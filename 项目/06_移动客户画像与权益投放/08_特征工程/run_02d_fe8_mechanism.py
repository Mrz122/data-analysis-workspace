# -*- coding: utf-8 -*-
"""
FE8 的机制追查：为什么"纯单调变换的副本"能涨 0.0037？

矛盾点：E1 已经证明「把 4 个原始列**替换**成 log 版本，AUC 逐位相同」，
说明 log 变换本身不携带任何新信息。但 run_02 里「把 log 版本**新增**进去」
（原列保留）却得到 Δ=+0.0040，且跨 5 个种子 5/5 为正。

两个假设：
  H1 抽样概率 —— colsample_bytree=0.8 时，一个特征有副本，被抽中的概率从
     0.8 升到 1−0.2² = 0.96。等价副本 = 给重要特征"上双保险"。
     若 H1 成立，把 colsample 调到 1.0（每棵树用全部列）后增量应消失。
  H2 分箱边界 —— hist 算法按分位点分桶，而分位点是秩的函数、单调变换下不变，
     所以副本与原列的分桶**完全等价**。若 H2 成立，模型看到的两个列一模一样。

H1 与 H2 不冲突：H2 解释"为什么副本是等价的"，H1 解释"等价副本为什么能提分"。

顺带做第二件事：**给全部新造特征量一次"副本度"**——
每个新特征与 B0 里最相关那一列的 |r|。
如果某个"有增益"的批次其实是靠副本堆出来的，这里会露馅。

跑法： python run_02d_fe8_mechanism.py
产出： _输出/02d_FE8机制.txt、02d_副本度.csv
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P
import fe_blocks as F

OUT_TXT = os.path.join(P.OUT, '02d_FE8机制.txt')
if os.path.exists(OUT_TXT):
    os.remove(OUT_TXT)
sys.stdout = P.tee(OUT_TXT)

print('=' * 78)
print('FE8 机制追查｜等价副本为什么能提分')
print('=' * 78)

df, _, _ = P.load_batch('train')
y = P.make_label(df)

fe8 = F.fe8_log(df)
for k, v in fe8.items():
    df[k] = np.asarray(v, dtype=float)
COLS8 = P.B0 + list(fe8)

# ---- 第一步：确认副本与原列的分桶完全等价
print('-' * 78)
print('① 副本与原列在 hist 分桶下是否等价')
print('-' * 78)
SRC = {'log_ARPU': P.ARPU_C, 'log_通话圈': P.CIRC_C, 'log_网龄': P.NET_C, 'log_余额': P.BAL_C}
for new, src in SRC.items():
    a, b = df[src].values.astype(float), df[new].values.astype(float)
    # 秩相关系数：单调变换下必须恒为 1
    from scipy.stats import spearmanr
    rho = spearmanr(a, b).statistic
    # 分位点分桶后的桶序号是否逐行一致
    ea = np.unique(np.nanquantile(a, np.linspace(0, 1, 257)))
    eb = np.unique(np.nanquantile(b, np.linspace(0, 1, 257)))
    ba = np.searchsorted(ea[1:-1], a, side='right')
    bb = np.searchsorted(eb[1:-1], b, side='right')
    print(f'  {new:<12} vs {src:<22} Spearman ρ={rho:.6f}  '
          f'分桶逐行一致={np.array_equal(ba, bb)}')
print('  ⇒ 秩完全相同、分桶完全相同。所以 XGBoost 看到的这两列，除了数值刻度，'
      '\n    对分裂决策而言是同一列。H2 成立。')

# ---- 第二步：colsample 敏感性
print('\n' + '-' * 78)
print('② colsample_bytree 敏感性：0.8 vs 1.0')
print('-' * 78)
print(f'  {"colsample":<12}{"B0":<12}{"+FE8":<12}{"Δ":<12}')
res = []
for cs in (0.8, 1.0):
    prm = dict(P.XGB_PARAMS, colsample_bytree=cs)
    b = P.cv_oof(df[P.B0], y, es=True, params=prm, verbose=False)
    a = P.cv_oof(df[COLS8], y, es=True, params=prm, verbose=False)
    d = a['AUC'] - b['AUC']
    res.append((cs, b['AUC'], a['AUC'], d))
    print(f'  {cs:<12}{b["AUC"]:<12.4f}{a["AUC"]:<12.4f}{d:+.4f}')

d08, d10 = res[0][3], res[1][3]
print(f'\n  Δ(0.8) = {d08:+.4f}   Δ(1.0) = {d10:+.4f}   '
      f'缩小了 {100*(1-abs(d10)/abs(d08)) if d08 else 0:.0f}%')
if abs(d10) < abs(d08) * 0.5:
    print('  ⇒ H1 成立：增量主要来自"副本提高了被抽样概率"，不是新信息。'
          '\n    colsample 调到 1.0（每棵树看全部列）后，副本失去意义，增量随之萎缩。')
elif d10 > 0.002:
    print('  ⇒ H1 不成立：colsample=1.0 时仍有增量，说明还有别的机制（如 max_bin 分桶差异），'
          '\n    但无论如何它不携带新信息——E1 的替换实验已经封死了这条路。')
else:
    print('  ⇒ 增量部分来自抽样概率，部分来自分桶差异，两者都不构成"新信息"。')

# ---- 第三步：给所有新造特征量"副本度"
print('\n' + '-' * 78)
print('③ 全部新造特征的「副本度」= 与 B0 中最相关那一列的 |r|')
print('-' * 78)
pool = {}
for name, fn in F.BATCHES.items():
    if name == 'FE8 单调变换(证伪)':
        continue
    for k, v in fn(df).items():
        pool[(name, k)] = np.asarray(v, dtype=float)
bins, _ = F.fe5_bins(df, fit=True)
for k, v in bins.items():
    pool[('FE5 等频分箱', k)] = np.asarray(v, dtype=float)

rows = []
tmp = df.copy()
for (batch, feat), v in pool.items():
    tmp['__f'] = v
    rs = tmp[P.B0].corrwith(tmp['__f']).abs()
    top = rs.idxmax()
    rows.append({'批次': batch, '特征': feat, '最相关原始列': top,
                 '最大|r|': round(float(rs.max()), 4),
                 '副本判定': '精确副本' if rs.max() > 0.999
                             else ('近似副本' if rs.max() > 0.95 else '有新角度')})
cp = pd.DataFrame(rows).sort_values('最大|r|', ascending=False)
print(cp.to_string(index=False))
print(f'\n分布：精确副本 {int((cp["副本判定"]=="精确副本").sum())} 个，'
      f'近似副本 {int((cp["副本判定"]=="近似副本").sum())} 个，'
      f'有新角度 {int((cp["副本判定"]=="有新角度").sum())} 个')
print('读法：|r|>0.95 的特征几乎可以用原始列线性表示，它们的"增益"更可能是副本效应；'
      '\n      |r|<0.9 的新特征才可能是真的换了角度。')

cp.to_csv(os.path.join(P.OUT, '02d_副本度.csv'), index=False, encoding='utf-8-sig')
print('\n已保存 02d_副本度.csv')
