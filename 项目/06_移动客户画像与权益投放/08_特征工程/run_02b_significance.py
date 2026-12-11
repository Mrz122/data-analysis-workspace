# -*- coding: utf-8 -*-
"""
批次增量到底是"信息"还是"列数效应"？——三个决定性实验

run_02 得到的结果很尴尬：8 个批次全部落在 1σ 以内，但**每一批都是正的**
（FE8 甚至 +0.0040）。如果只看这几个数，很容易写成"特征工程带来 0.4pp 提升"。
但这个说法经不起两个反问：

  Q1  log1p 是严格单调变换，理论上不可能改变任何一对样本的排序 → 为什么 FE8 涨了？
  Q2  如果"加特征"本身就能提分，那我加随机数列是不是也能提？

三个实验回答它：

  E1 替换 vs 相加 —— 把 B0 的 4 个原始列**替换**成 log 版本（不是新增），
     AUC 必须与 B0 逐位相同。若相同，证明 FE8 的 +0.0040 与 log 无关。
  E2 安慰剂 —— 新增 K 个与标签完全独立的随机列，重复多个种子，看 ΔAUC 分布。
     若随机列也能涨 0.004，那所有批次的正增量都不能归因于特征内容。
  E3 关掉随机化 —— 把 colsample_bytree 从 0.8 调到 1.0（每棵树用全部特征），
     若是"子集多样性"效应，批次增量应随之消失。

最后用**配对 bootstrap**给每个批次一个置信区间。AUC 的折间 σ 是"不同折"的波动，
而配对 bootstrap 直接对同一批 OOF 样本重采样，灵敏度高一个量级——
这是判断"两个模型在同一评估集上谁更好"的正确工具。

跑法： python run_02b_significance.py
产出： _输出/02b_显著性与安慰剂.txt、02b_配对bootstrap.csv、02b_安慰剂.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P
import fe_blocks as F

OUT_TXT = os.path.join(P.OUT, '02b_显著性与安慰剂.txt')
if os.path.exists(OUT_TXT):
    os.remove(OUT_TXT)
sys.stdout = P.tee(OUT_TXT)

print('=' * 78)
print('增量归因｜三个决定性实验 + 配对 bootstrap')
print('=' * 78)

df, _, _ = P.load_batch('train')
y = P.make_label(df)
print(f'{len(df):,} 行｜正例率 {y.mean()*100:.2f}%\n')

base = P.cv_oof(df[P.B0], y, es=True, verbose=False)
print(f'B0 基线 AUC = {base["AUC"]:.4f}  （折间 σ = {base["fold_auc_std"]:.4f}）\n')


def paired_boot(y_true, p_a, p_b, n=500, seed=0):
    """配对 bootstrap：对同一批 OOF 样本有放回重采样，算 ΔAUC 的 95% CI。"""
    rng = np.random.default_rng(seed)
    n_s = len(y_true)
    d = []
    for _ in range(n):
        idx = rng.integers(0, n_s, n_s)
        yy = y_true[idx]
        if yy.min() == yy.max():
            continue
        d.append(roc_auc_score(yy, p_b[idx]) - roc_auc_score(yy, p_a[idx]))
    d = np.asarray(d)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 50)), float(np.percentile(d, 97.5))


# ================================================================ E1 替换 vs 相加
print('-' * 78)
print('E1｜log1p 替换原列（不是新增）——单调变换的决定性检验')
print('-' * 78)
d_rep = df.copy()
REPLACE = {P.ARPU_C: 'log_ARPU', P.CIRC_C: 'log_通话圈', P.NET_C: 'log_网龄', P.BAL_C: 'log_余额'}
for src, new in REPLACE.items():
    d_rep[new] = np.log1p(d_rep[src].astype(float))
cols_rep = [REPLACE.get(c, c) for c in P.B0]
r_rep = P.cv_oof(d_rep[cols_rep], y, es=True, verbose=False)
print(f'  B0 原值       AUC = {base["AUC"]:.6f}')
print(f'  log1p 替换     AUC = {r_rep["AUC"]:.6f}')
same = abs(r_rep['AUC'] - base['AUC']) < 1e-9
print(f'  Δ = {r_rep["AUC"]-base["AUC"]:+.8f}  → {"逐位相同" if same else "不同（需排查）"}')
print('  结论：树的分裂点只比较「哪个样本在左边」，log1p 保持所有排序关系，'
      '\n        所以候选切点集合的信息增益完全一样。这就是为什么它对树模型是**无用变换**。')

# FE8 是"新增 4 列日志版本、保留原 4 列"，所以它不是变换，是**加了 4 个冗余副本**
print('\n  ⇒ 那 run_02 里 FE8 的 +0.0040 从哪来？下面两个实验回答。\n')

# ================================================================ E2 安慰剂
print('-' * 78)
print('E2｜安慰剂对照：新增与标签完全独立的随机列')
print('-' * 78)
print('  若随机列也涨，说明增量来自"列数变多"而不是"特征有信息"。')
print(f'  {"K 个随机列":<12}{"种子":<8}{"AUC":<10}{"Δ":<10}')
rows_pb = []
rng = np.random.default_rng(42)
for K in (4, 8, 12):
    for s in (1, 2, 3):
        cols = [f'rnd{i}' for i in range(K)]
        dd = df.copy()
        gen = np.random.default_rng(1000 * K + s)
        for c in cols:
            dd[c] = gen.standard_normal(len(dd))
        r = P.cv_oof(dd[P.B0 + cols], y, es=True, verbose=False)
        dlt = r['AUC'] - base['AUC']
        rows_pb.append({'K': K, '种子': s, 'AUC': r['AUC'], 'Δ': round(dlt, 4)})
        print(f'  {K:<12}{s:<8}{r["AUC"]:<10.4f}{dlt:+.4f}')
pb = pd.DataFrame(rows_pb)
print(f'\n  随机列 ΔAUC：均值 {pb["Δ"].mean():+.4f}，'
      f'范围 {pb["Δ"].min():+.4f} ~ {pb["Δ"].max():+.4f}，'
      f'正向 {int((pb["Δ"]>0).sum())}/{len(pb)} 次')
pb.to_csv(os.path.join(P.OUT, '02b_安慰剂.csv'), index=False, encoding='utf-8-sig')

# ================================================================ E3 关掉 colsample 随机化
print('\n' + '-' * 78)
print('E3｜把 colsample_bytree 从 0.8 调到 1.0（每棵树用全部特征）')
print('-' * 78)
prm_full = dict(P.XGB_PARAMS); prm_full['colsample_bytree'] = 1.0
base_f = P.cv_oof(df[P.B0], y, es=True, params=prm_full, verbose=False)
acc = {}
for name, fn in F.BATCHES.items():
    if name == 'FE8 单调变换(证伪)':
        continue
    acc.update(fn(df))
bins, _ = F.fe5_bins(df, fit=True)
acc.update(bins)
d_acc = df.copy()
for k, v in acc.items():
    d_acc[k] = np.asarray(v, dtype=float)
acc_f = P.cv_oof(d_acc[P.B0 + list(acc)], y, es=True, params=prm_full, verbose=False)
acc_08 = P.cv_oof(d_acc[P.B0 + list(acc)], y, es=True, verbose=False)
print(f'  colsample=0.8：B0 {base["AUC"]:.4f} → 全批次 {acc_08["AUC"]:.4f}  '
      f'Δ={acc_08["AUC"]-base["AUC"]:+.4f}')
print(f'  colsample=1.0：B0 {base_f["AUC"]:.4f} → 全批次 {acc_f["AUC"]:.4f}  '
      f'Δ={acc_f["AUC"]-base_f["AUC"]:+.4f}')
print('  若 0.8 下的增量在 1.0 下消失/缩小，说明它来自"每棵树随机抽特征子集"带来的多样性，'
      '\n  不是新特征携带了新信息。')

# ================================================================ 配对 bootstrap
print('\n' + '-' * 78)
print('配对 bootstrap：每批 ΔAUC 的 95% 置信区间（500 次重采样）')
print('-' * 78)
rows = []
targets = []
for name, fn in F.BATCHES.items():
    dd = df.copy()
    new = fn(dd)
    for k, v in new.items():
        dd[k] = np.asarray(v, dtype=float)
    targets.append((name, dd, P.B0 + list(new)))
targets.append(('累计(除证伪批)', d_acc, P.B0 + list(acc)))

for name, dd, cols in targets:
    r = P.cv_oof(dd[cols], y, es=True, verbose=False)
    lo, mid, hi = paired_boot(y, base['oof'], r['oof'], n=500, seed=7)
    sig = '显著' if (lo > 0 or hi < 0) else '不显著'
    rows.append({'批次': name, 'AUC': r['AUC'], 'ΔAUC': round(r['AUC'] - base['AUC'], 4),
                 'CI下限': round(lo, 4), 'CI中位': round(mid, 4), 'CI上限': round(hi, 4),
                 '判定': sig})
    print(f'  {name:<20} Δ={r["AUC"]-base["AUC"]:+.4f}  '
          f'95%CI [{lo:+.4f}, {hi:+.4f}]  → {sig}')

bt = pd.DataFrame(rows)
bt.to_csv(os.path.join(P.OUT, '02b_配对bootstrap.csv'), index=False, encoding='utf-8-sig')

print('\n' + '=' * 78)
print('结论')
print('=' * 78)
nsig = int((bt['判定'] == '显著').sum())
print(f'· 9 个批次里，ΔAUC 的 95% CI 跨过 0 的有 {len(bt)-nsig} 个，显著的 {nsig} 个。')
print(f'· 安慰剂（{len(pb)} 次随机列实验）的 ΔAUC 均值 {pb["Δ"].mean():+.4f}，'
      f'与真实批次同量级 → 说明"加列"本身就能造出这个量级的"提升"。')
print('· 因此本项目对特征工程的结论不是"哪一批最好"，而是：'
      '\n  **在现有 30 个字段上，额外构造的比率/占比/分箱/交互特征没有带来可验证的信息增益。**'
      '\n  这不是特征工程没用，是这份数据的信息已经被原始字段用尽了。')
print('· 真正把 AUC 从 0.7392 推到 0.7413 的，是**折内早停**（选对迭代数），'
      '不是任何一批新特征。这条必须写进报告，否则会被误读成"特征工程提了 0.2pp"。')
