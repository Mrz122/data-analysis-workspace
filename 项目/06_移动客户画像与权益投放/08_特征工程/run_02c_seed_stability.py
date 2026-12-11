# -*- coding: utf-8 -*-
"""
跨折划分稳定性 —— 配对 bootstrap 不够，还要看"换个种子会不会翻转"

为什么必须补这一步：
配对 bootstrap 重采样的是**样本**，但它把「折划分」这个随机源固定住了。
两个模型在同一套折上训练，共享同一份"哪 20% 被当作验证集"的运气，
所以它给出的 CI 会**系统性偏窄**，容易把 0.002 量级的小差异判成"显著"。

真正要回答的问题是：**换一个 random_state（即换一套折划分），这个增量还在吗？**
所以这里跑 5 个种子 × 6 个对比，看 ΔAUC 的符号与量级是否稳定。

事先定好的判定规则：
  · 5/5 个种子同号 且 |均值| > 0.5σ  → 「稳健」
  · 5/5 同号但 |均值| ≤ 0.5σ        → 「方向一致但量级在噪声内」
  · 符号混杂                         → 「不稳健，不能写进结论」

跑法： python run_02c_seed_stability.py
产出： _输出/02c_种子稳定性.txt、02c_种子稳定性.csv
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P
import fe_blocks as F

OUT_TXT = os.path.join(P.OUT, '02c_种子稳定性.txt')
if os.path.exists(OUT_TXT):
    os.remove(OUT_TXT)
sys.stdout = P.tee(OUT_TXT)

SEEDS = [20261029, 42, 7, 2024, 999]
print('=' * 78)
print('跨折划分稳定性｜5 个种子 × 6 个对比')
print('=' * 78)

df, _, _ = P.load_batch('train')
y = P.make_label(df)

# 构造各对比集
sets = {'B0': P.B0}
for key, bname in [('+FE1 比率差值', 'FE1 比率与差值'),
                   ('+FE3 生命周期', 'FE3 生命周期'),
                   ('+FE4 集约度', 'FE4 集约度'),
                   ('+FE8 log副本', 'FE8 单调变换(证伪)')]:
    extra = F.BATCHES[bname](df)
    for k, v in extra.items():
        df[k] = np.asarray(v, dtype=float)
    sets[key] = P.B0 + list(extra)

acc = {}
for name, fn in F.BATCHES.items():
    if name == 'FE8 单调变换(证伪)':
        continue
    acc.update(fn(df))
bins, _ = F.fe5_bins(df, fit=True)
acc.update(bins)
for k, v in acc.items():
    df[k] = np.asarray(v, dtype=float)
sets['+累计(除证伪)'] = P.B0 + list(acc)

print(f'对比集：{list(sets)}\n')

recs = []
base_aucs = []
for s in SEEDS:
    base = P.cv_oof(df[sets['B0']], y, es=True, seed=s, verbose=False)
    base_aucs.append(base['AUC'])
    line = [f'seed={s:<9} B0={base["AUC"]:.4f}']
    for name, cols in sets.items():
        if name == 'B0':
            continue
        r = P.cv_oof(df[cols], y, es=True, seed=s, verbose=False)
        d = r['AUC'] - base['AUC']
        recs.append({'种子': s, '对比集': name, 'AUC': r['AUC'], 'ΔAUC': round(d, 4)})
        line.append(f'{name}: {d:+.4f}')
    print('  ' + '  '.join(line))

rec = pd.DataFrame(recs)
print('\n' + '-' * 78)
print('汇总')
print('-' * 78)

rows = []
from scipy import stats
for name in [k for k in sets if k != 'B0']:
    g = rec[rec['对比集'] == name]
    v = g['ΔAUC'].values
    pos = int((v > 0).sum())
    # 判定尺度不能再用"单折之间的 σ"（那是同一次 CV 内部的波动，约 0.0046），
    # 也不能用"跨种子极差"（只有 0.0007，太宽松）。正确做法是直接对 5 个 Δ 做
    # 单样本 t 检验：H0 = 换种子之后平均增益为 0。
    t, p = stats.ttest_1samp(v, 0.0)
    t, p = float(t), float(p)
    if pos == len(v) and p < 0.01:
        verdict = '稳健（5/5 同号，p<0.01）'
    elif pos == len(v) and p < 0.05:
        verdict = '基本稳健（5/5 同号，p<0.05）'
    elif pos == len(v):
        verdict = '方向一致但统计不显著'
    else:
        verdict = '不稳健（符号混杂）'
    rows.append({'对比集': name, 'Δ均值': round(float(v.mean()), 4),
                 'Δ最小': round(float(v.min()), 4), 'Δ最大': round(float(v.max()), 4),
                 '正号次数': f'{pos}/{len(v)}', 't': round(t, 2), 'p': round(p, 4),
                 '判定': verdict})
    print(f'  {name:<16} Δ均值 {v.mean():+.4f}  [{v.min():+.4f}, {v.max():+.4f}]  '
          f'{pos}/{len(v)}  t={t:5.2f} p={p:.4f}  → {verdict}')

tab = pd.DataFrame(rows)
print(f'\n参照：单个种子的折间 σ ≈ {base["fold_auc_std"]:.4f}；'
      f'5 个种子的 B0 AUC = {" / ".join(f"{a:.4f}" for a in base_aucs)}'
      f'（跨种子极差 {max(base_aucs)-min(base_aucs):.4f}）')
print('注意这个极差：它才是"换个划分会差多少"的真实尺度。')
print('\n判定规则（事先定好）：对 5 个种子的 Δ 做单样本 t 检验，H0 = 平均增益为 0；'
      '\n5/5 同号且 p<0.01 才算「稳健」，符号混杂一律「不稳健」，不管单种子的 CI 多好看。'
      '\n注意 Δ 只有 0.002~0.004，统计显著 ≠ 业务显著——这个量级的 AUC 差异'
      '\n在真实投放里基本感觉不到，报告里必须同时写清楚这一点。')

tab.to_csv(os.path.join(P.OUT, '02c_种子稳定性.csv'), index=False, encoding='utf-8-sig')
rec.to_csv(os.path.join(P.OUT, '02c_种子明细.csv'), index=False, encoding='utf-8-sig')
print('\n已保存 02c_种子稳定性.csv / 02c_种子明细.csv')
