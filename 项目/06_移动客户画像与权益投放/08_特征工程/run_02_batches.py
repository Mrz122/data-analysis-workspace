# -*- coding: utf-8 -*-
"""
特征批次逐批评估 —— 每一批单独归因，不做「一口气加完再比一次」

方法论 §11 第 2 条：每批次单独出数、单独记录增量，否则评审时讲不清哪一步起了作用。

协议（见 protocol.py）：
  · 5 折 StratifiedKFold(seed=20261029)，折内早停
  · 每批 = B0(24) + 本批新增，其余全同
  · 增量 = 本批 AUC − B0 AUC；对照尺度 = B0 的折间标准差（σ）

判断规则（事先定好，避免事后找理由）：
  · 增量 > +1σ        → 记为「有效」
  · |增量| ≤ 1σ       → 记为「噪声内，不采纳」
  · 增量 < −1σ        → 记为「有害」

跑法： python run_02_batches.py
产出： _输出/02_批次.txt、02_批次.csv、02_批次特征清单.csv
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P
import fe_blocks as F

OUT_TXT = os.path.join(P.OUT, '02_批次.txt')
if os.path.exists(OUT_TXT):
    os.remove(OUT_TXT)
sys.stdout = P.tee(OUT_TXT)

print('=' * 78)
print('特征批次逐批评估｜XGBoost · 5 折 · 折内早停')
print('=' * 78)

df, age_med, ratio_meds = P.load_batch('train')
y = P.make_label(df)
print(f'训练批 {len(df):,} 行｜正例率 {y.mean()*100:.2f}%｜B0 {len(P.B0)} 特征\n')

# ---- 基线
print('[基线] B0（24 个：通信侧 11 + APP 7 + 既有派生 6）')
base = P.cv_oof(df[P.B0], y, es=True, verbose=True)
SIG = base['fold_auc_std']
print(f'    折间标准差 σ = {SIG:.4f} ← 后续所有"增量"都以它为准绳\n')

rows = [{'批次': 'B0 基线', '新增特征数': 0, '合计特征数': len(P.B0),
         'AUC': base['AUC'], 'ΔAUC': 0.0, 'Δ相对σ': 0.0,
         'AP': base['AP'], 'KS': base['KS'],
         'Top1%': base['Top1%'], 'Top5%': base['Top5%'], '判定': '—'}]
detail = []

# ---- 逐批
edges_map = {}
for name, fn in F.BATCHES.items():
    new = fn(df)
    for k, v in new.items():
        df[k] = np.asarray(v, dtype=float)
    cols = P.B0 + list(new)
    r = P.cv_oof(df[cols], y, es=True)
    d = r['AUC'] - base['AUC']
    if d > SIG:
        verdict = '有效'
    elif d < -SIG:
        verdict = '有害'
    else:
        verdict = '噪声内'
    print(f'[{name}]  +{len(new)} 特征 → {len(cols)}')
    print(f'  AUC={r["AUC"]:.4f}  Δ={d:+.4f}  ({d/SIG:+.2f}σ)  '
          f'AP={r["AP"]:.4f}  Top1%={r["Top1%"]*100:5.2f}%  判定={verdict}')
    rows.append({'批次': name, '新增特征数': len(new), '合计特征数': len(cols),
                 'AUC': r['AUC'], 'ΔAUC': round(d, 4), 'Δ相对σ': round(d / SIG, 2),
                 'AP': r['AP'], 'KS': r['KS'],
                 'Top1%': r['Top1%'], 'Top5%': r['Top5%'], '判定': verdict})
    na = {k: round(float(pd.Series(df[k]).isna().mean()), 4) for k in new}
    for k in new:
        detail.append({'批次': name, '特征': k, '缺失率': na[k]})
    print(f'  新增特征缺失率：{ {k: f"{v:.2%}" for k, v in na.items() if v > 0} or "全部 0"}')
    df = df.drop(columns=list(new))
    print()

# ---- 分箱（要带边界，单独处理）
print('[FE5 等频分箱]  +6 特征（每列 10 档）')
bins, edges_map = F.fe5_bins(df, fit=True)
for k, v in bins.items():
    df[k] = np.asarray(v, dtype=float)
cols = P.B0 + list(bins)
r = P.cv_oof(df[cols], y, es=True)
d = r['AUC'] - base['AUC']
verdict = '有效' if d > SIG else ('有害' if d < -SIG else '噪声内')
print(f'  AUC={r["AUC"]:.4f}  Δ={d:+.4f}  ({d/SIG:+.2f}σ)  判定={verdict}')
print('  ⚠️ 这一批是**证伪性质**的：树模型本来就在连续值上找切点，'
      '等频分箱只是把候选切点从"所有取值"压到 9 个，理论上不该增益。')
rows.append({'批次': 'FE5 等频分箱', '新增特征数': len(bins), '合计特征数': len(cols),
             'AUC': r['AUC'], 'ΔAUC': round(d, 4), 'Δ相对σ': round(d / SIG, 2),
             'AP': r['AP'], 'KS': r['KS'], 'Top1%': r['Top1%'], 'Top5%': r['Top5%'],
             '判定': verdict})
for k in bins:
    detail.append({'批次': 'FE5 等频分箱', '特征': k, '缺失率': 0.0})
df = df.drop(columns=list(bins))
print()

# ---- 累计版：把所有「有效」与「噪声内但不害」的批次叠起来
POS = [n for n in F.BATCHES if n not in ('FE8 单调变换(证伪)',)]
print('[累计] B0 + 除证伪批外的全部 6 批')
acc = {}
for name in POS:
    acc.update(F.BATCHES[name](df))
bins2, _ = F.fe5_bins(df, edges_map=edges_map, fit=False)
acc.update(bins2)
for k, v in acc.items():
    df[k] = np.asarray(v, dtype=float)
cols = P.B0 + list(acc)
r = P.cv_oof(df[cols], y, es=True)
d = r['AUC'] - base['AUC']
print(f'  {len(cols)} 特征  AUC={r["AUC"]:.4f}  Δ={d:+.4f}  ({d/SIG:+.2f}σ)  '
      f'Top1%={r["Top1%"]*100:5.2f}%')
rows.append({'批次': '累计(除证伪批)', '新增特征数': len(acc), '合计特征数': len(cols),
             'AUC': r['AUC'], 'ΔAUC': round(d, 4), 'Δ相对σ': round(d / SIG, 2),
             'AP': r['AP'], 'KS': r['KS'], 'Top1%': r['Top1%'], 'Top5%': r['Top5%'],
             '判定': '—'})

print('\n' + '=' * 78)
print('汇总')
print('=' * 78)
tab = pd.DataFrame(rows)
print(tab.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

print(f'\n读法：σ={SIG:.4f} 是折间波动。任何 |Δ| < σ 的批次都不能说成"改进"——'
      '\n      换个随机种子就能翻转。这是本项目对特征工程的第一道纪律。')

n_eff = sum(1 for x in rows if x['判定'] == '有效')
n_noise = sum(1 for x in rows if x['判定'] == '噪声内')
n_bad = sum(1 for x in rows if x['判定'] == '有害')
print(f'\n判定分布：有效 {n_eff} 批 / 噪声内 {n_noise} 批 / 有害 {n_bad} 批')

tab.to_csv(os.path.join(P.OUT, '02_批次.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame(detail).to_csv(os.path.join(P.OUT, '02_批次特征清单.csv'),
                            index=False, encoding='utf-8-sig')

# 分箱边界落盘，测试批要复用同一把尺子
pd.DataFrame([{'列': k, '边界': ','.join(f'{x:.4f}' for x in v)}
              for k, v in edges_map.items()]).to_csv(
    os.path.join(P.OUT, '02_分箱边界.csv'), index=False, encoding='utf-8-sig')
print('\n已保存 02_批次.csv / 02_批次特征清单.csv / 02_分箱边界.csv')
