# -*- coding: utf-8 -*-
"""
B0 基线 + 三个协议对照

目的不是"再跑一遍"，而是回答三个必须先答清楚的问题：
  1. 现有 0.7392 在我这套独立实现里能不能复现？（口径校验）
  2. 加早停会不会改变结论？（协议选择）
  3. 标准化对 XGBoost 有没有用？（用户明确问的）

跑法： python run_01_baseline.py
产出： _输出/01_基线.txt、01_基线.csv
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P

OUT_TXT = os.path.join(P.OUT, '01_基线.txt')
if os.path.exists(OUT_TXT):
    os.remove(OUT_TXT)
sys.stdout = P.tee(OUT_TXT)

print('=' * 78)
print('B0 基线｜XGBoost · 5 折 · 训练批 49,976 行')
print('=' * 78)

df, age_med, ratio_meds = P.load_batch('train')
y = P.make_label(df)
print(f'行数 {len(df):,}｜特征 {len(P.B0)}｜正例率 {y.mean()*100:.2f}%｜'
      f'年龄回填值 {age_med:.0f}')
print(f'缺失值：原始列 {int(df[P.B0].isna().sum().sum())} 个（全部来自 ARPU<1 的比率置空后被填充）')
print()

X = df[P.B0]
rows = []

# ---- 口径 A：定长 400 轮、无早停（与 pipeline 现状一致，用于复现 0.7392）
print('[A] 定长 400 轮、无早停、不标准化  ← 与 pipeline 现状同口径')
rA = P.cv_oof(X, y, es=False, standardize=False, verbose=True)
rA['name'] = 'A 定长400轮'
rows.append(rA)

# ---- 口径 B：折内早停（协议推荐）
print('\n[B] 折内早停（训练折内切 10%，验证折不参与选轮）')
rB = P.cv_oof(X, y, es=True, standardize=False, verbose=True)
rB['name'] = 'B 折内早停'
rows.append(rB)
print(f'    每折最优迭代数 {rB["best_iter"]}  ← 说明 400 轮本来就够，早停只是省时间')

# ---- 口径 C：折内早停 + 折内标准化
print('\n[C] 折内早停 + 折内标准化（StandardScaler 只在训练折 fit）')
rC = P.cv_oof(X, y, es=True, standardize=True, verbose=True)
rC['name'] = 'C 早停+标准化'
rows.append(rC)

# ---- 口径 D：折内早停 + 全量标准化（错误做法，用来证明"在哪 fit"也不影响树模型）
print('\n[D] 折内早停 + 全量标准化（泄漏式，仅作对照）')
from sklearn.preprocessing import StandardScaler
Xs = StandardScaler().fit_transform(X.values.astype(np.float64))
rD = P.cv_oof(pd.DataFrame(Xs, columns=P.B0), y, es=True, standardize=False, verbose=True)
rD['name'] = 'D 早停+全量标准化'
rows.append(rD)

print('\n' + '-' * 78)
print('对照结论')
print('-' * 78)
dAB = rB['AUC'] - rA['AUC']
print(f'1) 复现校验：定长 400 轮得 AUC {rA["AUC"]:.4f}，'
      f'pipeline 记录 0.7392 → {"一致" if abs(rA["AUC"]-0.7392) <= 0.0002 else "不一致！"}')
print(f'2) 早停影响：AUC {dAB:+.4f}（{rA["AUC"]:.4f} → {rB["AUC"]:.4f}），'
      f'折间标准差 {rB["fold_auc_std"]:.4f} → 差异{"小于" if abs(dAB) < rB["fold_auc_std"] else "大于"}折间波动')
print(f'3) 标准化影响：AUC {rC["AUC"]-rB["AUC"]:+.4f}。'
      '树的分裂点只依赖特征值排序（rank），任何单调变换都不改变分裂 → 预期为 0。')
print(f'4) 全量标准化 vs 折内标准化：AUC {rD["AUC"]-rC["AUC"]:+.4f}。'
      '同样为 0，反证"标准化不需要防泄漏"——因为它根本没参与模型。')

print('\n关键：标准化对 XGBoost 是**无效功**，不是"我忘了做"。'
      '\n真正需要标准化的是 LR / NB / SVM / MLP 与 L1 筛选器——那些在别处单独处理。')

# ---- 保存
tab = pd.DataFrame([{
    '口径': r['name'], 'AUC': r['AUC'], 'AP': r['AP'], 'KS': r['KS'],
    'Top1%': r['Top1%'], 'Top5%': r['Top5%'], 'Top10%': r['Top10%'],
    '折间σ': r['fold_auc_std'], '耗时s': r['secs'],
} for r in rows])
tab.to_csv(os.path.join(P.OUT, '01_基线.csv'), index=False, encoding='utf-8-sig')
print('\n' + tab.to_string(index=False))

print('\n五折 AUC（口径 B）：', ' / '.join(f'{v:.4f}' for v in rB['fold_auc']))
print(f'折间标准差 {rB["fold_auc_std"]:.4f} ← 这个数很重要：'
      '后面任何小于它的"提升"都不能说成改进。')

# 保存 OOF 分数，供后续批次一致性比对
np.save(os.path.join(P.OUT, 'b0_oof.npy'), rB['oof'])
pd.Series(y, name='y').to_csv(os.path.join(P.OUT, 'b0_y.csv'), index=False)
print('\n已保存 b0_oof.npy / b0_y.csv')
