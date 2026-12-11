# -*- coding: utf-8 -*-
"""
FE8 的最后一击：复制列 vs log 副本 —— 增量到底来自"复制"还是"变换"

已排除的两条：
  · H2 分桶差异 → 已证伪：log 副本与原列的 hist 分桶**逐行完全一致**（见 02d）。
  · H1 colsample 抽样 → 已证伪：colsample=1.0 时增量不但没消失，还略升。

那就只剩一个可能：**"多一列"这件事本身**。所以直接测最干净的版本——
把原始列**原样复制**一份（数值完全相同，不做任何变换）：

  A  B0 + 复制 4 个「重要列」（ARPU / 通话圈 / 网龄 / 余额）
  B  B0 + 复制 4 个「不重要列」（实名 / 大学生 / 4G不健康 / 黑名单）
  C  B0 + 4 个随机列（已测：−0.0015）

若 A 涨、B 不涨，说明机制是**给重要特征做了一次隐式加权**：
副本提高了该特征在列采样里的代表比例，等价于"这棵树更可能用到它"。
这与特征内容无关，任何数据集上复制强特征都能复现。

这个实验的意义不是"能不能用"——用它就是刷分。
它的意义是给"特征工程有效"这个说法设一道反证：
**如果一个新特征的增益，和"把老特征复制一份"的增益一样大，那它就不算新特征。**

跑法： python run_02e_replicate.py
产出： _输出/02e_复制列对照.txt
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P

OUT_TXT = os.path.join(P.OUT, '02e_复制列对照.txt')
if os.path.exists(OUT_TXT):
    os.remove(OUT_TXT)
sys.stdout = P.tee(OUT_TXT)

print('=' * 78)
print('复制列对照｜增量来自"复制"还是"变换"')
print('=' * 78)

df, _, _ = P.load_batch('train')
y = P.make_label(df)
base = P.cv_oof(df[P.B0], y, es=True, verbose=False)
print(f'B0：{len(P.B0)} 个特征，AUC {base["AUC"]:.4f}（折间 σ {base["fold_auc_std"]:.4f}）\n')

IMPORTANT = [P.ARPU_C, P.CIRC_C, P.NET_C, P.BAL_C]
MINOR = ['用户实名制是否通过核实', '是否大学生客户', '是否4G不健康客户', '是否黑名单客户']

cases = []
# A 复制重要列
d = df.copy()
cols = list(P.B0)
for c in IMPORTANT:
    d[f'{c}__copy'] = d[c].astype(float)
    cols.append(f'{c}__copy')
cases.append(('A 复制 4 个重要列', cols, d))

# B 复制不重要列
d2 = df.copy()
cols2 = list(P.B0)
for c in MINOR:
    d2[f'{c}__copy'] = d2[c].astype(float)
    cols2.append(f'{c}__copy')
cases.append(('B 复制 4 个不重要列', cols2, d2))

# C log 副本（复测，作为对照）
d3 = df.copy()
cols3 = list(P.B0)
for src, nm in [(P.ARPU_C, 'log_ARPU'), (P.CIRC_C, 'log_通话圈'),
                (P.NET_C, 'log_网龄'), (P.BAL_C, 'log_余额')]:
    d3[nm] = np.log1p(d3[src].astype(float))
    cols3.append(nm)
cases.append(('C 4 个 log 副本', cols3, d3))

print(f'{"用例":<22}{"特征数":<8}{"AUC":<10}{"Δ":<10}')
rows = []
for name, cols, dd in cases:
    r = P.cv_oof(dd[cols], y, es=True, verbose=False)
    dlt = r['AUC'] - base['AUC']
    rows.append({'用例': name, '特征数': len(cols), 'AUC': r['AUC'], 'ΔAUC': round(dlt, 4)})
    print(f'{name:<22}{len(cols):<8}{r["AUC"]:<10.4f}{dlt:+.4f}')

tab = pd.DataFrame(rows)
dA = tab.loc[0, 'ΔAUC']
dB = tab.loc[1, 'ΔAUC']
dC = tab.loc[2, 'ΔAUC']

print('\n' + '-' * 78)
print('结论')
print('-' * 78)
print(f'· 复制**重要**列：Δ = {dA:+.4f}')
print(f'· 复制**不重要**列：Δ = {dB:+.4f}')
print(f'· log 副本（等价于复制的另一种写法）：Δ = {dC:+.4f}')
if dA > 0.002 and abs(dB) < 0.002:
    print('\n⇒ 机制确认：**给强特征复制一份 = 隐式加权**。与变换无关，与信息无关。'
          '\n  这也解释了为什么 FE8 的 +0.0040 与"log"毫无关系——'
          '\n  真正起作用的是"多了一列强特征"，而不是"取了对数"。')
elif abs(dA - dB) < 0.002:
    print('\n⇒ 复制重要列与不重要列效果接近，说明机制不是"加权"，需进一步排查。')
else:
    print('\n⇒ 结果与预期不符，需进一步排查。')

print('\n**这条对特征工程的意义**：')
print('  评价一个新特征值不值，不能只看 ΔAUC。要先问一句：'
      '\n  「把这个新特征换成"把某个老特征复制一份"，能不能拿到同样的增益？」'
      '\n  能，就说明增益来自"列变多/强特征被加权"，不是新信息。')
print('\n**同时它也解释了一个常见现象**：很多人做特征工程后指标变好，'
      '\n  做的其实是"复制强特征"或"平行移动刻度"，而不是引入新信息。'
      '\n  本项目把这条单独立项，就是为了不让 FE8 那 +0.0040 混进"特征工程收益"。')

tab.to_csv(os.path.join(P.OUT, '02e_复制列对照.csv'), index=False, encoding='utf-8-sig')
print('\n已保存 02e_复制列对照.csv')
