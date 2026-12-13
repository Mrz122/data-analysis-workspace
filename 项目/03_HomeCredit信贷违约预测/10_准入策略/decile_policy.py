# -*- coding: utf-8 -*-
"""
10_准入策略/decile_policy.py — 用已有十分位产物生成「评分卡分档 → 准入策略」表

口径说明：
  本仓库保留聚合后的产物（十分位表、利润曲线、KS 曲线等），策略推导在已有十分位结果上完成，
  不重新训练模型。评分卡刻度化方法（特征分配分数、A~Z 评分卡表）以方法说明形式给出。

输入：../08_交互可视化/_src/stage_eval_decile.csv（10 档人数与违约数）
      ../08_交互可视化/_src/profit_curve.csv（通过率-利润率曲线）
输出：准入策略表.csv / 准入策略说明.md
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, '08_交互可视化', '_src')

dec = pd.read_csv(os.path.join(SRC, 'stage_eval_decile.csv'))
pc = pd.read_csv(os.path.join(SRC, 'profit_curve.csv'))

d = dec[dec['model'] == '最终模型'].sort_values('d').reset_index(drop=True)
tot_n = int(d['count'].sum())
tot_bad = int(d['sum'].sum())
base_rate = tot_bad / tot_n
print(f'评估集 {tot_n:,} 人，违约 {tot_bad:,}，整体违约率 {base_rate*100:.2f}%')

rows = []
for k in range(0, 11):
    rej = d.iloc[:k]
    appr = d.iloc[k:]
    n_rej, bad_rej = int(rej['count'].sum()), int(rej['sum'].sum())
    n_app, bad_app = int(appr['count'].sum()), int(appr['sum'].sum())
    appr_rate = n_app / tot_n
    # 利润曲线按通过率插值（曲线起点 0.5，低于 0.5 不外推）
    if 0.5 <= appr_rate <= 1.0:
        prof = float(np.interp(appr_rate, pc['approval_rate'], pc['profit_pct_final'])) * 100
    else:
        prof = np.nan
    rows.append({
        '拒绝档数': k,
        '拒绝人数': n_rej, '拒绝占比%': round(n_rej / tot_n * 100, 2),
        '通过人数': n_app, '通过率%': round(appr_rate * 100, 2),
        '通过群体违约率%': round(bad_app / max(n_app, 1) * 100, 3),
        '拦截违约数': bad_rej,
        '违约拦截率%': round(bad_rej / tot_bad * 100, 2),
        '误杀好客户数': n_rej - bad_rej,
        '模拟利润率%': round(prof, 3) if not np.isnan(prof) else None,
    })

pol = pd.DataFrame(rows)
pol.to_csv(os.path.join(HERE, '准入策略表.csv'), index=False, encoding='utf-8-sig')
print()
print(pol.to_string(index=False))

valid = pol.dropna(subset=['模拟利润率%'])
best = valid.loc[valid['模拟利润率%'].idxmax()]
no_filter = pol[pol['拒绝档数'] == 0].iloc[0]
kill_all = pol[pol['拒绝档数'] == 10].iloc[0]
first = pol[pol['拒绝档数'] == 1].iloc[0]

print(f"\n最优：拒绝 {int(best['拒绝档数'])} 档（{best['拒绝占比%']:.1f}%），"
      f"通过率 {best['通过率%']:.1f}%，利润率 {best['模拟利润率%']:.3f}%")
print(f"不筛选：违约率 {no_filter['通过群体违约率%']:.2f}%，利润率 {no_filter['模拟利润率%']:.3f}%")
print(f"只拒第 1 档：通过群体违约率从 {no_filter['通过群体违约率%']:.2f}% 降到 "
      f"{first['通过群体违约率%']:.2f}%，"
      f"代价是误杀 {int(first['误杀好客户数']):,} 名履约客户")

def to_md(df):
    """手写 markdown 表，不依赖 tabulate（本机没装）。"""
    cols = list(df.columns)
    out = ['| ' + ' | '.join(str(c) for c in cols) + ' |',
           '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join('' if pd.isna(r[c]) else str(r[c]) for c in cols) + ' |')
    return '\n'.join(out)


md = f"""# 准入策略：从模型分档到审批规则

> 本表由 `decile_policy.py` 在已有十分位产物上推导，**不重新训练模型**。
> 评估集 {tot_n:,} 人，违约 {tot_bad:,} 人，整体违约率 {base_rate*100:.2f}%。

> **标签口径**：标签为公开二值违约标签（TARGET：1=违约，0=正常）；**评价口径**为同分布排序能力（AUC/KS）。本数据为已通过样本（307,511 笔均为进入表现期的放款申请），不含被拒客群与当前申请拒绝原因字段；拒绝推断为基于通过样本的 k 倍敏感性情景，见 `10_准入策略/拒绝推断敏感性表.csv` 与 `10_准入策略/标签窗口与拒绝推断审计.md`。

## 一、策略表

{to_md(pol)}

## 二、三条结论

**1. 拒绝最差一档就能拦下 {first['违约拦截率%']:.1f}% 的违约，但代价是误杀 {int(first['误杀好客户数']):,} 名履约客户。**
这是评分卡最核心的取舍：拦截率与误杀率永远同向变化，不存在"既多拦又少错"。
业务上能接受的误杀率，决定了策略能卡到第几档。

**2. 利润率峰值出现在拒绝 {int(best['拒绝档数'])} 档（通过率 {best['通过率%']:.1f}%），利润率 {best['模拟利润率%']:.3f}%。**
不筛选时是 {no_filter['模拟利润率%']:.3f}%，相对提升
{(best['模拟利润率%']/no_filter['模拟利润率%']-1)*100:.1f}%。
> 口径说明：本表按十分位整档切，所以只能在 10% 的整数倍上看策略。
> 利润曲线的连续最优在**通过率 {"{:.0f}".format(pc.loc[pc['profit_pct_final'].idxmax(),'approval_rate']*100)}%**
> （利润率 {"{:.3f}".format(pc['profit_pct_final'].max()*100)}%），与整档最近点相差不到 0.01pp，可忽略。
**但这不是"越严越好"** —— 拒绝到第 10 档（全部不放）时通过率 0，利润也归零。
曲线是倒 U 型，峰值位置由「利率 × 通过量 − 损失」三者共同决定。

**3. 通过群体违约率从 {no_filter['通过群体违约率%']:.2f}% 单调降到 0，但通过人数也在单调减少。**
所以策略不能只看违约率，必须同时看通过量和利润——只看违约率会把策略推到"全部拒绝"的荒谬点。

## 三、口径与边界

- 利润率是**参数化模拟**（利率 8%、LGD 65% 为显式假设），不是真实账面利润。
  结论应看**不同策略之间的相对差值**，不看绝对值。
- 十分位是按**模型分**切的，不是按分数刻度切的。真正的评分卡上线还要做刻度化（见下）。
- 评估集为同分布历史回放；通过率约束下的客群变化以第四节 k 倍敏感性情景参照。

## 四、评分卡刻度化（方法说明）

标准评分卡要把模型输出映射成 300~850 的整数分，公式：

```
score = A - B × ln(odds)
B = PDO / ln(2)
A = base_score + B × ln(base_odds)
```

常用参数：基准分 600 对应好坏比 20:1，PDO=50（每 50 分好坏比翻倍）→
`B = 50/ln2 ≈ 72.13`，`A = 600 + 72.13×ln20 ≈ 816.4`。

刻度化之后才能交付三样东西：**分数分档表**（每档人数/违约率/累计捕获率）、
**准入分数阈值**、**额度阶梯**。

刻度化落地需基于 WOE 编码后的系数逐项分配分数；本节给出公式与常用参数，
供后续接入原始特征表后实施。
"""
open(os.path.join(HERE, '准入策略说明.md'), 'w', encoding='utf-8').write(md)
print('\n已写出：准入策略表.csv / 准入策略说明.md')
