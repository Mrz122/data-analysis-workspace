# -*- coding: utf-8 -*-
"""演示：断点间隙很小（分布平滑）时，阈值怎么定。
三个角度：1) 间隙显著性bootstrap检验  2) 跨窗口断点稳定性  3) 分位数兜底法
"""
import numpy as np
import pandas as pd

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent.parent

FACT = str(ROOT / "2_metrics/output/fact_orders.csv")
df = pd.read_csv(FACT)
df = df[df['purchase_month'] >= '2017-01']

g = df.groupby('purchase_month').agg(delay_rate=('is_delayed', 'mean')).reset_index()
tmp = df[df['review_score'].notna()].groupby('purchase_month')['review_score'].apply(
    lambda s: (s <= 2).mean()).rename('bad_review_rate').reset_index()
g = g.merge(tmp, on='purchase_month')

rng = np.random.default_rng(42)

def gap_stats(s):
    sv = np.sort(np.asarray(s, dtype=float))
    gaps = np.diff(sv)
    i = int(np.argmax(gaps))
    return gaps[i], gaps[i] / np.median(gaps), sv[i], sv[i + 1]

def bootstrap_gap_pvalue(s, n=2000):
    """零假设：20个月值来自单一连续分布（无真实双状态）。
    用样本均值/方差生成正态样本，看真实最大间隙比落在随机分布的哪个位置。"""
    s = np.asarray(s, dtype=float)
    mu, sd = s.mean(), s.std(ddof=1)
    obs = gap_stats(s)[1]
    sim = np.array([gap_stats(rng.normal(mu, sd, len(s)))[1] for _ in range(n)])
    return obs, float((sim >= obs).mean())

for col in ['delay_rate', 'bad_review_rate']:
    s = g[col].values
    print(f'=== {col}（{len(s)}个月）===')
    print('  排序: ' + '  '.join(f'{v:.1%}' for v in np.sort(s)))

    mg, ratio, lo, hi = gap_stats(s)
    med = float(np.median(np.diff(np.sort(s))))
    print(f'  [角度1] 最大间隙: {lo:.1%} → {hi:.1%}（宽{mg:.1%}），中位间隙={med:.1%}，显著性比={ratio:.2f}')

    obs, p = bootstrap_gap_pvalue(s)
    verdict = '间隙显著，断点可用' if p <= 0.05 else '间隙与随机噪声无法区分，断点法失效'
    print(f'         bootstrap检验: 观测比={obs:.2f}，p={p:.3f} → {verdict}')

    print('  [角度2] 跨窗口稳定性（真断点应大致稳定，假断点会搬家）:')
    for label, sub in [('2017年12个月', g.loc[g['purchase_month'] < '2018-01', col].values),
                       ('2018年8个月  ', g.loc[g['purchase_month'] >= '2018-01', col].values)]:
        m, r, a, b = gap_stats(sub)
        print(f'    {label}: 断点={a:.1%} → {b:.1%}（比={r:.2f}）')

    print('  [角度3] 分位数兜底（阈值=告警预算的显式化）:')
    for q in [0.60, 0.75, 0.90]:
        th = float(np.quantile(s, q))
        alerts = g.loc[g[col] > th, 'purchase_month'].tolist()
        print(f'    阈值=P{int(q*100)}={th:.1%} → 设计告警频率{12*(1-q):.0f}次/年，历史触发{len(alerts)}个月: {alerts}')
    print()
