# -*- coding: utf-8 -*-
"""演示：阈值是怎么从数据分布里"读"出来的。"""
import pandas as pd

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent.parent

FACT = str(ROOT / "2_metrics/output/fact_orders.csv")
df = pd.read_csv(FACT)
df = df[df['purchase_month'] >= '2017-01']

g = df.groupby('purchase_month').agg(
    delay_rate=('is_delayed', 'mean'),
).reset_index()
tmp = df[df['review_score'].notna()].groupby('purchase_month')['review_score'].apply(
    lambda s: (s <= 2).mean()).rename('bad_review_rate').reset_index()
g = g.merge(tmp, on='purchase_month')

for col, th in [('delay_rate', 0.12), ('bad_review_rate', 0.15)]:
    s = g[col].sort_values().reset_index(drop=True)
    print(f'=== {col} 月度值排序（共{len(s)}个月）===')
    print(' ', '  '.join(f'{v:.1%}' for v in s))
    print(f'  分位数: P50={s.quantile(.5):.1%}  P75={s.quantile(.75):.1%}  P90={s.quantile(.9):.1%}  P95={s.quantile(.95):.1%}')
    print(f'  我的阈值 {th:.0%} 落在哪: 高于 {sum(s < th)}/{len(s)} 个月的水平')
    below, above = s[s < th], s[s >= th]
    gap = above.iloc[0] - below.iloc[-1]
    print(f'  断点检查: 阈值下方最大值={below.iloc[-1]:.1%}, 上方最小值={above.iloc[0]:.1%}, 中间空隙={gap:.1%}')
    print()
