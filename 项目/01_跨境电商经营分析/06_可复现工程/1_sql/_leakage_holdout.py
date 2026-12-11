# -*- coding: utf-8 -*-
"""留出检验：监控阈值是否"用了答案再考试"？
用2017年12个月重新推导阈值（2018全年留出），对比全量法阈值，
再看2018年的告警是否复现。若两版阈值/告警一致 => 无实质循环论证。"""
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

train = g[g['purchase_month'] < '2018-01']
test = g[g['purchase_month'] >= '2018-01']

def largest_gap_mid(s):
    s = s.sort_values().reset_index(drop=True)
    gaps = (s - s.shift()).iloc[1:]
    i = gaps.idxmax()
    return (s[i-1] + s[i]) / 2, s[i-1], s[i]

for col in ['delay_rate', 'bad_review_rate']:
    th, lo, hi = largest_gap_mid(train[col])
    print(f'=== {col} ===')
    print(f'  仅用2017数据推阈值: 最大空隙 {lo:.1%}~{hi:.1%}, 中点阈值 = {th:.1%}')
    flagged = test[test[col] > th]
    for _, r in flagged.iterrows():
        print(f"  2018留出集告警: {r['purchase_month']} | {r[col]:.1%}")
    if len(flagged) == 0:
        print('  2018留出集无告警')
    print()
