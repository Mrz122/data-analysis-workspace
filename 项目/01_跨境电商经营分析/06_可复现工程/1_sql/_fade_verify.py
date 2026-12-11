# -*- coding: utf-8 -*-
"""验证：尾部GMV"渐弱"曲线 = 配送时长D的存活曲线。
某日下单的订单被计入fact表的概率 = P(配送天数 <= 截止日-下单日)。
把"理论入选率"和"实际GMV/基线GMV"放一起对比。"""
import pandas as pd
import numpy as np

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent.parent

FACT = str(ROOT / "2_metrics/output/fact_orders.csv")
df = pd.read_csv(FACT)
df['ts'] = pd.to_datetime(df['order_purchase_timestamp'])
df = df[df['purchase_month'] >= '2017-01']

ds = np.sort(df['delivery_days'].values)
def p_le(t):
    return (ds <= t).mean()

print('=== 配送天数累计分布 P(送达<=t天) ===')
for t in [0, 5, 10, 15, 20, 25, 29]:
    print(f'  t={t:2d}天 -> {p_le(t):.0%}')

cutoff_day = df['ts'].max().normalize()
print('\n=== 理论入选率 vs 实际GMV留存率（8月逐日）===')
df['date'] = df['ts'].dt.normalize()
daily = df.groupby('date')['order_gmv'].sum()
base = daily[(daily.index >= '2018-07-15') & (daily.index <= '2018-08-11')]  # 干净区作基线

print(f"{'日期':<12}{'实际GMV':>9}{'基线GMV':>9}{'实际留存':>8}{'理论入选率':>9}")
for X in pd.date_range('2018-08-10', '2018-08-29'):
    same = [d for d in base.index if d.weekday() == X.weekday()]
    if not same:
        continue
    b = base[same].mean()
    act = daily.get(X, 0)
    remain = (cutoff_day - X).days
    print(f"{str(X.date()):<12}{act:>9.0f}{b:>9.0f}{act/b:>7.0%}{p_le(remain):>9.0%}")
