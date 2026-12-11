# -*- coding: utf-8 -*-
"""思想实验：把数据截止日从8-29挪到7-29，看6-7月的"渐弱"如何跟着搬家。
模拟方法：剔除 order_delivered_customer_date > 模拟截止日 的订单，
等价于"数据集在7月29日导出"时的 delivered 快照。"""
import pandas as pd
import numpy as np

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent.parent

FACT = str(ROOT / "2_metrics/output/fact_orders.csv")
df = pd.read_csv(FACT)
df['ts'] = pd.to_datetime(df['order_purchase_timestamp'])
df['dlv'] = pd.to_datetime(df['order_delivered_customer_date'])
df = df[df['purchase_month'] >= '2017-01']

print('=== 真实数据集的时间边界 ===')
print('最后下单时间:', df['ts'].max())
print('最晚送达日期:', df['dlv'].max())
print('最早送达日期:', df['dlv'].min())

SIM = pd.Timestamp('2018-07-29')
sim = df[df['dlv'] <= SIM].copy()
ds = np.sort(sim['delivery_days'].values)
def p_le(t):
    return (ds <= t).mean()

sim['date'] = sim['ts'].dt.normalize()
daily = sim.groupby('date')['order_gmv'].sum()
base = daily[(daily.index >= '2018-05-15') & (daily.index <= '2018-06-11')]

print('\n=== 模拟：截止日=7-29 时，6月/7月的日GMV留存 ===')
print(f"{'日期':<12}{'实际GMV':>9}{'基线GMV':>9}{'实际留存':>8}{'理论入选率':>9}")
for X in pd.date_range('2018-06-10', '2018-07-29'):
    same = [d for d in base.index if d.weekday() == X.weekday()]
    if not same:
        continue
    b = base[same].mean()
    act = daily.get(X, 0)
    remain = (SIM.normalize() - X).days
    print(f"{str(X.date()):<12}{act:>9.0f}{b:>9.0f}{act/b:>7.0%}{p_le(remain):>9.0%}")
