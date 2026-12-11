# -*- coding: utf-8 -*-
"""平衡版指标监控：复杂度接近旧版，检出能力接近新版。
最终只保留两条规则：
- R2快报（周）：本周GMV vs 前4周均值，只监控下行(<-40%)→P1。
  砍掉上行监控(暴涨多为大促/增长，交给月报复盘)、砍掉白名单机制
  (节假日误报一年一两次，在告警记录里注释即可，不值得维护系统)。
- 月度环比：降级为复盘展示指标，不告警。
保留：边界裁剪(delivered-only截尾)、T+7发现速度、4周warmup(比8周快一个月)。
"""
import pandas as pd

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent.parent

FACT = str(ROOT / "2_metrics/output/fact_orders.csv")

df = pd.read_csv(FACT)
df['ts'] = pd.to_datetime(df['order_purchase_timestamp'])
df = df[df['purchase_month'] >= '2017-01']

# ---- 月度层：R1完整性 + R3履约红线 + R4口碑红线 ----
g = df.groupby('purchase_month').agg(
    orders=('order_id', 'nunique'),
    delay_rate=('is_delayed', 'mean'),
).reset_index()
tmp = df[df['review_score'].notna()].groupby('purchase_month')['review_score'].apply(
    lambda s: (s <= 2).mean()).rename('bad_review_rate').reset_index()
g = g.merge(tmp, on='purchase_month')

for i in range(1, len(g)):
    cur, prev, m = g.iloc[i], g.iloc[i - 1], g.iloc[i]['purchase_month']
    if cur['orders'] / prev['orders'] - 1 < -0.5:
        print(f"  [严重] {m} | R1 完整性 | 订单量环比 {cur['orders']/prev['orders']-1:.0%}")
    if cur['delay_rate'] > 0.12:
        print(f"  [严重] {m} | R3 履约红线 | 延迟率 {cur['delay_rate']:.1%}")
    if cur['bad_review_rate'] > 0.15:
        print(f"  [警告] {m} | R4 口碑红线 | 差评率 {cur['bad_review_rate']:.1%}")

# ---- R2 平衡版：周GMV下行快报 ----
p95 = df['delivery_days'].quantile(0.95)
cutoff = df['ts'].max() - pd.Timedelta(days=p95)
wk = df.set_index('ts').resample('W')['order_gmv'].sum().reset_index()
wk.columns = ['week', 'gmv']
wk = wk[wk['week'] <= cutoff]

print('\n=== R2 平衡版：周GMV vs 前4周均值，仅下行 ===')
hits = 0
for i in range(4, len(wk)):
    cur, w = wk.iloc[i]['gmv'], wk.iloc[i]['week']
    dev = cur / wk.iloc[i - 4:i]['gmv'].mean() - 1
    if dev < -0.4:
        hits += 1
        print(f'  [P1] {w.date()} | 较前4周均值 {dev:+.0%}')
print(f'共 {hits} 条（旧版月环比：0条下行告警；完整版：1条P1+复杂度×4）')
