import pandas as pd

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(str(ROOT / "2_metrics/output/fact_orders.csv"))

def kpi(d, label):
    n = d.order_id.nunique()
    if len(d) == 0:
        print(f'{label}: 无数据'); return
    bad = (d.review_score <= 2).sum()
    scored = d.review_score.notna().sum()
    print(f'{label}: 差评率={bad/scored:.2%} | 准时率={1-d.is_delayed.mean():.2%} | '
          f'配送={d.delivery_days.mean():.1f} | 评分={d.review_score.mean():.2f} | 订单={n:,}')

print('=== 全量基准 ===')
kpi(df, '全量')
print()
print('=== 假设1: 各支付方式 ===')
for pt, g in df.groupby('payment_type'):
    kpi(g, f'  {pt}')
print()
print('=== 假设2: 各配送区间（直方图点击残留?） ===')
bins = [(0,7,'0-7天'), (8,15,'8-15天'), (16,25,'16-25天'), (26,999,'25天+')]
for lo, hi, lab in bins:
    kpi(df[(df.delivery_days>=lo)&(df.delivery_days<=hi)], f'  {lab}')
print()
print('=== 假设3: delivery_days非空子集 ===')
kpi(df[df.delivery_days.notna()], '  已配送')
print()
print('=== 假设4: 差评率≈13.5%的州（同时看该州准时率是否≈91.9%） ===')
st = df.groupby('customer_state').apply(
    lambda g: pd.Series({
        '差评率': (g.review_score<=2).sum()/g.review_score.notna().sum(),
        '准时率': 1-g.is_delayed.mean(),
        '订单': g.order_id.nunique()}), include_groups=False)
hit = st[(st.差评率>=0.134)&(st.差评率<=0.136)]
print(hit.sort_values('订单', ascending=False).to_string())
print()
print('=== 假设5: 差评率13.4%-13.6%的类目 ===')
cat = df.groupby('category_en').apply(
    lambda g: pd.Series({
        '差评率': (g.review_score<=2).sum()/g.review_score.notna().sum(),
        '准时率': 1-g.is_delayed.mean(),
        '订单': g.order_id.nunique()}), include_groups=False)
hit2 = cat[(cat.差评率>=0.134)&(cat.差评率<=0.136)]
print(hit2.sort_values('订单', ascending=False).to_string())
