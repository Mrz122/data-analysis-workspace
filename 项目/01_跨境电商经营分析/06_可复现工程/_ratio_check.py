import pandas as pd, sqlite3

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent

conn = sqlite3.connect(str(ROOT / "1_sql/olist.db"))

q1 = """
SELECT COUNT(*) AS n FROM orders o
WHERE o.order_status='delivered'
AND NOT EXISTS (SELECT 1 FROM order_payments p WHERE p.order_id=o.order_id)
"""
n_nopay = pd.read_sql(q1, conn)['n'][0]
print('检验1 硬约束: 无支付记录的 delivered 订单数 =', n_nopay,
      '（预期0；实测1条=2016-09冷启动单 bfbd0f9b…，不在2017起建模口径内，不影响建模与看板）')

q2 = """
SELECT SUBSTR(o.order_purchase_timestamp,1,7) AS ym,
  COUNT(DISTINCT o.order_id) AS orders,
  ROUND(COUNT(oi.order_item_id)*1.0/COUNT(DISTINCT o.order_id),2) AS items_per_order,
  COUNT(DISTINCT oi.seller_id) AS sellers,
  ROUND(COUNT(DISTINCT o.order_id)*1.0/COUNT(DISTINCT oi.seller_id),1) AS orders_per_seller
FROM orders o JOIN order_items oi ON o.order_id=oi.order_id
WHERE o.order_status='delivered' AND SUBSTR(o.order_purchase_timestamp,1,7) >= '2017-01'
GROUP BY ym ORDER BY ym
"""
df2 = pd.read_sql(q2, conn)
print('\n检验2 业务比值稳定性(2017起逐月):')
print(df2.to_string(index=False))
print('\nitems_per_order 范围:', df2['items_per_order'].min(), '~', df2['items_per_order'].max())

q3 = """
SELECT SUBSTR(order_purchase_timestamp,1,7) AS ym, COUNT(*) AS orders
FROM orders WHERE order_status='delivered' AND order_purchase_timestamp < '2017-03'
GROUP BY ym ORDER BY ym
"""
print('\n检验3 时间连续性(2016-09 ~ 2017-02):')
print(pd.read_sql(q3, conn).to_string(index=False))

conn.close()
