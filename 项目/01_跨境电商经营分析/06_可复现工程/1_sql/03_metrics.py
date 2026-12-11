# -*- coding: utf-8 -*-
"""03 指标导出：执行 02_sql_queries.sql 中的查询 -> output/ 下的BI数据源CSV
运行: python 03_metrics.py
产出: output/monthly_kpi.csv, category_top10.csv, state_gmv.csv, payment_mix.csv,
      repurchase.csv, delivery_perf.csv, review_dist.csv, fact_orders.csv
内置校验: 月度GMV合计 == 全量GMV；宽表行数 == delivered订单数
"""
import os, sqlite3, csv
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "olist.db")
OUT = os.path.join(BASE, "..", "2_metrics", "output")
os.makedirs(OUT, exist_ok=True)

Q = {}
Q["monthly_kpi"] = """
WITH item_agg AS (
  SELECT oi.order_id, SUM(oi.price + oi.freight_value) AS order_value
  FROM order_items oi GROUP BY oi.order_id
),
ok_orders AS (
  SELECT o.order_id, o.customer_id,
         strftime('%Y-%m', o.order_purchase_timestamp) AS ym
  FROM orders o WHERE o.order_status = 'delivered'
)
SELECT
  ym,
  ROUND(SUM(order_value), 2) AS gmv,
  COUNT(DISTINCT ok.order_id) AS orders_cnt,
  ROUND(SUM(order_value) * 1.0 / COUNT(DISTINCT ok.order_id), 2) AS aov,
  COUNT(DISTINCT c.customer_unique_id) AS buyers,
  ROUND(100.0 * (SUM(order_value) * 1.0 / NULLIF(SUM(SUM(order_value)) OVER (
      ORDER BY ym ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING), 0) - 1), 2) AS gmv_mom_pct
FROM ok_orders ok
JOIN item_agg ia ON ia.order_id = ok.order_id
JOIN customers c ON c.customer_id = ok.customer_id
GROUP BY ym ORDER BY ym
"""

Q["category_top10"] = """
SELECT
  COALESCE(t.product_category_name_english, '(uncategorized)') AS category_en,
  ROUND(SUM(oi.price + oi.freight_value), 2) AS gmv,
  COUNT(DISTINCT oi.order_id) AS orders_cnt,
  ROUND(SUM(oi.price + oi.freight_value) / COUNT(*), 2) AS avg_item_value
FROM order_items oi
JOIN orders o ON o.order_id = oi.order_id AND o.order_status = 'delivered'
LEFT JOIN products p ON p.product_id = oi.product_id
LEFT JOIN category_translation t ON t.product_category_name = p.product_category_name
GROUP BY category_en ORDER BY gmv DESC LIMIT 10
"""

Q["state_gmv"] = """
SELECT
  c.customer_state AS state,
  ROUND(SUM(oi.price + oi.freight_value), 2) AS gmv,
  COUNT(DISTINCT oi.order_id) AS orders_cnt
FROM order_items oi
JOIN orders o ON o.order_id = oi.order_id AND o.order_status = 'delivered'
JOIN customers c ON c.customer_id = o.customer_id
GROUP BY state ORDER BY gmv DESC
"""

Q["payment_mix"] = """
WITH pay_main AS (
  SELECT order_id, MAX(payment_type) AS payment_type
  FROM order_payments GROUP BY order_id
),
base AS (
  SELECT DISTINCT pm.order_id, pm.payment_type
  FROM pay_main pm
  JOIN orders o ON o.order_id = pm.order_id AND o.order_status = 'delivered'
)
SELECT payment_type,
       COUNT(*) AS orders_cnt,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM base), 2) AS pct_orders
FROM base
GROUP BY payment_type ORDER BY orders_cnt DESC
"""

Q["repurchase"] = """
WITH cust_orders AS (
  SELECT c.customer_unique_id, COUNT(DISTINCT o.order_id) AS order_cnt
  FROM orders o
  JOIN customers c ON c.customer_id = o.customer_id
  WHERE o.order_status = 'delivered'
  GROUP BY c.customer_unique_id
)
SELECT
  COUNT(*) AS total_customers,
  SUM(CASE WHEN order_cnt >= 2 THEN 1 ELSE 0 END) AS repeat_customers,
  ROUND(100.0 * SUM(CASE WHEN order_cnt >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct
FROM cust_orders
"""

Q["delivery_perf"] = """
SELECT
  ROUND(AVG(JULIANDAY(o.order_delivered_customer_date)
          - JULIANDAY(o.order_purchase_timestamp)), 1) AS avg_delivery_days,
  ROUND(100.0 * SUM(CASE WHEN o.order_delivered_customer_date <= o.order_estimated_delivery_date
                         THEN 1 ELSE 0 END) / COUNT(*), 2) AS ontime_rate_pct,
  SUM(CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date
           THEN 1 ELSE 0 END) AS delayed_orders,
  COUNT(*) AS delivered_orders
FROM orders o
WHERE o.order_status = 'delivered' AND o.order_delivered_customer_date IS NOT NULL
"""

Q["review_dist"] = """
WITH latest_review AS (
  SELECT order_id, review_score,
         ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY review_answer_timestamp DESC) AS rn
  FROM order_reviews
)
SELECT lr.review_score, COUNT(*) AS review_cnt,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM latest_review lr
JOIN orders o ON o.order_id = lr.order_id AND o.order_status = 'delivered'
WHERE lr.rn = 1
GROUP BY lr.review_score ORDER BY lr.review_score
"""

Q["fact_orders"] = """
WITH item_sum AS (
  SELECT order_id, SUM(price) AS price_sum, SUM(freight_value) AS freight_sum, COUNT(*) AS item_cnt
  FROM order_items GROUP BY order_id
),
pay_sum AS (
  SELECT order_id, SUM(payment_value) AS payment_total FROM order_payments GROUP BY order_id
),
pay_main AS (
  SELECT order_id, MAX(payment_type) AS payment_type
  FROM order_payments GROUP BY order_id
),
latest_review AS (
  SELECT order_id, review_score FROM (
    SELECT order_id, review_score,
           ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY review_answer_timestamp DESC) AS rn
    FROM order_reviews
  ) WHERE rn = 1
),
main_cat AS (
  SELECT order_id, category_en FROM (
    SELECT oi.order_id,
           ct.product_category_name_english AS category_en,
           ROW_NUMBER() OVER (PARTITION BY oi.order_id
                              ORDER BY oi.price DESC, oi.order_item_id ASC) AS rn
    FROM order_items oi
    LEFT JOIN products p ON p.product_id = oi.product_id
    LEFT JOIN category_translation ct ON ct.product_category_name = p.product_category_name
  ) WHERE rn = 1
)
SELECT
  o.order_id, c.customer_unique_id, c.customer_state,
  strftime('%Y-%m', o.order_purchase_timestamp) AS purchase_month,
  o.order_purchase_timestamp, o.order_delivered_customer_date, o.order_estimated_delivery_date,
  i.price_sum, i.freight_sum, i.price_sum + i.freight_sum AS order_gmv, i.item_cnt,
  pm.payment_type, ps.payment_total, lr.review_score,
  CAST(JULIANDAY(o.order_delivered_customer_date) - JULIANDAY(o.order_purchase_timestamp) AS REAL) AS delivery_days,
  CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 1 ELSE 0 END AS is_delayed,
  mc.category_en
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id
JOIN item_sum i ON i.order_id = o.order_id
LEFT JOIN pay_main pm ON pm.order_id = o.order_id
LEFT JOIN pay_sum ps ON ps.order_id = o.order_id
LEFT JOIN latest_review lr ON lr.order_id = o.order_id
LEFT JOIN main_cat mc ON mc.order_id = o.order_id
WHERE o.order_status = 'delivered'
"""

def main():
    conn = sqlite3.connect(DB)
    frames = {}
    for name, sql in Q.items():
        df = pd.read_sql_query(sql, conn)
        frames[name] = df
        df.to_csv(os.path.join(OUT, name + ".csv"), index=False, encoding="utf-8-sig")
        print(f"[导出] {name}.csv  行数={len(df)}")

    # ---- 内置口径校验 ----
    mk = frames["monthly_kpi"]
    fo = frames["fact_orders"]
    gmv_monthly = round(mk["gmv"].sum(), 2)
    gmv_fact = round(fo["order_gmv"].sum(), 2)
    print(f"\n[校验1] 月度GMV合计={gmv_monthly} vs 宽表GMV合计={gmv_fact} -> {'一致' if abs(gmv_monthly-gmv_fact)<1 else '不一致!'}")
    print(f"[校验2] 宽表行数={len(fo)} vs 月度订单合计={mk['orders_cnt'].sum()} -> {'一致' if len(fo)==mk['orders_cnt'].sum() else '不一致!'}")
    delivered = pd.read_sql_query("SELECT COUNT(*) AS n FROM orders WHERE order_status='delivered'", conn)["n"][0]
    print(f"[校验3] delivered订单数={delivered} vs 宽表行数={len(fo)} -> {'一致' if delivered==len(fo) else '不一致!'}")
    neg = fo[fo["delivery_days"] < 0]
    print(f"[校验4] 配送天数为负(送达早于下单,数据异常)条数: {len(neg)}")
    print(f"\n[预览] 月度KPI前3行:\n{mk.head(3).to_string(index=False)}")
    print(f"\n[预览] 复购口径: {frames['repurchase'].to_dict('records')}")
    conn.close()
    print(f"\n[完成] BI数据源已输出至: {OUT}")

if __name__ == "__main__":
    main()
