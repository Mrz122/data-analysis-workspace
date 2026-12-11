-- ============================================================
-- 02_sql_queries.sql — Olist 电商取数SQL（SQLite语法）
-- 每个查询对应看板的一个模块，均在 03_metrics.py 中被执行并导出
-- ============================================================

-- 【口径说明】
-- GMV = order_items.price + freight_value（商品价+运费），主口径只统计 order_status='delivered'
--     （Olist 官方分析惯例；'canceled'/'unavailable' 剔除，'shipped'等在途口径需另行标注）
-- 订单数 = COUNT(DISTINCT order_id)：order_items 一行是一个商品项，不是一单
-- 评价表一单可能多条评价（用户改评），一律先按 order_id 取最新一条

-- Q1 月度核心指标：GMV / 订单数 / 客单价AOV / 买家数 + 环比
WITH item_agg AS (
  SELECT oi.order_id, SUM(oi.price + oi.freight_value) AS order_value
  FROM order_items oi GROUP BY oi.order_id
),
ok_orders AS (
  SELECT o.order_id, o.customer_id,
         strftime('%Y-%m', o.order_purchase_timestamp) AS ym
  FROM orders o
  WHERE o.order_status = 'delivered'
)
SELECT
  ym,
  ROUND(SUM(order_value), 2)                         AS gmv,
  COUNT(DISTINCT ok.order_id)                        AS orders_cnt,
  ROUND(SUM(order_value) * 1.0 / COUNT(DISTINCT ok.order_id), 2) AS aov,
  COUNT(DISTINCT c.customer_unique_id)               AS buyers,
  ROUND(SUM(order_value) * 1.0
        / SUM(SUM(order_value)) OVER (ORDER BY ym ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING) - 1, 4)
                                                     AS gmv_mom_pct
FROM ok_orders ok
JOIN item_agg  ia ON ia.order_id = ok.order_id
JOIN customers c  ON c.customer_id = ok.customer_id
GROUP BY ym ORDER BY ym;


-- Q2 品类GMV Top10（中文注释：join 翻译表得英文类目名）
SELECT
  COALESCE(t.product_category_name_english, '(未分类)') AS category_en,
  ROUND(SUM(oi.price + oi.freight_value), 2)            AS gmv,
  COUNT(DISTINCT oi.order_id)                           AS orders_cnt,
  ROUND(SUM(oi.price + oi.freight_value) / COUNT(*), 2) AS avg_item_value
FROM order_items oi
JOIN orders o        ON o.order_id = oi.order_id AND o.order_status = 'delivered'
LEFT JOIN products p ON p.product_id = oi.product_id
LEFT JOIN category_translation t ON t.product_category_name = p.product_category_name
GROUP BY category_en
ORDER BY gmv DESC
LIMIT 10;


-- Q3 州维度分布（客户州）
SELECT
  c.customer_state AS state,
  ROUND(SUM(oi.price + oi.freight_value), 2) AS gmv,
  COUNT(DISTINCT oi.order_id)                AS orders_cnt
FROM order_items oi
JOIN orders o     ON o.order_id = oi.order_id AND o.order_status = 'delivered'
JOIN customers c  ON c.customer_id = o.customer_id
GROUP BY state ORDER BY gmv DESC;


-- Q4 支付方式构成（一单多支付取 MAX(payment_type) 字母序，与 Q8 宽表 / BI 环形图一致）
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
GROUP BY payment_type ORDER BY orders_cnt DESC;


-- Q5 复购率：按 customer_unique_id（跨州唯一客户），购买≥2次为复购
WITH cust_orders AS (
  SELECT c.customer_unique_id, COUNT(DISTINCT o.order_id) AS order_cnt
  FROM orders o
  JOIN customers c ON c.customer_id = o.customer_id
  WHERE o.order_status = 'delivered'
  GROUP BY c.customer_unique_id
)
SELECT
  COUNT(*)                                        AS total_customers,
  SUM(CASE WHEN order_cnt >= 2 THEN 1 ELSE 0 END) AS repeat_customers,
  ROUND(100.0 * SUM(CASE WHEN order_cnt >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct
FROM cust_orders;


-- Q6 配送履约：实际时效 / 承诺达成率 / 延迟单占比
SELECT
  ROUND(AVG(JULIANDAY(o.order_delivered_customer_date)
          - JULIANDAY(o.order_purchase_timestamp)), 1)              AS avg_delivery_days,
  ROUND(100.0 * SUM(CASE WHEN o.order_delivered_customer_date <= o.order_estimated_delivery_date
                         THEN 1 ELSE 0 END) / COUNT(*), 2)          AS ontime_rate_pct,
  SUM(CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date
           THEN 1 ELSE 0 END)                                       AS delayed_orders,
  COUNT(*)                                                          AS delivered_orders
FROM orders o
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL;


-- Q7 评分分布与差评率（一单多评取最新）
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
GROUP BY lr.review_score ORDER BY lr.review_score;


-- Q8 订单级宽表（Power BI 接这一张即可自行建模聚合）：一行 = 一个订单
--     商品项取金额合计，支付取合计金额+主要类型，评价取最新分，类目取主类目
--     主类目口径：一单多商品项时取 price 最高 item 的英文类目，price 并列取 order_item_id 最小
WITH item_sum AS (
  SELECT order_id,
         SUM(price) AS price_sum,
         SUM(freight_value) AS freight_sum,
         COUNT(*) AS item_cnt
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
  o.order_id,
  c.customer_unique_id,
  c.customer_state,
  strftime('%Y-%m', o.order_purchase_timestamp) AS purchase_month,
  o.order_purchase_timestamp,
  o.order_delivered_customer_date,
  o.order_estimated_delivery_date,
  i.price_sum,
  i.freight_sum,
  i.price_sum + i.freight_sum AS order_gmv,
  i.item_cnt,
  pm.payment_type,
  ps.payment_total,
  lr.review_score,
  CAST(JULIANDAY(o.order_delivered_customer_date) - JULIANDAY(o.order_purchase_timestamp) AS REAL) AS delivery_days,
  CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 1 ELSE 0 END AS is_delayed,
  mc.category_en
FROM orders o
JOIN customers c    ON c.customer_id = o.customer_id
JOIN item_sum  i    ON i.order_id = o.order_id
LEFT JOIN pay_main pm ON pm.order_id = o.order_id
LEFT JOIN pay_sum  ps ON ps.order_id = o.order_id
LEFT JOIN latest_review lr ON lr.order_id = o.order_id
LEFT JOIN main_cat mc ON mc.order_id = o.order_id
WHERE o.order_status = 'delivered';
