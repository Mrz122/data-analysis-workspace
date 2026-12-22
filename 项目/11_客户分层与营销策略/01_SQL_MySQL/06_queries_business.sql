-- 06_queries_business.sql | 多维客户行为分析 + 分群结构（窗口函数版）
-- 每段 SQL 与 06_结果分析/02_多维客户行为分析.md 的小节一一对应；
-- 期望值来自 out/03_RFM.json（Python 脚本的真值），用于执行后对账。

USE olist;

-- Q1 总量对账
-- 期望：orders_final 96114 / customers 93009 / gmv 15049721.31
SELECT COUNT(*) AS orders_final,
       COUNT(DISTINCT customer_unique_id) AS customers,
       ROUND(SUM(amount), 2) AS gmv
FROM clean_orders;

-- Q2 八分群结构（客户数、客户占比、GMV、GMV 占比、客单价中位）
-- 期望（示例）：一般挽留 57032 / 61.32% / 30.09% / 74.67；重要挽留 27087 / 29.12% / 58.10% / 227.60
WITH aov_rk AS (
  SELECT segment, aov,
         ROW_NUMBER() OVER (PARTITION BY segment ORDER BY aov) AS rn,
         COUNT(*) OVER (PARTITION BY segment) AS n
  FROM customer_rfm
),
seg AS (
  SELECT segment, COUNT(*) AS customers, SUM(monetary) AS gmv
  FROM customer_rfm
  GROUP BY segment
),
seg_med AS (
  SELECT segment, ROUND(AVG(aov), 2) AS aov_median
  FROM aov_rk
  WHERE rn IN (FLOOR((n + 1) / 2), CEIL((n + 1) / 2))
  GROUP BY segment
)
SELECT s.segment,
       s.customers,
       ROUND(100 * s.customers / (SELECT COUNT(*) FROM customer_rfm), 2) AS customer_pct,
       s.gmv,
       ROUND(100 * s.gmv / (SELECT SUM(monetary) FROM customer_rfm), 2) AS gmv_pct,
       m.aov_median
FROM seg s
JOIN seg_med m USING (segment)
ORDER BY s.customers DESC;

-- Q3 地域：州 Top10 的 GMV 占比与客单价中位（窗口函数求中位数）
-- 期望：SP 39033 人 / 37.70% / 93.82；RJ 13.26% / 113.03；MG 11.78% / 108.72；BA 3.81% / 118.17
WITH aov_rk AS (
  SELECT state, aov,
         ROW_NUMBER() OVER (PARTITION BY state ORDER BY aov) AS rn,
         COUNT(*) OVER (PARTITION BY state) AS n
  FROM customer_rfm
),
st AS (
  SELECT state, COUNT(*) AS customers, SUM(monetary) AS gmv
  FROM customer_rfm
  GROUP BY state
),
st_med AS (
  SELECT state, ROUND(AVG(aov), 2) AS aov_median
  FROM aov_rk
  WHERE rn IN (FLOOR((n + 1) / 2), CEIL((n + 1) / 2))
  GROUP BY state
)
SELECT s.state,
       s.customers,
       ROUND(100 * s.gmv / (SELECT SUM(monetary) FROM customer_rfm), 2) AS gmv_pct,
       m.aov_median
FROM st s
JOIN st_med m USING (state)
ORDER BY s.gmv DESC
LIMIT 10;

-- Q4 品类 Top10（主品类口径，GMV 占比与订单数）
-- 实测（与 Python out/03_RFM.json 完全一致）：beleza_saude 9.27% / 8593 单；cama_mesa_banho 8.23% / 9223 单；relogios_presentes 8.17% / 5446 单
SELECT product_category_name,
       ROUND(100 * SUM(amount) / (SELECT SUM(amount) FROM clean_orders), 2) AS gmv_pct,
       COUNT(DISTINCT order_id) AS orders
FROM clean_orders
WHERE product_category_name IS NOT NULL
GROUP BY product_category_name
ORDER BY SUM(amount) DESC
LIMIT 10;

-- Q5 月度订单与环比（LAG 取上月）
-- 期望：2017-11 7281 单（环比 +62.7%）；2017-12 5509 单（-24.3%）；2018-08 6344 单（+3.1%）
WITH m AS (
  SELECT DATE_FORMAT(order_purchase_timestamp, '%Y-%m') AS ym,
         COUNT(*) AS orders,
         ROUND(SUM(amount), 2) AS gmv,
         COUNT(DISTINCT customer_unique_id) AS customers
  FROM clean_orders
  GROUP BY DATE_FORMAT(order_purchase_timestamp, '%Y-%m')
),
mm AS (
  SELECT ym, orders, gmv, customers,
         LAG(orders) OVER (ORDER BY ym) AS prev_orders,
         ROUND(100 * (orders / LAG(orders) OVER (ORDER BY ym) - 1), 1) AS mom_pct
  FROM m
)
SELECT * FROM mm ORDER BY ym;

-- Q6 客单价档结构
-- 期望：<50 15640 人 / 3.92% GMV；200~500 14897 人 / 29.64%；500+ 3851 人 / 22.50%
SELECT CASE WHEN aov < 50  THEN '<50'
            WHEN aov < 100 THEN '50~100'
            WHEN aov < 200 THEN '100~200'
            WHEN aov < 500 THEN '200~500'
            ELSE '500+' END AS aov_band,
       COUNT(*) AS customers,
       ROUND(100 * SUM(monetary) / (SELECT SUM(monetary) FROM customer_rfm), 2) AS gmv_pct
FROM customer_rfm
GROUP BY aov_band
ORDER BY MIN(aov);

-- Q7 支付方式：订单数与金额中位（窗口函数）
-- 期望：credit_card 73660 / 108.73；boleto 19120 / 93.65；debit_card 1478 / 89.44；voucher 1856 / 74.87
WITH t AS (
  SELECT pay_type, amount,
         ROW_NUMBER() OVER (PARTITION BY pay_type ORDER BY amount) AS rn,
         COUNT(*) OVER (PARTITION BY pay_type) AS n
  FROM clean_orders
)
SELECT pay_type,
       MAX(n) AS orders,
       ROUND(AVG(amount), 2) AS amount_median
FROM t
WHERE rn IN (FLOOR((n + 1) / 2), CEIL((n + 1) / 2))
GROUP BY pay_type
ORDER BY orders DESC;

-- Q8 复购漏斗：解释「重要保持」为何只有 2%
-- 期望：93009 → 2787 → 2587 → 1890
SELECT COUNT(*) AS customers,
       SUM(frequency >= 2) AS f2,
       SUM(frequency >= 2 AND recency_days > 30) AS f2_not_recent,
       SUM(frequency >= 2 AND recency_days > 30 AND monetary >= 151.49666666666658) AS important_keep
FROM customer_rfm;

-- Q9 季内复购率（同季度内下单 >=2 次的客户占该季度客户比）
-- 期望：2017Q1 4838 人 / 1.78% … 2018Q2 19365 人 / 1.27%
SELECT t.y, t.q,
       COUNT(DISTINCT t.customer_unique_id) AS customers,
       ROUND(100 * AVG(t.per_freq > 1), 2) AS repeat_pct
FROM (
  SELECT DATE_FORMAT(order_purchase_timestamp, '%Y') AS y,
         QUARTER(order_purchase_timestamp) AS q,
         customer_unique_id,
         COUNT(DISTINCT order_id) AS per_freq
  FROM clean_orders
  GROUP BY y, q, customer_unique_id
) t
GROUP BY t.y, t.q
ORDER BY t.y, t.q;
