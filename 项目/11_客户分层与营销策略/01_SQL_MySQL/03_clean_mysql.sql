-- 03_clean_mysql.sql | 去重审计 → 订单宽表 clean_orders → 客户级宽表 customer_fact
-- 口径与 02_数据准备/s2_清洗与宽表.py 逐条对齐：
--   * 观察窗 2017-01-01 00:00:00 ~ 2018-08-31 23:59:59（筛 < '2018-09-01'）
--   * 仅 order_status = 'delivered'
--   * 金额 = payments 正数之和；缺失时回退 items 的 price+freight；仍 <= 0 的剔除
--   * 异常值上限取 P99.9 = 2332.80（s2 在 96,211 单上算得 quantile(0.999)），剔除 97 单
--   * 客户按 customer_unique_id 聚合；州/城市取最近一单
-- 对账真值（out/02_清洗日志.json）：96114 单 / 93009 客户 / GMV 15049721.31

USE olist;

-- ---------- 1 去重审计（窗口函数 / GROUP BY；期望四项均为 0） ----------
SELECT 'orders_full_dup' AS check_item, COUNT(*) AS n
FROM (SELECT 1 FROM orders
      GROUP BY order_id, customer_id, order_status, order_purchase_timestamp, order_approved_at,
               order_delivered_carrier_date, order_delivered_customer_date, order_estimated_delivery_date
      HAVING COUNT(*) > 1) t
UNION ALL
SELECT 'orders_id_dup', COUNT(*)
FROM (SELECT 1 FROM orders GROUP BY order_id HAVING COUNT(*) > 1) t
UNION ALL
SELECT 'items_full_dup', COUNT(*)
FROM (SELECT 1 FROM order_items
      GROUP BY order_id, order_item_id, product_id, seller_id, shipping_limit_date, price, freight_value
      HAVING COUNT(*) > 1) t
UNION ALL
SELECT 'pays_full_dup', COUNT(*)
FROM (SELECT 1 FROM order_payments
      GROUP BY order_id, payment_sequential, payment_type, payment_installments, payment_value
      HAVING COUNT(*) > 1) t;

-- 本数据集去重命中 0，不做删除。换数据集若命中 > 0，用窗口函数保留 rn = 1 后重建去重表：
--   CREATE TABLE orders_dedup AS
--   SELECT * FROM (SELECT o.*, ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY order_purchase_timestamp) AS rn
--                  FROM orders o) t WHERE rn = 1;

-- ---------- 2 订单宽表 clean_orders ----------
DROP TABLE IF EXISTS clean_orders;
CREATE TABLE clean_orders AS
SELECT b.*
FROM (
  SELECT o.order_id,
         o.customer_id,
         c.customer_unique_id,
         c.customer_city,
         c.customer_state,
         o.order_purchase_timestamp,
         o.order_status,
         COALESCE(p.pay_value, COALESCE(i.price_sum, 0) + COALESCE(i.freight_sum, 0)) AS amount,
         COALESCE(p.pay_type, 'unknown') AS pay_type,
         COALESCE(i.item_cnt, 1)         AS item_cnt,
         cm.product_category_name,
         r.review_score
  FROM orders o
  JOIN customers c ON c.customer_id = o.customer_id
  -- 支付汇总：每单 pay_value=正数支付之和；pay_type 取该单出现次数最多的类型（与 s2 的 mode 一致）
  LEFT JOIN (
    SELECT order_id,
           SUM(payment_value) AS pay_value,
           MAX(payment_installments) AS installments,
           SUBSTRING_INDEX(GROUP_CONCAT(payment_type ORDER BY cnt DESC, payment_type), ',', 1) AS pay_type
    FROM (
      SELECT op.order_id, op.payment_type, op.payment_value, op.payment_installments,
             COUNT(*) OVER (PARTITION BY op.order_id, op.payment_type) AS cnt
      FROM order_payments op
      WHERE op.payment_value > 0        -- 支付金额 <= 0 的行不参与（s2：9 行）
    ) t
    GROUP BY order_id
  ) p ON p.order_id = o.order_id
  -- 明细汇总：price_sum / freight_sum / item_cnt
  LEFT JOIN (
    SELECT order_id,
           SUM(price) AS price_sum,
           SUM(freight_value) AS freight_sum,
           MAX(order_item_id) AS item_cnt
    FROM order_items
    GROUP BY order_id
  ) i ON i.order_id = o.order_id
  -- 主品类：该单明细里出现次数最多的非空品类（排除 NULL 组，并列按品类名升序，与 s2 的 groupby+稳定排序去重一致）
  LEFT JOIN (
    SELECT order_id, product_category_name
    FROM (
      SELECT i2.order_id, pr.product_category_name,
             ROW_NUMBER() OVER (PARTITION BY i2.order_id
                                ORDER BY COUNT(*) DESC, pr.product_category_name) AS rn
      FROM order_items i2
      LEFT JOIN products pr ON pr.product_id = i2.product_id
      WHERE pr.product_category_name IS NOT NULL
      GROUP BY i2.order_id, pr.product_category_name
    ) x
    WHERE rn = 1
  ) cm ON cm.order_id = o.order_id
  -- 订单评分：同一单多条评价取均值（s2：review_score = mean）
  LEFT JOIN (
    SELECT order_id, AVG(review_score) AS review_score
    FROM order_reviews
    GROUP BY order_id
  ) r ON r.order_id = o.order_id
  WHERE o.order_purchase_timestamp >= '2017-01-01 00:00:00'
    AND o.order_purchase_timestamp <  '2018-09-01 00:00:00'
    AND o.order_status = 'delivered'
) b
WHERE b.amount > 0
  AND b.amount <= 2332.80;       -- P99.9 上限，剔除 97 单

ALTER TABLE clean_orders
  ADD INDEX idx_clean_customer (customer_unique_id),
  ADD INDEX idx_clean_purchase (order_purchase_timestamp),
  ADD INDEX idx_clean_state (customer_state);

-- 清洗日志核对（期望：96211 → 96114；剔 97 单；349 单在窗外；2,881 单非 delivered 另见 01 勘探）
SELECT COUNT(*) AS orders_after_amount_filter,
       SUM(amount > 2332.80) AS over_p999,
       SUM(amount > 0 AND amount <= 2332.80) AS orders_final
FROM (
  SELECT o.*, COALESCE(p.pay_value, COALESCE(i.price_sum, 0) + COALESCE(i.freight_sum, 0)) AS amount
  FROM orders o
  LEFT JOIN (SELECT order_id, SUM(payment_value) AS pay_value FROM order_payments WHERE payment_value > 0 GROUP BY order_id) p ON p.order_id = o.order_id
  LEFT JOIN (SELECT order_id, SUM(price) AS price_sum, SUM(freight_value) AS freight_sum FROM order_items GROUP BY order_id) i ON i.order_id = o.order_id
  WHERE o.order_purchase_timestamp >= '2017-01-01 00:00:00'
    AND o.order_purchase_timestamp <  '2018-09-01 00:00:00'
    AND o.order_status = 'delivered'
) t;

-- ---------- 3 客户级宽表 customer_fact ----------
DROP TABLE IF EXISTS customer_fact;
CREATE TABLE customer_fact AS
SELECT a.customer_unique_id,
       a.first_purchase,
       a.last_purchase,
       a.frequency,
       a.monetary,
       a.items,
       a.review_mean,
       ls.customer_state AS state,
       ls.customer_city  AS city,
       TIMESTAMPDIFF(DAY, a.last_purchase, '2018-09-01 00:00:00') AS recency_days,
       a.monetary / a.frequency AS aov          -- 不预先舍入，与 s2 的 aov = monetary / frequency 一致
FROM (
  SELECT customer_unique_id,
         MIN(order_purchase_timestamp) AS first_purchase,
         MAX(order_purchase_timestamp) AS last_purchase,
         COUNT(DISTINCT order_id)      AS frequency,
         SUM(amount)                   AS monetary,
         SUM(item_cnt)                 AS items,
         AVG(review_score)             AS review_mean
  FROM clean_orders
  GROUP BY customer_unique_id
) a
JOIN (
  SELECT customer_unique_id, customer_state, customer_city
  FROM (
    SELECT customer_unique_id, customer_state, customer_city,
           ROW_NUMBER() OVER (PARTITION BY customer_unique_id
                              ORDER BY order_purchase_timestamp DESC, order_id DESC) AS rn
    FROM clean_orders
  ) t
  WHERE rn = 1
) ls ON ls.customer_unique_id = a.customer_unique_id;

ALTER TABLE customer_fact
  ADD PRIMARY KEY (customer_unique_id),
  ADD INDEX idx_fact_state (state);

-- 客户级核对（期望：93009 客户 / 2787 复购 / 复购率 0.03 / GMV 15049721.31）
SELECT COUNT(*) AS customers,
       SUM(frequency > 1) AS repeat_customers,
       ROUND(AVG(frequency > 1), 4) AS repeat_rate,
       ROUND(SUM(monetary), 2) AS gmv,
       ROUND(AVG(recency_days), 0) AS recency_mean_days
FROM customer_fact;
