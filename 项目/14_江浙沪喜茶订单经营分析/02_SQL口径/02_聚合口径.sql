-- ============================================================
-- 江浙沪喜茶订单数据集 聚合口径（SQLite 可执行视图）
-- 运行前提：01_数据准备/s1_质量门禁与数据契约.py 已生成 data/heytea_2025.sqlite
-- 粒度约定：一条销售记录 = dwd_sales_line 一行；订单数一律用 order_key（推定订单）
-- ============================================================

DROP VIEW IF EXISTS v_overview_kpi;
CREATE VIEW v_overview_kpi AS
SELECT
    COUNT(*)                                                              AS records,
    SUM(qty)                                                              AS qty,
    ROUND(SUM(amount), 2)                                                 AS amount,
    COUNT(DISTINCT store_name)                                            AS stores,
    COUNT(DISTINCT product_name)                                          AS products,
    COUNT(DISTINCT channel)                                               AS channels,
    COUNT(DISTINCT province)                                              AS provinces,
    COUNT(DISTINCT city)                                                  AS cities,
    COUNT(DISTINCT district)                                              AS districts,
    COUNT(DISTINCT sale_date)                                             AS days,
    COUNT(DISTINCT order_key)                                             AS est_orders,
    COUNT(DISTINCT store_name || '|' || sale_date)                        AS active_store_days,
    ROUND(SUM(amount) / COUNT(*), 2)                                      AS avg_record_amount,
    ROUND(SUM(amount) / SUM(qty), 2)                                      AS avg_unit_price,
    ROUND(SUM(amount) / COUNT(DISTINCT order_key), 2)                     AS avg_est_order_amount,
    ROUND(SUM(amount) / COUNT(DISTINCT store_name || '|' || sale_date), 2) AS avg_amount_per_store_active_day,
    ROUND(COUNT(*) * 1.0 / COUNT(DISTINCT store_name || '|' || sale_date), 2) AS avg_records_per_store_active_day,
    ROUND(1.0 * SUM(is_multi) / COUNT(*), 4)                              AS multi_record_share,
    ROUND(1.0 * SUM(CASE WHEN is_multi THEN qty ELSE 0 END) / SUM(qty), 4) AS multi_qty_share,
    ROUND(1.0 * SUM(is_key_multi) / COUNT(*), 6)                          AS same_key_multi_row_share
FROM dwd_sales_line;

-- ---------- 时间维度 ----------
DROP VIEW IF EXISTS v_monthly;
CREATE VIEW v_monthly AS
WITH m AS (
    SELECT
        month,
        COUNT(*)                                              AS records,
        SUM(qty)                                              AS qty,
        ROUND(SUM(amount), 2)                                 AS amount,
        COUNT(DISTINCT store_name)                            AS active_stores,
        COUNT(DISTINCT store_name || '|' || sale_date)        AS active_store_days,
        COUNT(DISTINCT CASE WHEN is_valid_store = 1 THEN store_name || '|' || sale_date END) AS valid_active_store_days,
        ROUND(SUM(amount) / COUNT(DISTINCT store_name || '|' || sale_date), 2) AS avg_amount_per_store_active_day,
        ROUND(SUM(amount) / COUNT(*), 2)                      AS avg_record_amount
    FROM dwd_sales_line
    GROUP BY month
)
SELECT
    m.*,
    ROUND(amount - LAG(amount) OVER (ORDER BY month), 2)                       AS mom_amount_diff,
    ROUND((amount - LAG(amount) OVER (ORDER BY month))
          / LAG(amount) OVER (ORDER BY month), 4)                              AS mom_rate,
    ROUND(amount / (SELECT SUM(amount) FROM dwd_sales_line) * 12, 4)          AS seasonal_index,
    ROUND(amount / (SELECT SUM(amount) FROM dwd_sales_line), 4)               AS amount_share,
    ROUND(qty * 1.0 / (SELECT SUM(qty) FROM dwd_sales_line), 4)               AS qty_share,
    RANK() OVER (ORDER BY amount DESC)                                         AS rank_amount
FROM m
ORDER BY month;

DROP VIEW IF EXISTS v_weekday;
CREATE VIEW v_weekday AS
SELECT
    weekday, weekday_name, is_weekend,
    COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    COUNT(DISTINCT store_name || '|' || sale_date) AS active_store_days,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (), 4) AS amount_share,
    ROUND(SUM(amount) / COUNT(*), 2) AS avg_record_amount
FROM dwd_sales_line
GROUP BY weekday, weekday_name, is_weekend
ORDER BY weekday;

DROP VIEW IF EXISTS v_hour;
CREATE VIEW v_hour AS
SELECT
    hour, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (), 4) AS amount_share
FROM dwd_sales_line
GROUP BY hour
ORDER BY hour;

DROP VIEW IF EXISTS v_period;
CREATE VIEW v_period AS
SELECT
    period, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (), 4) AS amount_share,
    ROUND(SUM(amount) / COUNT(*), 2) AS avg_record_amount, ROUND(SUM(amount) / SUM(qty), 2) AS unit_price
FROM dwd_sales_line
GROUP BY period
ORDER BY CASE period WHEN '凌晨' THEN 1 WHEN '上午' THEN 2 WHEN '午间' THEN 3
                      WHEN '下午' THEN 4 WHEN '晚间' THEN 5 WHEN '深夜' THEN 6 END;

DROP VIEW IF EXISTS v_day_type;
CREATE VIEW v_day_type AS
SELECT
    day_type, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    COUNT(DISTINCT sale_date) AS days,
    ROUND(SUM(amount) / COUNT(DISTINCT sale_date), 2) AS avg_daily_amount,
    ROUND(SUM(amount) / COUNT(*), 2) AS avg_record_amount
FROM dwd_sales_line
GROUP BY day_type;

DROP VIEW IF EXISTS v_month_channel;
CREATE VIEW v_month_channel AS
SELECT
    month, channel, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (PARTITION BY month), 4) AS share_in_month,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (PARTITION BY channel), 4) AS share_of_channel
FROM dwd_sales_line
GROUP BY month, channel
ORDER BY month, channel;

DROP VIEW IF EXISTS v_weekday_hour;
CREATE VIEW v_weekday_hour AS
SELECT
    weekday, weekday_name, is_weekend, hour, period,
    COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount
FROM dwd_sales_line
GROUP BY weekday, weekday_name, is_weekend, hour, period
ORDER BY weekday, hour;

-- ---------- 产品维度 ----------
DROP VIEW IF EXISTS v_product_abc;
CREATE VIEW v_product_abc AS
WITH p AS (
    SELECT
        product_name,
        COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
        COUNT(DISTINCT store_name) AS stores_count,
        COUNT(DISTINCT city) AS cities_count,
        COUNT(DISTINCT month) AS months_covered
    FROM dwd_sales_line
    GROUP BY product_name
),
s AS (
    SELECT
        p.*,
        SUM(amount) OVER () AS total_amount,
        SUM(amount) OVER (ORDER BY amount DESC, product_name ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_amount,
        SUM(qty) OVER () AS total_qty,
        RANK() OVER (ORDER BY amount DESC) AS rank_amount,
        RANK() OVER (ORDER BY qty DESC) AS rank_qty,
        ROUND(amount / qty, 4) AS unit_price
    FROM p
)
SELECT
    *,
    ROUND(cum_amount / total_amount, 4) AS cum_amount_share,
    CASE WHEN cum_amount / total_amount <= 0.80 THEN 'A'
         WHEN cum_amount / total_amount <= 0.95 THEN 'B' ELSE 'C' END AS abc_main,
    CASE WHEN cum_amount / total_amount <= 0.70 THEN 'A'
         WHEN cum_amount / total_amount <= 0.90 THEN 'B' ELSE 'C' END AS abc_sens,
    ROUND(amount / total_amount, 4) AS amount_share,
    ROUND(1.0 * qty / total_qty, 4) AS qty_share
FROM s
ORDER BY rank_amount;

DROP VIEW IF EXISTS v_product_channel;
CREATE VIEW v_product_channel AS
SELECT
    product_name, channel, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / SUM(qty), 2) AS unit_price,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (PARTITION BY product_name), 4) AS share_in_product
FROM dwd_sales_line
GROUP BY product_name, channel
ORDER BY product_name, amount DESC;

DROP VIEW IF EXISTS v_product_region;
CREATE VIEW v_product_region AS
SELECT
    product_name, province, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (PARTITION BY product_name), 4) AS share_in_product
FROM dwd_sales_line
GROUP BY product_name, province
ORDER BY product_name, amount DESC;

DROP VIEW IF EXISTS v_qty_band;
CREATE VIEW v_qty_band AS
SELECT
    qty AS qty_value, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / COUNT(*), 2) AS avg_record_amount,
    ROUND(SUM(amount) / SUM(qty), 2) AS unit_price,
    ROUND(COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (), 4) AS record_share,
    ROUND(SUM(qty) * 1.0 / SUM(SUM(qty)) OVER (), 4) AS qty_share,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (), 4) AS amount_share
FROM dwd_sales_line
GROUP BY qty
ORDER BY qty;

DROP VIEW IF EXISTS v_price_band;
CREATE VIEW v_price_band AS
SELECT
    price_band, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (), 4) AS record_share
FROM dwd_sales_line
GROUP BY price_band;

-- ---------- 区域与门店维度 ----------
DROP VIEW IF EXISTS v_region;
CREATE VIEW v_region AS
SELECT
    province, city, district,
    COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    COUNT(DISTINCT store_name) AS stores,
    COUNT(DISTINCT CASE WHEN is_valid_store = 1 THEN store_name END) AS valid_stores,
    COUNT(DISTINCT sale_date) AS days,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (PARTITION BY province), 4) AS share_in_province,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (), 4) AS share_total
FROM dwd_sales_line
GROUP BY province, city, district
ORDER BY province, city, amount DESC;

DROP VIEW IF EXISTS v_province;
CREATE VIEW v_province AS
SELECT
    province, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (), 4) AS amount_share,
    COUNT(DISTINCT city) AS cities, COUNT(DISTINCT store_name) AS stores,
    ROUND(SUM(amount) / COUNT(*), 2) AS avg_record_amount,
    ROUND(SUM(amount) / SUM(qty), 2) AS unit_price
FROM dwd_sales_line
GROUP BY province
ORDER BY amount DESC;

DROP VIEW IF EXISTS v_city;
CREATE VIEW v_city AS
SELECT
    province, city, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (), 4) AS amount_share,
    COUNT(DISTINCT store_name) AS stores,
    ROUND(SUM(amount) / COUNT(*), 2) AS avg_record_amount,
    ROUND(SUM(amount) / SUM(qty), 2) AS unit_price
FROM dwd_sales_line
GROUP BY province, city
ORDER BY amount DESC;

DROP VIEW IF EXISTS v_store_efficiency;
CREATE VIEW v_store_efficiency AS
SELECT
    store_name, province, city, district,
    COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    COUNT(DISTINCT sale_date) AS active_days,
    COUNT(DISTINCT product_name) AS product_width,
    COUNT(DISTINCT channel) AS channel_count,
    ROUND(SUM(amount) * 1.0 / COUNT(DISTINCT sale_date), 2) AS avg_daily_amount,
    ROUND(COUNT(*) * 1.0 / COUNT(DISTINCT sale_date), 2) AS avg_daily_records,
    ROUND(SUM(amount) / COUNT(*), 2) AS avg_record_amount,
    ROUND(SUM(amount) / SUM(qty), 2) AS unit_price,
    ROUND(SUM(amount) / 365, 2) AS avg_calendar_daily_amount,
    RANK() OVER (ORDER BY SUM(amount) * 1.0 / COUNT(DISTINCT sale_date) DESC) AS rank_avg_daily_amount,
    RANK() OVER (ORDER BY SUM(amount) DESC) AS rank_amount
FROM dwd_sales_line
WHERE is_valid_store = 1
GROUP BY store_name, province, city, district;

-- 分档规则：秩等频五分位（1–5 分，5 为最优）；并列取同名次、同档
-- R 为逆向：距年末越近得分越高；F、M 正向：活跃天数/金额越高得分越高
DROP VIEW IF EXISTS v_store_rfm_proxy;
CREATE VIEW v_store_rfm_proxy AS
WITH base AS (
    SELECT
        store_name,
        CAST(julianday('2025-12-31') - julianday(MAX(sale_date)) AS INTEGER) AS recency_days,
        COUNT(DISTINCT sale_date) AS frequency_days,
        ROUND(SUM(amount), 2) AS monetary
    FROM dwd_sales_line
    WHERE is_valid_store = 1
    GROUP BY store_name
)
SELECT
    store_name, recency_days, frequency_days, monetary,
    5 - CAST(FLOOR((RANK() OVER (ORDER BY recency_days ASC) - 1) * 5.0 / COUNT(*) OVER ()) AS INTEGER) AS r_score,
    CAST(CEIL(RANK() OVER (ORDER BY frequency_days ASC) * 5.0 / COUNT(*) OVER ()) AS INTEGER) AS f_score,
    CAST(CEIL(RANK() OVER (ORDER BY monetary ASC) * 5.0 / COUNT(*) OVER ()) AS INTEGER) AS m_score
FROM base;

DROP VIEW IF EXISTS v_store_channel;
CREATE VIEW v_store_channel AS
SELECT
    store_name, channel, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (PARTITION BY store_name), 4) AS share_in_store
FROM dwd_sales_line
GROUP BY store_name, channel;

DROP VIEW IF EXISTS v_store_product;
CREATE VIEW v_store_product AS
SELECT
    store_name, product_name, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount
FROM dwd_sales_line
GROUP BY store_name, product_name;

-- ---------- 渠道维度 ----------
DROP VIEW IF EXISTS v_channel_summary;
CREATE VIEW v_channel_summary AS
SELECT
    channel,
    COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (), 4) AS amount_share,
    ROUND(SUM(qty) * 1.0 / SUM(SUM(qty)) OVER (), 4) AS qty_share,
    ROUND(SUM(amount) / COUNT(*), 2) AS avg_record_amount,
    ROUND(SUM(amount) / SUM(qty), 4) AS unit_price,
    COUNT(DISTINCT product_name) AS product_count,
    COUNT(DISTINCT store_name) AS store_count,
    COUNT(DISTINCT city) AS city_count,
    COUNT(DISTINCT month) AS months_covered
FROM dwd_sales_line
GROUP BY channel
ORDER BY amount DESC;

DROP VIEW IF EXISTS v_channel_monthly_cv;
CREATE VIEW v_channel_monthly_cv AS
WITH mc AS (
    SELECT channel, month, SUM(amount) AS amt
    FROM dwd_sales_line GROUP BY channel, month
),
st AS (
    SELECT channel,
           AVG(amt) AS mean_amt,
           SQRT(AVG(amt * amt) - AVG(amt) * AVG(amt)) AS sd_amt
    FROM mc GROUP BY channel
)
SELECT channel, ROUND(mean_amt, 2) AS mean_month_amount, ROUND(sd_amt, 2) AS sd_month_amount,
       ROUND(sd_amt / mean_amt, 4) AS monthly_cv
FROM st;

DROP VIEW IF EXISTS v_channel_period;
CREATE VIEW v_channel_period AS
SELECT
    channel, period, COUNT(*) AS records, SUM(qty) AS qty, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (PARTITION BY channel), 4) AS share_in_channel
FROM dwd_sales_line
GROUP BY channel, period;

DROP VIEW IF EXISTS v_channel_weekday;
CREATE VIEW v_channel_weekday AS
SELECT
    channel, is_weekend, COUNT(*) AS records, ROUND(SUM(amount), 2) AS amount,
    ROUND(SUM(amount) / SUM(SUM(amount)) OVER (PARTITION BY channel), 4) AS share_in_channel
FROM dwd_sales_line
GROUP BY channel, is_weekend;