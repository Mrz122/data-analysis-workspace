-- 04_rfm_mysql.sql | RFM 三层评分（3/2/1）与八分群
-- 口径与 03_RFM分群/s3_RFM.py 逐条对齐：
--   R：距快照日 2018-09-01 <=30 天 → 3；31~90 天 → 2；>90 天 → 1
--   F：>=3 单 → 3；=2 单 → 2；=1 单 → 1
--   M：>= m_q66（约 151.50）→ 3；m_q33（约 75.16）~ m_q66 → 2；< m_q33 → 1（m_q33 / m_q66 为 s3_RFM.py 的 quantile(1/3)、quantile(2/3) 未舍入值）
-- 分群（R 高=3、F 高>=2、M 高=3；其余为「一般」）：
--   重要价值 3/>=2/3；重要保持 </>=2/3；重要发展 3/</3；重要挽留 </</3；
--   一般价值 3/>=2/<3；一般保持 </>=2/<3；一般发展 3/</<3；一般挽留 </</<3

USE olist;

-- 0) M 阈值对账：MySQL 无 quantile 函数，用窗口函数近似复算，仅供核对
--    打分采用未舍入线性插值分位点 75.15666666666664 / 151.49666666666658，与 pandas quantile 精确对齐
WITH rk AS (
  SELECT monetary,
         ROW_NUMBER() OVER (ORDER BY monetary) AS rn,
         COUNT(*) OVER () AS n
  FROM customer_fact
)
SELECT ROUND(MAX(CASE WHEN rn <= CEIL(n / 3) THEN monetary END), 2) AS m_q33_approx,
       ROUND(MAX(CASE WHEN rn <= CEIL(2 * n / 3) THEN monetary END), 2) AS m_q66_approx,
       MAX(n) AS n_customers
FROM rk;

-- 1) 打分 + 分群
DROP TABLE IF EXISTS customer_rfm;
CREATE TABLE customer_rfm AS
SELECT s.customer_unique_id,
       s.state,
       s.city,
       s.first_purchase,
       s.last_purchase,
       s.frequency,
       s.monetary,
       s.aov,
       s.items,
       s.review_mean,
       s.recency_days,
       s.r_score,
       s.f_score,
       s.m_score,
       CONCAT(s.r_score, s.f_score, s.m_score) AS rfm,
       CASE
         WHEN s.r_score >= 3 AND s.f_score >= 2 AND s.m_score >= 3 THEN '重要价值'
         WHEN s.r_score <  3 AND s.f_score >= 2 AND s.m_score >= 3 THEN '重要保持'
         WHEN s.r_score >= 3 AND s.f_score <  2 AND s.m_score >= 3 THEN '重要发展'
         WHEN s.r_score <  3 AND s.f_score <  2 AND s.m_score >= 3 THEN '重要挽留'
         WHEN s.r_score >= 3 AND s.f_score >= 2 AND s.m_score <  3 THEN '一般价值'
         WHEN s.r_score <  3 AND s.f_score >= 2 AND s.m_score <  3 THEN '一般保持'
         WHEN s.r_score >= 3 AND s.f_score <  2 AND s.m_score <  3 THEN '一般发展'
         ELSE '一般挽留'
       END AS segment
FROM (
  SELECT f.*,
         CASE WHEN f.recency_days <= 30 THEN 3 WHEN f.recency_days <= 90 THEN 2 ELSE 1 END AS r_score,
         CASE WHEN f.frequency >= 3 THEN 3 WHEN f.frequency = 2 THEN 2 ELSE 1 END AS f_score,
         CASE WHEN f.monetary >= 151.49666666666658 THEN 3 WHEN f.monetary >= 75.15666666666664 THEN 2 ELSE 1 END AS m_score
  FROM customer_fact f
) s;

ALTER TABLE customer_rfm
  ADD PRIMARY KEY (customer_unique_id),
  ADD INDEX idx_rfm_segment (segment),
  ADD INDEX idx_rfm_score (r_score, f_score, m_score);

-- 2) 分群核对（真值见 out/03_RFM.json segments；例：重要挽留 27087 人 / 58.10% GMV；重要保持 1890 人 / 4.71%）
SELECT segment,
       COUNT(*) AS customers,
       ROUND(100 * COUNT(*) / (SELECT COUNT(*) FROM customer_rfm), 2) AS customer_pct,
       ROUND(100 * SUM(monetary) / (SELECT SUM(monetary) FROM customer_rfm), 2) AS gmv_pct
FROM customer_rfm
GROUP BY segment
ORDER BY customers DESC;
