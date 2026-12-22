-- 05_procedure_mysql.sql | 存储过程：按给定快照日重建 customer_rfm
-- SQL 窗口函数 / 存储过程：把打分→分群固化成可每月调度的过程
-- 调用：CALL sp_refresh_customer_rfm('2018-09-01');
-- 说明：过程内只依赖 customer_fact（由 03_clean_mysql.sql 生成）；
--       快照日作为参数传入，R 值随调度日变化，其余口径与 04_rfm_mysql.sql 一致。

USE olist;

DROP PROCEDURE IF EXISTS sp_refresh_customer_rfm;

DELIMITER $$

CREATE PROCEDURE sp_refresh_customer_rfm(IN p_snapshot DATE)
BEGIN
  DECLARE v_n INT DEFAULT 0;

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
    SELECT f.customer_unique_id, f.state, f.city, f.first_purchase, f.last_purchase,
           f.frequency, f.monetary, f.aov, f.items, f.review_mean,
           TIMESTAMPDIFF(DAY, f.last_purchase, TIMESTAMP(p_snapshot)) AS recency_days,
           CASE WHEN TIMESTAMPDIFF(DAY, f.last_purchase, TIMESTAMP(p_snapshot)) <= 30 THEN 3
                WHEN TIMESTAMPDIFF(DAY, f.last_purchase, TIMESTAMP(p_snapshot)) <= 90 THEN 2
                ELSE 1 END AS r_score,
           CASE WHEN f.frequency >= 3 THEN 3 WHEN f.frequency = 2 THEN 2 ELSE 1 END AS f_score,
           CASE WHEN f.monetary >= 151.49666666666658 THEN 3 WHEN f.monetary >= 75.15666666666664 THEN 2 ELSE 1 END AS m_score
    FROM customer_fact f
  ) s;

  ALTER TABLE customer_rfm
    ADD PRIMARY KEY (customer_unique_id),
    ADD INDEX idx_rfm_segment (segment);

  SELECT COUNT(*) INTO v_n FROM customer_rfm;
  SELECT CONCAT('sp_refresh_customer_rfm: snapshot=', p_snapshot, ', customers=', v_n) AS msg;
END$$

DELIMITER ;

-- 示例调用（快照日与 s2/s3 一致）
-- CALL sp_refresh_customer_rfm('2018-09-01');
-- SELECT segment, COUNT(*) AS customers FROM customer_rfm GROUP BY segment ORDER BY customers DESC;
