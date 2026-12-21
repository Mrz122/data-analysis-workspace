-- ============================================================
-- MySQL 存储过程（本机 MySQL 5.7.36 已执行验证，兼容 MySQL 5.7+）
-- 用途：一键刷新 ads_metrics 并做对账断言
-- 前置：dwd_sales_line 已按 01_数据准备 生成并导入 MySQL（本机已导入 heytea_2025.dwd_sales_line，96,027 行）
-- 说明：存储过程内禁止硬编码指标结果，只做聚合与对账断言
-- 验证：本机 heytea_2025 库执行后 p_status='PASS'，ads_metrics 产出 7 项指标
-- ============================================================

DROP PROCEDURE IF EXISTS sp_refresh_ads_metrics;
DELIMITER $$
CREATE PROCEDURE sp_refresh_ads_metrics(OUT p_status VARCHAR(16))
BEGIN
    DECLARE v_rows BIGINT;
    DECLARE v_qty BIGINT;
    DECLARE v_amount DECIMAL(14,2);

    DROP TABLE IF EXISTS ads_metrics;
    CREATE TABLE ads_metrics (
        metric_key   VARCHAR(64) PRIMARY KEY,
        metric_name  VARCHAR(128),
        metric_value DECIMAL(16,4),
        denominator  VARCHAR(255),
        updated_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

    INSERT INTO ads_metrics (metric_key, metric_name, metric_value, denominator)
    SELECT 'records', '销售记录数', COUNT(*), '全部销售记录行'
    FROM dwd_sales_line
    UNION ALL
    SELECT 'qty', '销售数量', SUM(qty), '全部销售记录行'
    FROM dwd_sales_line
    UNION ALL
    SELECT 'amount', '销售金额（元）', ROUND(SUM(amount), 2), '全部销售记录行'
    FROM dwd_sales_line
    UNION ALL
    SELECT 'est_orders', '推定订单数', COUNT(DISTINCT order_key), '订单ID+日期+销售时间+门店名称'
    FROM dwd_sales_line
    UNION ALL
    SELECT 'avg_record_amount', '行均金额（元）', ROUND(SUM(amount) / COUNT(*), 2), '销售金额/销售记录数'
    FROM dwd_sales_line
    UNION ALL
    SELECT 'avg_unit_price', '成交均价代理（元）', ROUND(SUM(amount) / SUM(qty), 2), '销售金额/销售数量'
    FROM dwd_sales_line
    UNION ALL
    SELECT 'multi_record_share', '多杯记录占比', ROUND(SUM(is_multi) / COUNT(*), 4), '多杯记录数/销售记录数'
    FROM dwd_sales_line;

    -- 对账断言：与原始 CSV 核对（值来自需求口径文档 v1.0 第 11 节）
    SELECT COUNT(*), SUM(qty), ROUND(SUM(amount), 2) INTO v_rows, v_qty, v_amount FROM dwd_sales_line;
    IF v_rows <> 96027 OR v_qty <> 110275 OR ABS(v_amount - 1668952.42) > 0.001 THEN
        SIGNAL SQLSTATE '45000'
            SET MESSAGE_TEXT = '对账断言失败：记录数/销售数量/销售金额与需求口径期望不一致';
    END IF;

    SET p_status = 'PASS';
END$$
DELIMITER ;

-- 执行与调用：
-- USE heytea_2025;
-- SOURCE 02_SQL口径/03_MySQL存储过程.sql;
-- CALL sp_refresh_ads_metrics(@status);
-- SELECT @status; SELECT * FROM ads_metrics;