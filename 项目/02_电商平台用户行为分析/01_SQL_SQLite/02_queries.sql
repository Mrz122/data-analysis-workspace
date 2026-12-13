-- ============================================================
-- 项目2 转化分析查询集 (SQLite)
-- 口径: sessions_clean = age<=100 剔除年龄越界2条 + 不整行去重 + '0'占位值保留为未知（不填众数）
-- converted = confirmation_page (支付确认页到达 = 转化)
-- ============================================================

-- Q1: 五层漏斗总览
SELECT COUNT(*) AS total_sessions,
       SUM(listing_page)      AS listing_cnt,
       SUM(product_page)      AS product_cnt,
       SUM(payment_page)      AS payment_cnt,
       SUM(confirmation_page) AS confirmation_cnt,
       ROUND(AVG(confirmation_page) * 100, 4) AS conv_rate_pct
FROM sessions_clean;

-- Q2: 分渠道转化
SELECT source,
       COUNT(*) AS sessions,
       SUM(confirmation_page) AS converted,
       ROUND(AVG(confirmation_page) * 100, 4) AS conv_rate_pct
FROM sessions_clean
GROUP BY source
ORDER BY conv_rate_pct DESC;

-- Q3: 新老客对比
SELECT CASE WHEN new_user = 1 THEN '新用户' ELSE '老用户' END AS user_type,
       COUNT(*) AS sessions,
       SUM(confirmation_page) AS converted,
       ROUND(AVG(confirmation_page) * 100, 4) AS conv_rate_pct
FROM sessions_clean
GROUP BY user_type
ORDER BY conv_rate_pct DESC;

-- Q4: 设备x操作系统交叉 (样本>=100)
SELECT device, operative_system AS os,
       COUNT(*) AS sessions,
       ROUND(AVG(confirmation_page) * 100, 4) AS conv_rate_pct
FROM sessions_clean
GROUP BY device, operative_system
HAVING COUNT(*) >= 100
ORDER BY conv_rate_pct DESC;

-- Q5: 年龄分组转化
SELECT CASE WHEN age <= 20 THEN '17-20'
            WHEN age <= 25 THEN '21-25'
            WHEN age <= 30 THEN '26-30'
            WHEN age <= 35 THEN '31-35'
            ELSE '36+' END AS age_group,
       COUNT(*) AS sessions,
       ROUND(AVG(confirmation_page) * 100, 4) AS conv_rate_pct
FROM sessions_clean
GROUP BY age_group
ORDER BY age_group;

-- Q6: 高浏览未转化人群 (意图强但未成交)
SELECT COUNT(*) AS heavy_users,
       SUM(CASE WHEN confirmation_page = 0 THEN 1 ELSE 0 END) AS heavy_unconverted,
       ROUND(100.0 * SUM(CASE WHEN confirmation_page = 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS unconverted_pct,
       ROUND(AVG(total_pages_visited), 2) AS avg_pages
FROM sessions_clean
WHERE total_pages_visited >= 15;

-- Q7: 浏览深度分层 (活跃度)
SELECT CASE WHEN total_pages_visited <= 3  THEN '低活跃(1-3页)'
            WHEN total_pages_visited <= 8  THEN '中活跃(4-8页)'
            WHEN total_pages_visited <= 15 THEN '高活跃(9-15页)'
            ELSE '核心(16页+)' END AS activity_tier,
       COUNT(*) AS sessions,
       ROUND(AVG(confirmation_page) * 100, 4) AS conv_rate_pct,
       ROUND(AVG(total_pages_visited), 2) AS avg_pages
FROM sessions_clean
GROUP BY activity_tier
ORDER BY avg_pages;

-- Q8: 购物数据-品类价值
SELECT Category,
       COUNT(*) AS orders,
       ROUND(AVG("Purchase Amount (USD)"), 2) AS avg_amount,
       SUM("Purchase Amount (USD)") AS total_amount
FROM shopping_clean
GROUP BY Category
ORDER BY total_amount DESC;

-- Q9: 购物数据-用户画像 (性别x订阅状态)
SELECT Gender, "Subscription Status" AS subscription,
       COUNT(*) AS customers,
       ROUND(AVG("Purchase Amount (USD)"), 2) AS avg_amount,
       ROUND(AVG("Previous Purchases"), 1) AS avg_prev_purchases
FROM shopping_clean
GROUP BY Gender, subscription
ORDER BY customers DESC;

-- Q10: 渠道 x 新老客交叉转化 (Wilson 95% 区间由 03_run_sql.py 在 Python 层按公式计算落盘)
SELECT source,
       new_user,
       COUNT(*) AS sessions,
       SUM(confirmation_page) AS converted,
       ROUND(AVG(confirmation_page) * 100, 4) AS conv_rate_pct
FROM sessions_clean
GROUP BY source, new_user
ORDER BY source, new_user;
