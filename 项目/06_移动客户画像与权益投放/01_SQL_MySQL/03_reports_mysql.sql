-- =====================================================================
-- 03_reports_mysql.sql — 10 张业务报表（每条独立可执行）
-- =====================================================================
-- 【版本约束】MySQL 5.7.36：无 CTE、无窗口函数。
--   分位排名用「相关子查询计数」与「用户变量累加」两种方式改写，
--   8.0 上可换成 RANK() OVER / NTILE()，见每条的注脚。
--
-- 【口径约定】
--   batch='T' 训练批（5 万人，有信用分）  batch='V' 验证批（5 万人，无信用分）
--   「活跃」= fact_billing_month.is_offline_active（线下广度 ≥3）
--   金额单位：元。比率统一保留 2 位小数、百分数记法。
--
-- 【为什么报表要写成 SQL 而不是 pandas】
--   业务方要的是「下个月同一张表」，SQL 能挂调度直接跑；pandas 脚本要人点。
--   这 10 张表就是交给市场线的例行报表清单。
-- =====================================================================
USE mobile_portrait;

-- ---------------------------------------------------------------------
-- R01｜消费分层 × 话费敏感度：钱在哪个价位段、哪类价格敏感人群
--   业务问题：营销预算按 ARPU 分层时，每层的价格敏感结构是什么样？
--   档位用业务价位而不是数学五分位：业务方是按"30/60/100/150 元"定档的，
--   按分位切出来的边界每个月都会漂，报表没法月度对比。
--   （问题记录：原先想用用户变量 @rn 做 NTILE，实测两个问题 —
--     ① 变量在派生表里只求值一次，整列都变成同一个档；
--     ② 内层 `SELECT b.*` 双层派生会让外层列名解析失败（1054）。
--     改用业务价位 CASE，问题消失，且 8.0 上也不必改写。）
-- ---------------------------------------------------------------------
SELECT 'R01' AS rpt,
       CASE WHEN b.arpu_6m < 30 THEN '1_30元以下'
            WHEN b.arpu_6m < 60 THEN '2_30到60元'
            WHEN b.arpu_6m < 100 THEN '3_60到100元'
            WHEN b.arpu_6m < 150 THEN '4_100到150元'
            ELSE '5_150元以上' END AS 消费档,
       c.fee_sensitivity AS 话费敏感度,
       COUNT(*) AS 客户数,
       ROUND(COUNT(*) / (SELECT COUNT(*) FROM fact_billing_month WHERE batch = 'T') * 100, 2) AS 占比pct,
       ROUND(AVG(b.arpu_6m), 2) AS 该档均ARPU,
       ROUND(AVG(b.balance), 1) AS 均余额,
       ROUND(SUM(b.is_offline_active) / COUNT(*) * 100, 2) AS 活跃率pct,
       ROUND(AVG(b.offline_breadth), 3) AS 均广度
FROM fact_billing_month b
JOIN dim_customer c ON c.cust_id = b.cust_id
WHERE b.batch = 'T'
GROUP BY 消费档, c.fee_sensitivity
ORDER BY 消费档, c.fee_sensitivity;


-- ---------------------------------------------------------------------
-- R02｜APP 渗透率矩阵：7 类 APP × 年龄档（透视表）
--   业务问题：哪个年龄段装哪类 APP —— 决定权益走哪个阵地
--   长表优势：加一类 APP 只加行，透视列不用改
-- ---------------------------------------------------------------------
SELECT 'R02' AS rpt, a.app_name AS APP类别, a.app_group AS 归类,
       ROUND(SUM(CASE WHEN c.age_fixed < 25 THEN u.is_used ELSE 0 END)
             / NULLIF(SUM(CASE WHEN c.age_fixed < 25 THEN 1 ELSE 0 END), 0) * 100, 2) AS `lt25岁`,
       ROUND(SUM(CASE WHEN c.age_fixed >= 25 AND c.age_fixed < 35 THEN u.is_used ELSE 0 END)
             / NULLIF(SUM(CASE WHEN c.age_fixed >= 25 AND c.age_fixed < 35 THEN 1 ELSE 0 END), 0) * 100, 2) AS `25_34岁`,
       ROUND(SUM(CASE WHEN c.age_fixed >= 35 AND c.age_fixed < 45 THEN u.is_used ELSE 0 END)
             / NULLIF(SUM(CASE WHEN c.age_fixed >= 35 AND c.age_fixed < 45 THEN 1 ELSE 0 END), 0) * 100, 2) AS `35_44岁`,
       ROUND(SUM(CASE WHEN c.age_fixed >= 45 THEN u.is_used ELSE 0 END)
             / NULLIF(SUM(CASE WHEN c.age_fixed >= 45 THEN 1 ELSE 0 END), 0) * 100, 2) AS `ge45岁`,
       ROUND(SUM(u.is_used) / COUNT(*) * 100, 2) AS 全体渗透率
FROM fact_app_usage u
JOIN dim_customer c ON c.cust_id = u.cust_id
JOIN dim_app_type a ON a.app_id = u.app_id
WHERE c.batch = 'T'
GROUP BY a.app_id, a.app_name, a.app_group
ORDER BY 全体渗透率 DESC;


-- ---------------------------------------------------------------------
-- R03｜线下场景 × 信用档：哪些场景是有钱人的场景
--   业务问题：商圈券投给哪档客户才不浪费
-- ---------------------------------------------------------------------
SELECT 'R03' AS rpt, s.scene_name AS 场景, s.scene_group AS 归类,
       ROUND(SUM(CASE WHEN c.credit_band = '低' THEN sc.is_hit ELSE 0 END)
             / NULLIF(SUM(CASE WHEN c.credit_band = '低' THEN 1 ELSE 0 END), 0) * 100, 2) AS 信用低,
       ROUND(SUM(CASE WHEN c.credit_band = '中' THEN sc.is_hit ELSE 0 END)
             / NULLIF(SUM(CASE WHEN c.credit_band = '中' THEN 1 ELSE 0 END), 0) * 100, 2) AS 信用中,
       ROUND(SUM(CASE WHEN c.credit_band = '高' THEN sc.is_hit ELSE 0 END)
             / NULLIF(SUM(CASE WHEN c.credit_band = '高' THEN 1 ELSE 0 END), 0) * 100, 2) AS 信用高,
       ROUND(SUM(sc.is_hit) / COUNT(*) * 100, 2) AS 全体命中率
FROM fact_offline_scene sc
JOIN dim_customer c ON c.cust_id = sc.cust_id
JOIN dim_scene s ON s.scene_id = sc.scene_id
WHERE c.batch = 'T'
GROUP BY s.scene_id, s.scene_name, s.scene_group
ORDER BY 全体命中率 DESC;


-- ---------------------------------------------------------------------
-- R04｜高价值低活跃名单：营销最该捞的那批"睡着了的有钱人"
--   业务问题：ARPU 前 30% 但线下广度 ≤1 的客户，本月名单出多少人
--   注：不用相关子查询算 RANK（5.7 无 RANK()）。
--   若按"每人算一遍比自己 ARPU 高的有多少人"来排名，3000 人 × 5 万行 = 1.5 亿次比较，
--   实测 45 秒超时。业务只要名单不要名次，所以排序 + LIMIT，不排名次。
-- ---------------------------------------------------------------------
SELECT 'R04' AS rpt, f.cust_id AS 用户编码, f.arpu_6m AS 月均消费,
       f.balance AS 账户余额, f.offline_breadth AS 线下广度,
       c.tenure_month AS 网龄月, c.fee_sensitivity AS 话费敏感度,
       c.credit_score AS 信用分, c.credit_band AS 信用档
FROM fact_billing_month f
JOIN dim_customer c ON c.cust_id = f.cust_id
WHERE f.batch = 'T' AND f.arpu_6m >= 100 AND f.offline_breadth <= 1
ORDER BY f.arpu_6m DESC
LIMIT 3000;


-- ---------------------------------------------------------------------
-- R05｜网龄生命周期：网龄越长的客户还剩多少消费力
--   业务问题：续约提醒该在哪个网龄段发
-- ---------------------------------------------------------------------
SELECT 'R05' AS rpt,
       CASE WHEN c.tenure_month < 12 THEN '1_不足1年'
            WHEN c.tenure_month < 36 THEN '2_1到3年'
            WHEN c.tenure_month < 60 THEN '3_3到5年'
            WHEN c.tenure_month < 120 THEN '4_5到10年'
            ELSE '5_10年以上' END AS 网龄档,
       COUNT(*) AS 客户数,
       ROUND(COUNT(*) / (SELECT COUNT(*) FROM dim_customer WHERE batch = 'T') * 100, 2) AS 占比pct,
       ROUND(AVG(b.arpu_6m), 2) AS 均ARPU,
       ROUND(SUM(b.is_offline_active) / COUNT(*) * 100, 2) AS 活跃率pct,
       ROUND(AVG(b.call_circle), 0) AS 均通话圈,
       ROUND(AVG(b.balance), 1) AS 均余额
FROM dim_customer c
JOIN fact_billing_month b ON b.cust_id = c.cust_id AND b.stat_month = '2018-XX'
WHERE c.batch = 'T'
GROUP BY 网龄档
ORDER BY 网龄档;


-- ---------------------------------------------------------------------
-- R06｜APP 使用广度分布：一个人装几类 APP，广度与线下活跃的关系
--   业务问题：APP 广度能不能当"数字触达难度"的代理指标
--   长表 COUNT 优势：一次 GROUP BY 就把 7 列压成一个广度指标
-- ---------------------------------------------------------------------
SELECT 'R06' AS rpt, t.used_cnt AS APP广度类别数,
       COUNT(*) AS 客户数,
       ROUND(COUNT(*) / (SELECT COUNT(*) FROM dim_customer WHERE batch = 'T') * 100, 2) AS 占比pct,
       ROUND(SUM(b.is_offline_active) / COUNT(*) * 100, 2) AS 活跃率pct,
       ROUND(AVG(b.offline_breadth), 3) AS 均线下广度,
       ROUND(AVG(b.arpu_6m), 2) AS 均ARPU
FROM (
    SELECT u.cust_id, SUM(u.is_used) AS used_cnt
    FROM fact_app_usage u
    JOIN dim_customer c ON c.cust_id = u.cust_id
    WHERE c.batch = 'T'
    GROUP BY u.cust_id
) t
JOIN fact_billing_month b ON b.cust_id = t.cust_id AND b.stat_month = '2018-XX'
GROUP BY t.used_cnt
ORDER BY t.used_cnt;


-- ---------------------------------------------------------------------
-- R07｜欠费与余额风险画像：欠费用户到底是什么人
--   业务问题：这是"风险识别评估模型"的规则雏形，不是机器学习
-- ---------------------------------------------------------------------
SELECT 'R07' AS rpt,
       CASE WHEN b.is_arrears = 1 THEN '欠费' ELSE '正常' END AS 缴费状态,
       COUNT(*) AS 客户数,
       ROUND(COUNT(*) / (SELECT COUNT(*) FROM fact_billing_month WHERE batch = 'T') * 100, 2) AS 占比pct,
       ROUND(AVG(b.arpu_6m), 2) AS 均ARPU,
       ROUND(AVG(b.balance), 1) AS 均余额,
       ROUND(MIN(b.balance), 1) AS 最低余额,
       ROUND(AVG(b.pay_recency), 2) AS 均缴费间隔月,
       ROUND(SUM(b.is_offline_active) / COUNT(*) * 100, 2) AS 活跃率pct,
       ROUND(AVG(c.tenure_month), 0) AS 均网龄,
       ROUND(AVG(c.credit_score), 1) AS 均信用分,
       ROUND(SUM(c.is_blacklist) / COUNT(*) * 100, 2) AS 黑名单pct
FROM fact_billing_month b
JOIN dim_customer c ON c.cust_id = b.cust_id
WHERE b.batch = 'T'
GROUP BY b.is_arrears
ORDER BY 缴费状态;


-- ---------------------------------------------------------------------
-- R08｜场景两两同现（关联分析基础）：哪两个场景共享同一批人
--   业务问题：商圈券和电影票能不能打包卖
--   输出同现率 + 提升度 Lift，是关联规则的置信度雏形
--   注：先把 is_hit=1 的行单独取出来再自连接。原先直接对 60 万行原表自连接、
--   又对每组套三层相关子查询算渗透率，实测 45 秒超时；
--   改成「先聚合出场景对 → 再 join 预聚合的边际渗透率」，降到 1 秒级。
-- ---------------------------------------------------------------------
SELECT 'R08' AS rpt, sa.scene_name AS 场景A, sb.scene_name AS 场景B,
       p.c AS 同时命中人数,
       ROUND(p.c / tot.n * 100, 3) AS 同现率pct,
       ROUND(p.c / pa.hit * 100, 3) AS 条件概率pct,
       ROUND((p.c / tot.n) / ((pa.hit / pa.n) * (pb.hit / pb.n)), 3) AS 提升度Lift
FROM (
    SELECT f1.scene_id AS s1, f2.scene_id AS s2, COUNT(*) AS c
    FROM (SELECT cust_id, scene_id FROM fact_offline_scene
          WHERE is_hit = 1 AND stat_month = '2018-XX') f1
    JOIN (SELECT cust_id, scene_id FROM fact_offline_scene
          WHERE is_hit = 1 AND stat_month = '2018-XX') f2
      ON f1.cust_id = f2.cust_id AND f1.scene_id < f2.scene_id
    JOIN dim_customer c ON c.cust_id = f1.cust_id
    WHERE c.batch = 'T'
    GROUP BY f1.scene_id, f2.scene_id
) p
JOIN (SELECT a.scene_id, COUNT(*) AS n, SUM(a.is_hit) AS hit
      FROM fact_offline_scene a
      JOIN dim_customer c2 ON c2.cust_id = a.cust_id
      WHERE c2.batch = 'T' AND a.stat_month = '2018-XX'
      GROUP BY a.scene_id) pa ON pa.scene_id = p.s1
JOIN (SELECT a.scene_id, COUNT(*) AS n, SUM(a.is_hit) AS hit
      FROM fact_offline_scene a
      JOIN dim_customer c3 ON c3.cust_id = a.cust_id
      WHERE c3.batch = 'T' AND a.stat_month = '2018-XX'
      GROUP BY a.scene_id) pb ON pb.scene_id = p.s2
JOIN dim_scene sa ON sa.scene_id = p.s1
JOIN dim_scene sb ON sb.scene_id = p.s2
CROSS JOIN (SELECT COUNT(*) AS n FROM dim_customer WHERE batch = 'T') tot
ORDER BY 提升度Lift DESC;


-- ---------------------------------------------------------------------
-- R09｜批次一致性对比（报表级监控）：两张报表换个批次还能不能用
--   业务问题：本月定的名单逻辑，下月直接复用行不行
--   做法：同一指标在 T/V 两批上各算一遍，看占比差
-- ---------------------------------------------------------------------
SELECT 'R09' AS rpt, m.指标,
       MAX(CASE WHEN m.batch = 'T' THEN m.值 END) AS 训练批,
       MAX(CASE WHEN m.batch = 'V' THEN m.值 END) AS 验证批,
       ROUND(MAX(CASE WHEN m.batch = 'V' THEN m.值 END)
             - MAX(CASE WHEN m.batch = 'T' THEN m.值 END), 3) AS 差值pp
FROM (
    SELECT b.batch, '活跃率pct' AS 指标, ROUND(SUM(b.is_offline_active) / COUNT(*) * 100, 3) AS 值
    FROM fact_billing_month b GROUP BY b.batch
    UNION ALL
    SELECT b.batch, '欠费率pct', ROUND(SUM(b.is_arrears) / COUNT(*) * 100, 3)
    FROM fact_billing_month b GROUP BY b.batch
    UNION ALL
    SELECT b.batch, '均ARPU', ROUND(AVG(b.arpu_6m), 3)
    FROM fact_billing_month b GROUP BY b.batch
    UNION ALL
    SELECT u_batch.batch, 'APP平均广度',
           ROUND(SUM(u.is_used) / COUNT(DISTINCT u.cust_id), 3)
    FROM fact_app_usage u
    JOIN (SELECT cu.cust_id, cu.batch FROM dim_customer cu) u_batch ON u_batch.cust_id = u.cust_id
    GROUP BY u_batch.batch
    UNION ALL
    SELECT c.batch, '实名通过率pct', ROUND(SUM(c.is_verified) / COUNT(*) * 100, 3)
    FROM dim_customer c GROUP BY c.batch
    UNION ALL
    SELECT c.batch, '黑名单率pct', ROUND(SUM(c.is_blacklist) / COUNT(*) * 100, 3)
    FROM dim_customer c GROUP BY c.batch
    UNION ALL
    SELECT c.batch, '均网龄月', ROUND(AVG(c.tenure_month), 3)
    FROM dim_customer c GROUP BY c.batch
    UNION ALL
    SELECT c.batch, '话费敏感度均值', ROUND(AVG(c.fee_sensitivity), 3)
    FROM dim_customer c GROUP BY c.batch
) m
GROUP BY m.指标
ORDER BY ABS(ROUND(MAX(CASE WHEN m.batch = 'V' THEN m.值 END)
                  - MAX(CASE WHEN m.batch = 'T' THEN m.值 END), 3)) DESC;


-- ---------------------------------------------------------------------
-- R10｜模型名单按客群汇总：名单出来了，谁在名单里
--   业务问题：Top 5% 名单的客群结构，决定权益怎么打包
-- ---------------------------------------------------------------------
SELECT 'R10' AS rpt, s.cluster_name AS 客群名,
       COUNT(*) AS 名单人数,
       ROUND(COUNT(*) / (SELECT COUNT(*) FROM result_score WHERE is_top5 = 1) * 100, 2) AS 名单占比pct,
       ROUND(AVG(s.score), 4) AS 均分,
       ROUND(MIN(s.score), 4) AS 最低分,
       ROUND(AVG(b.arpu_6m), 2) AS 均ARPU,
       ROUND(AVG(b.offline_breadth), 2) AS 均线下广度,
       ROUND(SUM(b.is_offline_active) / COUNT(*) * 100, 2) AS 命中率pct,
       ROUND(AVG(c.credit_score), 1) AS 均信用分
FROM result_score s
JOIN fact_billing_month b ON b.cust_id = s.cust_id AND b.stat_month = '2018-XX'
JOIN dim_customer c ON c.cust_id = s.cust_id
WHERE s.is_top5 = 1
GROUP BY s.cluster_name
ORDER BY 名单人数 DESC;
