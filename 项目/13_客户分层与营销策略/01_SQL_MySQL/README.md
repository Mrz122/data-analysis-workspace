# 01_SQL_MySQL · MySQL 8.0 版清洗与 RFM 分层

对应简历里“用 MySQL 执行数据清洗 / SQL 窗口函数 / 存储过程”的取数链路。口径与 Python 主线（`01_数据准备/s2_清洗与宽表.py`、`02_RFM分群/s3_RFM.py`）逐条对齐；**数字真值源仍是 `out/*.json`**，本目录用于 MySQL 环境复跑与面试演示。

> 状态说明：仓库作者本机只有 MySQL 5.7（无窗口函数、无客户端），本目录 SQL **未在仓库内固化执行日志**。在 MySQL 8.0+ 上执行后，用 `06_queries_business.sql` 的 Q1–Q9 对照注释里的期望值（即 `out/03_RFM.json`、`out/02_清洗日志.json`）核验；若不一致，以 `out/*.json` 为准并回改 SQL。

## 文件与执行顺序

| 顺序 | 文件 | 作用 |
|---|---|---|
| 1 | `01_ddl_mysql.sql` | 建库 `olist` + 6 张表（customers / orders / products / order_items / order_payments / order_reviews） |
| 2 | `02_load_mysql.sql` | `LOAD DATA LOCAL INFILE` 载入 6 个 CSV（空日期转 NULL；路径需替换成本机 raw 目录） |
| 3 | `03_clean_mysql.sql` | 去重审计（4 项期望为 0）→ 订单宽表 `clean_orders`（时间窗 / delivered / 金额回退 / P99.9）→ 客户级 `customer_fact` |
| 4 | `04_rfm_mysql.sql` | M 阈值对账 → R/F/M 3/2/1 打分 → 八分群 `customer_rfm`（`ROW_NUMBER` / `COUNT OVER` / `CASE`） |
| 5 | `05_procedure_mysql.sql` | 存储过程 `sp_refresh_customer_rfm(p_snapshot DATE)`：按快照日重建 `customer_rfm` |
| 6 | `06_queries_business.sql` | 多维分析：八群结构、州 Top10、品类 Top10、月度环比（`LAG`）、客单档、支付方式中位（窗口中位数）、复购漏斗、季内复购率 |

```text
mysql --local-infile=1 -uroot -p
SOURCE 01_ddl_mysql.sql;
-- 先改 02 里的 /path/to/raw/ 再执行
SOURCE 02_load_mysql.sql;
SOURCE 03_clean_mysql.sql;
SOURCE 04_rfm_mysql.sql;
SOURCE 05_procedure_mysql.sql;
CALL sp_refresh_customer_rfm('2018-09-01');   -- 可选：用存储过程重建
SOURCE 06_queries_business.sql;
```

## 清洗口径对照（与 s2 一致）

| 步骤 | SQL 位置 | 口径 | 结果 / 期望（`out/02_清洗日志.json`） |
|---|---|---|---|
| 去重 | 03 第 1 段 | `GROUP BY` 整行 / 主键重复计数；命中 0 不删 | orders 0、items 0、pays 0 |
| 时间窗 | 03 `clean_orders` WHERE | `>= '2017-01-01'` 且 `< '2018-09-01'` | 窗外 349 单（01 勘探） |
| 订单状态 | 03 `clean_orders` WHERE | 仅 `delivered` | 剔 2,881 单（shipped 1,097、unavailable 602、canceled 580 等） |
| 金额回退 | 03 `clean_orders` COALESCE | `SUM(payment_value > 0)`，缺失回退 `price + freight`，`<= 0` 剔除 | 支付 ≤0 的 9 行不参与；回退后无缺失 |
| 异常值 | 03 `clean_orders` WHERE | `amount <= 2332.80`（P99.9，s2 在 96,211 单上算得） | 剔 97 单 → 96,114 单 |
| 客户维度 | 03 `customer_fact` | `customer_unique_id` 聚合；州/城市取最近一单 | 93,009 客户、2,787 复购（3.0%）、GMV 15,049,721.31 |

## RFM 口径对照（与 s3 一致）

| 维度 | 3 分 | 2 分 | 1 分 |
|---|---|---|---|
| R（`DATEDIFF('2018-09-01', last_purchase)`） | ≤30 天 | 31~90 天 | >90 天 |
| F（`COUNT(DISTINCT order_id)`） | ≥3 单 | 2 单 | 1 单 |
| M（`SUM(amount)`） | ≥151.50 | 75.16~151.50 | <75.16 |

分群：R 高=3、F 高（≥2）、M 高=3，按 2×2×2 映射到「重要价值/保持/发展/挽留、一般价值/保持/发展/挽留」八群（`CASE` 见 `04_rfm_mysql.sql`）。

## 对账期望值（来自 out/*.json）

| 指标 | 期望值 | SQL 核对位置 |
|---|---|---|
| 订单 / 客户 / GMV | 96,114 / 93,009 / 15,049,721.31 | Q1 |
| 八群：一般挽留 / 重要挽留 | 57,032（61.32%，GMV 30.09%，客单中位 74.67） / 27,087（29.12%，GMV 58.10%，客单中位 227.60） | Q2 |
| 重要保持 / 重要发展 / 一般保持+一般挽留 | 1,890（2.03%）/ 1,875（2.02%）/ 62.07% | Q2 |
| 州 Top10（SP） | 39,033 人 / GMV 37.70% / 客单中位 93.82 | Q3 |
| 品类 Top10（beleza_saude） | GMV 9.27% / 8,593 单 | Q4 |
| 2017-11 / 2017-12 月度环比 | 7,281 单（+62.7%）/ 5,509 单（−24.3%） | Q5 |
| 客单 ≥200 客户 | 18,748 人（20.16%）/ GMV 52.14% | Q6 |
| 支付中位：credit_card / boleto | 108.73 / 93.65 | Q7 |
| 复购漏斗 | 93,009 → 2,787 → 2,587 → 1,890 | Q8 |

注：`out/03_RFM.json` 中「重要保持」客单价中位 135.64、GMV 占比 4.71%，与上表 Q2 对账时以 JSON 为准。
