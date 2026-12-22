# 01_SQL_MySQL · MySQL 8.0 版清洗与 RFM 分层

本目录提供 MySQL 8.0 版数据清洗、窗口函数与存储过程实现，口径与 Python 流程（`02_数据准备/s2_清洗与宽表.py`、`03_RFM分群/s3_RFM.py`）逐条对齐；关键数字以 `out/*.json` 为准，本目录用于 MySQL 环境复跑与 SQL 实现审阅。

> 状态说明：本目录全部 SQL 已在 MySQL 8.0.29 实例完整实跑通过（含 `01_ddl` 至 `06_queries` 全部脚本及存储过程 `CALL sp_refresh_customer_rfm('2018-09-01')`）。`06_queries_business.sql` 的 Q1–Q9 实测结果与 `out/03_RFM.json`、`out/02_清洗日志.json` 一致。

## 文件与执行顺序

| 顺序 | 文件 | 作用 |
|---|---|---|
| 1 | `01_ddl_mysql.sql` | 建库 `olist` + 6 张表（customers / orders / products / order_items / order_payments / order_reviews） |
| 2 | `02_load_mysql.sql` | `LOAD DATA LOCAL INFILE` 载入 6 个 CSV（空日期与空品类经 `NULLIF` 转 NULL；`order_reviews` 设 `ESCAPED BY ''` 避免文本反斜杠导致跨行合并，装载 99,224 行；路径需替换成本机 raw 目录） |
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
| R（`TIMESTAMPDIFF(DAY, last_purchase, '2018-09-01 00:00:00')`） | ≤30 天 | 31~90 天 | >90 天 |
| F（`COUNT(DISTINCT order_id)`） | ≥3 单 | 2 单 | 1 单 |
| M（`SUM(amount)`） | ≥ m_q66 | m_q33 ~ m_q66 | < m_q33 |

其中 `m_q33` / `m_q66` 为 `monetary` 的 1/3 与 2/3 线性插值分位数（未舍入值 75.156666… / 151.496666…，约 75.16 / 151.50），SQL 与 `s3_RFM.py` 的 `quantile([1/3, 2/3])` 精确对齐。

分群：R 高=3、F 高（≥2）、M 高=3，按 2×2×2 映射到「重要价值/保持/发展/挽留、一般价值/保持/发展/挽留」八群（`CASE` 见 `04_rfm_mysql.sql`）。

## 对账期望值（来自 out/*.json）

| 指标 | 期望值 | SQL 核对位置 |
|---|---|---|
| 订单 / 客户 / GMV | 96,114 / 93,009 / 15,049,721.31 | Q1 |
| 八群：一般挽留 / 重要挽留 | 57,032（61.32%，GMV 30.09%，客单中位 74.67） / 27,087（29.12%，GMV 58.10%，客单中位 227.60） | Q2 |
| 重要保持 / 重要发展 / 一般保持+一般挽留 | 1,890（2.03%）/ 1,875（2.02%）/ 62.07% | Q2 |
| 州 Top10（SP） | 39,033 人 / GMV 37.70% / 客单中位 93.82 | Q3 |
| 品类 Top10（beleza_saude） | GMV 9.27% / 8,593 单（主品类排除空品类，与 Python 归属完全一致） | Q4 |
| 2017-11 / 2017-12 月度环比 | 7,281 单（+62.7%）/ 5,509 单（−24.3%） | Q5 |
| 客单 ≥200 客户 | 18,748 人（20.16%）/ GMV 52.14% | Q6 |
| 支付中位：credit_card / boleto | 108.73（73,660 单）/ 93.65（19,120 单） | Q7 |
| 复购漏斗 | 93,009 → 2,787 → 2,587 → 1,890 | Q8 |

以上期望值与 MySQL 8.0.29 实跑输出逐项一致；「重要保持」客单价中位 135.64、GMV 占比 4.71%。
