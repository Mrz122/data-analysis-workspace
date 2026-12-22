-- =====================================================================
-- 01_ddl_mysql.sql — 移动客户画像分析库 · 星型模型（维度建模）
-- =====================================================================
-- 【目标 MySQL 版本】MySQL 5.7 / 8.0（已在本机 MySQL 5.7.36 与 MySQL 8.0.29 实例真实建库、装载执行通过）。
--   注意：本脚本含 DROP DATABASE IF EXISTS mobile_portrait，会重建同名库。
--   ⚠ 5.7 无 CTE（WITH）也无窗口函数，03_reports_mysql.sql 里的排名/分档
--     一律用自连接 + 相关子查询 + 用户变量实现；8.0 可换成窗口函数。
--
-- 【为什么建这个库】JD 的标签里写着「数据仓库 / MySQL / 数据报表」，而原始数据
--   是一张 30 列的宽表 CSV。宽表能算数，但回答不了「按月、按 APP、按场景」的
--   任意维度下钻。所以这里做维度建模，把宽表拆成「维度 + 事实」。
--
-- 【建模决策】核心是把两组"一行多列"的字段转成"长表"：
--   7 个 APP 次数、6 个线下场景标记，原本是 7+6 个并列列，横向加列没有尽头
--   （换一版数据 APP 就从 7 类变成 12 类）。转成 (客户, 月, APP) 和
--   (客户, 月, 场景) 的长表后，加新 APP 只是加行，不动表结构 —— 这是维度
--   建模相对宽表的真正好处，不是为了好看。
--
-- 【粒度声明】（写清楚粒度是维度建模的第一件事）
--   dim_customer        1 行 / 客户
--   fact_billing_month  1 行 / 客户 × 月
--   fact_app_usage      1 行 / 客户 × 月 × APP 类型
--   fact_offline_scene  1 行 / 客户 × 月 × 线下场景
--   result_score        1 行 / 客户（模型输出，可重算覆盖）
--
-- 【批次口径】batch = 'T'（训练批，5 万，带信用分）/ 'V'（验证批，5 万，无信用分）。
--   两批是竞赛方给的独立切分，这里当"本月 / 下月"两批用，只能做横截面对比，
--   不具备时间序列含义 —— 见 README 的边界声明。
--
-- 运行：mysql -u root -p < 01_ddl_mysql.sql
-- =====================================================================

DROP DATABASE IF EXISTS mobile_portrait;
CREATE DATABASE mobile_portrait DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE mobile_portrait;

-- ---------------------------------------------------------------------
-- 维度 1：APP 类型（7 类）
-- ---------------------------------------------------------------------
CREATE TABLE dim_app_type (
  app_id        TINYINT      NOT NULL COMMENT 'APP 类型编号',
  app_name      VARCHAR(32)  NOT NULL COMMENT '中文名',
  app_group     VARCHAR(16)  NOT NULL COMMENT '归类：消费/内容/出行/资讯',
  penetration   DECIMAL(6,3) NULL     COMMENT '渗透率%（装载后回填，用于报表兜底）',
  PRIMARY KEY (app_id),
  UNIQUE KEY uk_app_name (app_name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='APP 类型维度';

-- ---------------------------------------------------------------------
-- 维度 2：线下场景（6 个）
-- ---------------------------------------------------------------------
CREATE TABLE dim_scene (
  scene_id      TINYINT      NOT NULL COMMENT '场景编号',
  scene_name    VARCHAR(32)  NOT NULL COMMENT '中文名',
  scene_group   VARCHAR(16)  NOT NULL COMMENT '归类：商圈/会员店/文娱/出游/运动',
  penetration   DECIMAL(6,3) NULL     COMMENT '命中率%（装载后回填）',
  PRIMARY KEY (scene_id),
  UNIQUE KEY uk_scene_name (scene_name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='线下消费场景维度';

-- ---------------------------------------------------------------------
-- 维度 3：客户（SCD1，只保留当前状态）
-- ---------------------------------------------------------------------
CREATE TABLE dim_customer (
  cust_id         VARCHAR(32) NOT NULL COMMENT '用户编码（脱敏 MD5）',
  batch           CHAR(1)     NOT NULL COMMENT 'T=训练批 / V=验证批',
  age_raw         SMALLINT    NULL     COMMENT '原始年龄（含 0 值异常）',
  age_fixed       SMALLINT    NULL     COMMENT '年龄修正值：0 与 >80 用中位数回填',
  age_abnormal    TINYINT     NOT NULL DEFAULT 0 COMMENT '年龄异常标记（0 岁或 >80）',
  tenure_month    SMALLINT    NULL     COMMENT '网龄（月）',
  is_verified     TINYINT     NULL     COMMENT '实名核实是否通过',
  is_college      TINYINT     NULL     COMMENT '是否大学生客户',
  is_blacklist    TINYINT     NULL     COMMENT '是否黑名单客户',
  is_4g_unhealthy TINYINT     NULL     COMMENT '是否 4G 不健康客户',
  fee_sensitivity TINYINT     NULL     COMMENT '话费敏感度 1(最敏感)~5',
  credit_score    SMALLINT    NULL     COMMENT '信用分（验证批无此列，故可为空）',
  credit_band     VARCHAR(12) NULL     COMMENT '信用分档：低/中/高（装载时按训练批分位切）',
  PRIMARY KEY (cust_id),
  KEY idx_cust_batch (batch),
  KEY idx_cust_credit (credit_band),
  KEY idx_cust_tenure (tenure_month)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='客户维度：身份与资质';

-- ---------------------------------------------------------------------
-- 事实 1：客户月度账务（粒度 = 客户 × 月）
--   金额字段保留原始精度；比率类派生字段在这里算好，下游报表不用重复算
-- ---------------------------------------------------------------------
CREATE TABLE fact_billing_month (
  cust_id          VARCHAR(32)   NOT NULL COMMENT '用户编码',
  stat_month       CHAR(7)       NOT NULL COMMENT '统计月 YYYY-MM（本数据集只有单月）',
  batch            CHAR(1)       NOT NULL COMMENT '批次冗余存放，避免报表总要回连维表',
  arpu_6m          DECIMAL(12,2) NULL     COMMENT '近 6 个月平均消费（元）',
  bill_amount      DECIMAL(12,2) NULL     COMMENT '当月账单总费用（元）',
  balance          DECIMAL(12,2) NULL     COMMENT '当月账户余额（元）',
  pay_amount       DECIMAL(12,2) NULL     COMMENT '最近一次缴费金额（元）',
  pay_recency      TINYINT       NULL     COMMENT '最近一次缴费距今（月）',
  is_arrears       TINYINT       NULL     COMMENT '当前是否欠费',
  call_circle      INT           NULL     COMMENT '当月通话交往圈人数',
  mall_freq_3m     SMALLINT      NULL     COMMENT '近三个月月均商场出现次数（注意是 3 个月均值，非当月）',
  offline_breadth  TINYINT       NULL     COMMENT '派生：当月命中线下场景数 0~6',
  is_offline_active TINYINT      NULL     COMMENT '派生：线下广度 >= 3 记 1（项目标签）',
  bill_ratio       DECIMAL(8,4)  NULL     COMMENT '派生：当月账单 / 近 6 月均值（消费波动）',
  balance_months   DECIMAL(8,2)  NULL     COMMENT '派生：余额可撑月数',
  PRIMARY KEY (cust_id, stat_month),
  KEY idx_bill_batch (batch),
  KEY idx_bill_arpu (arpu_6m),
  KEY idx_bill_arrears (is_arrears),
  CONSTRAINT fk_bill_cust FOREIGN KEY (cust_id) REFERENCES dim_customer (cust_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='客户月度账务事实表';

-- ---------------------------------------------------------------------
-- 事实 2：APP 使用（粒度 = 客户 × 月 × APP）
-- ---------------------------------------------------------------------
CREATE TABLE fact_app_usage (
  cust_id     VARCHAR(32) NOT NULL,
  stat_month  CHAR(7)     NOT NULL,
  app_id      TINYINT     NOT NULL,
  use_cnt     INT         NOT NULL DEFAULT 0 COMMENT '当月使用次数',
  is_used     TINYINT     NOT NULL DEFAULT 0 COMMENT '是否用过（use_cnt>0）',
  PRIMARY KEY (cust_id, stat_month, app_id),
  KEY idx_app (app_id),
  KEY idx_app_used (is_used),
  CONSTRAINT fk_app_cust FOREIGN KEY (cust_id) REFERENCES dim_customer (cust_id),
  CONSTRAINT fk_app_type FOREIGN KEY (app_id) REFERENCES dim_app_type (app_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='APP 使用事实表（长表）';

-- ---------------------------------------------------------------------
-- 事实 3：线下场景（粒度 = 客户 × 月 × 场景）
-- ---------------------------------------------------------------------
CREATE TABLE fact_offline_scene (
  cust_id     VARCHAR(32) NOT NULL,
  stat_month  CHAR(7)     NOT NULL,
  scene_id    TINYINT     NOT NULL,
  is_hit      TINYINT     NOT NULL DEFAULT 0 COMMENT '当月是否发生',
  PRIMARY KEY (cust_id, stat_month, scene_id),
  KEY idx_scene (scene_id),
  KEY idx_scene_hit (is_hit),
  CONSTRAINT fk_scene_cust FOREIGN KEY (cust_id) REFERENCES dim_customer (cust_id),
  CONSTRAINT fk_scene_dim FOREIGN KEY (scene_id) REFERENCES dim_scene (scene_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='线下场景事实表（长表）';

-- ---------------------------------------------------------------------
-- 结果表：模型打分与名单（由 pipeline.py 产出后回灌）
-- ---------------------------------------------------------------------
CREATE TABLE result_score (
  cust_id      VARCHAR(32)  NOT NULL,
  batch        CHAR(1)      NOT NULL,
  score        DECIMAL(8,6) NULL     COMMENT '模型分（5 折 OOF 概率）',
  score_band   VARCHAR(8)   NULL     COMMENT '分档 R1~R5（按分位）',
  cluster_name VARCHAR(32)  NULL     COMMENT 'KMeans 客群名',
  credit_band  VARCHAR(12)  NULL     COMMENT '信用分档',
  rank_all     INT          NULL     COMMENT '全量内降序排名',
  is_top5      TINYINT      NOT NULL DEFAULT 0 COMMENT '是否进入 Top 5% 交付名单',
  PRIMARY KEY (cust_id),
  KEY idx_score (score),
  KEY idx_score_band (score_band),
  KEY idx_score_top (is_top5),
  CONSTRAINT fk_score_cust FOREIGN KEY (cust_id) REFERENCES dim_customer (cust_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='模型打分结果表';
