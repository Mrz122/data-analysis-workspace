-- =============================================================
-- 01_ddl_mysql.sql — Olist 跨境电商分析库 · MySQL 8.0+ 建表脚本
-- =============================================================
-- 【目录性质】本目录是 MySQL 展示口径（对齐 JD 技术栈 MySQL/窗口函数）。
--   本机无 MySQL 实例，脚本未在真实 MySQL 上执行过；所有语句已用 sqlglot
--   （MySQL 方言）解析通过。数字可复现的可执行后端见 ../../06_可复现工程
--   （SQLite，入口 1_sql/01_build_db.py）。
--
-- 【建模说明】9 张源表构成星型模型（维度建模）：
--   事实表：order_items(粒度=订单商品项，最细) / order_payments(支付流水)
--           / order_reviews(评价) / orders(订单头)
--   维度表：customers(客户) / sellers(卖家) / products(商品)
--           / category_translation(类目) / geolocation(地理)
--   一致性维度：customer_id / product_id / seller_id / order_id
--
-- 【外键策略】实测：orders.customer_id、order_items.{order_id,product_id,seller_id}、
--   order_payments.order_id、order_reviews.order_id 均无孤儿键 → 启用外键；
--   唯 products.product_category_name → category_translation 有 13 条商品记录
--   （pc_gamer、portateis_cozinha_e_preparadores_de_alimentos 共 2 个类目名）未翻译，
--   故该关系不加外键，仅建索引（用 LEFT JOIN 时以 '(未分类)' 兜底）。
--
-- 运行：mysql -u root -p < 01_ddl_mysql.sql
-- =============================================================

DROP DATABASE IF EXISTS olist;
CREATE DATABASE olist DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE olist;

-- -------------------------------------------------------------
-- 维度表 1：客户
-- -------------------------------------------------------------
CREATE TABLE customers (
  customer_id              CHAR(32)    NOT NULL COMMENT '订单级客户ID（一单一个，随单变化）',
  customer_unique_id       CHAR(32)    NOT NULL COMMENT '真实客户ID（跨单唯一，复购分析用这个）',
  customer_zip_code_prefix INT         NULL     COMMENT '邮编前5位',
  customer_city            VARCHAR(64) NULL,
  customer_state           CHAR(2)     NULL     COMMENT '州缩写（27个）',
  PRIMARY KEY (customer_id),
  KEY idx_cust_unique (customer_unique_id),
  KEY idx_cust_state (customer_state)
) ENGINE=InnoDB COMMENT='维度：客户';

-- -------------------------------------------------------------
-- 维度表 2：卖家
-- -------------------------------------------------------------
CREATE TABLE sellers (
  seller_id              CHAR(32)    NOT NULL,
  seller_zip_code_prefix INT         NULL,
  seller_city            VARCHAR(64) NULL,
  seller_state           CHAR(2)     NULL,
  PRIMARY KEY (seller_id),
  KEY idx_seller_state (seller_state)
) ENGINE=InnoDB COMMENT='维度：卖家';

-- -------------------------------------------------------------
-- 维度表 3：商品（注意：源列名 lenght 为数据集原始拼写错误，保持与源一致）
-- -------------------------------------------------------------
CREATE TABLE products (
  product_id                 CHAR(32)    NOT NULL,
  product_category_name      VARCHAR(64) NULL COMMENT '葡语类目名，610条为空',
  product_name_lenght        INT         NULL COMMENT '源数据集拼写为 lenght，保持原样',
  product_description_lenght INT         NULL,
  product_photos_qty         INT         NULL,
  product_weight_g           INT         NULL,
  product_length_cm          INT         NULL,
  product_height_cm          INT         NULL,
  product_width_cm           INT         NULL,
  PRIMARY KEY (product_id),
  KEY idx_prod_cat (product_category_name)
) ENGINE=InnoDB COMMENT='维度：商品';

-- -------------------------------------------------------------
-- 维度表 4：类目翻译（葡语 -> 英语）
-- -------------------------------------------------------------
CREATE TABLE category_translation (
  product_category_name         VARCHAR(64) NOT NULL,
  product_category_name_english VARCHAR(64) NULL,
  PRIMARY KEY (product_category_name)
) ENGINE=InnoDB COMMENT='维度：类目翻译';

-- -------------------------------------------------------------
-- 维度表 5：地理（邮编前5位 -> 经纬度；同一邮编多行，无自然主键）
-- -------------------------------------------------------------
CREATE TABLE geolocation (
  geolocation_zip_code_prefix INT            NULL,
  geolocation_lat             DECIMAL(11,8)  NULL,
  geolocation_lng             DECIMAL(11,8)  NULL,
  geolocation_city            VARCHAR(64)    NULL,
  geolocation_state           CHAR(2)        NULL,
  KEY idx_geo_zip (geolocation_zip_code_prefix)
) ENGINE=InnoDB COMMENT='维度：地理（无主键，邮编非唯一）';

-- -------------------------------------------------------------
-- 事实表 1：订单头
-- -------------------------------------------------------------
CREATE TABLE orders (
  order_id                      CHAR(32)    NOT NULL,
  customer_id                   CHAR(32)    NOT NULL,
  order_status                  VARCHAR(16) NOT NULL COMMENT 'delivered/shipped/canceled/unavailable/invoiced/processing/created/approved',
  order_purchase_timestamp      DATETIME    NULL,
  order_approved_at             DATETIME    NULL COMMENT '160条为空',
  order_delivered_carrier_date  DATETIME    NULL,
  order_delivered_customer_date DATETIME    NULL COMMENT '2965条为空（非delivered订单）',
  order_estimated_delivery_date DATETIME    NULL,
  PRIMARY KEY (order_id),
  KEY idx_orders_customer (customer_id),
  KEY idx_orders_status (order_status),
  KEY idx_orders_purchase (order_purchase_timestamp),
  CONSTRAINT fk_orders_customer FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
) ENGINE=InnoDB COMMENT='事实：订单头（粒度=订单）';

-- -------------------------------------------------------------
-- 事实表 2：订单商品项（最细粒度，一行=一单里的一个商品项）
-- -------------------------------------------------------------
CREATE TABLE order_items (
  order_id           CHAR(32)     NOT NULL,
  order_item_id      INT          NOT NULL COMMENT '单内序号，从1开始',
  product_id         CHAR(32)     NOT NULL,
  seller_id          CHAR(32)     NOT NULL,
  shipping_limit_date DATETIME    NULL,
  price              DECIMAL(10,2) NOT NULL COMMENT '商品价',
  freight_value      DECIMAL(10,2) NOT NULL COMMENT '该商品项分摊运费',
  PRIMARY KEY (order_id, order_item_id),
  KEY idx_items_product (product_id),
  KEY idx_items_seller (seller_id),
  CONSTRAINT fk_items_order   FOREIGN KEY (order_id)   REFERENCES orders (order_id),
  CONSTRAINT fk_items_product FOREIGN KEY (product_id) REFERENCES products (product_id),
  CONSTRAINT fk_items_seller  FOREIGN KEY (seller_id)  REFERENCES sellers (seller_id)
) ENGINE=InnoDB COMMENT='事实：订单商品项（最细粒度）';

-- -------------------------------------------------------------
-- 事实表 3：支付流水（一单可多行：多支付方式/分期）
-- -------------------------------------------------------------
CREATE TABLE order_payments (
  order_id             CHAR(32)      NOT NULL,
  payment_sequential   INT           NOT NULL COMMENT '单内支付序号',
  payment_type         VARCHAR(20)   NULL COMMENT 'credit_card/boleto/voucher/debit_card/not_defined',
  payment_installments INT           NULL,
  payment_value        DECIMAL(10,2) NULL,
  PRIMARY KEY (order_id, payment_sequential),
  KEY idx_pay_type (payment_type),
  CONSTRAINT fk_pay_order FOREIGN KEY (order_id) REFERENCES orders (order_id)
) ENGINE=InnoDB COMMENT='事实：支付流水';

-- -------------------------------------------------------------
-- 事实表 4：评价（547 个订单有多条评价 -> 分析一律取最新一条）
-- -------------------------------------------------------------
CREATE TABLE order_reviews (
  review_id               CHAR(32)     NOT NULL,
  order_id                CHAR(32)     NOT NULL,
  review_score            TINYINT      NULL COMMENT '1-5',
  review_comment_title    VARCHAR(255) NULL,
  review_comment_message  TEXT         NULL COMMENT '58247条为空',
  review_creation_date    DATETIME     NULL,
  review_answer_timestamp DATETIME     NULL COMMENT '取最新一条的排序键',
  PRIMARY KEY (review_id, order_id),
  KEY idx_rev_order (order_id),
  KEY idx_rev_answer (review_answer_timestamp),
  CONSTRAINT fk_rev_order FOREIGN KEY (order_id) REFERENCES orders (order_id)
) ENGINE=InnoDB COMMENT='事实：评价（一单可多条）';

-- =============================================================
-- 校验：各表行数应等于源 CSV 行数
-- =============================================================
SELECT 'customers' t, COUNT(*) n FROM customers
UNION ALL SELECT 'sellers', COUNT(*) FROM sellers
UNION ALL SELECT 'products', COUNT(*) FROM products
UNION ALL SELECT 'category_translation', COUNT(*) FROM category_translation
UNION ALL SELECT 'geolocation', COUNT(*) FROM geolocation
UNION ALL SELECT 'orders', COUNT(*) FROM orders
UNION ALL SELECT 'order_items', COUNT(*) FROM order_items
UNION ALL SELECT 'order_payments', COUNT(*) FROM order_payments
UNION ALL SELECT 'order_reviews', COUNT(*) FROM order_reviews;