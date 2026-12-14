-- 01_ddl_mysql.sql | 项目 13 · 客户分层与营销策略
-- 运行环境：MySQL 8.0+（需要窗口函数、CTE、存储过程）
-- 数据来源：Olist Brazilian E-Commerce 公开数据集（与 01_数据准备/s2_清洗与宽表.py 同一批 CSV）
-- 用法：按 01_ddl_mysql.sql → 02_load_mysql.sql → 03_clean_mysql.sql → 04_rfm_mysql.sql → 05_queries_business.sql 顺序执行

CREATE DATABASE IF NOT EXISTS olist
  CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
USE olist;

SET FOREIGN_KEY_CHECKS = 0;
DROP TABLE IF EXISTS order_reviews;
DROP TABLE IF EXISTS order_payments;
DROP TABLE IF EXISTS order_items;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS products;
SET FOREIGN_KEY_CHECKS = 1;

CREATE TABLE customers (
  customer_id              VARCHAR(32) NOT NULL,
  customer_unique_id       VARCHAR(32) NOT NULL,
  customer_zip_code_prefix INT,
  customer_city            VARCHAR(64),
  customer_state           CHAR(2),
  PRIMARY KEY (customer_id),
  KEY idx_customers_unique (customer_unique_id),
  KEY idx_customers_state  (customer_state)
) ENGINE = InnoDB;

CREATE TABLE orders (
  order_id                      VARCHAR(32) NOT NULL,
  customer_id                   VARCHAR(32) NOT NULL,
  order_status                  VARCHAR(16),
  order_purchase_timestamp      DATETIME,
  order_approved_at             DATETIME,
  order_delivered_carrier_date  DATETIME,
  order_delivered_customer_date DATETIME,
  order_estimated_delivery_date DATETIME,
  PRIMARY KEY (order_id),
  KEY idx_orders_customer (customer_id),
  KEY idx_orders_purchase (order_purchase_timestamp),
  KEY idx_orders_status   (order_status)
) ENGINE = InnoDB;

CREATE TABLE products (
  product_id            VARCHAR(32) NOT NULL,
  product_category_name VARCHAR(64),
  PRIMARY KEY (product_id)
) ENGINE = InnoDB;

CREATE TABLE order_items (
  order_id           VARCHAR(32) NOT NULL,
  order_item_id      INT NOT NULL,
  product_id         VARCHAR(32),
  seller_id          VARCHAR(32),
  shipping_limit_date DATETIME,
  price              DECIMAL(10, 2),
  freight_value      DECIMAL(10, 2),
  PRIMARY KEY (order_id, order_item_id),
  KEY idx_items_product (product_id)
) ENGINE = InnoDB;

CREATE TABLE order_payments (
  order_id             VARCHAR(32) NOT NULL,
  payment_sequential   INT NOT NULL,
  payment_type         VARCHAR(20),
  payment_installments INT,
  payment_value        DECIMAL(10, 2),
  PRIMARY KEY (order_id, payment_sequential)
) ENGINE = InnoDB;

-- 评价表不去重：Olist 同一 order_id 可能对应多条评价（s2 取均值），review_id 也不唯一，故不设主键
CREATE TABLE order_reviews (
  review_id              VARCHAR(40) NOT NULL,
  order_id               VARCHAR(32) NOT NULL,
  review_score           INT,
  review_comment_title   VARCHAR(255),
  review_comment_message TEXT,
  review_creation_date   DATETIME,
  review_answer_timestamp DATETIME,
  KEY idx_reviews_order (order_id)
) ENGINE = InnoDB;
