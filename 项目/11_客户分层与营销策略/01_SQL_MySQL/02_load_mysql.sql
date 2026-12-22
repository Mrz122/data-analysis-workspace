-- 02_load_mysql.sql | 把 Olist 原始 CSV 载入 01_ddl_mysql.sql 建好的表
-- 把下面的 /path/to/raw/ 替换成本机原始 CSV 目录（本仓库约定：项目/01_跨境电商经营分析/06_可复现工程/data/raw/）
-- 需要客户端开启 local_infile：SET GLOBAL local_infile = 1; 且连接时加 --local-infile=1
-- 若 CSV 是 CRLF 换行，把 LINES TERMINATED BY '\n' 改成 '\r\n'
-- 空日期用 NULLIF('', '') 转成 NULL，与 s2 的 pd.to_datetime(errors='coerce') 对齐

USE olist;

-- 1) customers（原表 5 列，列名一一对应）
LOAD DATA LOCAL INFILE '/path/to/raw/olist_customers_dataset.csv'
INTO TABLE customers
CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(customer_id, customer_unique_id, customer_zip_code_prefix, customer_city, customer_state);

-- 2) orders（8 列，日期列经变量转 NULL）
LOAD DATA LOCAL INFILE '/path/to/raw/olist_orders_dataset.csv'
INTO TABLE orders
CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(order_id, customer_id, order_status, @purchase, @approved, @carrier, @delivered, @estimated)
SET order_purchase_timestamp      = NULLIF(@purchase, ''),
    order_approved_at             = NULLIF(@approved, ''),
    order_delivered_carrier_date  = NULLIF(@carrier, ''),
    order_delivered_customer_date = NULLIF(@delivered, ''),
    order_estimated_delivery_date = NULLIF(@estimated, '');

-- 3) products（只取前两列：product_id、product_category_name；其余列忽略）
LOAD DATA LOCAL INFILE '/path/to/raw/olist_products_dataset.csv'
INTO TABLE products
CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(@product_id, @cat)
SET product_id = @product_id,
    product_category_name = NULLIF(@cat, '');

-- 4) order_items
LOAD DATA LOCAL INFILE '/path/to/raw/olist_order_items_dataset.csv'
INTO TABLE order_items
CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(order_id, order_item_id, product_id, seller_id, @shipping_limit, price, freight_value)
SET shipping_limit_date = NULLIF(@shipping_limit, '');

-- 5) order_payments
LOAD DATA LOCAL INFILE '/path/to/raw/olist_order_payments_dataset.csv'
INTO TABLE order_payments
CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(order_id, payment_sequential, payment_type, payment_installments, payment_value);

-- 6) order_reviews（comment 放在最后两列以外，避免引号/换行干扰；标题与正文用变量接收）
LOAD DATA LOCAL INFILE '/path/to/raw/olist_order_reviews_dataset.csv'
INTO TABLE order_reviews
CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' ESCAPED BY ''
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(review_id, order_id, review_score, @title, @message, @created, @answered)
SET review_comment_title    = NULLIF(@title, ''),
    review_comment_message  = NULLIF(@message, ''),
    review_creation_date    = NULLIF(@created, ''),
    review_answer_timestamp = NULLIF(@answered, '');

-- 载入核对（实测：99441 / 99441 / 32951 / 112650 / 103886 / 99224；ESCAPED BY '' 保证含反斜杠/换行评论不跨行合并）
SELECT 'customers' AS tbl, COUNT(*) AS n FROM customers
UNION ALL SELECT 'orders', COUNT(*) FROM orders
UNION ALL SELECT 'products', COUNT(*) FROM products
UNION ALL SELECT 'order_items', COUNT(*) FROM order_items
UNION ALL SELECT 'order_payments', COUNT(*) FROM order_payments
UNION ALL SELECT 'order_reviews', COUNT(*) FROM order_reviews;
