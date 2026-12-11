-- =============================================================
-- 02_load_mysql.sql — 9 张源 CSV 装载到 MySQL
-- =============================================================
-- 前置：
--   1) 客户端与服务端都开 local_infile：SET GLOBAL local_infile=1;
--      连接时加 --local-infile=1
--   2) 脚本中的相对路径以【项目根目录】为工作目录执行：
--        cd 项目1_跨境电商经营分析 && mysql --local-infile=1 -u root -p < 01_SQL_MySQL/02_load_mysql.sql
--   3) 行分隔符：源 CSV 为 \n；若报错把 LINES TERMINATED BY '\n' 换成 '\r\n'
--   4) 装载顺序必须遵守外键：维度表 -> orders -> order_items/payments/reviews
-- 说明：本文件同样未经真实 MySQL 执行（本机无实例）；仅作展示与操作指引。
-- =============================================================

USE olist;

-- ---------- 维度表 ----------
LOAD DATA LOCAL INFILE '06_可复现工程/data/raw/olist_customers_dataset.csv'
INTO TABLE customers CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' LINES TERMINATED BY '\n' IGNORE 1 LINES
(customer_id, customer_unique_id, customer_zip_code_prefix, customer_city, customer_state);

LOAD DATA LOCAL INFILE '06_可复现工程/data/raw/olist_sellers_dataset.csv'
INTO TABLE sellers CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' LINES TERMINATED BY '\n' IGNORE 1 LINES
(seller_id, seller_zip_code_prefix, seller_city, seller_state);

LOAD DATA LOCAL INFILE '06_可复现工程/data/raw/olist_products_dataset.csv'
INTO TABLE products CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' LINES TERMINATED BY '\n' IGNORE 1 LINES
(@product_id, @cat, @nlen, @dlen, @photos, @weight, @length, @height, @width)
SET product_id                 = @product_id,
    product_category_name      = NULLIF(@cat, ''),
    product_name_lenght        = NULLIF(@nlen, ''),
    product_description_lenght = NULLIF(@dlen, ''),
    product_photos_qty         = NULLIF(@photos, ''),
    product_weight_g           = NULLIF(@weight, ''),
    product_length_cm          = NULLIF(@length, ''),
    product_height_cm          = NULLIF(@height, ''),
    product_width_cm           = NULLIF(@width, '');

LOAD DATA LOCAL INFILE '06_可复现工程/data/raw/product_category_name_translation.csv'
INTO TABLE category_translation CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' LINES TERMINATED BY '\n' IGNORE 1 LINES
(product_category_name, product_category_name_english);

LOAD DATA LOCAL INFILE '06_可复现工程/data/raw/olist_geolocation_dataset.csv'
INTO TABLE geolocation CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' LINES TERMINATED BY '\n' IGNORE 1 LINES
(geolocation_zip_code_prefix, geolocation_lat, geolocation_lng, geolocation_city, geolocation_state);

-- ---------- 订单头（空字符串日期 -> NULL） ----------
LOAD DATA LOCAL INFILE '06_可复现工程/data/raw/olist_orders_dataset.csv'
INTO TABLE orders CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' LINES TERMINATED BY '\n' IGNORE 1 LINES
(@order_id, @customer_id, @status, @purchase, @approved, @carrier, @delivered, @estimated)
SET order_id                      = @order_id,
    customer_id                   = @customer_id,
    order_status                  = @status,
    order_purchase_timestamp      = STR_TO_DATE(NULLIF(@purchase,  ''), '%Y-%m-%d %H:%M:%S'),
    order_approved_at             = STR_TO_DATE(NULLIF(@approved,  ''), '%Y-%m-%d %H:%M:%S'),
    order_delivered_carrier_date  = STR_TO_DATE(NULLIF(@carrier,   ''), '%Y-%m-%d %H:%M:%S'),
    order_delivered_customer_date = STR_TO_DATE(NULLIF(@delivered, ''), '%Y-%m-%d %H:%M:%S'),
    order_estimated_delivery_date = STR_TO_DATE(NULLIF(@estimated, ''), '%Y-%m-%d %H:%M:%S');

-- ---------- 订单商品项 ----------
LOAD DATA LOCAL INFILE '06_可复现工程/data/raw/olist_order_items_dataset.csv'
INTO TABLE order_items CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' LINES TERMINATED BY '\n' IGNORE 1 LINES
(@order_id, @item_id, @product_id, @seller_id, @limit, @price, @freight)
SET order_id           = @order_id,
    order_item_id      = @item_id,
    product_id         = @product_id,
    seller_id          = @seller_id,
    shipping_limit_date = STR_TO_DATE(NULLIF(@limit, ''), '%Y-%m-%d %H:%M:%S'),
    price              = @price,
    freight_value      = @freight;

-- ---------- 支付流水 ----------
LOAD DATA LOCAL INFILE '06_可复现工程/data/raw/olist_order_payments_dataset.csv'
INTO TABLE order_payments CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' LINES TERMINATED BY '\n' IGNORE 1 LINES
(order_id, payment_sequential, payment_type, payment_installments, payment_value);

-- ---------- 评价 ----------
LOAD DATA LOCAL INFILE '06_可复现工程/data/raw/olist_order_reviews_dataset.csv'
INTO TABLE order_reviews CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' LINES TERMINATED BY '\n' IGNORE 1 LINES
(@review_id, @order_id, @score, @title, @msg, @create, @answer)
SET review_id               = @review_id,
    order_id                = @order_id,
    review_score            = @score,
    review_comment_title    = NULLIF(@title, ''),
    review_comment_message  = NULLIF(@msg, ''),
    review_creation_date    = STR_TO_DATE(NULLIF(@create, ''), '%Y-%m-%d %H:%M:%S'),
    review_answer_timestamp = STR_TO_DATE(NULLIF(@answer, ''), '%Y-%m-%d %H:%M:%S');

-- ---------- 装载后自检 ----------
SELECT 'customers' t, COUNT(*) n FROM customers
UNION ALL SELECT 'sellers', COUNT(*) FROM sellers
UNION ALL SELECT 'products', COUNT(*) FROM products
UNION ALL SELECT 'category_translation', COUNT(*) FROM category_translation
UNION ALL SELECT 'geolocation', COUNT(*) FROM geolocation
UNION ALL SELECT 'orders', COUNT(*) FROM orders
UNION ALL SELECT 'order_items', COUNT(*) FROM order_items
UNION ALL SELECT 'order_payments', COUNT(*) FROM order_payments
UNION ALL SELECT 'order_reviews', COUNT(*) FROM order_reviews;