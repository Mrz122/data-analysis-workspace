# -*- coding: utf-8 -*-
"""01 建库：Olist 9张CSV -> SQLite (olist.db)
运行: python 01_build_db.py
产出: ../olist.db + 各表行数清单（用于与CSV行数交叉验证）
"""
import csv, os, sqlite3, sys
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "..", "data", "raw")
DB = os.path.join(BASE, "olist.db")

TABLES = [
    ("olist_customers_dataset", "customers"),
    ("olist_geolocation_dataset", "geolocation"),
    ("olist_orders_dataset", "orders"),
    ("olist_order_items_dataset", "order_items"),
    ("olist_order_payments_dataset", "order_payments"),
    ("olist_order_reviews_dataset", "order_reviews"),
    ("olist_products_dataset", "products"),
    ("olist_sellers_dataset", "sellers"),
    ("product_category_name_translation", "category_translation"),
]

DATE_COLS = {
    "orders": ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"],
    "order_items": ["shipping_limit_date"],
    "order_reviews": ["review_creation_date", "review_answer_timestamp"],
}

def main():
    if os.path.exists(DB):
        os.remove(DB)
    conn = sqlite3.connect(DB)
    csv_counts, db_counts = {}, {}
    for fname, tname in TABLES:
        path = os.path.join(RAW, fname + ".csv")
        df = pd.read_csv(path)
        for col in DATE_COLS.get(tname, []):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        df.to_sql(tname, conn, if_exists="replace", index=False)
        csv_counts[tname] = len(df)
        db_counts[tname] = conn.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0]
        print(f"[导入] {tname:<22} CSV行数={csv_counts[tname]:>7}  DB行数={db_counts[tname]:>7}")
    conn.commit()
    bad = [t for t in csv_counts if csv_counts[t] != db_counts[t]]
    print(f"\n[校验] CSV与DB行数不一致的表: {bad if bad else '无，全部一致'}")
    idx_sql = """
    CREATE INDEX idx_orders_customer ON orders(customer_id);
    CREATE INDEX idx_items_order ON order_items(order_id);
    CREATE INDEX idx_items_product ON order_items(product_id);
    CREATE INDEX idx_payments_order ON order_payments(order_id);
    CREATE INDEX idx_reviews_order ON order_reviews(order_id);
    CREATE INDEX idx_products_cat ON products(product_category_name);
    """
    conn.executescript(idx_sql)
    conn.commit()
    conn.close()
    print(f"[完成] 数据库: {DB}")

if __name__ == "__main__":
    main()
