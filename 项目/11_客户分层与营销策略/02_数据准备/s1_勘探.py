# -*- coding: utf-8 -*-
"""S1 勘探：Olist 巴西电商五表结构与质量画像，产出 out/01_数据勘探.json"""
import os, json
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
_ROOT = os.path.dirname(os.path.dirname(PROJ))
RAW = os.environ.get("OLIST_DATA_DIR") or os.path.join(
    _ROOT, "项目", "01_跨境电商经营分析", "06_可复现工程", "data", "raw")
OUT = os.path.join(PROJ, "out")
os.makedirs(OUT, exist_ok=True)

T = {}
def load(name):
    p = os.path.join(RAW, name)
    T[name] = pd.read_csv(p, dtype=str, keep_default_na=True)
    return T[name]

cust = load("olist_customers_dataset.csv")
orders = load("olist_orders_dataset.csv")
items = load("olist_order_items_dataset.csv")
pays = load("olist_order_payments_dataset.csv")
revs = load("olist_order_reviews_dataset.csv")

for k, v in T.items():
    v.columns = [c.strip() for c in v.columns]

rep = {}
rep["rows"] = {k: int(len(v)) for k, v in T.items()}
rep["cols"] = {k: list(v.columns) for k, v in T.items()}

# 订单
rep["orders_dup_order_id"] = int(orders["order_id"].duplicated().sum())
rep["status_dist"] = orders["order_status"].value_counts().to_dict()
for c in ["order_purchase_timestamp","order_approved_at","order_delivered_customer_date","order_estimated_delivery_date"]:
    orders[c] = pd.to_datetime(orders[c], errors="coerce")
rep["time_missing"] = {c: int(orders[c].isna().sum()) for c in
                       ["order_purchase_timestamp","order_approved_at","order_delivered_customer_date","order_estimated_delivery_date"]}
rep["purchase_range"] = [str(orders["order_purchase_timestamp"].min()), str(orders["order_purchase_timestamp"].max())]
rep["monthly_rows"] = orders["order_purchase_timestamp"].dt.to_period("M").astype(str).value_counts().sort_index().to_dict()

# 客户
rep["customers_rows"] = int(len(cust))
rep["customer_id_unique"] = int(cust["customer_id"].nunique())
rep["unique_id_unique"] = int(cust["customer_unique_id"].nunique())
rep["cust_missing"] = {c: int(cust[c].isna().sum()) for c in cust.columns}
rep["state_n"] = int(cust["customer_state"].nunique())

# 明细
items["price"] = pd.to_numeric(items["price"], errors="coerce")
items["freight_value"] = pd.to_numeric(items["freight_value"], errors="coerce")
rep["items_price_le0"] = int((items["price"] <= 0).sum())
rep["items_price_null"] = int(items["price"].isna().sum())
rep["items_dup_full"] = int(items.duplicated().sum())

# 支付
pays["payment_value"] = pd.to_numeric(pays["payment_value"], errors="coerce")
pays["payment_installments"] = pd.to_numeric(pays["payment_installments"], errors="coerce")
rep["pay_value_le0"] = int((pays["payment_value"] <= 0).sum())
rep["pay_type_dist"] = pays["payment_type"].value_counts().to_dict()
rep["pay_multi_order_share"] = float(pays.groupby("order_id").size().gt(1).mean())
rep["installments_median"] = float(pays["payment_installments"].median())

# 评价
revs["review_score"] = pd.to_numeric(revs["review_score"], errors="coerce")
rep["review_score_dist"] = revs["review_score"].value_counts().sort_index().to_dict()
rep["review_missing_text"] = int(revs["review_comment_message"].isna().sum())

# 关联率
o = set(orders["order_id"])
rep["items_order_cover"] = float(items["order_id"].isin(o).mean())
rep["pays_order_cover"] = float(pays["order_id"].isin(o).mean())
rep["orders_with_items"] = float(orders["order_id"].isin(set(items["order_id"])).mean())
rep["orders_with_pay"] = float(orders["order_id"].isin(set(pays["order_id"])).mean())
rep["orders_with_cust"] = float(orders["customer_id"].isin(set(cust["customer_id"])).mean())

json.dump(rep, open(os.path.join(OUT, "01_数据勘探.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(rep, ensure_ascii=False, indent=1)[:4000])
