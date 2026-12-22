# -*- coding: utf-8 -*-
"""深入分析共用：与 s2 同口径的清洗订单表、首单随访表、评价表与绘图常量（96,114 单 / 93,009 人 / GMV 15,049,721.31）"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
_ROOT = os.path.dirname(os.path.dirname(PROJ))
RAW = os.environ.get("OLIST_DATA_DIR") or os.path.join(
    _ROOT, "项目", "01_跨境电商经营分析", "06_可复现工程", "data", "raw")
OUT = os.path.join(PROJ, "out")
FIG = os.path.join(HERE, "figs")
SNAP = pd.Timestamp("2018-09-01")
WIN = (pd.Timestamp("2017-01-01"), pd.Timestamp("2018-08-31 23:59:59"))
HORIZONS = (180, 365, 540)  # 6 / 12 / 18 个月
COHORT_CUTOFF = pd.Timestamp("2018-02-28 23:59:59")  # 满 180 天随访的首单截止日
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2", "#72B7B2", "#9D755D", "#FF9DA6"]

REGION = {
    "SP": "Sudeste", "RJ": "Sudeste", "MG": "Sudeste", "ES": "Sudeste",
    "RS": "Sul", "PR": "Sul", "SC": "Sul",
    "BA": "Nordeste", "PE": "Nordeste", "CE": "Nordeste", "MA": "Nordeste",
    "PB": "Nordeste", "RN": "Nordeste", "AL": "Nordeste", "SE": "Nordeste", "PI": "Nordeste",
    "DF": "Centro-Oeste", "GO": "Centro-Oeste", "MT": "Centro-Oeste", "MS": "Centro-Oeste",
    "PA": "Norte", "AM": "Norte", "RO": "Norte", "TO": "Norte",
    "AC": "Norte", "AP": "Norte", "RR": "Norte",
}


def load_clean_orders():
    """返回与 02_数据准备/s2_清洗与宽表.py 同口径的订单表，并补充履约、区域字段。"""
    rd = lambda n: pd.read_csv(os.path.join(RAW, n), encoding="utf-8")
    cust = rd("olist_customers_dataset.csv")
    orders = rd("olist_orders_dataset.csv")
    items = rd("olist_order_items_dataset.csv")
    pays = rd("olist_order_payments_dataset.csv")
    revs = rd("olist_order_reviews_dataset.csv")
    prods = rd("olist_products_dataset.csv")

    for c in ["order_purchase_timestamp", "order_approved_at",
              "order_delivered_customer_date", "order_estimated_delivery_date"]:
        orders[c] = pd.to_datetime(orders[c], errors="coerce")

    o = orders.drop_duplicates()
    items = items.drop_duplicates()
    pays = pays.drop_duplicates()

    o = o[o["order_purchase_timestamp"].between(*WIN)]
    o = o[o["order_status"] == "delivered"].copy()

    pays["payment_value"] = pd.to_numeric(pays["payment_value"], errors="coerce")
    pays = pays[pays["payment_value"] > 0]
    pay_amt = pays.groupby("order_id").agg(
        pay_value=("payment_value", "sum"), n_pay=("payment_type", "size"),
        pay_type=("payment_type", lambda s: s.mode().iat[0]),
        installments=("payment_installments", "max")).reset_index()

    items["price"] = pd.to_numeric(items["price"], errors="coerce")
    items["freight_value"] = pd.to_numeric(items["freight_value"], errors="coerce")
    it_amt = items.groupby("order_id").agg(
        price_sum=("price", "sum"), freight_sum=("freight_value", "sum"),
        item_cnt=("order_item_id", "max"), n_products=("product_id", "nunique")).reset_index()
    cat = items.merge(prods[["product_id", "product_category_name"]], on="product_id", how="left")
    cat_main = (cat.groupby(["order_id", "product_category_name"]).size()
                .reset_index(name="n").sort_values(["order_id", "n"], ascending=[True, False])
                .drop_duplicates("order_id")[["order_id", "product_category_name"]])
    it_amt = it_amt.merge(cat_main, on="order_id", how="left")

    rev = revs.copy()
    rev["review_score"] = pd.to_numeric(rev["review_score"], errors="coerce")
    rev["has_comment"] = rev["review_comment_message"].notna()
    rev_amt = rev.groupby("order_id").agg(
        review_score=("review_score", "mean"), has_comment=("has_comment", "any")).reset_index()

    od = (o[["order_id", "customer_id", "order_purchase_timestamp",
             "order_delivered_customer_date", "order_estimated_delivery_date"]]
          .merge(cust[["customer_id", "customer_unique_id", "customer_city", "customer_state"]],
                 on="customer_id", how="left")
          .merge(pay_amt, on="order_id", how="left")
          .merge(it_amt, on="order_id", how="left")
          .merge(rev_amt, on="order_id", how="left"))

    od["amount"] = od["pay_value"].fillna(od["price_sum"].fillna(0) + od["freight_sum"].fillna(0))
    od["n_pay"] = od["n_pay"].fillna(1)
    od["installments"] = od["installments"].fillna(1)
    od["item_cnt"] = od["item_cnt"].fillna(1)
    od = od[od["amount"] > 0].copy()
    q999 = od["amount"].quantile(0.999)
    clean = od[od["amount"] <= q999].copy()
    clean = clean.sort_values(["customer_unique_id", "order_purchase_timestamp", "order_id"]).reset_index(drop=True)

    clean = clean.rename(columns={
        "order_purchase_timestamp": "purchase_ts",
        "order_delivered_customer_date": "delivered_ts",
        "order_estimated_delivery_date": "estimated_ts",
        "customer_state": "state",
        "customer_city": "city",
        "product_category_name": "category",
    })
    clean["delivery_days"] = (clean["delivered_ts"] - clean["purchase_ts"]).dt.total_seconds() / 86400
    clean["promised_days"] = (clean["estimated_ts"] - clean["purchase_ts"]).dt.total_seconds() / 86400
    clean["delay_days"] = (clean["delivered_ts"] - clean["estimated_ts"]).dt.total_seconds() / 86400
    clean["late"] = (clean["delay_days"] > 0).astype(int)
    clean["freight_share"] = clean["freight_sum"] / (clean["price_sum"] + clean["freight_sum"])
    clean["region"] = clean["state"].map(REGION)
    clean["month"] = clean["purchase_ts"].dt.to_period("M").astype(str)
    clean["has_comment"] = clean["has_comment"].eq(True)
    return clean


def first_order_table(clean):
    """每位客户的首单 + 二单时间（严格晚于首单时间戳；同时间戳拆单不计复购）。

    返回首单表，新增 t2（二单时间，未复购为 NaT）、event、dur_event、dur_censor、time（天）。
    """
    first = clean.drop_duplicates("customer_unique_id", keep="first").copy()
    ts = clean[["customer_unique_id", "purchase_ts"]].drop_duplicates().sort_values(["customer_unique_id", "purchase_ts"])
    ts["rk"] = ts.groupby("customer_unique_id").cumcount() + 1
    t2 = ts[ts["rk"] == 2].set_index("customer_unique_id")["purchase_ts"]
    first = first.set_index("customer_unique_id")
    first["t2"] = t2.reindex(first.index)
    first["event"] = first["t2"].notna().astype(int)
    first["dur_event"] = (first["t2"] - first["purchase_ts"]).dt.total_seconds() / 86400
    first["dur_censor"] = (SNAP - first["purchase_ts"]).dt.total_seconds() / 86400
    first["time"] = np.where(first["event"] == 1, first["dur_event"], first["dur_censor"])
    first = first.reset_index()
    assert (first["time"] > 0).all(), "存在非正随访时间"
    return first


def order_reviews(clean):
    """挂在清洗后 delivered 订单上的评价（行级，含 msg 文本与 has_text），用于评论 NLP。"""
    revs = pd.read_csv(os.path.join(RAW, "olist_order_reviews_dataset.csv"), encoding="utf-8")
    revs["review_score"] = pd.to_numeric(revs["review_score"], errors="coerce")
    revs = revs.drop_duplicates()
    cols = ["order_id", "customer_unique_id", "late", "delivery_days", "state", "region", "category", "amount"]
    rv = revs.merge(clean[cols], on="order_id", how="inner").dropna(subset=["review_score"])
    rv["msg"] = rv["review_comment_message"].fillna("").astype(str)
    rv["has_text"] = rv["msg"].str.strip().str.len() > 0
    return rv


if __name__ == "__main__":
    c = load_clean_orders()
    f = first_order_table(c)
    r = order_reviews(c)
    print(len(c), c["customer_unique_id"].nunique(), round(c["amount"].sum(), 2))
    print(len(f), int(f["event"].sum()), round(float(f["time"].median()), 1))
    print(len(r), int(r["has_text"].sum()))
