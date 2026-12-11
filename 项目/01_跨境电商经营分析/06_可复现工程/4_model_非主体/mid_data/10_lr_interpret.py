# -*- coding: utf-8 -*-
"""
10_lr_interpret.py — LR系数解读（交叉验证09的permutation发现）
====================================================
验证点：freight_sum在gain口径仅1.0%、permutation第2(ΔAUC 0.056)——
LR系数能从第三个独立口径看它的真实边际效应。
数值特征已标准化，系数可直接比大小；one-hot列0/1系数亦可比。
"""
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

BASE = Path(__file__).resolve().parent.parent.parent
DB = BASE / "1_sql" / "olist.db"

con = sqlite3.connect(DB)
df = pd.read_sql("""
SELECT o.order_id, o.order_purchase_timestamp, o.order_estimated_delivery_date,
       o.order_delivered_customer_date, c.customer_state, c.customer_unique_id
FROM orders o JOIN customers c ON o.customer_id = c.customer_id
WHERE o.order_status='delivered'
  AND o.order_delivered_customer_date IS NOT NULL
  AND o.order_estimated_delivery_date IS NOT NULL
""", con, parse_dates=["order_purchase_timestamp", "order_estimated_delivery_date",
                       "order_delivered_customer_date"])
df = df[df["order_purchase_timestamp"].dt.year >= 2017].copy()
df["is_delayed"] = (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]).astype(int)
df["purchase_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)
df["estimated_days"] = (df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400
df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
df["purchase_weekday"] = df["order_purchase_timestamp"].dt.weekday
items = pd.read_sql("""
SELECT oi.order_id, oi.price, oi.freight_value, oi.seller_id,
       p.product_weight_g, p.product_photos_qty
FROM order_items oi LEFT JOIN products p ON oi.product_id = p.product_id
""", con)
g = items.groupby("order_id")
feat_items = pd.DataFrame({
    "price_sum": g["price"].sum(), "freight_sum": g["freight_value"].sum(),
    "item_cnt": g.size(), "seller_cnt": g["seller_id"].nunique(),
    "avg_item_price": g["price"].mean(),
    "total_weight_g": g["product_weight_g"].sum(min_count=1),
    "avg_photos": g["product_photos_qty"].mean(),
})
feat_items["freight_ratio"] = feat_items["freight_sum"] / feat_items["price_sum"]
feat_items["first_seller"] = items.sort_values(["order_id", "seller_id"]).groupby("order_id")["seller_id"].first()
sellers = pd.read_sql("SELECT seller_id, seller_state FROM sellers", con)
feat_items = feat_items.join(sellers.set_index("seller_id")["seller_state"], on="first_seller") \
                       .rename(columns={"seller_state": "main_seller_state"}).drop(columns=["first_seller"])
pays = pd.read_sql("SELECT order_id, payment_type, payment_installments, payment_value FROM order_payments", con)
main_pay = pays.sort_values("payment_value", ascending=False).drop_duplicates("order_id").set_index("order_id")
feat_pay = pd.DataFrame({"payment_type": main_pay["payment_type"],
                         "installments_max": pays.groupby("order_id")["payment_installments"].max()})
fact = pd.read_csv(BASE / "2_metrics" / "output" / "fact_orders.csv",
                   usecols=["order_id", "category_en"], dtype={"order_id": str})
cat_map = fact.dropna(subset=["category_en"]).drop_duplicates("order_id").set_index("order_id")["category_en"]
con.close()

df = df.set_index("order_id")
X = df.join([feat_items, feat_pay, cat_map.rename("category_en")])
y = X.pop("is_delayed").astype(int)
month = X.pop("purchase_month")
X = X.drop(columns=["order_purchase_timestamp", "order_estimated_delivery_date",
                    "order_delivered_customer_date", "customer_unique_id"])
X = X[(X["estimated_days"] > 0) & (X["estimated_days"] <= 90) & (X["price_sum"] > 0)]
y, month = y.loc[X.index], month.loc[X.index]
NUM_COLS = ["estimated_days", "purchase_hour", "purchase_weekday", "price_sum", "freight_sum",
            "item_cnt", "seller_cnt", "avg_item_price", "total_weight_g", "avg_photos",
            "freight_ratio", "installments_max"]
CAT_COLS = ["payment_type", "customer_state", "main_seller_state", "category_en"]
m_tr = month.str.startswith(("2017-01", "2017-02", "2017-03", "2017-04", "2017-05",
                             "2017-06", "2017-07", "2017-08", "2017-09", "2017-10"))
m_va = month.str.startswith(("2017-11", "2017-12"))
m_te = month.str.startswith("2018")
med = X.loc[m_tr, ["total_weight_g", "avg_photos"]].median()
X = X.fillna({"total_weight_g": med["total_weight_g"], "avg_photos": med["avg_photos"]})
for c in ["price_sum", "freight_sum", "total_weight_g", "freight_ratio", "avg_item_price"]:
    lo, hi = X.loc[m_tr, c].quantile([0.01, 0.99])
    X[c] = X[c].clip(lo, hi)
X_enc = pd.get_dummies(X, columns=CAT_COLS, dummy_na=True)
Xtr, ytr = X_enc[m_tr.values], y[m_tr.values]
Xva, yva = X_enc[m_va.values], y[m_va.values]
scaler = StandardScaler().fit(Xtr.loc[:, NUM_COLS])
for part in (Xtr, Xva):
    part.loc[:, NUM_COLS] = scaler.transform(part.loc[:, NUM_COLS])

lr = LogisticRegression(class_weight="balanced", max_iter=2000, solver="lbfgs")
lr.fit(Xtr, ytr)
coef = pd.Series(lr.coef_[0], index=Xtr.columns)
print("===== LR数值特征系数（标准化后，+1个标准差的延迟风险对数几率变化）=====")
num_coef = coef[NUM_COLS].sort_values(key=np.abs, ascending=False)
for name, v in num_coef.items():
    tag = " <-- 第三个口径验证" if name == "freight_sum" else ""
    print(f"  {name:<20} {v:+.4f}{tag}")
print("\n===== LR独热系数 |top8|（相对基准组=被dropp掉/全零行）=====")
dum_coef = coef.drop(index=NUM_COLS).reindex(coef.drop(index=NUM_COLS).abs().sort_values(ascending=False).index)
for name, v in dum_coef.head(8).items():
    print(f"  {name:<35} {v:+.4f}")
print(f"\n截距: {lr.intercept_[0]:+.4f}")
