# -*- coding: utf-8 -*-
"""S2 清洗与建宽表：订单事实表 + 客户级事实表

口径：
- 观察窗 2017-01-01 ~ 2018-08-31（首尾月份数据不完整，剔除 2016-09~12 与 2018-09~10）
- 主口径只保留 order_status = delivered（真实成交）
- 快照日 2018-09-01，用于 R 计算
- 订单金额优先用 payments 求和，缺失时用 items(price+freight) 求和
"""
import os, json
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
RAW = os.path.join(os.path.dirname(PROJ), "01_跨境电商经营分析",
                   "06_可复现工程", "data", "raw")
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
RAW = os.path.join(os.path.dirname(PROJ), "01_跨境电商经营分析",
                   "06_可复现工程", "data", "raw")
OUT = os.path.join(PROJ, "out")
DATA = os.path.join(PROJ, "data")
os.makedirs(DATA, exist_ok=True)
SNAP = pd.Timestamp("2018-09-01")
WIN = (pd.Timestamp("2017-01-01"), pd.Timestamp("2018-08-31 23:59:59"))

log = {}

cust = pd.read_csv(os.path.join(RAW, "olist_customers_dataset.csv"))
orders = pd.read_csv(os.path.join(RAW, "olist_orders_dataset.csv"))
items = pd.read_csv(os.path.join(RAW, "olist_order_items_dataset.csv"))
pays = pd.read_csv(os.path.join(RAW, "olist_order_payments_dataset.csv"))
revs = pd.read_csv(os.path.join(RAW, "olist_order_reviews_dataset.csv"))
prods = pd.read_csv(os.path.join(RAW, "olist_products_dataset.csv"))

for c in ["order_purchase_timestamp", "order_approved_at", "order_delivered_customer_date"]:
    orders[c] = pd.to_datetime(orders[c], errors="coerce")

log["raw_orders"] = int(len(orders))
log["raw_unique_customers"] = int(cust["customer_unique_id"].nunique())

# ---------- 1 去重 ----------
d1 = int(orders.duplicated().sum())
o = orders.drop_duplicates()
log["dup_full_rows_orders"] = d1
log["dup_order_id_orders"] = int(o["order_id"].duplicated().sum())
log["dup_full_rows_items"] = int(items.duplicated().sum())
log["dup_full_rows_pays"] = int(pays.duplicated().sum())
items = items.drop_duplicates()
pays = pays.drop_duplicates()

# ---------- 2 时间窗与状态 ----------
in_win = o["order_purchase_timestamp"].between(*WIN)
log["outside_window"] = int((~in_win).sum())
o = o[in_win].copy()

status_keep = ["delivered"]
log["status_dropped"] = o.loc[~o["order_status"].isin(status_keep), "order_status"].value_counts().to_dict()
log["status_dropped_total"] = int(sum(log["status_dropped"].values()))
o = o[o["order_status"].isin(status_keep)].copy()
log["orders_after_filter"] = int(len(o))

# ---------- 3 金额 ----------
pays["payment_value"] = pd.to_numeric(pays["payment_value"], errors="coerce")
pay_bad = pays[pays["payment_value"] <= 0]
log["payment_value_le0_rows"] = int(len(pay_bad))
pays = pays[pays["payment_value"] > 0]
pay_amt = pays.groupby("order_id").agg(pay_value=("payment_value", "sum"),
                                      n_pay=("payment_type", "size"),
                                      pay_type=("payment_type", lambda s: s.mode().iat[0]),
                                      installments=("payment_installments", "max")).reset_index()

items["price"] = pd.to_numeric(items["price"], errors="coerce")
items["freight_value"] = pd.to_numeric(items["freight_value"], errors="coerce")
it_amt = items.groupby("order_id").agg(price_sum=("price", "sum"),
                                      freight_sum=("freight_value", "sum"),
                                      item_cnt=("order_item_id", "max"),
                                      n_products=("product_id", "nunique")).reset_index()
cat = items.merge(prods[["product_id", "product_category_name"]], on="product_id", how="left")
cat_main = (cat.groupby(["order_id", "product_category_name"]).size()
              .reset_index(name="n").sort_values(["order_id", "n"], ascending=[True, False])
              .drop_duplicates("order_id")[["order_id", "product_category_name"]])
it_amt = it_amt.merge(cat_main, on="order_id", how="left")

rev = revs.copy()
rev["review_score"] = pd.to_numeric(rev["review_score"], errors="coerce")
rev_amt = rev.groupby("order_id").agg(review_score=("review_score", "mean")).reset_index()

od = (o[["order_id", "customer_id", "order_purchase_timestamp", "order_delivered_customer_date",
         "order_estimated_delivery_date"]]
      .merge(cust[["customer_id", "customer_unique_id", "customer_city", "customer_state"]], on="customer_id", how="left")
      .merge(pay_amt, on="order_id", how="left")
      .merge(it_amt, on="order_id", how="left")
      .merge(rev_amt, on="order_id", how="left"))

od["amount"] = od["pay_value"].fillna(od["price_sum"].fillna(0) + od["freight_sum"].fillna(0))
od["n_pay"] = od["n_pay"].fillna(1)
od["installments"] = od["installments"].fillna(1)
od["item_cnt"] = od["item_cnt"].fillna(1)
log["amount_missing_after_fill"] = int((od["amount"] <= 0).sum())
od = od[od["amount"] > 0].copy()

# ---------- 4 异常值 ----------
q999 = od["amount"].quantile(0.999)
log["amount_p999"] = float(round(q999, 2))
log["amount_gt_p999"] = int((od["amount"] > q999).sum())
od["amount_flag_outlier"] = od["amount"] > q999
od["approved_before_purchase"] = (o.set_index("order_id")["order_approved_at"].reindex(od["order_id"]).values < od["order_purchase_timestamp"].values)
log["approved_before_purchase"] = int(np.nansum(od["approved_before_purchase"]))

# 数据准确率（自定义口径：无缺失/无异常/金额为正/时间可解析 的行占比）
def accuracy(df):
    bad = (
        df["customer_unique_id"].isna()
        | df["amount"].isna() | (df["amount"] <= 0)
        | df["order_purchase_timestamp"].isna()
        | df["customer_state"].isna()
    )
    return float(1 - bad.mean())

acc_before = accuracy(od)
clean = od[(~od["amount_flag_outlier"])].copy()
acc_after = accuracy(clean)
log["accuracy_before"] = round(acc_before, 4)
log["accuracy_after"] = round(acc_after, 4)
log["rows_before"] = int(len(od))
log["rows_after"] = int(len(clean))

# ---------- 5 客户级 ----------
clean = clean.sort_values(["customer_unique_id", "order_purchase_timestamp"])
g = clean.groupby("customer_unique_id")
cf = pd.DataFrame({
    "first_purchase": g["order_purchase_timestamp"].min(),
    "last_purchase": g["order_purchase_timestamp"].max(),
    "frequency": g["order_id"].nunique(),
    "monetary": g["amount"].sum(),
    "items": g["item_cnt"].sum(),
    "n_categories": g["product_category_name"].nunique(),
    "review_mean": g["review_score"].mean(),
    "installments_mean": g["installments"].mean(),
    "state": g["customer_state"].last(),
    "city": g["customer_city"].last(),
    "pay_type": g["pay_type"].last(),
}).reset_index()
cf["recency_days"] = (SNAP - cf["last_purchase"]).dt.days
cf["tenure_days"] = (cf["last_purchase"] - cf["first_purchase"]).dt.days
cf["aov"] = cf["monetary"] / cf["frequency"]
cf["avg_interval"] = np.where(cf["frequency"] > 1, cf["tenure_days"] / (cf["frequency"] - 1), np.nan)

log["customers"] = int(len(cf))
log["repeat_customers"] = int((cf["frequency"] > 1).sum())
log["repeat_rate"] = round(float((cf["frequency"] > 1).mean()), 4)
log["one_time_share"] = round(float((cf["frequency"] == 1).mean()), 4)
log["snapshot"] = str(SNAP.date())
log["window"] = [str(WIN[0].date()), str(WIN[1].date())]
log["gmv"] = round(float(cf["monetary"].sum()), 2)
log["orders_final"] = int(len(clean))

clean.to_parquet(os.path.join(DATA, "orders_fact.parquet"), index=False)
cf.to_parquet(os.path.join(DATA, "customers_fact.parquet"), index=False)
json.dump(log, open(os.path.join(OUT, "02_清洗日志.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(log, ensure_ascii=False, indent=1))
