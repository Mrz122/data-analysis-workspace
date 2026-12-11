# -*- coding: utf-8 -*-
"""
13_more_features.py — 冲击0.7第二轮：发货窗口 + 季节性 + 州对/城市TE + 运费强度
==============================================================================
承运商维度在本数据集不存在（9表无承运商字段），诚实排除。
新特征（全部防泄漏纪律，下单时点已知或月初快照）：
  ship_limit_days  发货截止窗口 log1p（卖家最紧发货期限-下单，items自带）
  freight_per_km   运费每千公里强度 log1p（距离×运费条件结构）
  te_statepair     买家州|卖家州 组历史延迟率TE（k=20）
  te_city          买家城市 组历史延迟率TE（k=50，高基数强平滑）
  month_01..12     月度季节性哑变量（测试月2018可复用2017同月季节规律）
评估: 单特征消融 → 时序CV五折（同12纪律） → L1子集LR + XGB早停对照
"""
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                             recall_score, average_precision_score, roc_curve)
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "1_sql" / "olist.db"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# ---------- 1. 数据准备（同12口径 + city / shipping_limit_date） ----------
con = sqlite3.connect(DB)
df = pd.read_sql("""
SELECT o.order_id, o.order_purchase_timestamp, o.order_estimated_delivery_date,
       o.order_delivered_customer_date, c.customer_state, c.customer_zip_code_prefix,
       c.customer_city, c.customer_unique_id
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
SELECT oi.order_id, oi.price, oi.freight_value, oi.seller_id, oi.shipping_limit_date,
       p.product_weight_g, p.product_photos_qty,
       p.product_length_cm, p.product_width_cm, p.product_height_cm
FROM order_items oi LEFT JOIN products p ON oi.product_id = p.product_id
""", con)
items["volume_m3"] = (items["product_length_cm"] * items["product_width_cm"]
                      * items["product_height_cm"] / 1e6)
g = items.groupby("order_id")
feat_items = pd.DataFrame({
    "price_sum": g["price"].sum(), "freight_sum": g["freight_value"].sum(),
    "item_cnt": g.size(), "seller_cnt": g["seller_id"].nunique(),
    "avg_item_price": g["price"].mean(),
    "total_weight_g": g["product_weight_g"].sum(min_count=1),
    "avg_photos": g["product_photos_qty"].mean(),
    "avg_volume_m3": g["volume_m3"].mean(),
})
feat_items["freight_ratio"] = feat_items["freight_sum"] / feat_items["price_sum"]
feat_items["first_seller"] = items.sort_values(["order_id", "seller_id"]).groupby("order_id")["seller_id"].first()
sellers = pd.read_sql("SELECT seller_id, seller_state, seller_zip_code_prefix FROM sellers", con)
feat_items = feat_items.join(sellers.set_index("seller_id")["seller_state"], on="first_seller") \
                       .rename(columns={"seller_state": "main_seller_state"})
seller_map = feat_items["first_seller"]
feat_items = feat_items.drop(columns=["first_seller"])
pays = pd.read_sql("SELECT order_id, payment_type, payment_installments, payment_value FROM order_payments", con)
main_pay = pays.sort_values("payment_value", ascending=False).drop_duplicates("order_id").set_index("order_id")
feat_pay = pd.DataFrame({"payment_type": main_pay["payment_type"],
                         "installments_max": pays.groupby("order_id")["payment_installments"].max()})
fact = pd.read_csv(BASE / "2_metrics" / "output" / "fact_orders.csv",
                   usecols=["order_id", "category_en"], dtype={"order_id": str})
cat_map = fact.dropna(subset=["category_en"]).drop_duplicates("order_id").set_index("order_id")["category_en"]

geo = pd.read_sql("SELECT geolocation_zip_code_prefix, geolocation_lat, geolocation_lng FROM geolocation", con)
geo = geo[(geo["geolocation_lat"].between(-34, 6)) & (geo["geolocation_lng"].between(-74, -33))]
geo_pt = geo.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].median()
con.close()

df = df.set_index("order_id")
X = df.join([feat_items, feat_pay, cat_map.rename("category_en")])
y = X.pop("is_delayed").astype(int)
month = X.pop("purchase_month")
helper = {
    "t": X.pop("order_purchase_timestamp"),
    "delivered": X.pop("order_delivered_customer_date"),
    "buyer_zip": X.pop("customer_zip_code_prefix"),
}
city = X.pop("customer_city")
X = X.drop(columns=["customer_unique_id", "order_estimated_delivery_date"])
X = X[(X["estimated_days"] > 0) & (X["estimated_days"] <= 90) & (X["price_sum"] > 0)]
y, month = y.loc[X.index], month.loc[X.index]
helper = {k: v.reindex(X.index) for k, v in helper.items()}
city = city.reindex(X.index)

m_tr = month.str.startswith(("2017-01", "2017-02", "2017-03", "2017-04", "2017-05",
                             "2017-06", "2017-07", "2017-08", "2017-09", "2017-10"))
m_va = month.str.startswith(("2017-11", "2017-12"))
m_te = month.str.startswith("2018")
med = X.loc[m_tr, ["total_weight_g", "avg_photos", "avg_volume_m3"]].median()
X = X.fillna({"total_weight_g": med["total_weight_g"], "avg_photos": med["avg_photos"],
              "avg_volume_m3": med["avg_volume_m3"]})
for c in ["price_sum", "freight_sum", "total_weight_g", "freight_ratio", "avg_item_price"]:
    lo, hi = X.loc[m_tr, c].quantile([0.01, 0.99])
    X[c] = X[c].clip(lo, hi)
for c in ["price_sum", "freight_sum", "total_weight_g", "avg_item_price", "avg_volume_m3"]:
    X[c] = np.log1p(X[c])

# ---------- 2. 距离特征族（同12） ----------
sprefix = sellers.set_index("seller_id")["seller_zip_code_prefix"]
buy_pt = geo_pt.reindex(helper["buyer_zip"].astype(int))
sel_pt = geo_pt.reindex(sprefix.reindex(seller_map.reindex(X.index)).astype(int).values)


def haversine(lat1, lng1, lat2, lng2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dl = np.radians(lng2 - lng1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


dist_km = haversine(buy_pt["geolocation_lat"].values, buy_pt["geolocation_lng"].values,
                    sel_pt["geolocation_lat"].values, sel_pt["geolocation_lng"].values)
dist_km = pd.Series(dist_km, index=X.index)
log_dist = np.log1p(dist_km)
med_dist = log_dist[m_tr].median()
log_dist = log_dist.fillna(med_dist)
dist_filled = dist_km.fillna(np.expm1(med_dist))
X["log_geo_dist"] = log_dist
X["eta_per_1000km"] = X["estimated_days"] / (dist_filled / 1000 + 1)
print(f"[距离] 缺失坐标 {int(dist_km.isna().sum())} 单（{dist_km.isna().mean():.1%}）用训练段中位数填充")

# ---------- 3. 物流族（同12） ----------
base2 = pd.DataFrame({"order_id": X.index, "seller": seller_map.reindex(X.index).values,
                      "t": helper["t"].values})
cnt = (base2.merge(base2[["seller", "t"]], on="seller", suffixes=("", "_h"))
       .query("t_h < t").groupby("order_id").size())
X["seller_order_cnt"] = np.log1p(cnt.reindex(X.index).fillna(0))

# ---------- 4. 历史延迟率TE（同12） ----------
deliv_h = helper["delivered"]


def te_encode(gkey: pd.Series, k=20.0):
    out = pd.Series(np.nan, index=X.index)
    for m in sorted(month.unique()):
        mstart = pd.Period(m).start_time
        hist_idx = X.index[deliv_h.loc[X.index] < mstart]
        if len(hist_idx) == 0:
            glob = y[m_tr].mean()
            out.loc[month == m] = glob
            continue
        ys = y.loc[hist_idx]
        ks_ = gkey.loc[hist_idx]
        stat = pd.DataFrame({"k": ks_, "y": ys}).groupby("k")["y"].agg(["sum", "size"])
        glob = ys.mean()
        cur = X.index[month == m]
        kk = gkey.loc[cur]
        num = kk.map(stat["sum"]).fillna(0) + k * glob
        den = kk.map(stat["size"]).fillna(0) + k
        out.loc[cur] = num / den
    return out


X["te_state"] = te_encode(X["customer_state"].astype(str))
X["te_cat"] = te_encode(X["category_en"].astype(str))
X["te_statecat"] = te_encode(X["customer_state"].astype(str) + "|" + X["category_en"].astype(str))
print("[TE] te_state/te_cat/te_statecat 完成（k=20平滑，月度快照）")

# ---------- 4b. 11版特征回补（同12） ----------
gkey_z = X["customer_state"].astype(str) + "|" + X["category_en"].astype(str)
med_map = X.loc[m_tr].assign(k=gkey_z[m_tr]).groupby("k")["freight_sum"].median()
q1m = X.loc[m_tr].assign(k=gkey_z[m_tr]).groupby("k")["freight_sum"].quantile(0.25)
q3m = X.loc[m_tr].assign(k=gkey_z[m_tr]).groupby("k")["freight_sum"].quantile(0.75)
iqr_map = q3m - q1m
z = (X["freight_sum"] - gkey_z.map(med_map)) / gkey_z.map(iqr_map).clip(lower=0.5)
X["freight_zstatecat"] = z.clip(-5, 5).fillna(0)

base = pd.DataFrame({"order_id": df.index, "seller": seller_map.reindex(df.index).values,
                     "t": df["order_purchase_timestamp"].values,
                     "delivered": df["order_delivered_customer_date"].values})
hist = pd.DataFrame({"seller": seller_map.reindex(df.index).values,
                     "delivered": df["order_delivered_customer_date"].values,
                     "is_delayed": df["is_delayed"].values}, index=df.index).dropna(subset=["delivered", "seller"])
pairs = base.merge(hist, on="seller", suffixes=("", "_h"))
pairs = pairs[(pairs["delivered_h"] < pairs["t"])
              & (pairs["delivered_h"] >= pairs["t"] - pd.Timedelta(days=90))]
grp90 = pairs.groupby("order_id")["is_delayed"].agg(delay="mean", cnt="size")
global_delay = y[m_tr].mean()
X["seller_hist_delay90"] = X.index.map(grp90["delay"]).fillna(global_delay)
X["seller_hist_cnt90"] = np.log1p(X.index.map(grp90["cnt"]).fillna(0))
print("[回补] freight_zstatecat / seller_hist_delay90 / seller_hist_cnt90 完成")

# ---------- 4c. 13版新增特征 ----------
# (a) 发货截止窗口：卖家最紧发货期限-下单（下单时已知，items自带）
sl = pd.to_datetime(items.groupby("order_id")["shipping_limit_date"].min())
ship_days = (sl.reindex(X.index) - helper["t"]).dt.total_seconds() / 86400
X["ship_limit_days"] = np.log1p(ship_days.clip(lower=0))
X["ship_limit_days"] = X["ship_limit_days"].fillna(X.loc[m_tr, "ship_limit_days"].median())

# (b) 运费每千公里强度（freight_sum已log1p，expm1还原原始值再除距离）
X["freight_per_km"] = np.log1p(np.expm1(X["freight_sum"]) / (dist_filled / 1000 + 1))

# (c) 州对TE + 城市TE（月初快照，与te_state同纪律）
X["te_statepair"] = te_encode(X["customer_state"].astype(str) + "|" + X["main_seller_state"].astype(str))
X["te_city"] = te_encode(city.astype(str), k=50.0)
print("[新增] ship_limit_days / freight_per_km / te_statepair / te_city 完成")

# (d) 月度季节性哑变量（下单月份已知，测试月2018可复用2017同月规律）
moy = month.str[5:7]
MONTH_COLS = [f"month_{m:02d}" for m in range(1, 13)]
for m in range(1, 13):
    X[f"month_{m:02d}"] = (moy == f"{m:02d}").astype(int)
print(f"[新增] 季节性哑变量 {len(MONTH_COLS)} 列完成")

# ---------- 5. 组装与CV ----------
NUM_COLS = ["estimated_days", "purchase_hour", "purchase_weekday", "price_sum", "freight_sum",
            "item_cnt", "seller_cnt", "avg_item_price", "total_weight_g", "avg_photos",
            "avg_volume_m3", "freight_ratio", "installments_max",
            "freight_zstatecat", "seller_hist_delay90", "seller_hist_cnt90",
            "log_geo_dist", "eta_per_1000km", "seller_order_cnt",
            "te_state", "te_cat", "te_statecat",
            "ship_limit_days", "freight_per_km", "te_statepair", "te_city"] + MONTH_COLS
CAT_COLS = ["payment_type", "customer_state", "main_seller_state", "category_en"]
X_enc = pd.get_dummies(X, columns=CAT_COLS, dummy_na=True)
Xtr, ytr = X_enc[m_tr.values], y[m_tr.values]
Xva, yva = X_enc[m_va.values], y[m_va.values]
Xte, yte = X_enc[m_te.values], y[m_te.values]
scaler = StandardScaler().fit(Xtr.loc[:, NUM_COLS])
for part in (Xtr, Xva, Xte):
    part.loc[:, NUM_COLS] = scaler.transform(part.loc[:, NUM_COLS])
print(f"特征总数: {Xtr.shape[1]}（数值 {len(NUM_COLS)} + 独热 {Xtr.shape[1] - len(NUM_COLS)}）")


def xgb_single_auc(cols):
    m = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum(),
                      eval_metric="auc", random_state=42, n_jobs=-1)
    m.fit(Xtr[cols], ytr, verbose=False)
    return roc_auc_score(yte, m.predict_proba(Xte[cols])[:, 1])


print("\n===== 新特征单特征AUC消融（测试集，200轮小树）=====")
for c in [["ship_limit_days"], ["freight_per_km"], ["te_statepair"], ["te_city"], MONTH_COLS]:
    name = "month_01..12(组)" if len(c) > 1 else c[0]
    print(f"  {name:<22} AUC={xgb_single_auc(c):.4f}")

month_arr = month[m_tr.values]
months_sorted = sorted(month_arr.unique())
fold_results = []
print("\n===== 时序CV（5折，L1每折内独立选择）=====")
for k in range(5, 10):
    tr_mask = month_arr.isin(months_sorted[:k]).values
    va_mask = (month_arr == months_sorted[k]).values
    Xf_tr, yf_tr = Xtr[tr_mask], ytr[tr_mask]
    Xf_va, yf_va = Xtr[va_mask], ytr[va_mask]
    l1 = LogisticRegression(penalty="l1", C=0.1, solver="liblinear",
                            class_weight="balanced", max_iter=3000).fit(Xf_tr, yf_tr)
    sel = Xtr.columns[(l1.coef_[0] != 0)]
    if len(sel) < 10:
        sel = Xtr.columns
    m_sub = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xf_tr[sel], yf_tr)
    m_all = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xf_tr, yf_tr)
    auc_sub = roc_auc_score(yf_va, m_sub.predict_proba(Xf_va[sel])[:, 1])
    auc_all = roc_auc_score(yf_va, m_all.predict_proba(Xf_va)[:, 1])
    fold_results.append((months_sorted[k], len(sel), auc_sub, auc_all))
    print(f"  验证月={months_sorted[k]}  L1保留{len(sel):>3}列  子集AUC={auc_sub:.4f}  全特征AUC={auc_all:.4f}")
fa = pd.DataFrame(fold_results, columns=["val_month", "n_feat", "auc_subset", "auc_full"])
print(f"  均值: 子集={fa['auc_subset'].mean():.4f}±{fa['auc_subset'].std():.4f}  "
      f"全特征={fa['auc_full'].mean():.4f}±{fa['auc_full'].std():.4f}")


def eval_final(name, model, cols=None):
    Xv = Xva[cols] if cols is not None else Xva
    Xt_ = Xte[cols] if cols is not None else Xte
    pva = model.predict_proba(Xv)[:, 1]
    pte = model.predict_proba(Xt_)[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    thr = grid[np.argmax([f1_score(yva, (pva >= t).astype(int)) for t in grid])]
    pred = (pte >= thr).astype(int)
    auc = roc_auc_score(yte, pte)
    pr = average_precision_score(yte, pte)
    fpr, tpr, _ = roc_curve(yte, pte)
    ks = float((tpr - fpr).max())
    base_rate = yte.mean()
    k10 = max(int(len(pte) * 0.1), 1)
    lift = yte.values[np.argsort(-pte)[:k10]].mean() / base_rate
    print(f"  {name:<28} AUC={auc:.4f} | PR-AUC={pr:.4f}({pr / base_rate:.2f}x) | KS={ks:.4f} | "
          f"F1={f1_score(yte, pred):.4f} P={precision_score(yte, pred):.4f} R={recall_score(yte, pred):.4f} | "
          f"lift@10%={lift:.2f}x")
    return auc


print("\n===== 最终测试集对照（阈值=验证段F1最优）=====")
l1_full = LogisticRegression(penalty="l1", C=0.1, solver="liblinear",
                             class_weight="balanced", max_iter=3000).fit(Xtr, ytr)
sel_full = Xtr.columns[(l1_full.coef_[0] != 0)]
m_final = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xtr[sel_full], ytr)
m_allf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xtr, ytr)
auc_final = eval_final(f"LR-L1子集({len(sel_full)}列)", m_final, sel_full)
auc_allf = eval_final("LR全特征(对照)", m_allf)
print(f"  [历史对照: 12版L1子集0.6628 / 12版全特征0.6619 / 11版L1子集0.6490 / XGB+早停(旧特征)0.6382]")

xgb_es = XGBClassifier(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.8, scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum(),
                       eval_metric="auc", early_stopping_rounds=50, random_state=42, n_jobs=-1)
xgb_es.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
auc_xgb_es = roc_auc_score(yte, xgb_es.predict_proba(Xte)[:, 1])
print(f"\n  XGB+早停(最优轮次{xgb_es.best_iteration})  测试AUC={auc_xgb_es:.4f}")

fa.to_csv(OUT / "cv_results_more.csv", index=False, encoding="utf-8-sig")
pd.Series(sel_full, name="selected_feature").to_csv(OUT / "l1_selected_more.csv",
                                                    index=False, encoding="utf-8-sig")
print(f"\n已保存: {OUT / 'cv_results_more.csv'}, {OUT / 'l1_selected_more.csv'}")
