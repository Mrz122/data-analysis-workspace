# -*- coding: utf-8 -*-
"""
19_precision_at_k.py — 不平衡场景的模型水准主表达：精准率@K 细曲线
==================================================================
口径与17/18版一字不动（LR-L1主模型，时序5:2:3）。
逻辑：不平衡场景不孤立看精确率（阈值依赖，可牺牲召回做高），
      水准的主表达=精准率@K（按模型分排序取top K%的命中率）：
      不依赖阈值、业务可翻译（"每月重点看K%的单"）、免疫先验漂移、
      且校准前后完全一致（排序不变）——本脚本同时验证最后一点。
输出：K=0.5%~30%细网格（逐月top-K%加权），验证段/测试段对照，raw vs 校准后概率对照，出图。
"""
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "1_sql" / "olist.db"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# ---------- 数据准备（同17/18版，一字不动） ----------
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

m_tr = month.str.startswith(tuple([f"2017-{m:02d}" for m in range(1, 13)] + ["2018-01"]))
m_va = month.str.startswith(("2018-02", "2018-03", "2018-04"))
m_te = month.str.startswith(("2018-05", "2018-06", "2018-07", "2018-08"))
TE_MONTH_LIST = ["2018-05", "2018-06", "2018-07", "2018-08"]

med = X.loc[m_tr, ["total_weight_g", "avg_photos", "avg_volume_m3"]].median()
X = X.fillna({"total_weight_g": med["total_weight_g"], "avg_photos": med["avg_photos"],
              "avg_volume_m3": med["avg_volume_m3"]})
for c in ["price_sum", "freight_sum", "total_weight_g", "freight_ratio", "avg_item_price"]:
    lo, hi = X.loc[m_tr, c].quantile([0.01, 0.99])
    X[c] = X[c].clip(lo, hi)
for c in ["price_sum", "freight_sum", "total_weight_g", "avg_item_price", "avg_volume_m3"]:
    X[c] = np.log1p(X[c])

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

base2 = pd.DataFrame({"order_id": X.index, "seller": seller_map.reindex(X.index).values,
                      "t": helper["t"].values})
cnt = (base2.merge(base2[["seller", "t"]], on="seller", suffixes=("", "_h"))
       .query("t_h < t").groupby("order_id").size())
X["seller_order_cnt"] = np.log1p(cnt.reindex(X.index).fillna(0))

deliv_h = helper["delivered"]


def te_encode(gkey: pd.Series, k=20.0):
    out = pd.Series(np.nan, index=X.index)
    for m in sorted(month.unique()):
        mstart = pd.Period(m).start_time
        hist_idx = X.index[deliv_h.loc[X.index] < mstart]
        if len(hist_idx) == 0:
            out.loc[month == m] = y[m_tr].mean()
            continue
        ys = y.loc[hist_idx]
        stat = pd.DataFrame({"k": gkey.loc[hist_idx], "y": ys}).groupby("k")["y"].agg(["sum", "size"])
        glob = ys.mean()
        cur = X.index[month == m]
        kk = gkey.loc[cur]
        out.loc[cur] = (kk.map(stat["sum"]).fillna(0) + k * glob) / (kk.map(stat["size"]).fillna(0) + k)
    return out


X["te_state"] = te_encode(X["customer_state"].astype(str))
X["te_cat"] = te_encode(X["category_en"].astype(str))
X["te_statecat"] = te_encode(X["customer_state"].astype(str) + "|" + X["category_en"].astype(str))

gkey_z = X["customer_state"].astype(str) + "|" + X["category_en"].astype(str)
med_map = X.loc[m_tr].assign(k=gkey_z[m_tr]).groupby("k")["freight_sum"].median()
q1m = X.loc[m_tr].assign(k=gkey_z[m_tr]).groupby("k")["freight_sum"].quantile(0.25)
q3m = X.loc[m_tr].assign(k=gkey_z[m_tr]).groupby("k")["freight_sum"].quantile(0.75)
iqr_map = q3m - q1m
z_ = (X["freight_sum"] - gkey_z.map(med_map)) / gkey_z.map(iqr_map).clip(lower=0.5)
X["freight_zstatecat"] = z_.clip(-5, 5).fillna(0)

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
X["seller_hist_delay90"] = X.index.map(grp90["delay"]).fillna(y[m_tr].mean())
X["seller_hist_cnt90"] = np.log1p(X.index.map(grp90["cnt"]).fillna(0))

sl = pd.to_datetime(items.groupby("order_id")["shipping_limit_date"].min())
ship_days = (sl.reindex(X.index) - helper["t"]).dt.total_seconds() / 86400
X["ship_limit_days"] = np.log1p(ship_days.clip(lower=0))
X["ship_limit_days"] = X["ship_limit_days"].fillna(X.loc[m_tr, "ship_limit_days"].median())
X["freight_per_km"] = np.log1p(np.expm1(X["freight_sum"]) / (dist_filled / 1000 + 1))
X["te_statepair"] = te_encode(X["customer_state"].astype(str) + "|" + X["main_seller_state"].astype(str))
X["te_city"] = te_encode(city.astype(str), k=50.0)

NUM_COLS = ["estimated_days", "purchase_hour", "purchase_weekday", "price_sum", "freight_sum",
            "item_cnt", "seller_cnt", "avg_item_price", "total_weight_g", "avg_photos",
            "avg_volume_m3", "freight_ratio", "installments_max",
            "freight_zstatecat", "seller_hist_delay90", "seller_hist_cnt90",
            "log_geo_dist", "eta_per_1000km", "seller_order_cnt",
            "te_state", "te_cat", "te_statecat",
            "ship_limit_days", "freight_per_km", "te_statepair", "te_city"]
CAT_COLS = ["payment_type", "customer_state", "main_seller_state", "category_en"]
X_enc = pd.get_dummies(X, columns=CAT_COLS, dummy_na=True)
X_enc[NUM_COLS] = X_enc[NUM_COLS].astype(float)
scaler = StandardScaler().fit(X_enc.loc[m_tr, NUM_COLS])
X_all = X_enc.copy()
X_all[NUM_COLS] = scaler.transform(X_enc[NUM_COLS])
Xtr, ytr = X_all[m_tr.values], y[m_tr.values]
Xva, yva = X_all[m_va.values], y[m_va.values]
Xte, yte = X_all[m_te.values], y[m_te.values]
print(f"训练 {len(ytr)}（{ytr.mean():.2%}）| 验证 {len(yva)}（{yva.mean():.2%}）| 测试 {len(yte)}（{yte.mean():.2%}）")

l1_full = LogisticRegression(penalty="l1", C=0.1, solver="liblinear",
                             class_weight="balanced", max_iter=3000).fit(Xtr, ytr)
sel_full = Xtr.columns[(l1_full.coef_[0] != 0)]
m_final = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xtr[sel_full], ytr)
p_va_raw = m_final.predict_proba(Xva[sel_full])[:, 1]
p_te_raw = m_final.predict_proba(Xte[sel_full])[:, 1]

pi = ytr.mean()
p_te_cal = 1.0 / (1.0 + np.exp(-(np.log(np.clip(p_te_raw, 1e-6, 1 - 1e-6) / (1 - np.clip(p_te_raw, 1e-6, 1 - 1e-6)))
                                 + np.log(pi / (1 - pi)))))
rank_same = np.array_equal(np.argsort(-p_te_raw), np.argsort(-p_te_cal))
print(f"L1保留{len(sel_full)}列 | 测试AUC={roc_auc_score(yte, p_te_raw):.4f} | "
      f"PR-AUC={average_precision_score(yte, p_te_raw):.4f}（{average_precision_score(yte, p_te_raw) / yte.mean():.2f}x基线） | "
      f"校准前后排序一致={rank_same}")


def precision_at_k_curve(y_true, p, months_arr, month_list, k_grid):
    rows = []
    for k in k_grid:
        hits, wts = [], []
        for m in month_list:
            mask = months_arr == m
            n_k = max(1, int(mask.sum() * k))
            idx = np.argsort(-p[mask])[:n_k]
            hits.append(y_true[mask][idx].mean())
            wts.append(int(mask.sum()))
        rows.append(float(np.average(hits, weights=wts)))
    return np.array(rows)


m_te_arr = month[m_te.values].values
m_va_arr = month[m_va.values].values
k_grid = np.arange(0.005, 0.305, 0.005)
pr_te = precision_at_k_curve(yte.values, p_te_raw, m_te_arr, TE_MONTH_LIST, k_grid)
pr_te_cal = precision_at_k_curve(yte.values, p_te_cal, m_te_arr, TE_MONTH_LIST, k_grid)
va_list = sorted(set(m_va_arr))
pr_va = precision_at_k_curve(yva.values, p_va_raw, m_va_arr, va_list, k_grid)

print("\n===== 精准率@K（逐月top-K%加权）=====")
print(f"{'K':>6} | {'测试段':>7} {'lift':>6} | {'验证段':>7} {'lift':>6}")
for k in [0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30]:
    i = int(np.where(np.isclose(k_grid, k))[0][0])
    print(f"{k:>6.0%} | {pr_te[i]:>7.3f} {pr_te[i] / yte.mean():>6.2f}x | "
          f"{pr_va[i]:>7.3f} {pr_va[i] / yva.mean():>6.2f}x")
print(f"\n校准前后精准率@K最大差异={np.abs(pr_te - pr_te_cal).max():.6f}（应为0，验证'校准不改排序'）")

ks_curve = pd.DataFrame({"K": k_grid, "precision_te": pr_te, "lift_te": pr_te / yte.mean(),
                         "precision_va": pr_va, "lift_va": pr_va / yva.mean()})
ks_curve.to_csv(OUT / "precision_at_k_19.csv", index=False, encoding="utf-8-sig")

fpr, tpr, _ = roc_curve(yte, p_te_raw)
print(f"KS={float((tpr - fpr).max()):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
ax.plot(k_grid * 100, pr_te, "o-", ms=3, color="tab:blue", label="测试段（2018-05~08）")
ax.plot(k_grid * 100, pr_va, "s-", ms=3, color="tab:orange", label="验证段（2018-02~04）")
ax.axhline(yte.mean(), color="tab:blue", ls="--", lw=1, label=f"测试段基线 {yte.mean():.3f}")
ax.axhline(yva.mean(), color="tab:orange", ls=":", lw=1, label=f"验证段基线 {yva.mean():.3f}")
for k, c_ in [(1, "tab:blue"), (5, "tab:blue"), (10, "tab:blue")]:
    i = int(np.where(np.isclose(k_grid, k / 100))[0][0])
    ax.annotate(f"{pr_te[i]:.3f}", (k, pr_te[i]), textcoords="offset points", xytext=(0, 8),
                fontsize=9, color="tab:blue", ha="center")
ax.set_xlabel("K（每月重点看的订单比例 %）")
ax.set_ylabel("精准率（top-K%命中率）")
ax.set_title("精准率@K：模型水准的主表达（不平衡场景）")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(k_grid * 100, pr_te / yte.mean(), "o-", ms=3, color="tab:blue", label="测试段 lift")
ax.plot(k_grid * 100, pr_va / yva.mean(), "s-", ms=3, color="tab:orange", label="验证段 lift")
ax.axhline(1.0, color="k", ls="--", lw=1, label="无富集")
ax.set_xlabel("K（%）")
ax.set_ylabel("lift = 精准率@K / 基线正例率")
ax.set_title("富集倍数@K")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "precision_at_k_19.png", dpi=150)
print(f"\n已保存: {OUT / 'precision_at_k_19.png'}, {OUT / 'precision_at_k_19.csv'}")
