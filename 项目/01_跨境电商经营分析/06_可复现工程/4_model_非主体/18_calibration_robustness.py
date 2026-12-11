# -*- coding: utf-8 -*-
"""
18_calibration_robustness.py — 校准/成本阈值/读数分布化三件套（特征与切分与17版一字不动）
=========================================================================================
Part1 校准：raw(balanced) vs 先验解析修正 vs Platt vs isotonic（校准器只用验证段拟合，测试段终评）
       + 按月重校准生产模拟（每月初用"截至上月已妥投"的标签重拟合Platt，模型本身不重训）
Part2 阈值：成本矩阵最优（验证段选）vs F1最优 vs top-K月度预算制（测试段终评对比）
Part3 分布化：两阶段cluster bootstrap CI（月块×月内订单）+ 逐月伪在线AUC + 多训练终点敏感性
纪律：先验解析修正公式 logit_corr = logit_raw + ln(π/(1-π))（balanced把有效先验抬到0.5的逆变换）；
      成本矩阵 c_fn:c_fp 为演示假设（10:1），做5/10/20三档敏感性；测试段只出终评读数。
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
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "1_sql" / "olist.db"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# ---------- 1. 数据准备（同17版） ----------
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

TR_MONTHS = tuple([f"2017-{m:02d}" for m in range(1, 13)] + ["2018-01"])
m_tr = month.str.startswith(TR_MONTHS)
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

# ---------- 主模型（同17版：L1选择 + LR balanced） ----------
l1_full = LogisticRegression(penalty="l1", C=0.1, solver="liblinear",
                             class_weight="balanced", max_iter=3000).fit(Xtr, ytr)
sel_full = Xtr.columns[(l1_full.coef_[0] != 0)]
m_final = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xtr[sel_full], ytr)
p_va = m_final.predict_proba(Xva[sel_full])[:, 1]
p_te = m_final.predict_proba(Xte[sel_full])[:, 1]
print(f"L1保留{len(sel_full)}列 | 测试AUC={roc_auc_score(yte, p_te):.4f}")

p_te_s = pd.Series(p_te, index=yte.index)
p_va_s = pd.Series(p_va, index=yva.index)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def ece_brier(p, y_true, n_bins=10):
    brier = float(np.mean((p - y_true) ** 2))
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    curve = []
    for b in range(n_bins):
        m_ = bins == b
        if m_.sum() == 0:
            continue
        gap = abs(p[m_].mean() - y_true[m_].mean())
        ece += m_.mean() * gap
        curve.append((b / n_bins + 0.05, p[m_].mean(), y_true[m_].mean(), int(m_.sum())))
    return ece, brier, curve


# ---------- Part1a 校准四方案（测试段终评） ----------
pi = ytr.mean()
z_va, z_te = logit(p_va), logit(p_te)
p_pc_te = sigmoid(z_te + np.log(pi / (1 - pi)))
platt = LogisticRegression(C=1e6, max_iter=1000).fit(z_va.reshape(-1, 1), yva)
p_platt_te = platt.predict_proba(z_te.reshape(-1, 1))[:, 1]
iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p_va, yva)
p_iso_te = iso.predict(p_te)

print("\n===== Part1 校准（测试段终评）=====")
print(f"  raw平均概率={p_te.mean():.4f} vs 实际正例率={yte.mean():.4f}（balanced扭曲直接证据）")
calib_rows = []
for name, p_ in [("raw(balanced)", p_te), ("先验解析修正", p_pc_te),
                 ("Platt(验证段)", p_platt_te), ("Isotonic(验证段)", p_iso_te)]:
    ece, brier, curve = ece_brier(p_, yte.values)
    calib_rows.append((name, ece, brier, float(np.mean(p_))))
    print(f"  {name:<16} ECE={ece:.4f} | Brier={brier:.4f} | 平均预测概率={np.mean(p_):.4f} | AUC不变={roc_auc_score(yte, p_):.4f}")
pd.DataFrame(calib_rows, columns=["method", "ECE", "Brier", "mean_pred"]).to_csv(
    OUT / "calibration_18.csv", index=False, encoding="utf-8-sig")

# ---------- Part1b 按月重校准生产模拟（模型不重训，校准器每月刷新） ----------
p_all_raw = m_final.predict_proba(X_all[sel_full])[:, 1]
p_all_raw = pd.Series(p_all_raw, index=X_all.index)
y_all, t_all, d_all = y, helper["t"], helper["delivered"]
m_te_arr = month[m_te.values]

print("\n===== Part1b 按月重校准（生产模拟：月初用截至上月已妥投标签重拟合Platt）=====")
monthly_rows = []
for m in TE_MONTH_LIST:
    m0 = pd.Period(m).start_time
    cur_idx = X_all.index[(month == m).values]
    pool_mask = (t_all < m0) & (d_all < m0)
    pool_idx = X_all.index[pool_mask.values]
    z_pool = logit(p_all_raw.loc[pool_idx].values).reshape(-1, 1)
    platt_m = LogisticRegression(C=1e6, max_iter=1000).fit(z_pool, y_all.loc[pool_idx])
    z_cur = logit(p_all_raw.loc[cur_idx].values).reshape(-1, 1)
    p_cur = platt_m.predict_proba(z_cur)[:, 1]
    y_cur = y_all.loc[cur_idx].values
    ece_m, brier_m, _ = ece_brier(p_cur, y_cur)
    p_static = platt.predict_proba(z_cur)[:, 1]
    _, brier_static, _ = ece_brier(p_static, y_cur)
    monthly_rows.append((m, len(cur_idx), y_cur.mean(), int(pool_mask.sum()),
                         brier_static, brier_m, roc_auc_score(y_cur, p_cur)))
    print(f"  {m}  n={len(cur_idx):>5} 正例率={y_cur.mean():.2%} | 校准池={int(pool_mask.sum()):>5} | "
          f"Brier静态={brier_static:.4f} → 月刷={brier_m:.4f} | 当月AUC={roc_auc_score(y_cur, p_cur):.4f}")
md = pd.DataFrame(monthly_rows, columns=["month", "n", "base_rate", "pool_n",
                                         "brier_static", "brier_monthly_refresh", "auc_month"])
md.to_csv(OUT / "monthly_recalibration_18.csv", index=False, encoding="utf-8-sig")
w = md["n"] / md["n"].sum()
print(f"  加权Brier: 静态={float((md['brier_static'] * w).sum()):.4f} vs 月刷={float((md['brier_monthly_refresh'] * w).sum()):.4f}")

# ---------- Part2 阈值经济学 + top-K预算制 ----------
print("\n===== Part2 阈值策略（测试段终评）=====")
grid = np.linspace(0.01, 0.99, 197)
f1s = [f1_score(yva, (p_va >= t).astype(int)) for t in grid]
t_f1 = grid[int(np.argmax(f1s))]

cost_rows = []
yva_np = yva.values
for ratio in (5, 10, 20):
    c_fn, c_fp = ratio, 1
    costs = [c_fn * int(((yva_np == 1) & (p_va < t)).sum())
             + c_fp * int(((yva_np == 0) & (p_va >= t)).sum()) for t in grid]
    cost_rows.append((ratio, grid[int(np.argmin(costs))]))
print(f"  验证段F1最优阈值 t_f1={t_f1:.3f}")
for ratio, t_c in cost_rows:
    print(f"  验证段成本最优阈值(c_fn:c_fp={ratio}:1) t_cost={t_c:.3f}")


def strategy_eval(name, t_or_k, mode="threshold"):
    if mode == "threshold":
        pred = (p_te >= t_or_k).astype(int)
        yte_np = yte.values
        fp = int(((pred == 1) & (yte_np == 0)).sum())
        fn = int(((pred == 0) & (yte_np == 1)).sum())
        cost10 = 10 * fn + 1 * fp
        r = (name, t_or_k, precision_score(yte, pred), recall_score(yte, pred),
             fp, fn, cost10 / len(yte) * 1000, np.nan, np.nan, np.nan)
        print(f"  {name:<26} t={t_or_k:.3f} P={r[2]:.3f} R={r[3]:.3f} | FP={fp} FN={fn} | 成本/千单={r[6]:.1f}")
        return r
    k_pct = t_or_k
    hits, caps, bases, n_all = [], [], [], 0
    for m in TE_MONTH_LIST:
        idx_m = yte.index[m_te_arr == m]
        n_k = max(1, int(len(idx_m) * k_pct))
        top = p_te_s.loc[idx_m].sort_values(ascending=False).head(n_k).index
        y_top = yte.loc[top]
        hits.append(y_top.mean())
        caps.append(y_top.sum() / yte.loc[idx_m].sum())
        bases.append(yte.loc[idx_m].mean())
        n_all += len(idx_m)
    hit = float(np.average(hits, weights=[(m_te_arr == m).sum() for m in TE_MONTH_LIST]))
    cap = float(np.average(caps, weights=[yte[m_te_arr == m].sum() for m in TE_MONTH_LIST]))
    r = (name, k_pct, hit, cap, np.nan, np.nan, np.nan, hit / yte.mean(), cap, n_all)
    print(f"  {name:<26} K={k_pct:.0%} 命中率={hit:.3f}({hit / yte.mean():.2f}x基线) | 延迟单捕获率={cap:.3f}")
    return r


rows = [strategy_eval("F1最优(现状)", t_f1)]
for ratio, t_c in cost_rows:
    rows.append(strategy_eval(f"成本最优{ratio}:1", t_c))
for k_pct in (0.05, 0.10, 0.20):
    rows.append(strategy_eval(f"top-K月度预算", k_pct, mode="topk"))
pd.DataFrame(rows, columns=["strategy", "t_or_K", "precision_or_hit", "recall_or_capture",
                            "FP", "FN", "cost_per_1k", "hit_vs_base", "capture", "n"]).to_csv(
    OUT / "threshold_strategies_18.csv", index=False, encoding="utf-8-sig")

# ---------- Part3a 两阶段cluster bootstrap CI ----------
rng = np.random.default_rng(42)
blocks = [np.where(m_te_arr == m)[0] for m in TE_MONTH_LIST]
auc_boot = []
for _ in range(1000):
    pick = rng.integers(0, 4, 4)
    idx = np.concatenate([rng.choice(blocks[b], len(blocks[b]), replace=True) for b in pick])
    auc_boot.append(roc_auc_score(yte.values[idx], p_te[idx]))
auc_boot = np.array(auc_boot)
lo, hi = np.percentile(auc_boot, [2.5, 97.5])
print(f"\n===== Part3 读数分布化 =====")
print(f"  测试AUC点估计={roc_auc_score(yte, p_te):.4f} | cluster bootstrap(1000次) "
      f"mean={auc_boot.mean():.4f} std={auc_boot.std():.4f} 95%CI=[{lo:.4f},{hi:.4f}]")
pd.DataFrame({"auc": auc_boot}).to_csv(OUT / "bootstrap_auc_18.csv", index=False, encoding="utf-8-sig")

# ---------- Part3b 逐月伪在线AUC（主模型固定） ----------
monthly_auc = [(m, roc_auc_score(yte[m_te_arr == m], p_te[m_te_arr == m]),
                int((m_te_arr == m).sum()), int(yte[m_te_arr == m].sum())) for m in TE_MONTH_LIST]
for m, a, n, npos in monthly_auc:
    print(f"  {m} AUC={a:.4f} (n={n}, 正例{npos})")
ma = np.array([a for _, a, _, _ in monthly_auc])
print(f"  逐月AUC均值={ma.mean():.4f}±{ma.std():.4f}（月间波动即生产真实读数范围）")
pd.DataFrame(monthly_auc, columns=["month", "auc", "n", "n_pos"]).to_csv(
    OUT / "monthly_pseudo_online_18.csv", index=False, encoding="utf-8-sig")

# ---------- Part3c 多训练终点敏感性（测试段固定2018-05~08） ----------
print("\n===== Part3c 多训练终点（仅改拟合窗口，稳健统计沿用17版口径，scaler每配置重fit）=====")
endpoint_rows = []
for name, end_m in [("A: tr≤2018-01(现状)", "2018-01"), ("B: tr≤2017-11", "2017-11"),
                    ("C: tr≤2017-09", "2017-09")]:
    mtr_c = (month <= end_m).reindex(X_all.index).fillna(False)
    mva_c = ((month > end_m) & (month < "2018-05")).reindex(X_all.index).fillna(False)
    sc_c = StandardScaler().fit(X_enc.loc[mtr_c, NUM_COLS])
    Xt_c = X_enc.copy()
    Xt_c[NUM_COLS] = sc_c.transform(X_enc[NUM_COLS])
    Xtr_c, ytr_c = Xt_c[mtr_c.values], y[mtr_c.values]
    Xva_c, yva_c = Xt_c[mva_c.values], y[mva_c.values]
    l1_c = LogisticRegression(penalty="l1", C=0.1, solver="liblinear",
                              class_weight="balanced", max_iter=3000).fit(Xtr_c, ytr_c)
    sel_c = Xtr_c.columns[(l1_c.coef_[0] != 0)]
    lr_c = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xtr_c[sel_c], ytr_c)
    auc_va_c = roc_auc_score(yva_c, lr_c.predict_proba(Xva_c[sel_c])[:, 1])
    auc_te_c = roc_auc_score(yte, lr_c.predict_proba(Xte[sel_c])[:, 1])
    endpoint_rows.append((name, end_m, len(sel_c), auc_va_c, auc_te_c))
    print(f"  {name:<22} L1保留{len(sel_c):>3}列 | 验证AUC={auc_va_c:.4f} | 测试AUC={auc_te_c:.4f}")
ed = pd.DataFrame(endpoint_rows, columns=["config", "train_end", "n_feat", "auc_va", "auc_te"])
aucs = ed["auc_te"]
print(f"  测试AUC跨终点: mean={aucs.mean():.4f}±{aucs.std():.4f} range=[{aucs.min():.4f},{aucs.max():.4f}]")
ed.to_csv(OUT / "multi_endpoint_18.csv", index=False, encoding="utf-8-sig")

# ---------- 绘图 ----------
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
ax = axes[0, 0]
for name, p_, c_ in [("raw(balanced)", p_te, "tab:red"), ("先验解析修正", p_pc_te, "tab:orange"),
                     ("Platt", p_platt_te, "tab:blue"), ("Isotonic", p_iso_te, "tab:green")]:
    _, _, curve = ece_brier(p_, yte.values)
    xs = [c[1] for c in curve]
    ys = [c[2] for c in curve]
    ax.plot(xs, ys, "o-", color=c_, ms=4, label=name)
ax.plot([0, 0.5], [0, 0.5], "k--", lw=1, label="完美校准")
ax.set_xlim(0, 0.5)
ax.set_ylim(0, 0.5)
ax.set_xlabel("预测概率（桶均值）")
ax.set_ylabel("实际正例率")
ax.set_title("测试段校准曲线（对角线=完美）")
ax.legend(fontsize=9)

ax = axes[0, 1]
xs = [m[-2:] for m in TE_MONTH_LIST]
ax.plot(xs, [a for _, a, _, _ in monthly_auc], "o-", color="tab:blue", label="逐月AUC")
ax.axhline(roc_auc_score(yte, p_te), color="k", ls="--", lw=1, label=f"整体 {roc_auc_score(yte, p_te):.4f}")
ax.fill_between([-0.5, 3.5], lo, hi, alpha=0.15, color="tab:blue", label=f"bootstrap 95%CI [{lo:.3f},{hi:.3f}]")
ax.set_ylim(0.5, 0.75)
ax.set_xlabel("测试段月份")
ax.set_ylabel("AUC")
ax.set_title(f"逐月伪在线AUC（均值{ma.mean():.4f}±{ma.std():.4f}）")
ax.legend(fontsize=9)

ax = axes[1, 0]
c_fn, c_fp = 10, 1
costs = [(c_fn * int(((yte == 1) & (p_te < t)).sum()) + c_fp * int(((yte == 0) & (p_te >= t)).sum()))
         for t in grid]
ax.plot(grid, np.array(costs) / len(yte) * 1000, color="tab:purple")
ax.axvline(t_f1, color="tab:red", ls="--", lw=1, label=f"F1最优 t={t_f1:.2f}")
t10 = cost_rows[1][1]
ax.axvline(t10, color="tab:purple", ls=":", lw=1.5, label=f"成本最优(10:1) t={t10:.2f}")
ax.set_xlabel("阈值")
ax.set_ylabel("期望成本 / 千单（c_fn:c_fp=10:1）")
ax.set_title("成本曲线（阈值在验证段选，测试段画线仅作展示）")
ax.legend(fontsize=9)

ax = axes[1, 1]
ks = [0.05, 0.10, 0.20]
hit_rates, caps_ = [], []
for k_pct in ks:
    r = [r for r in rows if r[0] == "top-K月度预算" and abs(r[1] - k_pct) < 1e-9][0]
    hit_rates.append(r[2])
    caps_.append(r[3])
xx = np.arange(len(ks))
ax.bar(xx - 0.18, hit_rates, 0.36, color="tab:blue", label="top-K命中率")
ax.bar(xx + 0.18, caps_, 0.36, color="tab:orange", label="延迟单捕获率")
ax.axhline(yte.mean(), color="k", ls="--", lw=1, label=f"基线正例率 {yte.mean():.3f}")
for i, (h, c_) in enumerate(zip(hit_rates, caps_)):
    ax.text(i - 0.18, h + 0.003, f"{h:.3f}", ha="center", fontsize=9)
    ax.text(i + 0.18, c_ + 0.003, f"{c_:.3f}", ha="center", fontsize=9)
ax.set_xticks(xx)
ax.set_xticklabels([f"K={k:.0%}" for k in ks])
ax.set_ylim(0, 0.45)
ax.set_title("top-K月度预算制（测试段，逐月取K%）")
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUT / "calib_robustness_18.png", dpi=150)
print(f"\n已保存: {OUT / 'calib_robustness_18.png'} 及 4 个 CSV")
