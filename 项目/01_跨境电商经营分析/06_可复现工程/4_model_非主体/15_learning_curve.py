# -*- coding: utf-8 -*-
"""
15_learning_curve.py — 14版最优口径的学习曲线（过拟合诊断）
================================================================
纪律（与用户共识一致）：
  学习曲线只用 训练段(2017-01~10) + 验证段(2017-11~12)；
  测试段(2018, 52770单) 是模拟生产评估场，全程零触碰（不参与拟合/选择/早停/画图评估）。
  XGB早停的eval_set用验证段——验证段职能本就是调参/早停/选阈值，测试段保持干净。

设计：
  x轴 = 训练样本量（随机子抽样，保持月份覆盖不变，只变n——避免与"日历月数"混淆）
  两条线 = 训练子集样本内AUC（上偏，故意） vs 验证段样本外AUC
  Panel1 = LR-L1（主模型，14口径：L1选择+LR，class_weight=balanced）
  Panel2 = XGB+早停（挑战者，14口径全特征）
  每个规模3个随机种子（100%只1次），报告均值±std

判读标准：
  泛化间隙 gap = AUC_train - AUC_va @100%：<0.01健康 / 0.01-0.02轻度 / >0.02过拟合
  尾部斜率 d = AUC_va@100% - AUC_va@75%：>0.005 数据仍在上坡（加数据有用）；否则特征瓶颈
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
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "1_sql" / "olist.db"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# ---------- 1. 数据准备（同14口径，无月份哑变量） ----------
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
Xtr, ytr = X_enc[m_tr.values], y[m_tr.values]
Xva, yva = X_enc[m_va.values], y[m_va.values]
Xte = X_enc[m_te.values]          # 构建但全程不触碰（纪律断言用）
yte = y[m_te.values]
scaler = StandardScaler().fit(Xtr.loc[:, NUM_COLS])
for part in (Xtr, Xva):
    part.loc[:, NUM_COLS] = scaler.transform(part.loc[:, NUM_COLS])
print(f"训练 {len(Xtr)} | 验证 {len(Xva)} | 测试 {len(Xte)}（全程零触碰） | 特征 {Xtr.shape[1]} 列")
print("[纪律] 学习曲线仅使用训练段+验证段；XGB早停eval_set=验证段；测试段只在本行出现")

# ---------- 2. 学习曲线 ----------
SIZES = [0.10, 0.25, 0.50, 0.75, 1.00]
SEEDS = [42, 7, 2026]


def subsample(Xs, ys, frac, seed):
    if frac >= 1.0:
        return Xs, ys
    rng = np.random.default_rng(seed)
    n = int(round(len(Xs) * frac))
    idx = rng.choice(len(Xs), size=n, replace=False)
    return Xs.iloc[idx], ys.iloc[idx]


def fit_l1_lr(Xs, ys):
    l1 = LogisticRegression(penalty="l1", C=0.1, solver="liblinear",
                            class_weight="balanced", max_iter=3000).fit(Xs, ys)
    sel = Xs.columns[(l1.coef_[0] != 0)]
    if len(sel) < 10:
        sel = Xs.columns
    m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xs[sel], ys)
    return m, list(sel)


results = {"LR-L1": {s: [] for s in SIZES}, "XGB+早停": {s: [] for s in SIZES}}
CACHE = OUT / "learning_curve_15.csv"

if CACHE.exists():
    _df = pd.read_csv(CACHE)
    for _, w in _df.iterrows():
        results[w["model"]][w["frac"]].append(
            (int(w["n_train"]), float(w["auc_train"]), float(w["auc_va"]), int(w["n_sel_or_rounds"])))
    print(f"[缓存] 从 {CACHE.name} 载入 {len(_df)} 条拟合结果，跳过重复拟合")
else:
    for frac in SIZES:
        seed_list = SEEDS if frac < 1.0 else [42]
        for seed in seed_list:
            Xs, ys = subsample(Xtr, ytr, frac, seed)
            # LR-L1
            m_lr, sel = fit_l1_lr(Xs, ys)
            auc_tr = roc_auc_score(ys, m_lr.predict_proba(Xs[sel])[:, 1])
            auc_va = roc_auc_score(yva, m_lr.predict_proba(Xva[sel])[:, 1])
            results["LR-L1"][frac].append((len(Xs), auc_tr, auc_va, len(sel)))
            # XGB+早停
            m_x = XGBClassifier(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, scale_pos_weight=(ys == 0).sum() / (ys == 1).sum(),
                                eval_metric="auc", early_stopping_rounds=50, random_state=42, n_jobs=-1)
            m_x.fit(Xs, ys, eval_set=[(Xva, yva)], verbose=False)
            auc_tr_x = roc_auc_score(ys, m_x.predict_proba(Xs)[:, 1])
            auc_va_x = roc_auc_score(yva, m_x.predict_proba(Xva)[:, 1])
            results["XGB+早停"][frac].append((len(Xs), auc_tr_x, auc_va_x, int(m_x.best_iteration)))

# 拟合结果立即落盘：之后绘图/诊断改动无需重跑拟合
_rows = []
for name in results:
    for frac in SIZES:
        for n, a, b, c4 in results[name][frac]:
            _rows.append({"model": name, "n_train": n, "frac": frac, "auc_train": a, "auc_va": b,
                          "n_sel_or_rounds": c4})
pd.DataFrame(_rows).to_csv(CACHE, index=False, encoding="utf-8-sig")

print("[每规模均值±std（3种子，100%仅1次）]")
for frac in SIZES:
    a_lr = np.array(results["LR-L1"][frac], dtype=float)
    a_x = np.array(results["XGB+早停"][frac], dtype=float)
    print(f"  规模{frac:>5.0%}: LR-L1 train={a_lr[:, 1].mean():.4f} va={a_lr[:, 2].mean():.4f}"
          f" ({a_lr[:, 3].mean():.0f}列) | XGB train={a_x[:, 1].mean():.4f} va={a_x[:, 2].mean():.4f}"
          f" (早停轮次均值{a_x[:, 3].mean():.0f})")

# ---------- 3. 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, name in zip(axes, ["LR-L1", "XGB+早停"]):
    ns, tr_mean, tr_std, va_mean, va_std = [], [], [], [], []
    for frac in SIZES:
        arr = np.array(results[name][frac], dtype=float)  # 列: [n, auc_tr, auc_va, n_sel或轮次]
        ns.append(arr[0, 0])
        tr_mean.append(arr[:, 1].mean()); tr_std.append(arr[:, 1].std())
        va_mean.append(arr[:, 2].mean()); va_std.append(arr[:, 2].std())
    ns, tr_mean, tr_std = np.array(ns), np.array(tr_mean), np.array(tr_std)
    va_mean, va_std = np.array(va_mean), np.array(va_std)
    ax.fill_between(ns, tr_mean - tr_std, tr_mean + tr_std, alpha=0.15, color="#4B3FE3")
    ax.fill_between(ns, va_mean - va_std, va_mean + va_std, alpha=0.15, color="#E8463A")
    ax.plot(ns, tr_mean, "o-", color="#4B3FE3", label="训练集（样本内）")
    ax.plot(ns, va_mean, "s-", color="#E8463A", label="验证段 2017-11/12（样本外）")
    gap = tr_mean[-1] - va_mean[-1]
    tail = va_mean[-1] - va_mean[-2]
    ax.set_title(f"{name} 学习曲线  gap={gap:.4f}  尾部增益={tail:+.4f}")
    ax.set_xlabel("训练样本量（单）")
    ax.set_ylabel("AUC")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "learning_curve_15.png", dpi=150, bbox_inches="tight")
print(f"\n已保存: {OUT / 'learning_curve_15.png'}")

# ---------- 4. 诊断结论 ----------
print("\n===== 过拟合诊断 =====")
for name in ["LR-L1", "XGB+早停"]:
    arr_full = np.array(results[name][1.00], dtype=float)
    arr_75 = np.array(results[name][0.75], dtype=float)
    gap = arr_full[:, 1].mean() - arr_full[:, 2].mean()
    tail = arr_full[:, 2].mean() - arr_75[:, 2].mean()
    level = "过拟合明显" if gap > 0.02 else ("轻度过拟合" if gap > 0.01 else "拟合健康（间隙<0.01）")
    data_state = "验证AUC仍在爬坡，加数据/加特征有空间" if tail > 0.005 else "验证AUC趋平，瓶颈在特征信息上限"
    print(f"  {name:<8} 泛化间隙={gap:.4f}（{level}） | 75%→100%验证增益={tail:+.4f}（{data_state}）")
    print(f"           100%验证段AUC={arr_full[:, 2].mean():.4f}  [测试段参照: LR-L1=0.6695 / XGB+早停=0.6722，仅供对照未参与]")

print(f"明细已落盘: {CACHE}")
