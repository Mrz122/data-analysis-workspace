# -*- coding: utf-8 -*-
"""
16_xgb_l2.py — XGB加强L2正则化实验（单变量：reg_lambda）
================================================================
前提纠偏：XGBClassifier默认reg_lambda=1——L2一直存在，本实验是"加强"而非"引入"。
设计：其余超参与14版XGB+早停完全锁死，只动reg_lambda ∈ {1,5,10,20,50} × 3种子
     （subsample=0.8引入随机性，多种子报均值±std）。

纪律（与15版一致）：
  选参只用训练段+验证段（早停与选型都在验证段）；
  测试段只对最终选中的reg_lambda跑一次（基线0.6722引用14版日志，同配置同口径）。

判读标准：
  主标准 = 验证段AUC（不损害泛化才有意义）；gap收窄只是过拟合表象被抑制。
  若L2加强后gap收窄但va持平/下降 → 再次确认瓶颈在特征信息上限（见方法复盘问题 27、29）。
  自检锚点：reg_lambda=1档（seed=42）应复现15版学习曲线 train=0.9555/va=0.6241/161轮。
"""
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parent.parent.parent
DB = BASE / "1_sql" / "olist.db"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# ---------- 1. 数据准备（同14/15口径，154列） ----------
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
Xte = X_enc[m_te.values]          # 构建但选型阶段零触碰（纪律）
yte = y[m_te.values]
print(f"训练 {len(Xtr)} | 验证 {len(Xva)} | 测试 {len(Xte)}（选型阶段零触碰） | 特征 {Xtr.shape[1]} 列")
print("[纪律] reg_lambda选型只用训练段+验证段；测试段只对最终选中配置跑一次")

# ---------- 2. reg_lambda 网格（单变量，其余超参锁死） ----------
LAMBDAS = [1, 5, 10, 20, 50]
SEEDS = [42, 7, 2026]
CACHE = OUT / "xgb_l2_16.csv"

results = {lam: [] for lam in LAMBDAS}
if CACHE.exists():
    _df = pd.read_csv(CACHE)
    for _, w in _df.iterrows():
        results[w["reg_lambda"]].append((int(w["best_iter"]), w["auc_train"], w["auc_va"]))
    print(f"[缓存] 从 {CACHE.name} 载入 {len(_df)} 条拟合结果，跳过重复拟合")
else:
    for lam in LAMBDAS:
        for seed in SEEDS:
            m = XGBClassifier(n_estimators=2000, max_depth=6, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, reg_lambda=lam,
                              scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum(),
                              eval_metric="auc", early_stopping_rounds=50,
                              random_state=seed, n_jobs=-1)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            auc_tr = roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1])
            auc_va = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
            results[lam].append((int(m.best_iteration), auc_tr, auc_va))
        b = results[lam][-1]
        print(f"  reg_lambda={lam:>2}: seed42轮次={b[0]:>3} train={b[1]:.4f} va={b[2]:.4f}")
    _rows = []
    for lam, rs in results.items():
        for it, a, b_ in rs:
            _rows.append({"reg_lambda": lam, "best_iter": it, "auc_train": a, "auc_va": b_})
    pd.DataFrame(_rows).to_csv(CACHE, index=False, encoding="utf-8-sig")

print("\n[每档均值±std（3种子）]")
mean_tbl = {}
for lam in LAMBDAS:
    arr = np.array(results[lam], dtype=float)  # 列: [best_iter, auc_train, auc_va]
    mean_tbl[lam] = (arr[:, 1].mean(), arr[:, 2].mean(), arr[:, 1].std(), arr[:, 2].std(), arr[:, 0].mean())
    print(f"  reg_lambda={lam:>2}: train={arr[:, 1].mean():.4f}±{arr[:, 1].std():.4f} "
          f"va={arr[:, 2].mean():.4f}±{arr[:, 2].std():.4f} gap={arr[:, 1].mean() - arr[:, 2].mean():.4f} "
          f"早停轮次均值={arr[:, 0].mean():.0f}")

# ---------- 3. 选型（只用验证段） ----------
best_lam = max(LAMBDAS, key=lambda l: mean_tbl[l][1])
gap_base = mean_tbl[1][0] - mean_tbl[1][1]
gap_best = mean_tbl[best_lam][0] - mean_tbl[best_lam][1]
print(f"\n[选型] 验证段AUC最高的 reg_lambda={best_lam} "
      f"(va={mean_tbl[best_lam][1]:.4f}, gap={gap_best:.4f}) | 基线gap={gap_base:.4f}")

# ---------- 4. 测试段（只对选中配置跑一次；基线引用14版日志） ----------
if best_lam == 1:
    print("[测试段] 选中配置=基线，零新消费。基线测试AUC=0.6722（14版日志，同配置同口径）")
else:
    m_te_model = XGBClassifier(n_estimators=2000, max_depth=6, learning_rate=0.05,
                               subsample=0.8, colsample_bytree=0.8, reg_lambda=best_lam,
                               scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum(),
                               eval_metric="auc", early_stopping_rounds=50,
                               random_state=42, n_jobs=-1)
    m_te_model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    auc_te = roc_auc_score(yte, m_te_model.predict_proba(Xte)[:, 1])
    print(f"[测试段] reg_lambda={best_lam}（seed=42, {m_te_model.best_iteration}轮） "
          f"测试AUC={auc_te:.4f} | 基线对照=0.6722（14版） | 变化={auc_te - 0.6722:+.4f}")

# ---------- 5. 绘图：L2强度 vs train/va AUC ----------
fig, ax = plt.subplots(figsize=(8, 5))
xs = np.array(LAMBDAS, dtype=float)
tr_m = np.array([mean_tbl[l][0] for l in LAMBDAS]); tr_s = np.array([mean_tbl[l][2] for l in LAMBDAS])
va_m = np.array([mean_tbl[l][1] for l in LAMBDAS]); va_s = np.array([mean_tbl[l][3] for l in LAMBDAS])
ax.fill_between(xs, tr_m - tr_s, tr_m + tr_s, alpha=0.15, color="#4B3FE3")
ax.fill_between(xs, va_m - va_s, va_m + va_s, alpha=0.15, color="#E8463A")
ax.plot(xs, tr_m, "o-", color="#4B3FE3", label="训练段 AUC（样本内）")
ax.plot(xs, va_m, "s-", color="#E8463A", label="验证段 2017-11/12 AUC（样本外）")
ax.annotate(f"gap={gap_base:.3f}", xy=(1, mean_tbl[1][0]), xytext=(1.6, mean_tbl[1][0] - 0.03),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="#888888"))
ax.annotate(f"gap={gap_best:.3f} @λ={best_lam}", xy=(best_lam, mean_tbl[best_lam][0]),
            xytext=(best_lam * 1.6, mean_tbl[best_lam][0] + 0.03),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="#888888"))
ax.set_xscale("log")
ax.set_xticks(LAMBDAS)
ax.set_xticklabels([str(l) for l in LAMBDAS])
ax.set_xlabel("reg_lambda（L2正则强度，对数轴）")
ax.set_ylabel("AUC")
ax.set_title("XGB加强L2正则：gap收窄是否换来泛化提升？")
ax.legend(loc="center left", fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "xgb_l2_16.png", dpi=150, bbox_inches="tight")
print(f"\n已保存: {OUT / 'xgb_l2_16.png'}")
