# -*- coding: utf-8 -*-
"""
20_feature_mining_shap.py — 特征信息上限再挖掘（eta_per_1000km同族套路）+ 终版SHAP Top10
=========================================================================================
预注册纪律（先于结果写定，防事后挑选）：
  1) 候选特征单特征AUC在训练段检验，方向无关门槛 max(auc, 1-auc) > 0.6 才进入模型对比；
  2) 是否采纳新特征只看验证段AUC（超过基线 + 0.3pp 才切换主配置）；
  3) 测试段仅对最终选中的配置评估一次（基线复现为同配置复验，不构成新决策）；
  4) SHAP作用于最终主模型；线性模型SHAP=coef×(x-背景均值)，与LinearExplainer等价，双引擎互验。
候选设计（eta_per_1000km同族=条件归一化/比值剥离内生结构，全部只用下单时点已知信息）：
  比值族: c_price_per_kg(件值密度) c_freight_per_kg(单位重量运费) c_weight_per_item
          c_density(kg/m³) c_handling_share(卖家处理占承诺窗口比) c_carrier_leg(承运段剩余承诺)
  z分数族: c_est_zstate c_dist_zstate c_price_zcat（训练段映射，镜像freight_zstatecat）
  支付结构: c_pay_gap(实付-货值-运费)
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "1_sql" / "olist.db"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# ---------- 1. 数据准备（同17版口径） ----------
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
pay_total = pays.groupby("order_id")["payment_value"].sum()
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

# ---------- 2. 切分掩码 ----------
TR_MONTHS = tuple([f"2017-{m:02d}" for m in range(1, 13)] + ["2018-01"])
VA_MONTHS = ("2018-02", "2018-03", "2018-04")
TE_MONTHS = ("2018-05", "2018-06", "2018-07", "2018-08")
m_tr = month.str.startswith(TR_MONTHS)
m_va = month.str.startswith(VA_MONTHS)
m_te = month.str.startswith(TE_MONTHS)
print(f"训练 {int(m_tr.sum())}（正例率 {y[m_tr].mean():.2%}）| "
      f"验证 {int(m_va.sum())}（{y[m_va].mean():.2%}）| "
      f"测试 {int(m_te.sum())}（{y[m_te].mean():.2%}）")

med = X.loc[m_tr, ["total_weight_g", "avg_photos", "avg_volume_m3"]].median()
X = X.fillna({"total_weight_g": med["total_weight_g"], "avg_photos": med["avg_photos"],
              "avg_volume_m3": med["avg_volume_m3"]})

# 原始量纲快照（供比值族候选使用；此刻已填NA、未clip/log）
RAW = pd.DataFrame({"price": X["price_sum"].copy(), "freight": X["freight_sum"].copy(),
                    "weight_g": X["total_weight_g"].copy(), "vol_m3": X["avg_volume_m3"].copy(),
                    "items": X["item_cnt"].copy()}, index=X.index)

for c in ["price_sum", "freight_sum", "total_weight_g", "freight_ratio", "avg_item_price"]:
    lo, hi = X.loc[m_tr, c].quantile([0.01, 0.99])
    X[c] = X[c].clip(lo, hi)
for c in ["price_sum", "freight_sum", "total_weight_g", "avg_item_price", "avg_volume_m3"]:
    X[c] = np.log1p(X[c])

# ---------- 3. 距离特征族（同17版） ----------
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

# ---------- 4. 物流/TE/回补/13版特征（同17版） ----------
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

# ---------- 5. 候选特征构造（eta_per_1000km同族） ----------
wkg = (RAW["weight_g"] / 1000.0).clip(lower=0)
vol_order = (RAW["vol_m3"] * RAW["items"]).clip(lower=0)
ship_raw = ship_days.copy()
ship_raw = ship_raw.fillna(np.nanmedian(ship_raw[m_tr].values))
est = X["estimated_days"]


def clip_tr(s):
    lo, hi = s[m_tr].quantile([0.01, 0.99])
    return s.clip(lo, hi)


def izqr(col, group):
    gm = X.loc[m_tr].assign(g=group[m_tr])
    medg = gm.groupby("g")[col].median()
    q1 = gm.groupby("g")[col].quantile(0.25)
    q3 = gm.groupby("g")[col].quantile(0.75)
    iqr = (q3 - q1)
    zc = (X[col] - group.map(medg)) / group.map(iqr).clip(lower=1e-6)
    return zc.clip(-5, 5).fillna(0)


CAND = {
    "c_price_per_kg": np.log1p(clip_tr(RAW["price"] / (wkg + 1e-6))),
    "c_freight_per_kg": np.log1p(clip_tr(RAW["freight"] / (wkg + 1e-6))),
    "c_weight_per_item": np.log1p(clip_tr(wkg / RAW["items"].clip(lower=1))),
    "c_density": np.log1p(clip_tr(wkg / (vol_order + 1e-6))),
    "c_handling_share": (ship_raw / est).clip(-3, 3),
    "c_carrier_leg": (est - ship_raw).clip(-10, 90),
    "c_est_zstate": izqr("estimated_days", X["customer_state"].astype(str)),
    "c_dist_zstate": izqr("log_geo_dist", X["customer_state"].astype(str)),
    "c_price_zcat": izqr("price_sum", X["category_en"].astype(str)),
    "c_pay_gap": (pay_total.reindex(X.index) - (RAW["price"] + RAW["freight"])).clip(-100, 100),
}
for nm, s in CAND.items():
    X[nm] = s.fillna(np.nanmedian(s[m_tr].values) if s[m_tr].notna().any() else 0.0)

ANCHORS = ["eta_per_1000km", "freight_per_km", "freight_ratio", "ship_limit_days",
           "freight_zstatecat", "seller_hist_delay90"]
CORR_WITH = {"c_price_per_kg": "price_sum", "c_freight_per_kg": "freight_per_km",
             "c_weight_per_item": "total_weight_g", "c_density": "avg_volume_m3",
             "c_handling_share": "ship_limit_days", "c_carrier_leg": "estimated_days",
             "c_est_zstate": "estimated_days", "c_dist_zstate": "log_geo_dist",
             "c_price_zcat": "price_sum", "c_pay_gap": "freight_ratio"}

print("\n===== 单特征AUC筛选（训练段门槛 max(auc,1-auc)>0.6；验证段仅参考）=====")
screen_rows = []
for nm, s in CAND.items():
    auc_tr = roc_auc_score(y[m_tr], s[m_tr])
    auc_va = roc_auc_score(y[m_va], s[m_va])
    gate = max(auc_tr, 1 - auc_tr)
    corr = X.loc[m_tr, [nm, CORR_WITH[nm]]].corr().iloc[0, 1]
    passed = gate > 0.6
    screen_rows.append({"feature": nm, "auc_train": auc_tr, "auc_val": auc_va,
                        "gate": gate, "pass": passed, "corr_with": CORR_WITH[nm], "corr": corr})
    print(f"  {nm:<18} train={auc_tr:.4f} val={auc_va:.4f} gate={gate:.4f} "
          f"{'PASS' if passed else 'fail'} corr({CORR_WITH[nm]})={corr:+.3f}")
print("  --- 锚点对照（既有特征，校准0.6门槛的手感）---")
for nm in ANCHORS:
    auc_tr = roc_auc_score(y[m_tr], X.loc[m_tr, nm])
    auc_va = roc_auc_score(y[m_va], X.loc[m_va, nm])
    print(f"  {nm:<20} train={auc_tr:.4f} val={auc_va:.4f}")
scr = pd.DataFrame(screen_rows)
scr.to_csv(OUT / "candidate_screen_20.csv", index=False, encoding="utf-8-sig")
passed = [r["feature"] for r in screen_rows if r["pass"]]

# ---------- 6. 组装与双配置管线 ----------
NUM_COLS = ["estimated_days", "purchase_hour", "purchase_weekday", "price_sum", "freight_sum",
            "item_cnt", "seller_cnt", "avg_item_price", "total_weight_g", "avg_photos",
            "avg_volume_m3", "freight_ratio", "installments_max",
            "freight_zstatecat", "seller_hist_delay90", "seller_hist_cnt90",
            "log_geo_dist", "eta_per_1000km", "seller_order_cnt",
            "te_state", "te_cat", "te_statecat",
            "ship_limit_days", "freight_per_km", "te_statepair", "te_city"]
CAT_COLS = ["payment_type", "customer_state", "main_seller_state", "category_en"]
NUM_ALL = set(NUM_COLS) | set(CAND)
X_enc_full = pd.get_dummies(X, columns=CAT_COLS, dummy_na=True)


def test_eval(tag, model, sel, store):
    Xv, Xt_ = store["Mva"][sel], store["Mte"][sel]
    pva = model.predict_proba(Xv)[:, 1]
    pte = model.predict_proba(Xt_)[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    thr = grid[np.argmax([f1_score(y[m_va.values], (pva >= t).astype(int)) for t in grid])]
    pred = (pte >= thr).astype(int)
    auc = roc_auc_score(y[m_te.values], pte)
    pr = average_precision_score(y[m_te.values], pte)
    fpr, tpr, _ = roc_curve(y[m_te.values], pte)
    ks = float((tpr - fpr).max())
    base_rate = y[m_te.values].mean()
    k10 = max(int(len(pte) * 0.1), 1)
    lift = y[m_te.values].values[np.argsort(-pte)[:k10]].mean() / base_rate
    print(f"  [{tag}] 测试AUC={auc:.4f} | PR-AUC={pr:.4f}({pr / base_rate:.2f}x) | KS={ks:.4f} | "
          f"F1={f1_score(y[m_te.values], pred):.4f} P={precision_score(y[m_te.values], pred):.4f} "
          f"R={recall_score(y[m_te.values], pred):.4f} | lift@10%={lift:.2f}x")
    store["te_auc"] = auc
    store["te_ks"] = ks
    store["te_lift10"] = lift


def run_pipeline(num_cols, tag, eval_test=True, with_xgb=False):
    dummy_cols = [c for c in X_enc_full.columns if c not in NUM_ALL]
    M = X_enc_full[num_cols + dummy_cols].copy()
    Mtr, Mva, Mte = M.loc[m_tr.values].copy(), M.loc[m_va.values].copy(), M.loc[m_te.values].copy()
    ytr_, yva_, yte_ = y[m_tr.values], y[m_va.values], y[m_te.values]
    scaler = StandardScaler().fit(Mtr[num_cols])
    for part in (Mtr, Mva, Mte):
        part.loc[:, num_cols] = scaler.transform(part.loc[:, num_cols])
    store = {"Mtr": Mtr, "Mva": Mva, "Mte": Mte}

    month_arr = month[m_tr.values]
    months_sorted = sorted(month_arr.unique())
    fold_results = []
    print(f"\n===== [{tag}] 训练段内时序CV（扩展窗口7折，L1每折独立选择）=====")
    for k in range(6, 13):
        tr_mask = month_arr.isin(months_sorted[:k]).values
        va_mask = (month_arr == months_sorted[k]).values
        l1f = LogisticRegression(penalty="l1", C=0.1, solver="liblinear",
                                 class_weight="balanced", max_iter=3000).fit(Mtr[tr_mask], ytr_[tr_mask])
        sel = Mtr.columns[(l1f.coef_[0] != 0)]
        if len(sel) < 10:
            sel = Mtr.columns
        m_s = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Mtr[tr_mask][sel], ytr_[tr_mask])
        m_a = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Mtr[tr_mask], ytr_[tr_mask])
        auc_s = roc_auc_score(ytr_[va_mask], m_s.predict_proba(Mtr[va_mask][sel])[:, 1])
        auc_a = roc_auc_score(ytr_[va_mask], m_a.predict_proba(Mtr[va_mask])[:, 1])
        fold_results.append((months_sorted[k], len(sel), auc_s, auc_a))
    fa = pd.DataFrame(fold_results, columns=["val_month", "n_feat", "auc_subset", "auc_full"])
    print(f"  均值: 子集={fa['auc_subset'].mean():.4f}±{fa['auc_subset'].std():.4f}  "
          f"全特征={fa['auc_full'].mean():.4f}±{fa['auc_full'].std():.4f}")

    l1_full = LogisticRegression(penalty="l1", C=0.1, solver="liblinear",
                                 class_weight="balanced", max_iter=3000).fit(Mtr, ytr_)
    sel_full = Mtr.columns[(l1_full.coef_[0] != 0)]
    m_final = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Mtr[sel_full], ytr_)
    va_sub = roc_auc_score(yva_, m_final.predict_proba(Mva[sel_full])[:, 1])
    print(f"  [{tag}] L1保留{len(sel_full)}列 | 验证AUC={va_sub:.4f}")
    m_allf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Mtr, ytr_)
    va_all = roc_auc_score(yva_, m_allf.predict_proba(Mva)[:, 1])
    print(f"  [{tag}] LR全特征对照 验证AUC={va_all:.4f}")
    store.update({"tag": tag, "va": va_sub, "va_all": va_all, "sel": list(sel_full),
                  "model": m_final, "fa": fa, "num_cols": num_cols})
    if eval_test:
        test_eval(tag, m_final, sel_full, store)
    if with_xgb:
        xgb_es = XGBClassifier(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.8,
                               colsample_bytree=0.8, scale_pos_weight=(ytr_ == 0).sum() / (ytr_ == 1).sum(),
                               eval_metric="auc", early_stopping_rounds=50, random_state=42, n_jobs=-1)
        xgb_es.fit(Mtr, ytr_, eval_set=[(Mva, yva_)], verbose=False)
        va_x = roc_auc_score(yva_, xgb_es.predict_proba(Mva)[:, 1])
        print(f"  [{tag}] XGB+早停(轮次{xgb_es.best_iteration}) 验证AUC={va_x:.4f}")
        store["va_xgb"] = va_x
    return store


res_base = run_pipeline(NUM_COLS, "基线复现(17版配置)", eval_test=True)
res_aug = run_pipeline(NUM_COLS + passed, f"增强集(+{len(passed)}候选)", eval_test=False, with_xgb=True)

print("\n===== 验证段选型（预注册规则：增强集需 > 基线 + 0.3pp）=====")
print(f"  基线验证AUC={res_base['va']:.4f} | 增强集验证AUC={res_aug['va']:.4f} "
      f"| 差值={res_aug['va'] - res_base['va']:+.4f}")
if res_aug["va"] >= res_base["va"] + 0.003:
    print("  [选型] 增强集胜出 → 测试段终评（唯一一次）")
    test_eval("增强集(终选)", res_aug["model"], res_aug["sel"], res_aug)
    final = res_aug
else:
    print("  [选型] 增强集无实质增量 → 主配置维持基线（测试段不新增消费）")
    final = res_base

# ---------- 7. SHAP Top10（最终主模型） ----------
print("\n===== SHAP特征重要性Top10（最终主模型，测试段）=====")
sel = final["sel"]
model = final["model"]
Xb = final["Mtr"][sel]
Xe = final["Mte"][sel]
bg = Xb.sample(min(2000, len(Xb)), random_state=42)
engine = ""
try:
    import shap
    expl = shap.LinearExplainer(model, bg)
    sv = expl.shap_values(Xe)
    engine = f"shap.LinearExplainer({shap.__version__})"
except Exception as e:
    sv = (Xe.values - bg.values.mean(0)) * model.coef_[0]
    engine = f"manual coef*(x-mean) (原因: {type(e).__name__})"
print(f"  引擎: {engine}")
imp = np.abs(sv).mean(0)
order = np.argsort(-imp)[:10]
coefs = model.coef_[0]
rows = []
for rank, i in enumerate(order, 1):
    rows.append({"rank": rank, "feature": sel[i], "mean_abs_shap": imp[i],
                 "coef": coefs[i], "direction": "延迟风险+" if coefs[i] > 0 else "延迟风险-"})
shap_df = pd.DataFrame(rows)
print(shap_df.to_string(index=False))
shap_df.to_csv(OUT / "shap_top10_20.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(8, 4.8))
names = [f"{r['feature']} ({r['direction']})" for r in rows][::-1]
vals = [r["mean_abs_shap"] for r in rows][::-1]
ax.barh(range(len(vals)), vals, color="#3C2ECA")
ax.set_yticks(range(len(vals)))
ax.set_yticklabels(names, fontsize=9)
ax.set_xlabel("mean |SHAP value|")
ax.set_title(f"SHAP Top10 — final LR-L1 ({final['tag']}, test set)")
fig.tight_layout()
fig.savefig(OUT / "shap_top10_20.png", dpi=150)
plt.close(fig)

print(f"\n已保存: {OUT / 'candidate_screen_20.csv'}, {OUT / 'shap_top10_20.csv'}, {OUT / 'shap_top10_20.png'}")
