# -*- coding: utf-8 -*-
"""
09_model_diagnosis.py — 模型诊断三问（与08同口径数据）
====================================================
Q1 estimated_days低gain是"被稀释"还是"本来就弱"？
   → 单特征模型AUC对照（稀释实锤=单特征AUC接近头部特征但gain排名垫底）
Q2 gain排名失真多少？ → 组级permutation importance（验证集AUC下降，整组行置换保结构）
Q3 可解释线性模型的代价？ → LR(class_weight=balanced)全特征基线 vs XGB 0.6284

预期（实施前写明）：
  - estimated_days单特征AUC 0.55-0.60；customer_state组0.60-0.63
  - LR全特征 0.60-0.62（主要靠类别变量加性效应，非线性增量小）
  - 组级permutation下customer_state/category应显著高于单列gain排名所暗示的水平
"""
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent.parent.parent
DB = BASE / "1_sql" / "olist.db"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
rng = np.random.RandomState(42)

# ---------- 数据准备（与08完全同口径） ----------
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
Xte, yte = X_enc[m_te.values], y[m_te.values]
scaler = StandardScaler().fit(Xtr.loc[:, NUM_COLS])
for part in (Xtr, Xva, Xte):
    part.loc[:, NUM_COLS] = scaler.transform(part.loc[:, NUM_COLS])
spw = (ytr == 0).sum() / (ytr == 1).sum()
print(f"训练 {len(Xtr)} | 验证 {len(Xva)} | 测试 {len(Xte)}（特征 {Xtr.shape[1]} 列）")


def group_of(col):
    for p in ["customer_state", "main_seller_state", "category_en", "payment_type"]:
        if col.startswith(p + "_"):
            return p
    return col


col_groups = {}
for c in Xtr.columns:
    col_groups.setdefault(group_of(c), []).append(c)

# ---------- Q1: 单特征/单组模型AUC对照 ----------
def xgb_auc(cols, n_est=200):
    m = XGBClassifier(n_estimators=n_est, max_depth=3, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="auc",
                      random_state=42, n_jobs=-1)
    m.fit(Xtr[cols], ytr, verbose=False)
    return roc_auc_score(yte, m.predict_proba(Xte[cols])[:, 1])

print("\n===== Q1 单特征/单组 AUC 对照（测试集，200轮小树）=====")
single = {}
for name in ["estimated_days", "freight_ratio", "total_weight_g", "item_cnt",
             "customer_state", "main_seller_state", "category_en", "payment_type"]:
    cols = col_groups[name]
    a = xgb_auc(cols)
    single[name] = a
    print(f"  {name:<22} AUC={a:.4f}  （{'单列' if len(cols) == 1 else f'{len(cols)}个独热列'}）")

# ---------- Q2: 组级permutation importance（验证集，整组行置换保结构） ----------
print("\n===== Q2 组级Permutation Importance（验证集AUC下降，5次重复）=====")
m_full = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="auc",
                       random_state=42, n_jobs=-1)
m_full.fit(Xtr, ytr, verbose=False)
pva = m_full.predict_proba(Xva)[:, 1]
base_auc = roc_auc_score(yva, pva)
perm_imp = {}
for gname, cols in col_groups.items():
    drops = []
    for _ in range(5):
        perm = rng.permutation(len(Xva))
        Xp = Xva.copy()
        Xp.loc[:, cols] = Xva[cols].values[perm]
        drops.append(base_auc - roc_auc_score(yva, m_full.predict_proba(Xp)[:, 1]))
    perm_imp[gname] = float(np.mean(drops))
perm_imp = pd.Series(perm_imp).sort_values(ascending=False)
print(f"  基线验证AUC={base_auc:.4f}")
for i, (name, v) in enumerate(perm_imp.items(), 1):
    print(f"  {i:>2}. {name:<22} ΔAUC={v:+.4f}")

# ---------- Q3: LR线性基线 ----------
print("\n===== Q3 可解释线性基线 LR(class_weight=balanced) =====")
lr = LogisticRegression(class_weight="balanced", max_iter=2000, solver="lbfgs")
lr.fit(Xtr, ytr)
auc_lr_te = roc_auc_score(yte, lr.predict_proba(Xte)[:, 1])
auc_lr_va = roc_auc_score(yva, lr.predict_proba(Xva)[:, 1])
print(f"  LR验证AUC={auc_lr_va:.4f} | 测试AUC={auc_lr_te:.4f}  （XGB测试参照 0.6284）")

# ---------- 汇总存档 ----------
res = pd.DataFrame({
    "item": [f"single:{k}" for k in single] + [f"perm:{k}" for k in perm_imp.index]
            + ["lr_valid_auc", "lr_test_auc"],
    "value": list(single.values()) + list(perm_imp.values) + [auc_lr_va, auc_lr_te],
})
res.to_csv(OUT / "diagnosis_results.csv", index=False, encoding="utf-8-sig")
print(f"\n已保存: {OUT / 'diagnosis_results.csv'}")
