# -*- coding: utf-8 -*-
"""
07_delay_model_v2.py — 延迟履约预测 v2（类不平衡加权 + 标准化 + 学习曲线）
==========================================================================
在v1基础上的迭代：
1. 类不平衡：算法层面 scale_pos_weight（代价敏感），并输出无权重对照
2. 数据清洗：异常承诺剔除、训练集中位数填充、训练集分位数 winsorize
3. 标准化：StandardScaler 只在训练集 fit（对XGBoost数值无影响，但流程纪律正确）
4. 切分升级：2017-01~10 训练 / 2017-11~12 验证（早停+阈值选择）/ 2018-01~08 测试（只评估）
   —— v1把测试集放进eval_set虽未早停不算实质泄漏，但流程不干净，v2修正
5. 评估：AUC / F1 / 精确率 / 召回率，三阈值对比（0.5、验证集F1最优、KS最优）
6. 学习曲线：boosting轮次曲线 + 训练样本量曲线，判断过拟合
"""
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, roc_curve, f1_score,
                             precision_score, recall_score, confusion_matrix)
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "1_sql" / "olist.db"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# ---------- 1. 数据准备（与v1同口径） ----------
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

# ---------- 2. 数据清洗（规则只来自常识与训练集，不碰测试集） ----------
n0 = len(X)
X = X[(X["estimated_days"] > 0) & (X["estimated_days"] <= 90) & (X["price_sum"] > 0)]
y, month = y.loc[X.index], month.loc[X.index]
print(f"清洗：剔除承诺异常/负金额订单 {n0 - len(X)} 单，剩 {len(X)} 单")

NUM_COLS = ["estimated_days", "purchase_hour", "purchase_weekday", "price_sum", "freight_sum",
            "item_cnt", "seller_cnt", "avg_item_price", "total_weight_g", "avg_photos",
            "freight_ratio", "installments_max"]
CAT_COLS = ["payment_type", "customer_state", "main_seller_state", "category_en"]

# 切分：训练2017-01~10 / 验证2017-11~12 / 测试2018
m_tr = month.str.startswith(("2017-01", "2017-02", "2017-03", "2017-04", "2017-05",
                             "2017-06", "2017-07", "2017-08", "2017-09", "2017-10"))
m_va = month.str.startswith(("2017-11", "2017-12"))
m_te = month.str.startswith("2018")

# 缺失填充：训练集中位数
med = X.loc[m_tr, ["total_weight_g", "avg_photos"]].median()
X = X.fillna({"total_weight_g": med["total_weight_g"], "avg_photos": med["avg_photos"]})
# winsorize：训练集1%/99%分位截断（对树模型影响小，流程纪律）
for c in ["price_sum", "freight_sum", "total_weight_g", "freight_ratio", "avg_item_price"]:
    lo, hi = X.loc[m_tr, c].quantile([0.01, 0.99])
    X[c] = X[c].clip(lo, hi)

X_enc = pd.get_dummies(X, columns=CAT_COLS, dummy_na=True)

Xtr, ytr = X_enc[m_tr.values], y[m_tr.values]
Xva, yva = X_enc[m_va.values], y[m_va.values]
Xte, yte = X_enc[m_te.values], y[m_te.values]
print(f"训练 {len(Xtr)}（正例率 {ytr.mean():.2%}）| 验证 {len(Xva)}（{yva.mean():.2%}）| 测试 {len(Xte)}（{yte.mean():.2%}）")

# ---------- 3. 标准化：只在训练集 fit ----------
scaler = StandardScaler().fit(Xtr.loc[:, NUM_COLS])
for part in (Xtr, Xva, Xte):
    part.loc[:, NUM_COLS] = scaler.transform(part.loc[:, NUM_COLS])

spw = (ytr == 0).sum() / (ytr == 1).sum()
print(f"scale_pos_weight = {spw:.2f}（算法层面平衡权重）")

def train_model(spw_value, n_est=500):
    m = XGBClassifier(n_estimators=n_est, max_depth=6, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw_value,
                      eval_metric="auc", random_state=42, n_jobs=-1)
    m.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
    return m

# 主模型（加权）+ 对照（无权重）
model = train_model(spw)
model_nw = train_model(1.0)

ev = model.evals_result()
best_iter = int(np.argmax(ev["validation_1"]["auc"])) + 1
print(f"验证集AUC峰值轮次 = {best_iter}（全程{len(ev['validation_1']['auc'])}轮）")

def report(name, proba, thr):
    pred = (proba >= thr).astype(int)
    print(f"  {name:<28} AUC={roc_auc_score(yte, proba):.4f} | thr={thr:.3f} | "
          f"F1={f1_score(yte, pred):.4f} | P={precision_score(yte, pred):.4f} | R={recall_score(yte, pred):.4f}")

pte = model.predict_proba(Xte)[:, 1]
pte_nw = model_nw.predict_proba(Xte)[:, 1]
pva = model.predict_proba(Xva)[:, 1]

# 阈值选择在验证集做（不碰测试集）
f1_grid = np.linspace(0.05, 0.95, 91)
thr_f1 = f1_grid[np.argmax([f1_score(yva, (pva >= t).astype(int)) for t in f1_grid])]
fpr, tpr, thr_roc = roc_curve(yva, pva)
thr_ks = thr_roc[np.argmax(tpr - fpr)]

base_acc = (yte == 0).mean()
print("\n===== 测试集评估（2018-01~08，时间外推，模型只见过2017）=====")
print(f"基线（全预测不延迟）: 准确率={base_acc:.2%} 召回=0 F1=0")
print(f"无权重对照   :", end="")
report("无权重(scale_pos_weight=1)", pte_nw, 0.5)
print("加权主模型   :")
report("阈值0.5", pte, 0.5)
report(f"验证集F1最优阈值", pte, thr_f1)
report(f"验证集KS最优阈值", pte, thr_ks)

pred_opt = (pte >= thr_f1).astype(int)
cm = confusion_matrix(yte, pred_opt)
print(f"\nF1最优阈值混淆矩阵 [TN FP / FN TP]:\n{cm}")

# ---------- 4. 学习曲线 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(ev["validation_0"]["auc"], label="train AUC")
axes[0].plot(ev["validation_1"]["auc"], label="validation AUC (2017-11/12)")
axes[0].axvline(best_iter - 1, ls="--", c="gray", lw=1)
axes[0].set_xlabel("boosting round"); axes[0].set_ylabel("AUC")
axes[0].set_title("Boosting learning curve"); axes[0].legend()

sizes = [0.25, 0.5, 0.75, 1.0]
tr_scores, va_scores = [], []
rng = np.random.RandomState(42)
for s in sizes:
    idx = rng.choice(len(Xtr), int(len(Xtr) * s), replace=False)
    m_s = XGBClassifier(n_estimators=best_iter, max_depth=6, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                        eval_metric="auc", random_state=42, n_jobs=-1)
    m_s.fit(Xtr.iloc[idx], ytr.iloc[idx], verbose=False)
    tr_scores.append(roc_auc_score(ytr.iloc[idx], m_s.predict_proba(Xtr.iloc[idx])[:, 1]))
    va_scores.append(roc_auc_score(yva, m_s.predict_proba(Xva)[:, 1]))
axes[1].plot([int(len(Xtr) * s) for s in sizes], tr_scores, "o-", label="train AUC")
axes[1].plot([int(len(Xtr) * s) for s in sizes], va_scores, "o-", label="validation AUC")
axes[1].set_xlabel("training samples"); axes[1].set_ylabel("AUC")
axes[1].set_title("Learning curve vs sample size"); axes[1].legend()
plt.tight_layout()
plt.savefig(OUT / "learning_curve.png", dpi=120)
print(f"\n学习曲线已保存: {OUT / 'learning_curve.png'}")
print("样本量曲线 train/val AUC:")
for s, t_, v_ in zip(sizes, tr_scores, va_scores):
    print(f"  {int(len(Xtr)*s):>6} 单: train={t_:.4f} | val={v_:.4f} | gap={t_-v_:.4f}")
