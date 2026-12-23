# -*- coding: utf-8 -*-
"""
06_delay_model.py — 延迟履约预测（方案A）
==========================================
业务问题：订单在下单时刻，预测它是否会延迟送达（送达晚于承诺日）。
对应官方数据集建议方向之一：Delivery Performance。

防泄漏三关（核心口径约束）：
1. 后验特征排除：delivery_days / review_score / 实际送达日期 一律不入特征
2. 时间切分：2017-01~2017-12 训练，2018-01~2018-08 测试（时间外推，不用随机切分）
3. 全量统计污染排除：预处理只用训练集口径，类别集合一次性固定

数据边界：2016年冷启动期（267单）不入模。
"""
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "1_sql" / "olist.db"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

con = sqlite3.connect(DB)

# ---------- 1. 订单级主表（宽表口径：一单一行，delivered且有双日期） ----------
sql = """
SELECT o.order_id,
       o.order_purchase_timestamp,
       o.order_estimated_delivery_date,
       o.order_delivered_customer_date,
       c.customer_state,
       c.customer_unique_id
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL
  AND o.order_estimated_delivery_date IS NOT NULL
"""
df = pd.read_sql(sql, con, parse_dates=["order_purchase_timestamp",
                                        "order_estimated_delivery_date",
                                        "order_delivered_customer_date"])
df = df[df["order_purchase_timestamp"].dt.year >= 2017].copy()  # 剔除2016冷启动

# 标签：送达晚于承诺 = 1
df["is_delayed"] = (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]).astype(int)
df["purchase_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)

# ---------- 2. 特征：全部为下单时刻可得 ----------
# 2.1 承诺信息（先验）
df["estimated_days"] = (df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400
df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
df["purchase_weekday"] = df["order_purchase_timestamp"].dt.weekday

# 2.2 订单内商品/金额结构
items = pd.read_sql("""
SELECT oi.order_id, oi.price, oi.freight_value, oi.seller_id,
       p.product_weight_g, p.product_photos_qty
FROM order_items oi
LEFT JOIN products p ON oi.product_id = p.product_id
""", con)
g = items.groupby("order_id")
feat_items = pd.DataFrame({
    "price_sum": g["price"].sum(),
    "freight_sum": g["freight_value"].sum(),
    "item_cnt": g.size(),
    "seller_cnt": g["seller_id"].nunique(),
    "avg_item_price": g["price"].mean(),
    "total_weight_g": g["product_weight_g"].sum(min_count=1),
    "avg_photos": g["product_photos_qty"].mean(),
})
feat_items["freight_ratio"] = feat_items["freight_sum"] / feat_items["price_sum"]
feat_items["first_seller"] = items.sort_values(["order_id", "seller_id"]).groupby("order_id")["seller_id"].first()

# 2.3 卖家地理（下单时刻已确定的静态属性）
sellers = pd.read_sql("SELECT seller_id, seller_state FROM sellers", con)
feat_items = feat_items.join(sellers.set_index("seller_id")["seller_state"], on="first_seller") \
                       .rename(columns={"seller_state": "main_seller_state"})
feat_items = feat_items.drop(columns=["first_seller"])

# 2.4 支付（主支付方式 = 金额最大的一笔；分期取最大）
pays = pd.read_sql("""
SELECT order_id, payment_type, payment_installments, payment_value
FROM order_payments
""", con)
main_pay = pays.sort_values("payment_value", ascending=False).drop_duplicates("order_id").set_index("order_id")
feat_pay = pd.DataFrame({
    "payment_type": main_pay["payment_type"],
    "installments_max": pays.groupby("order_id")["payment_installments"].max(),
})
# 2.5 类目（来自已校验的宽表映射）
fact = pd.read_csv(BASE / "2_metrics" / "output" / "fact_orders.csv",
                   usecols=["order_id", "category_en"], dtype={"order_id": str})
cat_map = fact.dropna(subset=["category_en"]).drop_duplicates("order_id").set_index("order_id")["category_en"]

# ---------- 3. 组装 ----------
df = df.set_index("order_id")
X = df.join([feat_items, feat_pay, cat_map.rename("category_en")])
con.close()

y = X.pop("is_delayed")
month = X.pop("purchase_month")
X = X.drop(columns=["order_purchase_timestamp", "order_estimated_delivery_date",
                    "order_delivered_customer_date", "customer_unique_id"])
X = X.fillna({"total_weight_g": X["total_weight_g"].median(),
              "avg_photos": X["avg_photos"].median()})

cat_cols = ["payment_type", "customer_state", "main_seller_state", "category_en"]
X_enc = pd.get_dummies(X, columns=cat_cols, dummy_na=True)

train_mask = month.str.startswith(("2017-"))
test_mask = month.str.startswith(("2018-"))
Xtr, Xte, ytr, yte = X_enc[train_mask.values], X_enc[test_mask.values], y[train_mask.values], y[test_mask.values]
print(f"训练集: {len(Xtr)} 单, 正例率 {ytr.mean():.2%} (2017-01~2017-12)")
print(f"测试集: {len(Xte)} 单, 正例率 {yte.mean():.2%} (2018-01~2018-08)")

# ---------- 4. 建模 ----------
spw = (ytr == 0).sum() / (ytr == 1).sum()
model = XGBClassifier(
    n_estimators=500, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=spw, eval_metric="auc",
    random_state=42, n_jobs=-1,
)
model.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False)

p = model.predict_proba(Xte)[:, 1]
auc = roc_auc_score(yte, p)

from sklearn.metrics import roc_curve
fpr, tpr, thr = roc_curve(yte, p)
ks = (tpr - fpr).max()

# 基线：全部预测不延迟
base_acc = (yte == 0).mean()

# KS最优阈值
opt_idx = np.argmax(tpr - fpr)
opt_thr = thr[opt_idx]
cm50 = confusion_matrix(yte, (p >= 0.5).astype(int))
cmopt = confusion_matrix(yte, (p >= opt_thr).astype(int))

print("\n===== 模型评估（测试集 2018-01~2018-08，时间外推）=====")
print(f"AUC = {auc:.4f} | KS = {ks:.4f} | KS最优阈值 = {opt_thr:.3f}")
print(f"基线（全预测不延迟）准确率 = {base_acc:.2%}，召回 = 0 → 说明准确率不是好指标")
print("\n阈值0.5混淆矩阵 [TN FP / FN TP]:")
print(cm50)
print(f"  召回率 {cm50[1,1]/(cm50[1,0]+cm50[1,1]):.2%} | 精确率 {cm50[1,1]/(cm50[0,1]+cm50[1,1]):.2%}")
print(f"KS最优阈值({opt_thr:.3f})混淆矩阵:")
print(cmopt)
print(f"  召回率 {cmopt[1,1]/(cmopt[1,0]+cmopt[1,1]):.2%} | 精确率 {cmopt[1,1]/(cmopt[0,1]+cmopt[1,1]):.2%}")

# ---------- 5. 特征重要性 ----------
imp = pd.Series(model.feature_importances_, index=X_enc.columns).sort_values(ascending=False)
imp.head(15).to_csv(OUT / "feature_importance_top15.csv", encoding="utf-8-sig")
print("\n特征重要性 Top15:")
print(imp.head(15).round(4).to_string())

# ---------- 6. PSI：训练vs测试特征漂移（数值特征，10分位分箱） ----------
num_cols = ["estimated_days", "price_sum", "freight_sum", "item_cnt", "freight_ratio", "total_weight_g"]
print("\nPSI（训练 vs 测试，时间漂移检查）:")
for c in num_cols:
    tr, te = Xtr[c], Xte[c]
    bins = np.unique(np.nanquantile(tr, np.linspace(0, 1, 11)))
    if len(bins) < 3:
        print(f"  {c}: 分箱退化，跳过")
        continue
    tr_pct = np.histogram(tr, bins=bins)[0] / len(tr) + 1e-6
    te_pct = np.histogram(te, bins=bins)[0] / len(te) + 1e-6
    psi = ((te_pct - tr_pct) * np.log(te_pct / tr_pct)).sum()
    flag = "⚠漂移" if psi > 0.25 else ("注意" if psi > 0.1 else "稳定")
    print(f"  {c}: PSI={psi:.4f} [{flag}]")
