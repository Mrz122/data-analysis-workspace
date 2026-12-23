# -*- coding: utf-8 -*-
"""
08_imbalance_experiments.py — 延迟预测最终模型（A方案：scale_pos_weight）
====================================================================
类不平衡三方案对照的完整分析记录见 05_建模附录/监控与统计检验复盘.md 问题 22–25：
  代价加权AUC 0.6284 > focal loss 0.6005 > 难例重训0.5557
  → 表格+XGBoost场景 scale_pos_weight 为落地方案：focal loss与boosting内生
    梯度衰减机制重复；完全丢弃易分样本的难例重训破坏先验校准。

本脚本职责：
  1. 特征清单与数量（独热后总数）
  2. 数据泄漏自检：逐特征"下单时刻可得"口径审查 + 硬断言 + 打乱标签实证
  3. 评估：AUC / PR-AUC / KS / F1 / 精确率 / 召回率 / lift@Top10%
  4. XGBoost特征重要性Top10（gain）

实验设计：三段切分（2017-01~10训练 / 2017-11~12验证 / 2018测试），
阈值在验证集选F1最优，测试集只评估一次。
"""
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, roc_curve, f1_score, precision_score,
                             recall_score, average_precision_score)
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "1_sql" / "olist.db"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# ---------- 1. 数据准备（与07同口径） ----------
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

print(f"特征总数（独热后）: {Xtr.shape[1]} = 数值特征 {len(NUM_COLS)} + 独热特征 {Xtr.shape[1] - len(NUM_COLS)}")
print(f"训练 {len(Xtr)}（正例率 {ytr.mean():.2%}）| 验证 {len(Xva)}（{yva.mean():.2%}）| 测试 {len(Xte)}（{yte.mean():.2%}）")

# ---------- 2. 数据泄漏自检 ----------
# 2a. 口径审查：预测时点=订单创建（标签在妥投后才产生），逐特征确认"下单时刻可得"
AUDIT = [
    ("estimated_days / purchase_hour / purchase_weekday", "承诺送达日与下单时间结算页已知"),
    ("price_sum / freight_sum / item_cnt / seller_cnt / avg_item_price", "购物车内容，下单已知"),
    ("total_weight_g / avg_photos / freight_ratio", "商品属性+运费报价，下单已知"),
    ("payment_type / installments_max", "支付确认时确定（紧随下单），全表最宽松的一条"),
    ("customer_state / main_seller_state / category_en", "买家地址/卖家/商品类目，下单已知"),
    ("已排除", "订单ID类标识（order_id/customer_unique_id）、全部后验时间字段"),
]
print("\n===== 泄漏自检 =====")
print("[口径] 预测时点=订单创建，标签在妥投后才产生；逐特征审查：")
for k, v in AUDIT:
    print(f"  {k:<62} {v}")

# 2b. 硬断言：标签与后验字段不得进入特征矩阵
FORBIDDEN = ["is_delayed", "delivery_days", "review_score",
             "order_delivered_customer_date", "order_estimated_delivery_date",
             "order_purchase_timestamp", "review_creation_date", "review_answer_timestamp"]
leaked = [c for c in FORBIDDEN if c in Xtr.columns]
leaked += list(Xtr.columns[Xtr.columns.str.contains("deliver|review|delayed")])
assert not leaked, f"发现疑似泄漏列: {leaked}"
print("[断言] 特征矩阵中无标签列、无delivered/review类后验字段 —— 通过")

# 2c. 结构性保证（由代码构造保证）：中位数填充/winsorize分位/StandardScaler仅在训练段fit；
#     按月份时间外推切分（非随机切分）；阈值仅在验证集选；测试集只评估一次
print("[结构] 预处理仅训练段fit + 时间外推切分 + 阈值仅验证集选 —— 由构造保证")

# 2d. 实证检验：打乱标签重训，AUC应≈0.5（说明增益来自真实特征-标签关系，非管道bug）
print("[实证] 打乱标签重训（管道完整性检验）...")
ysw = ytr.sample(frac=1.0, random_state=0).values
m_null = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="auc",
                       random_state=42, n_jobs=-1)
m_null.fit(Xtr, ysw, verbose=False)
auc_null = roc_auc_score(yva, m_null.predict_proba(Xva)[:, 1])
print(f"  打乱标签后验证AUC={auc_null:.4f}（≈0.5即通过）")
assert abs(auc_null - 0.5) < 0.03, f"打乱标签AUC={auc_null:.4f}偏离0.5，疑似泄漏或管道bug"

# ---------- 3. 最终模型 ----------
print("\n训练最终模型（scale_pos_weight代价加权）...")
model = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, scale_pos_weight=spw, importance_type="gain",
                      eval_metric="auc", random_state=42, n_jobs=-1)
model.fit(Xtr, ytr, verbose=False)

# ---------- 4. 统一评估 ----------
pva = model.predict_proba(Xva)[:, 1]
pte = model.predict_proba(Xte)[:, 1]
grid = np.linspace(0.05, 0.95, 91)
thr = grid[np.argmax([f1_score(yva, (pva >= t).astype(int)) for t in grid])]
pred = (pte >= thr).astype(int)
auc = roc_auc_score(yte, pte)
pr_auc = average_precision_score(yte, pte)
fpr, tpr, _ = roc_curve(yte, pte)
ks = float((tpr - fpr).max())
f1, prec, rec = f1_score(yte, pred), precision_score(yte, pred), recall_score(yte, pred)
base_rate = yte.mean()
k = max(int(len(pte) * 0.1), 1)
top_hits = yte.values[np.argsort(-pte)[:k]].mean()

print(f"\n===== 测试集评估（阈值={thr:.2f}，验证集F1最优）=====")
print(f"AUC={auc:.4f} | PR-AUC={pr_auc:.4f}（基线=正例率{base_rate:.4f}，提升{pr_auc / base_rate:.2f}x） | KS={ks:.4f}")
print(f"F1={f1:.4f} | 精确率={prec:.4f} | 召回率={rec:.4f}")
print(f"业务视角 lift@Top10%: 风险分最高的10%订单中延迟占比 {top_hits:.1%}，"
      f"是随机基线({base_rate:.1%})的 {top_hits / base_rate:.2f}x")

# ---------- 5. 特征重要性Top10（gain） ----------
imp = pd.Series(model.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
top10 = imp.head(10)
print("\n===== 特征重要性Top10（原始列粒度，gain占比）=====")
for i, (name, v) in enumerate(top10.items(), 1):
    print(f"{i:>2}. {name:<40} gain占比 {v / imp.sum():.1%}")
print("注：gain口径对高基数独热变量有已知偏差（各州/品类列被拆散计票），需看下方分组聚合视图")

def group_of(col):
    for p in ["customer_state", "main_seller_state", "category_en", "payment_type"]:
        if col.startswith(p + "_"):
            return p
    return col

grp = imp.groupby(pd.Series(imp.index, index=imp.index).map(group_of)).sum().sort_values(ascending=False)
print("\n===== 分组聚合视图（原始特征粒度，gain占比）=====")
for i, (name, v) in enumerate(grp.head(12).items(), 1):
    print(f"{i:>2}. {name:<40} gain占比 {v / imp.sum():.1%}")
imp.rename("gain_share").to_csv(OUT / "feature_importance_top10.csv", encoding="utf-8-sig")
print(f"\n已保存全部140列重要性: {OUT / 'feature_importance_top10.csv'}")
