# -*- coding: utf-8 -*-
"""
11_lr_upgrade.py — LR主模型升级：特征工程+L1筛选+时序CV+树模型归因
====================================================================
四问四实验（全程 class_weight='balanced' / scale_pos_weight 加权不撤）：
  Q1 树为何输给LR？→ XGB加验证集早停（归因过拟合 vs 加性结构）
                     + LR显式条件特征（树的独占信息能否被特征工程转移）
  Q2 共线性处理？  → 数值特征相关矩阵诊断，判断正则化吸收 vs 手动删
  Q3 特征140→N？   → L1嵌入式选择，每折内独立选择（选择只见该折训练段，无泄漏）
  Q4 效果优化？    → 卖家近90天历史延迟率（历史单须在预测时点前已妥投——右删失防泄漏）
                     + 州×品类运费异常z值 + log1p偏态变换
时序扩展窗口CV：fold = (2017-01~k训练, 第k+1月验证)，k=5..9，共5折；
最终模型全训练段(01-10)拟合 → 验证段(11-12)选阈值 → 测试段(2018)一次性评估。
"""
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve, f1_score, precision_score,
                             recall_score, average_precision_score)
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "1_sql" / "olist.db"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# ---------- 1. 数据准备（与08同口径） ----------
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
con.close()

df = df.set_index("order_id")
X = df.join([feat_items, feat_pay, cat_map.rename("category_en")])
y = X.pop("is_delayed").astype(int)
month = X.pop("purchase_month")
X = X.drop(columns=["order_purchase_timestamp", "order_estimated_delivery_date",
                    "order_delivered_customer_date", "customer_unique_id"])
X = X[(X["estimated_days"] > 0) & (X["estimated_days"] <= 90) & (X["price_sum"] > 0)]
y, month = y.loc[X.index], month.loc[X.index]

med = X.loc[m_tr := month.str.startswith(("2017-01", "2017-02", "2017-03", "2017-04", "2017-05",
                                          "2017-06", "2017-07", "2017-08", "2017-09", "2017-10")),
            ["total_weight_g", "avg_photos"]].median()
X = X.fillna({"total_weight_g": med["total_weight_g"], "avg_photos": med["avg_photos"]})
for c in ["price_sum", "freight_sum", "total_weight_g", "freight_ratio", "avg_item_price"]:
    lo, hi = X.loc[m_tr, c].quantile([0.01, 0.99])
    X[c] = X[c].clip(lo, hi)

# ---------- 2. 新特征（全部仅用训练段fit，防泄漏三关） ----------
# 2a. log1p偏态变换（无参数变换，无fit无泄漏）
for c in ["price_sum", "freight_sum", "total_weight_g", "avg_item_price"]:
    X[c] = np.log1p(X[c])

# 2b. 州×品类运费异常z值：把"州内运费异常"的条件信息显式交给线性模型
key = X["customer_state"].astype(str) + "|" + X["category_en"].astype(str)
med_map = X.loc[m_tr].assign(k=key[m_tr]).groupby("k")["freight_sum"].median()
q1 = X.loc[m_tr].assign(k=key[m_tr]).groupby("k")["freight_sum"].quantile(0.25)
q3 = X.loc[m_tr].assign(k=key[m_tr]).groupby("k")["freight_sum"].quantile(0.75)
iqr_map = (q3 - q1)
z = (X["freight_sum"] - key.map(med_map)) / key.map(iqr_map).clip(lower=0.5)
X["freight_zstatecat"] = z.clip(-5, 5).fillna(0)

# 2c. 卖家近90天历史延迟率：历史单必须在该单下单前已妥投（t时刻信息已定，防右删失泄漏）
base = pd.DataFrame({
    "order_id": df.index, "seller": seller_map.reindex(df.index).values,
    "t": df["order_purchase_timestamp"].values,
    "delivered": df["order_delivered_customer_date"].values,
})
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
print(f"[新特征] freight_zstatecat / seller_hist_delay90 / seller_hist_cnt90 完成；"
      f"无历史订单 {int((X.index.map(grp90['cnt']).isna()).sum())} 单用训练段全局延迟率 {global_delay:.2%} 填充")

NUM_COLS = ["estimated_days", "purchase_hour", "purchase_weekday", "price_sum", "freight_sum",
            "item_cnt", "seller_cnt", "avg_item_price", "total_weight_g", "avg_photos",
            "freight_ratio", "installments_max",
            "freight_zstatecat", "seller_hist_delay90", "seller_hist_cnt90"]
CAT_COLS = ["payment_type", "customer_state", "main_seller_state", "category_en"]
m_va = month.str.startswith(("2017-11", "2017-12"))
m_te = month.str.startswith("2018")
X_enc = pd.get_dummies(X, columns=CAT_COLS, dummy_na=True)
Xtr, ytr = X_enc[m_tr.values], y[m_tr.values]
Xva, yva = X_enc[m_va.values], y[m_va.values]
Xte, yte = X_enc[m_te.values], y[m_te.values]
scaler = StandardScaler().fit(Xtr.loc[:, NUM_COLS])
for part in (Xtr, Xva, Xte):
    part.loc[:, NUM_COLS] = scaler.transform(part.loc[:, NUM_COLS])
print(f"特征总数: {Xtr.shape[1]}（数值 {len(NUM_COLS)} + 独热 {Xtr.shape[1] - len(NUM_COLS)}）")

# ---------- 3. 共线性诊断 ----------
print("\n===== Q2 共线性诊断（数值特征 Pearson，训练段）=====")
corr = Xtr[NUM_COLS].corr()
seen = set()
for i, a in enumerate(NUM_COLS):
    for b in NUM_COLS[i + 1:]:
        if abs(corr.loc[a, b]) > 0.6:
            print(f"  {a:<22} x {b:<22} r={corr.loc[a, b]:+.3f}")
            seen.add(a)
if not seen:
    print("  无|r|>0.6的对")

# ---------- 4. 时序扩展窗口CV：全特征 vs L1子集（每折内独立选择） ----------
month_arr = month[m_tr.values]
months_sorted = sorted(month_arr.unique())
fold_results = []
print("\n===== Q3 时序扩展窗口CV（5折，L1每折内独立选择；验证月取自训练段内部，11-12月保持独立）=====")
for k in range(5, 10):
    tr_mask = month_arr.isin(months_sorted[:k]).values
    va_mask = (month_arr == months_sorted[k]).values
    Xf_tr, yf_tr = Xtr[tr_mask], ytr[tr_mask]
    Xf_va, yf_va = Xtr[va_mask], ytr[va_mask]
    l1 = LogisticRegression(penalty="l1", C=0.1, solver="liblinear",
                            class_weight="balanced", max_iter=3000)
    l1.fit(Xf_tr, yf_tr)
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

# ---------- 5. 最终模型（全训练段 → 验证段选阈值 → 测试段一次评估） ----------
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

# ---------- 6. XGB早停对照（Q1归因） ----------
print("\n===== Q1 XGB加验证集早停（2000轮上限）=====")
xgb_es = XGBClassifier(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.8, scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum(),
                       eval_metric="auc", early_stopping_rounds=50, random_state=42, n_jobs=-1)
xgb_es.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
auc_xgb_es = roc_auc_score(yte, xgb_es.predict_proba(Xte)[:, 1])
print(f"  XGB+早停(最优轮次{xgb_es.best_iteration})     测试AUC={auc_xgb_es:.4f}   "
      f"[历史对照: XGB无早停0.6284 / LR全特征旧版0.6389]")

# ---------- 7. 单特征诊断：卖家历史延迟率的独立贡献 ----------
print("\n===== 卖家历史特征单组贡献 =====")
m_h = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xtr[["seller_hist_delay90"]], ytr)
print(f"  seller_hist_delay90 单特征AUC="
      f"{roc_auc_score(yte, m_h.predict_proba(Xte[['seller_hist_delay90']])[:, 1]):.4f}")

# ---------- 8. 结论汇总 ----------
print("\n===== 结论 =====")
print(f"1. L1筛选: {Xtr.shape[1]}列 -> {len(sel_full)}列, CV五折子集均值{fa['auc_subset'].mean():.4f} "
      f"vs 全特征{fa['auc_full'].mean():.4f}")
print(f"2. 最终LR-L1测试AUC={auc_final:.4f} (全特征{auc_allf:.4f}, XGB+早停{auc_xgb_es:.4f})")
print(f"3. 树输给的归因: 早停后XGB={auc_xgb_es:.4f} vs LR={auc_final:.4f}")
fa.to_csv(OUT / "cv_results.csv", index=False, encoding="utf-8-sig")
pd.Series(sel_full, name="selected_feature").to_csv(OUT / "l1_selected_features.csv",
                                                    index=False, encoding="utf-8-sig")
print(f"已保存: {OUT / 'cv_results.csv'}, {OUT / 'l1_selected_features.csv'}")
