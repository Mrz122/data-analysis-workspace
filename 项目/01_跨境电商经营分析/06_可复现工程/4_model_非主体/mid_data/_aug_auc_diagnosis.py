# -*- coding: utf-8 -*-
"""_aug_auc_diagnosis.py — 诊断2018-08月度AUC=0.5352偏低的原因（一次性脚本，不进主线）"""
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent.parent
DB = BASE / "1_sql" / "olist.db"
con = sqlite3.connect(DB)

raw = pd.read_sql("""
SELECT order_id, order_status, order_purchase_timestamp AS pt,
       order_estimated_delivery_date AS eta, order_delivered_customer_date AS dl
FROM orders
""", con, parse_dates=["pt", "eta", "dl"])

print("=== 0. 数据边界 ===")
print("raw purchase max:", raw["pt"].max(), "| delivered max:", raw["dl"].max())
print("raw status counts (2018-08 purchases):")
aug_raw = raw[raw["pt"].dt.to_period("M") == "2018-08"]
print(aug_raw["order_status"].value_counts().to_string())

df = raw[raw["order_status"] == "delivered"].copy()
df = df[df["dl"].notna() & df["eta"].notna()]
df = df[df["pt"] >= "2017-01-01"].copy()
df["y"] = (df["dl"] > df["eta"]).astype(int)
df["dur"] = (df["dl"] - df["pt"]).dt.total_seconds() / 86400
df["est"] = (df["eta"] - df["pt"]).dt.total_seconds() / 86400
df = df[(df["est"] > 0) & (df["est"] <= 90)]

print("\n=== 1. 测试段各月：样本量/正例率/时长结构 ===")
t = df[df["pt"] >= "2018-05-01"].copy()
t["mo"] = t["pt"].dt.to_period("M").astype(str)
g = t.groupby("mo").agg(n=("y", "size"), pos_rate=("y", "mean"),
                        dur_med=("dur", "median"), dur_p90=("dur", lambda s: s.quantile(0.9)),
                        est_med=("est", "median"), est_p90=("est", lambda s: s.quantile(0.9)))
print(g.round(3).to_string())

print("\n=== 2. 8月按周拆解（censoring深度） ===")
a = t[t["mo"] == "2018-08"].copy()
a["wk"] = a["pt"].dt.isocalendar().week.astype(int)
gw = a.groupby("wk").agg(n=("y", "size"), pos_rate=("y", "mean"), dur_med=("dur", "median"),
                         est_med=("est", "median"), dl_min=("dl", "min"), dl_max=("dl", "max"))
print(gw.round(3).to_string())

print("\n=== 3. 8月已妥投订单的送达月份分布（标签成熟度） ===")
print(a["dl"].dt.to_period("M").value_counts().sort_index().to_string())
print("8月订单按送达月分的正例率:")
print(a.groupby(a["dl"].dt.to_period("M").astype(str))["y"].agg(["size", "mean"]).round(3).to_string())

print("\n=== 4. 参照：5-7月同样有 late-arrival 问题吗（每月最后两周妥投占比） ===")
for mo in ["2018-05", "2018-06", "2018-07", "2018-08"]:
    sub = t[t["mo"] == mo]
    late = sub[sub["pt"] >= (pd.Period(mo).end_time.normalize() - pd.Timedelta(days=13))]
    print(f"{mo}: 月内最后两周购买占当月 {len(late)/len(sub):.1%}，其正例率 {late['y'].mean():.2%}，dur中位 {late['dur'].median():.1f}天")

print("\n=== 5. 高风险特征（eta承诺窗口）在8月的分布漂移 ===")
print("训练段(2017-01~2018-01) est 分位数:",
      df[df["pt"] < "2018-02-01"]["est"].quantile([0.5, 0.9]).round(1).tolist())
print("8月 est 分位数:", a["est"].quantile([0.5, 0.9]).round(1).tolist())
print("8月 est>25天(长窗口=高风险)占比:", f"{(a['est'] > 25).mean():.1%}",
      "| 5-7月:", f"{(t[t['mo'] != '2018-08']['est'] > 25).mean():.1%}")

print("\n=== 6. est单特征月度AUC（主信号衰减检验，风险方向=-est，>0.5=信号存活） ===")
from sklearn.metrics import roc_auc_score
d2 = df.copy()
d2["mo2"] = d2["pt"].dt.to_period("M").astype(str)
sel = d2[d2["mo2"].isin(["2017-10", "2017-11", "2017-12", "2018-01",
                         "2018-05", "2018-06", "2018-07", "2018-08"])]
for mo, sub in sel.groupby("mo2"):
    if sub["y"].nunique() < 2:
        continue
    auc_risk = roc_auc_score(sub["y"], -sub["est"])
    print(f"{mo}: n={len(sub):5d} pos={sub['y'].mean():.1%} AUC(-est)={auc_risk:.4f}")

print("\n=== 7. 分段汇总对照 ===")
tr = d2[d2["pt"] < "2018-02-01"]
va = d2[(d2["pt"] >= "2018-02-01") & (d2["pt"] < "2018-05-01")]
print(f"训练段整体(2017-01~2018-01): n={len(tr)} AUC(-est)={roc_auc_score(tr['y'], -tr['est']):.4f}")
print(f"验证段整体(2018-02~04):      n={len(va)} AUC(-est)={roc_auc_score(va['y'], -va['est']):.4f}")
print("参照: 模型月度AUC 2018-08 = 0.5352（18版实测）")

print("\n=== 8. 8月逐周AUC(-est)（区分截断伪信号 vs 真实结构） ===")
for wk, sub in a.groupby("wk"):
    if sub["y"].nunique() < 2:
        continue
    print(f"wk{wk}: n={len(sub):5d} pos={sub['y'].mean():.1%} "
          f"AUC(-est)={roc_auc_score(sub['y'], -sub['est']):.4f} dur_p95={sub['dur'].quantile(0.95):.1f}天")

print("\n=== 9. raw周购买量（8~10月，判断月末塌陷来源） ===")
r = raw[raw["pt"] >= "2018-08-01"].copy()
r["wk"] = r["pt"].dt.isocalendar().week.astype(int)
gr = r.groupby("wk").agg(all=("order_id", "size"),
                         delivered=("order_status", lambda s: int((s == "delivered").sum())))
print(gr.to_string())

con.close()
