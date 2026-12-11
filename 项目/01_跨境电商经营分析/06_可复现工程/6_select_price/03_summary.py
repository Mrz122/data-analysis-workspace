# -*- coding: utf-8 -*-
"""03_summary.py · 生成写报告要用的汇总数字（只读，不改动上游数据）"""
import os, sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
OUT = os.path.join(HERE, "out")

oi = pd.read_csv(os.path.join(RAW, "olist_order_items_dataset.csv"))
od = pd.read_csv(os.path.join(RAW, "olist_orders_dataset.csv"))
pr = pd.read_csv(os.path.join(RAW, "olist_products_dataset.csv"))
rv = pd.read_csv(os.path.join(RAW, "olist_order_reviews_dataset.csv"))

od = od[od["order_status"] == "delivered"].copy()
od["order_purchase_timestamp"] = pd.to_datetime(od["order_purchase_timestamp"], errors="coerce")
od = od[od["order_purchase_timestamp"] >= "2017-01-01"]
rv["review_creation_date"] = pd.to_datetime(rv["review_creation_date"], errors="coerce")
rv = rv.sort_values("review_creation_date").drop_duplicates("order_id", keep="last")[["order_id", "review_score"]]

f = (oi.merge(od[["order_id", "order_purchase_timestamp"]], on="order_id")
       .merge(pr[["product_id", "product_category_name"]], on="product_id", how="left")
       .merge(rv, on="order_id", how="left"))
f["product_category_name"] = f["product_category_name"].fillna("unknown")
f["gmv"] = f["price"] + f["freight_value"]
t = f["order_purchase_timestamp"]

print("== 平台同比 ==")
a = f[(t >= "2017-01-01") & (t < "2017-09-01")]["gmv"].sum()
b = f[(t >= "2018-01-01") & (t < "2018-09-01")]["gmv"].sum()
print("2017H1 %.0f  2018H1 %.0f  同比 %+.1f%%" % (a, b, (b/a-1)*100))

print("\n== 低价段（<50 BRL，商品价）==")
low = f[f["price"] < 50]
print("单量 %d (%.1f%%)  GMV %.0f (%.1f%%)  运费/该段GMV %.1f%%" % (
    len(low), len(low)/len(f)*100, low["gmv"].sum(), low["gmv"].sum()/f["gmv"].sum()*100,
    low["freight_value"].sum()/low["gmv"].sum()*100))
print("全站运费/GMV %.1f%%" % (f["freight_value"].sum()/f["gmv"].sum()*100))

print("\n== 品类集中度 ==")
cg = f.groupby("product_category_name")["gmv"].sum().sort_values(ascending=False)
print("Top5 合计 %.1f%%" % (cg.head(5).sum()/cg.sum()*100))
print(cg.head(5).round(0).to_string())

print("\n== 打分卡分组 ==")
sc = pd.read_csv(os.path.join(OUT, "01_品类打分卡.csv"), index_col=0)
g = sc.groupby("建议").agg(品类数=("gmv", "size"), GMV=("gmv", "sum"))
g["GMV占比%"] = (g["GMV"]/sc["gmv"].sum()*100).round(1)
print(g.round(0).to_string())

print("\n== 各建议组代表品类 ==")
for k, sub in sc.groupby("建议"):
    print(" ", k, ":", ", ".join(sub.nlargest(4, "gmv").index.tolist()))

print("\n== 主力品类甜点价格带（50-200 BRL 的 GMV 份额）==")
pb = pd.read_csv(os.path.join(OUT, "04_主力品类价格带.csv"))
piv = pb.pivot_table(index="product_category_name", columns="band", values="gmv_share", aggfunc="sum").fillna(0)
piv["50-200合计"] = piv.get("50-100", 0) + piv.get("100-200", 0)
print((piv["50-200合计"]*100).round(1).sort_values(ascending=False).to_string())

print("\n== 差评率 vs 价格带（是否价格驱动）==")
pb2 = pd.read_csv(os.path.join(OUT, "03_全局价格带.csv"))
print(pb2[["band", "bad_rate", "freight_share", "units_per_product"]].to_string(index=False))
