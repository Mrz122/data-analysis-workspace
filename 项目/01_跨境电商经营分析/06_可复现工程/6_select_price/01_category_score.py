# -*- coding: utf-8 -*-
"""
01_category_score.py · 品类选品打分卡
数据：Olist 公开数据集（data/raw）
口径：order_status='delivered'，下单时间 >= 2017-01-01（与项目主口径一致）
输出：out/01_品类打分卡.csv、out/02_品类打分卡_长表.csv

打分维度（权重可调，见 WEIGHTS）：
  规模 0.25  log(GMV)
  增长 0.25  2018-01~08 GMV / 2017-01~08 GMV - 1
  盈利 0.20  客单价 z 与 (1-运费占比) z 的均值
  口碑 0.20  平均评分 z 与 (1-差评率) z 的均值
  履约 0.10  准时率 z
所有维度先做 1%/99% 缩尾，再 z-score；最终分数转成 0-100 百分位，便于跨期比较。
"""
import os
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

START = pd.Timestamp("2017-01-01")
MIN_ORDERS = 300          # 样本太小的品类不参与打分（统计不稳）
WEIGHTS = {"scale": 0.25, "growth": 0.25, "profit": 0.20, "voice": 0.20, "fulfil": 0.10}


def load():
    oi = pd.read_csv(os.path.join(RAW, "olist_order_items_dataset.csv"))
    od = pd.read_csv(os.path.join(RAW, "olist_orders_dataset.csv"))
    pr = pd.read_csv(os.path.join(RAW, "olist_products_dataset.csv"))
    rv = pd.read_csv(os.path.join(RAW, "olist_order_reviews_dataset.csv"))
    return oi, od, pr, rv


def build_fact(oi, od, pr, rv):
    od = od[od["order_status"] == "delivered"].copy()
    for c in ["order_purchase_timestamp", "order_delivered_customer_date",
              "order_estimated_delivery_date"]:
        od[c] = pd.to_datetime(od[c], errors="coerce")
    od = od[od["order_purchase_timestamp"] >= START]

    # 一单多评价取最新一条
    rv["review_creation_date"] = pd.to_datetime(rv["review_creation_date"], errors="coerce")
    rv = (rv.sort_values("review_creation_date")
            .drop_duplicates("order_id", keep="last")[["order_id", "review_score"]])

    fact = (oi.merge(od[["order_id", "order_purchase_timestamp",
                         "order_delivered_customer_date", "order_estimated_delivery_date"]],
                     on="order_id", how="inner")
              .merge(pr[["product_id", "product_category_name"]], on="product_id", how="left")
              .merge(rv, on="order_id", how="left"))
    fact["product_category_name"] = fact["product_category_name"].fillna("unknown")
    fact["gmv"] = fact["price"] + fact["freight_value"]
    fact["ontime"] = (fact["order_delivered_customer_date"]
                      <= fact["order_estimated_delivery_date"]).astype("float")
    fact.loc[fact["order_delivered_customer_date"].isna(), "ontime"] = np.nan
    return fact


def winsor_z(s, lo=0.01, hi=0.99):
    s = s.astype(float)
    ql, qh = s.quantile(lo), s.quantile(hi)
    s = s.clip(ql, qh)
    sd = s.std(ddof=0)
    return (s - s.mean()) / (sd if sd else 1.0)


def main():
    fact = build_fact(*load())

    g = fact.groupby("product_category_name")
    cat = pd.DataFrame({
        "gmv": g["gmv"].sum(),
        "orders": g["order_id"].nunique(),
        "items": g["gmv"].size,
        "freight": g["freight_value"].sum(),
        "products": g["product_id"].nunique(),
        "avg_score": g["review_score"].mean(),
        "review_n": g["review_score"].count(),
        "bad_n": g["review_score"].apply(lambda x: (x <= 2).sum()),
        "ontime_n": g["ontime"].sum(),
        "ontime_base": g["ontime"].count(),
    })
    cat["aov"] = cat["gmv"] / cat["orders"]
    cat["freight_share"] = cat["freight"] / cat["gmv"]
    cat["bad_rate"] = cat["bad_n"] / cat["review_n"].replace(0, np.nan)
    cat["ontime_rate"] = cat["ontime_n"] / cat["ontime_base"].replace(0, np.nan)
    cat["gmv_per_product"] = cat["gmv"] / cat["products"]

    # 同比：2018-01~08 vs 2017-01~08
    f = fact[fact["order_purchase_timestamp"] >= pd.Timestamp("2017-01-01")]
    cur = f[(f["order_purchase_timestamp"] >= "2018-01-01") &
            (f["order_purchase_timestamp"] < "2018-09-01")].groupby("product_category_name")["gmv"].sum()
    pre = f[(f["order_purchase_timestamp"] >= "2017-01-01") &
            (f["order_purchase_timestamp"] < "2017-09-01")].groupby("product_category_name")["gmv"].sum()
    cat["gmv_2018h1"] = cur.reindex(cat.index).fillna(0)
    cat["gmv_2017h1"] = pre.reindex(cat.index).fillna(0)
    # 基数保护：2017 上半年 GMV 不足 1 万 BRL（约 60 单）的品类，同比会被小基数放大，
    # 不参与增长打分，单独标记为"新品类/基数不足"
    base_ok = cat["gmv_2017h1"] >= 10000
    cat["yoy"] = np.where(base_ok, cat["gmv_2018h1"] / cat["gmv_2017h1"] - 1, np.nan)
    cat["growth_flag"] = np.where(base_ok, "", "新品类/基数不足")

    # 只保留样本足够的品类（unknown 不是业务品类，剔除）
    sc = cat[(cat["orders"] >= MIN_ORDERS) & (cat.index != "unknown")].copy()

    sc["z_scale"] = winsor_z(np.log(sc["gmv"]))
    yoy_c = sc["yoy"].clip(-0.8, 3.0)
    sc["z_growth"] = winsor_z(yoy_c.fillna(yoy_c.median()))
    sc["z_profit"] = (winsor_z(sc["aov"]) + winsor_z(-sc["freight_share"])) / 2
    sc["z_voice"] = (winsor_z(sc["avg_score"]) + winsor_z(-sc["bad_rate"].fillna(sc["bad_rate"].median()))) / 2
    sc["z_fulfil"] = winsor_z(sc["ontime_rate"].fillna(sc["ontime_rate"].median()))

    sc["score_raw"] = (WEIGHTS["scale"] * sc["z_scale"] +
                       WEIGHTS["growth"] * sc["z_growth"] +
                       WEIGHTS["profit"] * sc["z_profit"] +
                       WEIGHTS["voice"] * sc["z_voice"] +
                       WEIGHTS["fulfil"] * sc["z_fulfil"])
    sc["score"] = (sc["score_raw"].rank(pct=True) * 100).round(1)

    # 四象限：增长 vs 口碑（按中位数切；增长用缩尾后的值，新品类按中位数处理）
    sc["yoy_c"] = yoy_c
    g_med, v_med = sc["yoy_c"].median(), sc["bad_rate"].median()
    def quadrant(r):
        hi_g = r["yoy_c"] >= g_med
        good_v = r["bad_rate"] <= v_med
        if hi_g and good_v:
            return "加投放"
        if hi_g and not good_v:
            return "先治履约口碑"
        if (not hi_g) and good_v:
            return "提客单/交叉销售"
        return "收缩或重谈供应链"
    sc["建议"] = sc.apply(quadrant, axis=1)

    cols = ["orders", "gmv", "aov", "yoy", "growth_flag", "freight_share", "avg_score",
            "bad_rate", "ontime_rate", "products", "gmv_per_product", "score", "建议"]
    out = sc.sort_values("score", ascending=False)[cols].round(4)
    out.index.name = "品类"
    out.to_csv(os.path.join(OUT, "01_品类打分卡.csv"), encoding="utf-8-sig")

    # 维度明细长表，便于逐项核查与解释
    dims = sc[["z_scale", "z_growth", "z_profit", "z_voice", "z_fulfil", "score_raw", "score"]].round(4)
    dims.to_csv(os.path.join(OUT, "02_品类打分卡_维度明细.csv"), encoding="utf-8-sig")

    print("参与打分品类数:", len(sc), " 全部品类:", len(cat))
    print("\nTop 10 (score):")
    print(out.head(10).to_string())
    print("\nBottom 8:")
    print(out.tail(8).to_string())
    print("\n建议分布:")
    print(out["建议"].value_counts().to_string())
    print("\n总分口径校验: GMV 合计 = %.2f" % sc["gmv"].sum())


if __name__ == "__main__":
    main()
