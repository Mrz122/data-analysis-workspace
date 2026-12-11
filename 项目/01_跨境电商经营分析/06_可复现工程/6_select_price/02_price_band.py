# -*- coding: utf-8 -*-
"""
02_price_band.py · 价格带结构与降价保本测算
数据：Olist 公开数据集（data/raw）
口径：delivered + 2017-01 起；价格取 order_items.price（不含运费），运费单列

产出：
  out/03_全局价格带.csv        价格带 × 单量/GMV/运费占比/差评率
  out/04_主力品类价格带.csv      Top8 品类内部的价位分布
  out/05_价格需求弹性.csv       产品级 log-log 回归（控制评分与品类）
  out/06_降价保本测算.csv       不同毛利率下，降价 x% 需要的销量增幅 vs 弹性可带来的增量
  out/07_同款价格稳定性.csv     同一商品跨订单单价变异（中位 CV / P90 / 零变动占比）

重要边界：
  Olist 同一商品的价格几乎不动：出现两次以上的商品里 60% 价格完全不变，
  同款价格变异系数中位数 0.0%、P90 约 9.7%（由 07_同款价格稳定性.csv 实算）。
  价格不动 → 没有时间维度的价格变动可识别，
  因此这里估的是"跨商品的价格—销量关系"（横截面），不是同一商品降价后的因果弹性。
  结论用于判断价格带结构与折扣可行性，不能当作 A/B 实验结论。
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

BANDS = [0, 25, 50, 100, 200, 500, np.inf]
BAND_LABELS = ["0-25", "25-50", "50-100", "100-200", "200-500", "500+"]


def load_fact():
    oi = pd.read_csv(os.path.join(RAW, "olist_order_items_dataset.csv"))
    od = pd.read_csv(os.path.join(RAW, "olist_orders_dataset.csv"))
    pr = pd.read_csv(os.path.join(RAW, "olist_products_dataset.csv"))
    rv = pd.read_csv(os.path.join(RAW, "olist_order_reviews_dataset.csv"))

    od = od[od["order_status"] == "delivered"].copy()
    for c in ["order_purchase_timestamp", "order_delivered_customer_date",
              "order_estimated_delivery_date"]:
        od[c] = pd.to_datetime(od[c], errors="coerce")
    od = od[od["order_purchase_timestamp"] >= START]

    rv["review_creation_date"] = pd.to_datetime(rv["review_creation_date"], errors="coerce")
    rv = (rv.sort_values("review_creation_date")
            .drop_duplicates("order_id", keep="last")[["order_id", "review_score"]])

    f = (oi.merge(od[["order_id", "order_delivered_customer_date", "order_estimated_delivery_date"]],
                  on="order_id", how="inner")
           .merge(pr[["product_id", "product_category_name"]], on="product_id", how="left")
           .merge(rv, on="order_id", how="left"))
    f["product_category_name"] = f["product_category_name"].fillna("unknown")
    f["gmv"] = f["price"] + f["freight_value"]
    f["ontime"] = (f["order_delivered_customer_date"]
                   <= f["order_estimated_delivery_date"]).astype("float")
    f.loc[f["order_delivered_customer_date"].isna(), "ontime"] = np.nan
    f["band"] = pd.cut(f["price"], bins=BANDS, labels=BAND_LABELS, right=False)
    return f


def band_table(f, by=None):
    keys = ["band"] + ([by] if by else [])
    g = f.groupby(keys, observed=True)
    t = pd.DataFrame({
        "units": g.size(),
        "orders": g["order_id"].nunique(),
        "gmv": g["gmv"].sum(),
        "freight": g["freight_value"].sum(),
        "bad_n": g["review_score"].apply(lambda x: (x <= 2).sum()),
        "review_n": g["review_score"].count(),
        "ontime_n": g["ontime"].sum(),
        "ontime_base": g["ontime"].count(),
        "products": g["product_id"].nunique(),
    }).reset_index()
    t["gmv_share"] = t["gmv"] / t["gmv"].sum()
    t["freight_share"] = t["freight"] / t["gmv"]
    t["bad_rate"] = t["bad_n"] / t["review_n"].replace(0, np.nan)
    t["ontime_rate"] = t["ontime_n"] / t["ontime_base"].replace(0, np.nan)
    t["units_per_product"] = t["units"] / t["products"].replace(0, np.nan)
    return t


def ols(y, X):
    """最小二乘 + 经典标准误"""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    dof = max(n - k, 1)
    sigma2 = resid @ resid / dof
    XtX_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(XtX_inv) * sigma2)
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid @ resid) / ss_tot if ss_tot else np.nan
    return beta, se, r2, n


def elasticity(f):
    """产品级：log(销量) ~ log(均价) + 品类固定效应；另跑一版加评分作稳健性对照"""
    p = (f.groupby(["product_id", "product_category_name"], observed=True)
           .agg(units=("price", "size"),
                price=("price", "mean"),
                score=("review_score", "mean"))
           .reset_index())
    p = p[(p["units"] >= 1) & (p["price"] > 0)]
    p["log_units"] = np.log(p["units"])
    p["log_price"] = np.log(p["price"])
    p["score"] = p["score"].fillna(p["score"].median())

    keep = p["product_category_name"].value_counts()
    p = p[p["product_category_name"].isin(keep[keep >= 30].index)].copy()
    dummies = pd.get_dummies(p["product_category_name"], drop_first=True, dtype=float)

    X1 = np.column_stack([np.ones(len(p)), p["log_price"].values, dummies.values])
    b1, se1, r2_1, n = ols(p["log_units"].values, X1)

    X2 = np.column_stack([np.ones(len(p)), p["log_price"].values, p["score"].values, dummies.values])
    b2, se2, r2_2, _ = ols(p["log_units"].values, X2)

    res = pd.DataFrame({
        "模型": ["A. 价格+品类FE", "A. 价格+品类FE", "B. 价格+评分+品类FE", "B. 价格+评分+品类FE"],
        "项": ["log(价格)", "R²", "log(价格)", "平均评分"],
        "系数": [b1[1], r2_1, b2[1], b2[2]],
        "标准误": [se1[1], np.nan, se2[1], se2[2]],
    })
    res["t值"] = res["系数"] / res["标准误"]
    res.attrs["n"] = n

    # 分品类斜率（仅保留商品数 >= 100 的品类）
    rows = []
    for cat, sub in p.groupby("product_category_name", observed=True):
        if len(sub) < 100:
            continue
        Xc = np.column_stack([np.ones(len(sub)), sub["log_price"].values])
        bc, sec, _, _ = ols(sub["log_units"].values, Xc)
        rows.append({"品类": cat, "商品数": len(sub), "弹性": round(bc[1], 3),
                     "标准误": round(sec[1], 3)})
    per_cat = pd.DataFrame(rows).sort_values("弹性")
    return res, b1[1], per_cat


def breakeven(b_hat):
    rows = []
    for m in (0.20, 0.30, 0.40):
        for x in (0.05, 0.10, 0.15, 0.20):
            if x >= m:
                need = np.inf
            else:
                need = x / (m - x) * 100                 # 保本所需销量增幅 %
            implied = -b_hat * x * 100                   # 弹性可带来的销量增幅 %
            rows.append({"毛利率": f"{int(m*100)}%", "降价幅度": f"{int(x*100)}%",
                         "保本所需销量增幅%": (round(need, 1) if np.isfinite(need) else "不可保本"),
                         "弹性可带来增幅%": round(implied, 1),
                         "缺口pp": (round(need - implied, 1) if np.isfinite(need) else "—")})
    return pd.DataFrame(rows)


def price_stability(f):
    """同款价格稳定性：同一 product_id 在不同订单里的单价变异
    用于支撑"Olist 标价刚性、无法用时间维度识别价格效应"这一边界声明"""
    p = (f.groupby("product_id", observed=True)["price"]
           .agg(n="size", mean="mean", std=lambda x: x.std(ddof=0))
           .reset_index())
    p["cv"] = p["std"] / p["mean"]
    multi = p[p["n"] >= 2]
    dev = (f["price"] - f.groupby("product_id")["price"].transform("median")).abs() \
        / f.groupby("product_id")["price"].transform("median")
    rows = [
        ("商品数（2017 起 delivered）", int(len(p))),
        ("出现 2 次及以上的商品数", int(len(multi))),
        ("多件商品占比%", round(len(multi) / len(p) * 100, 2)),
        ("全部商品 CV 中位数%", round(p["cv"].median() * 100, 4)),
        ("多件商品 CV 中位数%", round(multi["cv"].median() * 100, 4)),
        ("多件商品 CV 均值%", round(multi["cv"].mean() * 100, 4)),
        ("多件商品 CV P90%", round(multi["cv"].quantile(0.9) * 100, 4)),
        ("多件商品 CV 最大值%", round(multi["cv"].max() * 100, 2)),
        ("多件商品中价格完全不变的比例%", round((multi["cv"] < 1e-9).mean() * 100, 2)),
        ("多件商品中 CV>1% 的比例%", round((multi["cv"] > 0.01).mean() * 100, 2)),
        ("订单行价格偏离同款中位价>5% 的占比%", round((dev > 0.05).mean() * 100, 3)),
    ]
    return pd.DataFrame(rows, columns=["指标", "数值"])


def main():
    f = load_fact()

    t = band_table(f)
    t = t.round(4)
    t.to_csv(os.path.join(OUT, "03_全局价格带.csv"), index=False, encoding="utf-8-sig")
    print("=== 全局价格带 ===")
    print(t[["band", "units", "gmv", "gmv_share", "freight_share", "bad_rate",
             "units_per_product"]].to_string(index=False))

    top8 = f.groupby("product_category_name", observed=True)["gmv"].sum().nlargest(8).index
    tc = band_table(f[f["product_category_name"].isin(top8)], by="product_category_name")
    tc = tc.round(4)
    tc.to_csv(os.path.join(OUT, "04_主力品类价格带.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 主力品类价格带（前 20 行）===")
    print(tc[["product_category_name", "band", "units", "gmv_share", "freight_share",
              "bad_rate"]].head(20).to_string(index=False))

    res, b, per_cat = elasticity(f)
    res.to_csv(os.path.join(OUT, "05_价格需求弹性.csv"), index=False, encoding="utf-8-sig")
    per_cat.to_csv(os.path.join(OUT, "05b_分品类弹性.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 价格需求弹性（产品级，n=%d）===" % res.attrs.get("n", 0))
    print(res.to_string(index=False))
    print("弹性点估计 b = %.3f" % b)
    print("\n=== 分品类弹性（最敏感/最不敏感各 5 个）===")
    print(pd.concat([per_cat.head(5), per_cat.tail(5)]).to_string(index=False))

    be = breakeven(b)
    be.to_csv(os.path.join(OUT, "06_降价保本测算.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 降价保本测算 ===")
    print(be.to_string(index=False))

    ps = price_stability(f)
    ps["数值"] = ps["数值"].map(lambda v: f"{v:g}")   # 计数不带小数，比率保留有效位
    ps.to_csv(os.path.join(OUT, "07_同款价格稳定性.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 同款价格稳定性（边界证据）===")
    print(ps.to_string(index=False))

    print("\n=== 全局校验 ===")
    print("GMV 合计 %.2f，单量 %d，商品项 %d" % (f["gmv"].sum(), f["order_id"].nunique(), len(f)))


if __name__ == "__main__":
    main()
