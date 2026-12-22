# -*- coding: utf-8 -*-
"""S3 RFM 分群 + 结构交叉 + 复购节奏，产出 out/03_RFM.json"""
import os, json
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
_ROOT = os.path.dirname(os.path.dirname(PROJ))
RAW = os.environ.get("OLIST_DATA_DIR") or os.path.join(
    _ROOT, "项目", "01_跨境电商经营分析", "06_可复现工程", "data", "raw")
DATA = os.path.join(PROJ, "data")
OUT = os.path.join(PROJ, "out")
SNAP = pd.Timestamp("2018-09-01")

cf = pd.read_parquet(os.path.join(DATA, "customers_fact.parquet"))
od = pd.read_parquet(os.path.join(DATA, "orders_fact.parquet"))
R = {}

R["n_customers"] = int(len(cf))
# 频次分布全量落盘，避免截断后"≥3 单 / ≥5 单"人数被少数长尾客户影响
R["f_dist"] = {str(int(k)): int(v) for k, v in cf["frequency"].value_counts().sort_index().items()}
R["f_dist_ge"] = {"3": int((cf["frequency"] >= 3).sum()), "5": int((cf["frequency"] >= 5).sum())}
R["items_dist"] = {"1": int((cf["items"] <= 1).sum()), "2": int((cf["items"] == 2).sum()),
                   "3-5": int(cf["items"].between(3, 5).sum()), "6+": int((cf["items"] >= 6).sum())}
R["r_dist"] = {q: float(round(cf["recency_days"].quantile(q), 0)) for q in [0.1, 0.25, 0.5, 0.75, 0.9]}
R["m_dist"] = {q: float(round(cf["monetary"].quantile(q), 1)) for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]}
R["aov_median"] = float(round(cf["aov"].median(), 2))
R["review_mean"] = float(round(cf["review_mean"].mean(), 3))

# ---------- RFM 三分档（3/2/1，3 为最优） ----------
# R 切点：1 个月内 / 1–3 个月 / 3 个月以上（超过 90 天整体并入 1 分档）
def score3_r(x):
    return 3 if x <= 30 else (2 if x <= 90 else 1)

def score3_f(x):
    return 3 if x >= 3 else (2 if x == 2 else 1)

m_q33, m_q66 = cf["monetary"].quantile([1/3, 2/3])

def score3_m(x):
    return 3 if x >= m_q66 else (2 if x >= m_q33 else 1)

cf["R_s"] = cf["recency_days"].map(score3_r)
cf["F_s"] = cf["frequency"].map(score3_f)
cf["M_s"] = cf["monetary"].map(score3_m)
cf["RFM"] = cf["R_s"].astype(str) + cf["F_s"].astype(str) + cf["M_s"].astype(str)
R["thresholds"] = {
    "R": {"3": "≤30 天（1 个月内）", "2": "31~90 天（1~3 个月）", "1": ">90 天（3 个月以上）"},
    "F": {"3": "≥3 单", "2": "2 单", "1": "1 单"},
    "M": {"3": f"≥{m_q66:.2f}", "2": f"{m_q33:.2f}~{m_q66:.2f}", "1": f"<{m_q33:.2f}"},
}

# R 三档落盘（文档第五节的 6,303 / 11,886 / 74,818 由此产生）
rband = cf.groupby("R_s").agg(customers=("customer_unique_id", "size"),
                              gmv=("monetary", "sum"))
R["r_bands"] = [{"score": int(s), "customers": int(r["customers"]),
                 "share": round(float(r["customers"]) / len(cf), 4),
                 "gmv_share": round(float(r["gmv"]) / cf["monetary"].sum(), 4)}
                for s, r in rband.sort_index(ascending=False).iterrows()]
# R=1 分档内部再分「可召回 / 沉默」，仅用于投放分层
r1 = cf[cf["R_s"] == 1]
split = [("91~365 天", r1[r1["recency_days"] <= 365]), (">365 天", r1[r1["recency_days"] > 365])]
R["r1_split"] = [{"band": k, "customers": int(len(g)),
                  "share": round(len(g) / len(cf), 4),
                  "gmv_share": round(float(g["monetary"].sum()) / cf["monetary"].sum(), 4)}
                 for k, g in split]

SEG = {
    "重要价值": lambda r, f, m: r >= 3 and f >= 2 and m >= 3,
    "重要保持": lambda r, f, m: r < 3 and f >= 2 and m >= 3,
    "重要发展": lambda r, f, m: r >= 3 and f < 2 and m >= 3,
    "重要挽留": lambda r, f, m: r < 3 and f < 2 and m >= 3,
    "一般价值": lambda r, f, m: r >= 3 and f >= 2 and m < 3,
    "一般保持": lambda r, f, m: r < 3 and f >= 2 and m < 3,
    "一般发展": lambda r, f, m: r >= 3 and f < 2 and m < 3,
    "一般挽留": lambda r, f, m: r < 3 and f < 2 and m < 3,
}

def seg(row):
    for k, fn in SEG.items():
        if fn(row["R_s"], row["F_s"], row["M_s"]):
            return k
    return "其他"

cf["segment"] = cf.apply(seg, axis=1)

gmv = cf["monetary"].sum()
rows = []
for name, g in cf.groupby("segment"):
    rows.append({
        "segment": name,
        "customers": int(len(g)),
        "share": round(len(g) / len(cf), 4),
        "gmv": round(float(g["monetary"].sum()), 2),
        "gmv_share": round(float(g["monetary"].sum()) / gmv, 4),
        "aov_median": round(float(g["aov"].median()), 2),
        "monetary_median": round(float(g["monetary"].median()), 2),
        "recency_median": float(g["recency_days"].median()),
        "repeat_rate": round(float((g["frequency"] > 1).mean()), 4),
        "review_mean": round(float(g["review_mean"].mean()), 3),
    })
seg_df = pd.DataFrame(rows).sort_values("customers", ascending=False)
R["segments"] = seg_df.to_dict("records")
R["segment_empty"] = [k for k in SEG if k not in set(cf["segment"])]

# ---------- 州 / 品类 / 支付 / 评价 ----------
st = cf.groupby("state").agg(customers=("customer_unique_id", "size"),
                             gmv=("monetary", "sum"),
                             aov=("aov", "median")).sort_values("gmv", ascending=False)
R["state_top10"] = [{"state": i, "customers": int(r["customers"]),
                     "gmv_share": round(float(r["gmv"]) / gmv, 4),
                     "aov_median": round(float(r["aov"]), 2)} for i, r in st.head(10).iterrows()]
R["state_n"] = int(cf["state"].nunique())

cat = od.groupby("product_category_name").agg(gmv=("amount", "sum"),
                                              orders=("order_id", "nunique"))
cat = cat.sort_values("gmv", ascending=False).head(10)
R["category_top10"] = [{"category": i, "gmv_share": round(float(r["gmv"]) / gmv, 4),
                        "orders": int(r["orders"])} for i, r in cat.iterrows()]

pt = od.groupby("pay_type").agg(orders=("order_id", "size"), amount=("amount", "median"))
R["pay_type"] = [{"type": i, "orders": int(r["orders"]),
                  "amount_median": round(float(r["amount"]), 2)} for i, r in pt.iterrows()]

# 订单评分可能来自多条评价的均值（小数），按四舍五入归到整数档，与原始 1~5 分口径对齐
rs = np.floor(od["review_score"].dropna() + 0.5).astype(int)
R["review_dist"] = {str(k): int(v) for k, v in rs.value_counts().sort_index().items()}
R["review_mean_order"] = float(round(od["review_score"].mean(), 3))

# ---------- 月度节奏 ----------
od["month"] = od["order_purchase_timestamp"].dt.to_period("M").astype(str)
mo = od.groupby("month").agg(orders=("order_id", "size"), gmv=("amount", "sum"),
                             customers=("customer_unique_id", "nunique"),
                             aov=("amount", "median"))
R["monthly"] = [{"month": i, "orders": int(r["orders"]), "gmv": round(float(r["gmv"]), 2),
                 "customers": int(r["customers"]), "aov_median": round(float(r["aov"]), 2)}
                for i, r in mo.iterrows()]

# 季度复购率：同季度内下单 ≥2 次的客户占该季度客户比
od["quarter"] = od["order_purchase_timestamp"].dt.to_period("Q").astype(str)
qq = []
for q, g in od.groupby("quarter"):
    per = g.groupby("customer_unique_id")["order_id"].nunique()
    qq.append({"quarter": q, "customers": int(per.size),
               "repeat_rate": round(float((per > 1).mean()), 4),
               "gmv": round(float(g["amount"].sum()), 2)})
R["quarter_repeat"] = qq

# 客单价档
bins = [0, 50, 100, 200, 500, 1e9]
labels = ["<50", "50~100", "100~200", "200~500", "500+"]
cf["aov_band"] = pd.cut(cf["aov"], bins=bins, labels=labels, right=False)
ab = cf.groupby("aov_band", observed=True).agg(customers=("customer_unique_id", "size"),
                                              gmv=("monetary", "sum"))
R["aov_bands"] = [{"band": str(i), "customers": int(r["customers"]),
                   "gmv_share": round(float(r["gmv"]) / gmv, 4)} for i, r in ab.iterrows()]

R["totals"] = {"customers": int(len(cf)), "gmv": round(float(gmv), 2),
               "orders": int(len(od)), "repeat_rate": round(float((cf["frequency"] > 1).mean()), 4),
               "aov_median": round(float(cf["aov"].median()), 2)}

# 口径漏斗：解释「重要保持」为何只有 2%
f2 = cf["frequency"] >= 2
near = cf["recency_days"] <= 30
m3 = cf["monetary"] >= cf["monetary"].quantile(2 / 3)
steps = [("全样本", cf.index), ("有过复购（F≥2）", cf.index[f2]),
         ("且超过 30 天未购买", cf.index[f2 & ~near]),
         ("且金额 ≥ 2/3 分位", cf.index[f2 & ~near & m3])]
R["funnel"] = [{"step": k, "customers": int(len(ix)),
                "share": round(len(ix) / len(cf), 4)} for k, ix in steps]

json.dump(R, open(os.path.join(OUT, "03_RFM.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
cf.to_parquet(os.path.join(DATA, "customers_rfm.parquet"), index=False)
print(json.dumps({k: R[k] for k in ["n_customers", "f_dist", "f_dist_ge", "thresholds", "segments", "segment_empty", "totals"]},
                 ensure_ascii=False, indent=1)[:3000])
print("state_top5", R["state_top10"][:5])
print("quarter", R["quarter_repeat"])
