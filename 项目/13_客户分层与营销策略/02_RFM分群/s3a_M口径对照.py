# -*- coding: utf-8 -*-
"""S3a M 口径稳健性对照：客户等频三分位 vs 金额等额三分
产出 out/06_M口径对照.json
用途：检验「高额客户贡献主要 GMV」这一结论是否依赖 M 的切分方式。
"""
import os, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
DATA = os.path.join(PROJ, "data")
OUT = os.path.join(PROJ, "out")

cf = pd.read_parquet(os.path.join(DATA, "customers_fact.parquet"))
out = {}

# ---------- R / F 口径与主脚本一致 ----------
cf["R_s"] = cf["recency_days"].map(lambda x: 3 if x <= 30 else (2 if x <= 90 else 1))
cf["F_s"] = cf["frequency"].map(lambda x: 3 if x >= 3 else (2 if x == 2 else 1))

# ---------- 口径 A：客户等频（现行主口径） ----------
a1, a2 = cf["monetary"].quantile([1 / 3, 2 / 3])
cf["M_A"] = cf["monetary"].map(lambda x: 3 if x >= a2 else (2 if x >= a1 else 1))

# ---------- 口径 B：金额等额（每档贡献约 1/3 GMV） ----------
s = np.sort(cf["monetary"].values)
cum = np.cumsum(s) / s.sum()
b1 = float(s[min(int(np.searchsorted(cum, 1 / 3)), len(s) - 1)])
b2 = float(s[min(int(np.searchsorted(cum, 2 / 3)), len(s) - 1)])
cf["M_B"] = cf["monetary"].map(lambda x: 3 if x >= b2 else (2 if x >= b1 else 1))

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

def assign(row, mc):
    for k, fn in SEG.items():
        if fn(row["R_s"], row["F_s"], row[mc]):
            return k
    return "其他"

gmv = cf["monetary"].sum()
out["n_customers"] = int(len(cf))
out["gmv_total"] = round(float(gmv), 2)

def band_stat(col):
    res = []
    for sc in (3, 2, 1):
        g = cf[cf[col] == sc]
        res.append({
            "score": sc,
            "customers": int(len(g)),
            "share": round(len(g) / len(cf), 4),
            "gmv_share": round(float(g["monetary"].sum()) / gmv, 4),
            "threshold_lo": round(float(g["monetary"].min()), 2),
            "threshold_hi": round(float(g["monetary"].max()), 2),
        })
    return res

def seg_stat(col):
    t = cf.assign(seg=cf.apply(lambda r: assign(r, col), axis=1))
    res = []
    for name in SEG:
        g = t[t["seg"] == name]
        if len(g) == 0:
            continue
        res.append({
            "segment": name,
            "customers": int(len(g)),
            "share": round(len(g) / len(t), 4),
            "gmv_share": round(float(g["monetary"].sum()) / gmv, 4),
            "aov_median": round(float(g["aov"].median()), 2),
            "repeat_rate": round(float((g["frequency"] > 1).mean()), 4),
        })
    res.sort(key=lambda x: -x["customers"])
    return t, res

tA, sA = seg_stat("M_A")
_, sB = seg_stat("M_B")

out["thresholds"] = {
    "A_customer_quantile": {"q33": round(float(a1), 2), "q66": round(float(a2), 2)},
    "B_gmv_equal": {"cut1": round(b1, 2), "cut2": round(b2, 2)},
}
out["m_band_A"] = band_stat("M_A")
out["m_band_B"] = band_stat("M_B")
out["segments_A"] = sA
out["segments_B"] = sB

def key_metrics(df, segs):
    d = {x["segment"]: x for x in segs}
    # 注意：名称含「重要」的共四个群（价值/保持/发展/挽留），不是两个
    imp = [x for x in segs if x["segment"].startswith("重要")]
    return {
        "important_retain_customer_share": d["重要挽留"]["share"],
        "important_retain_gmv_share": d["重要挽留"]["gmv_share"],
        "important_all_customer_share": round(sum(x["share"] for x in imp), 4),
        "important_all_gmv_share": round(sum(x["gmv_share"] for x in imp), 4),
        "high_value_4_customer_share": round(sum(x["share"] for x in segs
                                                  if x["segment"] in ["重要价值", "重要保持", "一般价值", "一般保持"]), 4),
        "high_value_4_gmv_share": round(sum(x["gmv_share"] for x in segs
                                             if x["segment"] in ["重要价值", "重要保持", "一般价值", "一般保持"]), 4),
    }

out["key_metrics"] = {"A": key_metrics(tA, sA), "B": key_metrics(cf.assign(seg=cf.apply(lambda r: assign(r, "M_B"), axis=1)), sB)}

# ---------- 迁移：两套口径下客户是否换群 ----------
t = cf.assign(segA=tA["seg"], segB=cf.apply(lambda r: assign(r, "M_B"), axis=1))
out["agreement"] = {
    "same_segment_rate": round(float((t["segA"] == t["segB"]).mean()), 4),
    "m_band_same_rate": round(float((t["M_A"] == t["M_B"]).mean()), 4),
    "migration_matrix": {
        a: {b: int(((t["segA"] == a) & (t["segB"] == b)).sum()) for b in SEG}
        for a in SEG
    },
}

out["method_note"] = (
    "口径 A 按客户数等频切三分位，每档约 33.3% 客户，但 GMV 高度集中于高档；"
    "口径 B 按累计 GMV 等额切，每档贡献约 1/3 销售额，高额档人数显著收缩。"
    "两套口径下若「高额客户贡献主要 GMV」的结论一致，说明结论不依赖切分方式。"
)

# 反例：按金额极值三等分的「等距切」，高档几乎无人（文档第五节引用）
ew = np.linspace(float(s.min()), float(s.max()), 4)
ew[-1] = np.nextafter(ew[-1], np.inf)  # 避免浮点边界把最大值排除在外
cf["M_EW"] = pd.cut(cf["monetary"], bins=ew, labels=[1, 2, 3], include_lowest=True).astype(int)
out["m_equal_width"] = {
    "cuts": [round(float(ew[1]), 2), round(float(ew[2]), 2)],
    "customers_m3": int((cf["M_EW"] == 3).sum()),
    "share_m3": round(float((cf["M_EW"] == 3).mean()), 6),
}

# 复购客户在金额等额切点上的分布（文档第六节「复购不等于高额」的依据）
rep = cf[cf["F_s"] >= 2]
out["repeat_band"] = {
    "customers": int(len(rep)),
    "above_cut2": int((rep["monetary"] >= b2).sum()),
    "above_cut2_share": round(float((rep["monetary"] >= b2).mean()), 4),
    "below_cut2": int((rep["monetary"] < b2).sum()),
    "min_monetary": round(float(rep["monetary"].min()), 2),
}

json.dump(out, open(os.path.join(OUT, "06_M口径对照.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

print(json.dumps({k: out[k] for k in ["thresholds", "m_band_A", "m_band_B", "key_metrics", "agreement"]},
                 ensure_ascii=False, indent=1))
