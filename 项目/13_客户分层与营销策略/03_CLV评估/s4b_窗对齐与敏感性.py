# -*- coding: utf-8 -*-
"""S4b CLV 窗对齐 + 折现/生命周期敏感性，产物 out/07_CLV敏感性.json

## 窗对齐方案选择（方案 B）

订单数据最晚为 2018-08-29；以 2018-03-01 为快照日，事后可观察窗只有 6 个月
（2018-03-01 ~ 2018-08-31）。12 个月事后窗只能把快照前移到 2017-07-01，
训练窗随之压缩到 6 个月（仅 13,567 人），会改变 RFM 阈值与既有 55,217 人校准样本，
重建成本高且样本口径不可比。因此采用方案 B：

- 保留观察窗实测的 n6（复购者在 6 个月窗内的平均订单数）；
- CLV 定义为「未来 6 个月期望毛利」，字段名 clv_6m；
- 概率与订单数同窗：clv_6m = AOV × p6(分群) × n6|repeat(分群) × 毛利率；
- 不再使用 1-(1-p6)^2 的 12 个月概率折算，消除「12 个月概率 × 6 个月订单数」错配。

## 折现与生命周期

无留存衰减曲线可估，按稳态外推：每 6 个月期望毛利等于 clv_6m，生命周期 L 个月
含 k=L/6 个 6 个月期；年化折现率 d，6 个月期折现因子 q6=(1+d)^0.5，
年金因子 A(L,d)=Σ_{t=1..k} q6^{-t}，CLV(L,d)=clv_6m × A(L,d)。
该外推仅作敏感性量级，不代表真实留存路径。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
DATA = PROJ / "data"
OUT = PROJ / "out"

SNAP = pd.Timestamp("2018-03-01")
OBS_END = pd.Timestamp("2018-09-01")
GROSS = 0.30

od = pd.read_parquet(DATA / "orders_fact.parquet")
train = od[od["order_purchase_timestamp"] < SNAP]
obs = od[(od["order_purchase_timestamp"] >= SNAP) & (od["order_purchase_timestamp"] < OBS_END)]

# 训练期客户级（与 s4_CLV.py 同一套切分与分群规则，保证口径可比）
g = train.groupby("customer_unique_id")
tr = pd.DataFrame({
    "first_purchase": g["order_purchase_timestamp"].min(),
    "last_purchase": g["order_purchase_timestamp"].max(),
    "frequency": g["order_id"].nunique(),
    "monetary": g["amount"].sum(),
    "n_categories": g["product_category_name"].nunique(),
    "state": g["customer_state"].last(),
}).reset_index()
tr["recency_days"] = (SNAP - tr["last_purchase"]).dt.days
tr["aov"] = tr["monetary"] / tr["frequency"]

ob = obs.groupby("customer_unique_id").agg(
    obs_orders=("order_id", "nunique"), obs_amount=("amount", "sum")).reset_index()
tr = tr.merge(ob, on="customer_unique_id", how="left")
tr["obs_orders"] = tr["obs_orders"].fillna(0)
tr["obs_amount"] = tr["obs_amount"].fillna(0)
tr["repeat_6m"] = (tr["obs_orders"] > 0).astype(int)

m_q33, m_q66 = tr["monetary"].quantile([1 / 3, 2 / 3])
tr["R_s"] = tr["recency_days"].map(lambda v: 3 if v <= 30 else (2 if v <= 90 else 1))
tr["F_s"] = tr["frequency"].map(lambda v: 3 if v >= 3 else (2 if v == 2 else 1))
tr["M_s"] = tr["monetary"].map(lambda v: 3 if v >= m_q66 else (2 if v >= m_q33 else 1))

SEG = {
    "重要价值": (3, 2, 3), "重要保持": (1, 2, 3), "重要发展": (3, 1, 3), "重要挽留": (1, 1, 3),
    "一般价值": (3, 2, 1), "一般保持": (1, 2, 1), "一般发展": (3, 1, 1), "一般挽留": (1, 1, 1),
}


def seg_of(r, f, m):
    r2 = 3 if r == 3 else 1
    f2 = 2 if f >= 2 else 1
    m2 = 3 if m == 3 else 1
    for k, v in SEG.items():
        if (r2, f2, m2) == v:
            return k
    return "其他"


tr["segment"] = [seg_of(r, f, m) for r, f, m in zip(tr["R_s"], tr["F_s"], tr["M_s"])]

# 分群校准：p6 与 n6 同窗（均来自 2018-03 ~ 08 观察窗）
rows = []
for name, g2 in tr.groupby("segment"):
    p = float(g2["repeat_6m"].mean())
    n = float(g2.loc[g2["obs_orders"] > 0, "obs_orders"].mean()) if (g2["obs_orders"] > 0).any() else 0.0
    rows.append({"segment": name, "customers": int(len(g2)),
                 "share": round(len(g2) / len(tr), 4),
                 "repeat_6m": round(p, 4), "n6_given_repeat": round(n, 3),
                 "aov_train": round(float(g2["aov"].median()), 2)})
segc = pd.DataFrame(rows).sort_values("repeat_6m", ascending=False)

p6_seg = tr.groupby("segment")["repeat_6m"].transform("mean")
n6_map = segc.set_index("segment")["n6_given_repeat"]
tr["p6_seg"] = p6_seg
tr["n6"] = tr["segment"].map(n6_map).fillna(0)
tr["exp_orders_6m"] = tr["p6_seg"] * tr["n6"]
tr["clv_6m"] = tr["aov"] * tr["exp_orders_6m"] * GROSS
tr["clv_total"] = tr["monetary"] + tr["clv_6m"]

# 弹性（6 个月口径）：p6 每提升 1pp 的增量毛利，不再做 12 个月概率折算
ela = []
for name, g2 in tr.groupby("segment"):
    inc = len(g2) * 0.01 * float(g2["n6"].mean()) * float(g2["aov"].median()) * GROSS
    ela.append({"segment": name, "customers": int(len(g2)),
                "aov": round(float(g2["aov"].median()), 2),
                "p6": round(float(g2["repeat_6m"].mean()), 4),
                "inc_clv_per_1pp_6m": round(inc, 2)})
ela = sorted(ela, key=lambda x: -x["inc_clv_per_1pp_6m"])

# 折现率 × 生命周期四组
combos = []
top10_sets, rank_map = {}, {}
for d in (0.05, 0.10):
    for L in (12, 24):
        k = L // 6
        q6 = (1 + d) ** 0.5
        annuity = sum(q6 ** (-t) for t in range(1, k + 1))
        clv = tr["clv_6m"] * annuity
        n = len(tr)
        t10, t1 = max(int(n * 0.10), 1), max(int(n * 0.01), 1)
        srt = clv.sort_values(ascending=False)
        key = f"d{int(d * 100)}_L{L}"
        top10_sets[key] = set(srt.index[:t10])
        rank_map[key] = clv.rank(ascending=False)
        combos.append({
            "discount_annual": d, "lifecycle_months": L, "periods_6m": k,
            "annuity_factor": round(annuity, 4),
            "clv_total": round(float(clv.sum()), 2),
            "clv_mean": round(float(clv.mean()), 2),
            "top10_share": round(float(srt.iloc[:t10].sum() / clv.sum()), 4),
            "top1_share": round(float(srt.iloc[:t1].sum() / clv.sum()), 4),
        })

# Top10% 名单重合率（Jaccard）与排序 Spearman 相关
keys = list(top10_sets)
overlap, spearman = {}, {}
for i, k1 in enumerate(keys):
    for k2 in keys[i + 1:]:
        inter = len(top10_sets[k1] & top10_sets[k2])
        union = len(top10_sets[k1] | top10_sets[k2])
        overlap[f"{k1}__{k2}"] = {"jaccard": round(inter / union, 4),
                                   "intersection": inter, "union": union}
        spearman[f"{k1}__{k2}"] = round(
            float(rank_map[k1].corr(rank_map[k2], method="spearman")), 4)

# 基线 clv_6m 集中度
n = len(tr)
t10, t1 = max(int(n * 0.10), 1), max(int(n * 0.01), 1)
srt6 = tr["clv_6m"].sort_values(ascending=False)
base_top10 = round(float(srt6.iloc[:t10].sum() / tr["clv_6m"].sum()), 4)
base_top1 = round(float(srt6.iloc[:t1].sum() / tr["clv_6m"].sum()), 4)

# 上限情景：单次客户复购率提升至多单客户水平（含选择偏差，仅作量级参考）
single = tr[tr["frequency"] == 1]
multi = tr[tr["frequency"] >= 2]
p_single, p_multi = float(single["repeat_6m"].mean()), float(multi["repeat_6m"].mean())
dp6 = p_multi - p_single
inc_scn = (len(single) * dp6 * float(single["n6"].mean())
           * float(single["aov"].median()) * GROSS)
scenario = {
    "note": "把单次客户复购率直接替换为多单客户水平，未剔除选择偏差，仅作量级参考",
    "single_customers": int(len(single)),
    "p6_single": round(p_single, 4), "p6_multi": round(p_multi, 4),
    "dp6": round(dp6, 4),
    "inc_clv_6m": round(float(inc_scn), 2),
    "base_clv6m_total": round(float(tr["clv_6m"].sum()), 2),
    "ratio_to_base": round(float(inc_scn / tr["clv_6m"].sum()), 4),
}

# 分群 / 四格 / 毛利敏感性（6 个月口径）
segs = tr.groupby("segment").agg(
    customers=("customer_unique_id", "size"),
    clv_mean=("clv_total", "mean"), clv6m_mean=("clv_6m", "mean"),
    clv_sum=("clv_total", "sum"), clv6m_sum=("clv_6m", "sum"),
    p6=("p6_seg", "mean"), aov=("aov", "median"), n6=("n6", "mean"))
segs["clv_share"] = segs["clv_sum"] / segs["clv_sum"].sum()
segs["clv6m_share"] = segs["clv6m_sum"] / segs["clv6m_sum"].sum()

tr["freq_band"] = np.where(tr["frequency"] >= 2, "多单", "单次")
med_aov = tr["aov"].median()
tr["aov_band"] = np.where(tr["aov"] >= med_aov, "高客单", "低客单")
grid = tr.groupby(["freq_band", "aov_band"]).agg(
    customers=("customer_unique_id", "size"), clv_mean=("clv_total", "mean"),
    clv6m_mean=("clv_6m", "mean"), clv_sum=("clv_total", "sum"),
    clv6m_sum=("clv_6m", "sum"), rep=("repeat_6m", "mean"))

gm_sens = []
for gm in (0.2, 0.3, 0.4):
    v = tr["aov"] * tr["exp_orders_6m"] * gm
    gm_sens.append({"gm": gm, "clv6m_mean": round(float(v.mean()), 2),
                    "clv6m_total": round(float(v.sum()), 2)})

# 归档旧值对照（旧 04_CLV.json 不覆盖，仅在此引用）
old = json.load(open(OUT / "04_CLV.json", encoding="utf-8"))

out = {
    "scheme": "B",
    "scheme_reason": [
        "订单数据最晚 2018-08-29，快照 2018-03-01 之后只有 6 个月事后观察窗；",
        "12 个月事后窗需把快照前移至 2017-07-01，训练窗压缩到 6 个月（13,567 人），"
        "会改变 RFM 阈值与既有 55,217 人校准样本，重建口径不可比；",
        "故保留 n6，CLV 定义为未来 6 个月期望毛利（clv_6m），概率与订单数同窗，不再做 12 个月概率折算。",
    ],
    "definition": "clv_6m = AOV × p6(分群) × n6|repeat(分群) × 毛利率；混合口径 = 历史 GMV（未乘毛利）+ clv_6m",
    "baseline": {
        "customers": int(len(tr)),
        "clv_6m_total": round(float(tr["clv_6m"].sum()), 2),
        "clv_6m_mean": round(float(tr["clv_6m"].mean()), 2),
        "clv_total_total": round(float(tr["clv_total"].sum()), 2),
        "clv_total_mean": round(float(tr["clv_total"].mean()), 2),
        "top10_share": base_top10, "top1_share": base_top1,
        "archived_clv_12m_total": old["clv"]["clv_12m_total"],
        "archived_clv_12m_mean": old["clv"]["clv_12m_mean"],
        "archived_note": "旧值为 12 个月概率 × 6 个月订单数的错配口径，仅作历史对照，不再对外引用",
    },
    "discount_lifecycle": combos,
    "stability": {
        "top10_overlap": overlap,
        "spearman": spearman,
        "note": "折现率与生命周期因子对全体客户同比例缩放，不改变个体间相对次序；"
                "故四组 Top10% 名单完全重合、Spearman 相关为 1.0。排序稳定性结论不适用于"
                "分群级留存率差异外推（本数据无此曲线）。",
    },
    "elasticity_6m": ela,
    "scenario_single_to_multi": scenario,
    "elasticity_basis": "6 个月口径：p6 每提升 1pp，增量毛利 = 群人数 × 1pp × n6 × 客单中位 × 30% 毛利",
    "clv_by_segment": [
        {"segment": i, "customers": int(r["customers"]),
         "clv_mean": round(float(r["clv_mean"]), 2),
         "clv6m_mean": round(float(r["clv6m_mean"]), 2),
         "clv_share": round(float(r["clv_share"]), 4),
         "clv6m_share": round(float(r["clv6m_share"]), 4),
         "p6": round(float(r["p6"]), 4), "n6": round(float(r["n6"]), 3)}
        for i, r in segs.sort_values("clv6m_mean", ascending=False).iterrows()],
    "grid": [
        {"freq": i[0], "aov": i[1], "customers": int(r["customers"]),
         "clv_mean": round(float(r["clv_mean"]), 2),
         "clv6m_mean": round(float(r["clv6m_mean"]), 2),
         "repeat_6m": round(float(r["rep"]), 4),
         "clv_share": round(float(r["clv_sum"] / tr["clv_total"].sum()), 4),
         "clv6m_share": round(float(r["clv6m_sum"] / tr["clv_6m"].sum()), 4)}
        for i, r in grid.iterrows()],
    "aov_median_train": round(float(med_aov), 2),
    "sensitivity_gm": gm_sens,
    "assumptions": [
        "毛利率 30% 为外部参数，可按财务口径替换后重算；",
        "生命周期外推假设各 6 个月期复购行为稳态重复，未引入留存衰减曲线，仅作敏感性量级；",
        "p6 与 n6 由同一观察窗估计后回代，属样本内校准，不是样本外验证；",
        "CLV 为分群级外推，不含个体级预测，个体级应用需另行建模。",
    ],
}

json.dump(out, open(OUT / "07_CLV敏感性.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
tr.to_parquet(DATA / "customers_clv6m.parquet", index=False)

print(json.dumps({"baseline": out["baseline"],
                  "discount_lifecycle": combos,
                  "stability_note": out["stability"]["note"]},
                 ensure_ascii=False, indent=1))
