# -*- coding: utf-8 -*-
"""S4 CLV：时间切分验证（训练期定 RFM，观察期验复购）+ 分层期望 CLV

设计理由：
- 直接对全样本拟合 BG/NBD 时，97% 客户仅 1 单，似然在幂次项上数值溢出、参数不可识别；
  这在稀疏复购数据上是常见现象，因此改用「时间切分 + 分层经验概率」，每一步都可被观察期数据检验。
- 切分：训练期 2017-01-01~2018-02-28（定 RFM，快照 2018-03-01）；观察期 2018-03-01~2018-08-31（6 个月）。
- CLV_12m = AOV × [P(12m 复购) × 复购者 6m 订单数] × 毛利率；P(12m) 由两个独立 6 个月窗折算 1-(1-p6)²，不再额外乘 2。
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def wilson(k, n, z=1.96):
    """二项比例的 Wilson 置信区间（小样本群比正态近似稳）"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - r) / d), min(1.0, (c + r) / d)


def ci95(s):
    return 1.96 * float(s.std(ddof=1)) / np.sqrt(len(s)) if len(s) > 1 else 0.0

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
DATA = os.path.join(PROJ, "data")
OUT = os.path.join(PROJ, "out")
SNAP = pd.Timestamp("2018-03-01")
OBS_END = pd.Timestamp("2018-09-01")

od = pd.read_parquet(os.path.join(DATA, "orders_fact.parquet"))

train = od[od["order_purchase_timestamp"] < SNAP]
obs = od[(od["order_purchase_timestamp"] >= SNAP) & (od["order_purchase_timestamp"] < OBS_END)]

# 训练期客户级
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

# 观察期结果
ob = obs.groupby("customer_unique_id").agg(obs_orders=("order_id", "nunique"),
                                          obs_amount=("amount", "sum")).reset_index()
tr = tr.merge(ob, on="customer_unique_id", how="left")
tr["obs_orders"] = tr["obs_orders"].fillna(0)
tr["obs_amount"] = tr["obs_amount"].fillna(0)
tr["repeat_6m"] = (tr["obs_orders"] > 0).astype(int)

# 用训练期口径重算 RFM 分群：R/F 用固定业务阈值；M 用训练期 1/3、2/3 分位，
# 避免用观察期信息切分训练期客户
m_q33, m_q66 = tr["monetary"].quantile([1/3, 2/3])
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

overall = {
    "customers": int(len(tr)),
    "repeat_6m_rate": round(float(tr["repeat_6m"].mean()), 4),
    "obs_orders_mean": round(float(tr["obs_orders"].mean()), 4),
    "obs_amount_mean": round(float(tr["obs_amount"].mean()), 2),
    "training_window": ["2017-01-01", "2018-02-28"],
    "observe_window": ["2018-03-01", "2018-08-31"],
}
out = {"split": overall}

# 分群校准：预测 vs 实际
rows = []
for name, g2 in tr.groupby("segment"):
    p = float(g2["repeat_6m"].mean())
    n = float(g2["obs_orders"][g2["obs_orders"] > 0].mean()) if (g2["obs_orders"] > 0).any() else 0.0
    lo, hi = wilson(int(g2["repeat_6m"].sum()), len(g2))
    rows.append({"segment": name, "customers": int(len(g2)),
                 "share": round(len(g2) / len(tr), 4),
                 "repeat_6m": round(p, 4), "repeat_6m_ci": [round(lo, 4), round(hi, 4)],
                 "n6_given_repeat": round(n, 3),
                 "aov_train": round(float(g2["aov"].median()), 2)})
segc = pd.DataFrame(rows).sort_values("repeat_6m", ascending=False)
out["segment_calibration"] = segc.to_dict("records")

# 排序能力：R/F/M 合成分数预测观察期复购
tr["score"] = -tr["recency_days"].rank(pct=True) + tr["frequency"].rank(pct=True) + tr["monetary"].rank(pct=True)
out["auc_rfm_vs_repeat6m"] = round(float(roc_auc_score(tr["repeat_6m"], tr["score"])), 4)

# 基线对照：单一指标排序是否已足够，RFM 合成是否带来增量
out["baseline_auc"] = {
    "rfm_score": out["auc_rfm_vs_repeat6m"],
    "monetary_only": round(float(roc_auc_score(tr["repeat_6m"], tr["monetary"])), 4),
    "frequency_only": round(float(roc_auc_score(tr["repeat_6m"], tr["frequency"])), 4),
    "recency_only": round(float(roc_auc_score(tr["repeat_6m"], -tr["recency_days"])), 4),
}

# 校准表：按 score 十分位
tr["dec"] = pd.qcut(tr["score"], 10, labels=False, duplicates="drop") + 1
cal = tr.groupby("dec").agg(n=("repeat_6m", "size"), actual=("repeat_6m", "mean"))
out["decile_calibration"] = [{"decile": int(i), "n": int(r["n"]), "actual": round(float(r["actual"]), 4)}
                             for i, r in cal.iterrows()]

# ---------- CLV ----------
GROSS = 0.30
p6_seg = tr["repeat_6m"].groupby(tr["segment"]).transform("mean")
tr["p12"] = 1 - (1 - p6_seg) ** 2
tr["n12"] = tr["segment"].map(segc.set_index("segment")["n6_given_repeat"]).fillna(0)
# 12 个月期望复购订单数 = P(12 个月内至少复购一次) × 复购发生时 6 个月窗内的订单数。
# P(12 个月) 假设两个 6 个月窗相互独立；该假设忽略状态依赖、会低估，故另给线性折算做敏感性。
tr["exp_orders_12m"] = tr["p12"] * tr["n12"]
tr["clv_12m"] = tr["aov"] * tr["exp_orders_12m"] * GROSS
tr["clv_total"] = tr["monetary"] + tr["clv_12m"]

# p12 口径敏感性：独立窗折算 vs 线性折算 p6×2
tr["p12_linear"] = np.minimum(1.0, p6_seg * 2)
clv12_linear = tr["aov"] * tr["p12_linear"] * tr["n12"] * GROSS

srt12 = tr.sort_values("clv_12m", ascending=False)
out["clv"] = {
    "gross_margin": GROSS,
    "clv_12m_mean": round(float(tr["clv_12m"].mean()), 2),
    "clv_12m_total": round(float(tr["clv_12m"].sum()), 2),
    "clv_12m_linear_total": round(float(clv12_linear.sum()), 2),
    "clv_total_mean": round(float(tr["clv_total"].mean()), 2),
    "clv_total_total": round(float(tr["clv_total"].sum()), 2),
    "clv_total_definition": "历史 GMV（未乘毛利）+ 12 个月期望增量毛利；集中度以增量口径 top10_share_clv12 为准",
    "exp_orders_12m_mean": round(float(tr["exp_orders_12m"].mean()), 4),
    "top10_share_clv12": round(float(srt12["clv_12m"].head(max(int(len(tr) * .1), 1)).sum() / tr["clv_12m"].sum()), 4),
    "top1_share_clv12": round(float(srt12["clv_12m"].head(max(int(len(tr) * .01), 1)).sum() / tr["clv_12m"].sum()), 4),
}
srt = tr.sort_values("clv_total", ascending=False)
out["clv"]["top10_share"] = round(float(srt["clv_total"].head(max(int(len(tr) * .1), 1)).sum() / tr["clv_total"].sum()), 4)
out["clv"]["top1_share"] = round(float(srt["clv_total"].head(max(int(len(tr) * .01), 1)).sum() / tr["clv_total"].sum()), 4)

segs = tr.groupby("segment").agg(customers=("customer_unique_id", "size"),
                                clv_mean=("clv_total", "mean"),
                                clv12_mean=("clv_12m", "mean"),
                                clv_sum=("clv_total", "sum"),
                                clv12_sum=("clv_12m", "sum"),
                                p12=("p12", "mean"),
                                aov=("aov", "median"),
                                n12=("n12", "mean"))
segs["clv_share"] = segs["clv_sum"] / segs["clv_sum"].sum()
segs["clv12_share"] = segs["clv12_sum"] / segs["clv12_sum"].sum()
segs["clv_ci"] = tr.groupby("segment")["clv_total"].apply(ci95)
pci = {}
p6ci = {}
for name, g2 in tr.groupby("segment"):
    k = int(g2["repeat_6m"].sum())
    lo, hi = wilson(k, len(g2))
    p6ci[name] = (lo, hi)
    # 置信区间随 p12 的定义同步变换，避免把 p6 的区间与 p12 的点估计并列
    pci[name] = (1 - (1 - lo) ** 2, 1 - (1 - hi) ** 2)
out["clv_by_segment"] = [{"segment": i, "customers": int(r["customers"]),
                          "clv_mean": round(float(r["clv_mean"]), 2),
                          "clv_mean_ci": round(float(r["clv_ci"]), 2),
                          "clv12_mean": round(float(r["clv12_mean"]), 2),
                          "clv_share": round(float(r["clv_share"]), 4),
                          "clv12_share": round(float(r["clv12_share"]), 4),
                          "p6": round(float([x for x in out["segment_calibration"]
                                             if x["segment"] == i][0]["repeat_6m"]), 4),
                          "p6_ci": [round(p6ci[i][0], 4), round(p6ci[i][1], 4)],
                          "p12": round(float(r["p12"]), 4),
                          "p12_ci": [round(pci[i][0], 4), round(pci[i][1], 4)]}
                         for i, r in segs.sort_values("clv12_mean", ascending=False).iterrows()]

# 弹性：群内 6 个月复购率每提升 1 个百分点，按 12 个月口径折算的增量 CLV
# p12 = 1-(1-p6)^2，故 Δp12 = 2(1-p6)Δp6，不能直接用 Δp6，否则与 CLV 的 12 个月口径不一致
ela = []
for name, g2 in tr.groupby("segment"):
    p6 = float(g2["repeat_6m"].mean())
    d_p12 = 2 * (1 - p6) * 0.01
    inc = len(g2) * d_p12 * float(g2["n12"].mean()) * float(g2["aov"].median()) * GROSS
    ela.append({"segment": name, "customers": int(len(g2)),
                "aov": round(float(g2["aov"].median()), 2),
                "p6": round(p6, 4),
                "d_p12_per_1pp": round(d_p12, 4),
                "inc_clv_per_1pp": round(inc, 2)})
out["elasticity"] = sorted(ela, key=lambda x: -x["inc_clv_per_1pp"])
out["elasticity_basis"] = "12 个月口径：Δp12 = 2(1-p6)×1pp，再乘复购者订单数与客单毛利"

# 上限情景：单次客户复购率提升到多单客户水平（含选择偏差，仅作量级参考，不代表干预效果）
single = tr[tr["frequency"] == 1]
multi = tr[tr["frequency"] >= 2]
p_single, p_multi = float(single["repeat_6m"].mean()), float(multi["repeat_6m"].mean())
dp12 = (1 - (1 - p_multi) ** 2) - (1 - (1 - p_single) ** 2)
inc_scn = (len(single) * dp12 * float(single["n12"].mean())
           * float(single["aov"].median()) * GROSS)
out["scenario_single_to_multi"] = {
    "note": "把单次客户复购率直接替换为多单客户水平，未剔除选择偏差，仅作量级上限参考",
    "single_customers": int(len(single)),
    "p6_single": round(p_single, 4),
    "p6_multi": round(p_multi, 4),
    "p12_single": round(1 - (1 - p_single) ** 2, 4),
    "p12_multi": round(1 - (1 - p_multi) ** 2, 4),
    "dp12": round(dp12, 4),
    "inc_clv": round(float(inc_scn), 2),
    "base_clv12_total": round(float(tr["clv_12m"].sum()), 2),
    "ratio_to_base": round(float(inc_scn / tr["clv_12m"].sum()), 4),
}

# 频率 × 客单 四格
tr["freq_band"] = np.where(tr["frequency"] >= 2, "多单", "单次")
med = tr["aov"].median()
tr["aov_band"] = np.where(tr["aov"] >= med, "高客单", "低客单")
grid = tr.groupby(["freq_band", "aov_band"]).agg(customers=("customer_unique_id", "size"),
                                                clv_mean=("clv_total", "mean"),
                                                clv_sum=("clv_total", "sum"),
                                                clv12_mean=("clv_12m", "mean"),
                                                clv12_sum=("clv_12m", "sum"),
                                                rep=("repeat_6m", "mean"))
out["grid"] = [{"freq": i[0], "aov": i[1], "customers": int(r["customers"]),
                "clv_mean": round(float(r["clv_mean"]), 2),
                "clv12_mean": round(float(r["clv12_mean"]), 2),
                "repeat_6m": round(float(r["rep"]), 4),
                "clv_share": round(float(r["clv_sum"] / tr["clv_total"].sum()), 4),
                "clv12_share": round(float(r["clv12_sum"] / tr["clv_12m"].sum()), 4)}
               for i, r in grid.iterrows()]
out["aov_median_train"] = round(float(med), 2)

# 敏感性
sens = []
for gm in [0.2, 0.3, 0.4]:
    v = tr["aov"] * tr["exp_orders_12m"] * gm
    sens.append({"gm": gm, "clv12_mean": round(float(v.mean()), 2), "clv12_total": round(float(v.sum()), 2)})
out["sensitivity"] = sens

tr.to_parquet(os.path.join(DATA, "customers_clv.parquet"), index=False)
json.dump(out, open(os.path.join(OUT, "04_CLV.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ["split", "auc_rfm_vs_repeat6m", "clv", "grid"]}, ensure_ascii=False, indent=1)[:1800])
print("cal:", json.dumps(out["segment_calibration"], ensure_ascii=False)[:900])
print("dec:", out["decile_calibration"])
