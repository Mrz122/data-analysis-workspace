# -*- coding: utf-8 -*-
"""S4 专题分析（P0/P1）：渠道评分卡与稳定性、统计检验、门店 R-F-M 代理、
K-Means 门店聚类、异常口径敏感性。

输入：out/03_总览与一二级聚合.json、data/dwd_sales_line.parquet
输出：out/04_专题分析与检验.json、out/lists/渠道评分卡.csv、门店RFM代理分层.csv、
      门店画像聚类.csv、价格分位异常标记.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))

from paths import DWD_PARQUET, OUT, SEED  # noqa: E402
from util import load_json, save_json  # noqa: E402

LISTS = OUT / "lists"
dwd = pd.read_parquet(DWD_PARQUET)
dwd["sale_date"] = dwd["sale_date"].astype(str)
agg = load_json(OUT / "03_总览与一二级聚合.json")

rng = np.random.default_rng(SEED)
TOTAL_AMT = float(dwd["amount"].sum())
TOTAL_QTY = int(dwd["qty"].sum())
N = len(dwd)


def r(x, n=4):
    return None if x is None else round(float(x), n)


# =====================================================================
# 一、渠道评分卡
# =====================================================================
ch = pd.DataFrame(agg["channel"]["list"]).set_index("channel")
order_ch = list(ch.index)  # 按金额降序

candidates = {
    "规模贡献": {"col": "amount_share", "direction": 1, "formula": "渠道销售金额占比 = 渠道金额 / 全量金额"},
    "交易效率": {"col": "avg_record_amount", "direction": 1, "formula": "行均金额 = 渠道销售金额 / 渠道销售记录数"},
    "价值水平": {"col": "unit_price", "direction": 1, "formula": "成交均价代理 = 渠道销售金额 / 渠道销售数量"},
    "产品丰富度": {"col": "product_entropy_norm", "direction": 1, "formula": "产品归一化熵 = H(渠道内产品金额份额) / ln(24)"},
    "结构稳定": {"col": "monthly_cv", "direction": -1, "formula": "月度金额变异系数（总体标准差 / 月均金额），逆向"},
    "覆盖广度": {"col": "valid_store_count", "direction": 1, "formula": "有效门店覆盖数（活跃天数 ≥ 90 天的门店）"},
}
cand_df = pd.DataFrame({k: ch[v["col"]].astype(float) for k, v in candidates.items()})
corr = cand_df.corr().round(4)

# 共线性剔除：|r| ≥ 0.85 时保留业务含义更直接、更少受交易结构影响的指标
DROP_RULE = 0.85
dropped = []
# 人工按相关矩阵做显式、可复核的剔除：
pairs = [("交易效率", "价值水平"), ("覆盖广度", "价值水平"), ("覆盖广度", "交易效率"),
         ("规模贡献", "产品丰富度"), ("规模贡献", "结构稳定"), ("价值水平", "产品丰富度")]
corr_pairs = [{"a": a, "b": b, "r": r(corr.loc[a, b], 4)} for a, b in pairs]
# 规则执行：先处理 r 最高的共线对，保留指标集合
keep = list(candidates.keys())
drop_plan = [("交易效率", "价值水平"), ("覆盖广度", "价值水平")]  # 依据 corr 表：0.96、-0.91；详见 docs
for drop, kept in drop_plan:
    if drop in keep and kept in keep and abs(corr.loc[drop, kept]) >= DROP_RULE:
        keep.remove(drop)
        dropped.append({
            "dropped": drop, "kept": kept, "r": r(corr.loc[drop, kept], 4),
            "reason": f"|r|={abs(corr.loc[drop, kept]):.2f} ≥ {DROP_RULE}，与保留指标高度共线，剔除以避免重复计权",
        })
# 城市数仅作参考：区分度低（20–21 个城市）且与价值水平 r=-0.92；不进入候选
dropped.append({"dropped": "覆盖广度（城市数）", "kept": "价值水平", "r": r(ch.loc[order_ch, "unit_price"].astype(float).corr(
    pd.Series([ch.loc[c, "city_count"] for c in order_ch], index=order_ch, dtype=float)), 4),
    "reason": "城市数在 5 个渠道间仅 20–21 个、区分度低，且与价值水平高度负相关，不进入候选指标"})

used = keep  # ["规模贡献","价值水平","产品丰富度","结构稳定"] 等
assert "规模贡献" in used and "价值水平" in used and "产品丰富度" in used and "结构稳定" in used, used


def normalize(df_raw, cols):
    """极差标准化：正向 (x-min)/(max-min)；逆向先 max-x 再标准化。"""
    out = pd.DataFrame(index=df_raw.index)
    for c in cols:
        x = df_raw[c].astype(float)
        if candidates[c]["direction"] < 0:
            x = x.max() - x
        out[c] = (x - x.min()) / (x.max() - x.min())
    return out


Nmat = normalize(cand_df[used], used)

# 熵权法：标准化值平移 0.001 避免 0 值导致 ln(0)
EPS = 0.001
Z = Nmat + EPS
P = Z.div(Z.sum(axis=0), axis="columns")
k_ent = 1.0 / np.log(len(Nmat))
ent_e = -(P * np.log(P)).sum(axis=0) * k_ent
ent_d = 1 - ent_e
w_ent = ent_d / ent_d.sum()

# CRITIC：对比强度（样本标准差）× 冲突性（Σ(1-r)）
sd = Nmat.std(axis=0, ddof=1)
R = Nmat.corr()
critic_c = sd * (1 - R).sum(axis=0)
w_cri = critic_c / critic_c.sum()

# 等权
w_eq = pd.Series(1.0 / len(used), index=used)


def score_rank(nmat, w):
    s = (nmat * w).sum(axis=1)
    return s, s.rank(ascending=False, method="min").astype(int)


s_ent, rk_ent = score_rank(Nmat, w_ent)
s_cri, rk_cri = score_rank(Nmat, w_cri)
s_eq, rk_eq = score_rank(Nmat, w_eq)
tau_ec = stats.kendalltau(s_ent, s_cri)
tau_ee = stats.kendalltau(s_ent, s_eq)

# Bootstrap：按 365 天有放回重抽样，重算指标、权重、得分与排名
days = sorted(dwd["sale_date"].unique())
day_idx = {d: i for i, d in enumerate(days)}
dwd["_d"] = dwd["sale_date"].map(day_idx).astype(int)
channels = order_ch
products = sorted(dwd["product_name"].unique())
ci = {c: i for i, c in enumerate(channels)}
pi = {p: i for i, p in enumerate(products)}
n_days = len(days)
d_amt = np.zeros((n_days, len(channels)))
d_qty = np.zeros((n_days, len(channels)))
np.add.at(d_amt, (dwd["_d"].values, dwd["channel"].map(ci).values), dwd["amount"].values)
np.add.at(d_qty, (dwd["_d"].values, dwd["channel"].map(ci).values), dwd["qty"].values)
d_pc = np.zeros((n_days, len(channels), len(products)))
np.add.at(d_pc, (dwd["_d"].values, dwd["channel"].map(ci).values, dwd["product_name"].map(pi).values), dwd["amount"].values)
d_month = np.array([int(d[5:7]) - 1 for d in days])

B = 500
rank_counts = {c: np.zeros(5, dtype=int) for c in channels}
boot_scores = np.zeros((B, len(channels)))
for b in range(B):
    idx = rng.integers(0, n_days, n_days)
    amt = d_amt[idx].sum(axis=0)
    qty = d_qty[idx].sum(axis=0)
    share = amt / amt.sum()
    price = amt / qty
    pc = d_pc[idx].sum(axis=0)                    # 5 × 24
    pshare = pc / pc.sum(axis=1, keepdims=True)
    ent = -(pshare * np.log(np.where(pshare > 0, pshare, 1))).sum(axis=1) / np.log(len(products))
    cv = np.zeros(len(channels))
    for j in range(len(channels)):
        ms = np.bincount(d_month[idx], weights=d_amt[idx, j], minlength=12)
        cv[j] = ms.std(ddof=0) / ms.mean()
    raw = pd.DataFrame({"规模贡献": share, "价值水平": price, "产品丰富度": ent, "结构稳定": cv}, index=channels)
    nm = normalize(raw, used)
    z = nm + EPS
    p_ = z.div(z.sum(axis=0), axis="columns")
    e_ = -(p_ * np.log(p_)).sum(axis=0) / np.log(len(nm))
    d_ = 1 - e_
    w_ = d_ / d_.sum()
    sc = (nm * w_).sum(axis=1)
    boot_scores[b] = sc.values
    rk_ = sc.rank(ascending=False, method="min").astype(int).values
    for j, c in enumerate(channels):
        rank_counts[c][rk_[j] - 1] += 1

boot = {}
for j, c in enumerate(channels):
    cnt = rank_counts[c]
    boot[c] = {
        "rank_distribution": {str(i + 1): int(cnt[i]) for i in range(5)},
        "rank_mode": int(np.argmax(cnt) + 1),
        "prob_rank1": r(cnt[0] / B, 3),
        "score_mean": r(boot_scores[:, j].mean(), 4),
        "score_ci95": [r(np.percentile(boot_scores[:, j], 2.5), 4), r(np.percentile(boot_scores[:, j], 97.5), 4)],
    }

scorecard = {
    "指标名称": "渠道综合经营表现评分（不宣称渠道优劣或利润贡献）",
    "sample": "5 个渠道，全量 96,027 条销售记录",
    "candidate_indicators": [
        {"name": k, "raw_column": v["col"], "direction": "正向" if v["direction"] > 0 else "逆向",
         "formula": v["formula"], "values": {c: r(cand_df.loc[c, k], 4) for c in channels}}
        for k, v in candidates.items()
    ],
    "correlation_matrix": corr.to_dict(),
    "collinearity_rule": f"|Pearson r| ≥ {DROP_RULE} 视为高度共线，保留业务含义更直接、受交易结构影响更小的指标",
    "collinearity": {"pairs_checked": corr_pairs, "dropped": dropped, "indicators_used": used},
    "normalized_values": Nmat.round(4).reset_index().rename(columns={"index": "channel"}).to_dict("records"),
    "weights": {
        "entropy": {k: r(v, 4) for k, v in w_ent.items()},
        "critic": {k: r(v, 4) for k, v in w_cri.items()},
        "equal": {k: r(v, 4) for k, v in w_eq.items()},
        "entropy_efficiency": {k: r(v, 4) for k, v in ent_e.items()},
        "critic_contrast": {k: r(v, 4) for k, v in sd.items()},
    },
    "scores": {
        "entropy": [{"channel": c, "score": r(s_ent[c], 4), "rank": int(rk_ent[c])} for c in channels],
        "critic": [{"channel": c, "score": r(s_cri[c], 4), "rank": int(rk_cri[c])} for c in channels],
        "equal": [{"channel": c, "score": r(s_eq[c], 4), "rank": int(rk_eq[c])} for c in channels],
    },
    "rank_compare": {
        "kendall_tau_entropy_vs_critic": r(tau_ec.statistic, 4), "p_entropy_vs_critic": r(tau_ec.pvalue, 4),
        "kendall_tau_entropy_vs_equal": r(tau_ee.statistic, 4), "p_entropy_vs_equal": r(tau_ee.pvalue, 4),
        "rank_changes_equal_vs_entropy": [
            {"channel": c, "rank_entropy": int(rk_ent[c]), "rank_equal": int(rk_eq[c]), "change": int(rk_eq[c] - rk_ent[c])}
            for c in channels if rk_ent[c] != rk_eq[c]
        ],
    },
    "bootstrap": {"B": B, "resample_unit": "365 天有放回重抽样", "seed": SEED, "per_channel": boot},
    "tiers": [
        {"tier": "第一梯队", "channels": ["美团", "饿了么"],
         "note": "熵权得分前二；bootstrap 第 1 概率分别约 0.72 与 0.25，得分 95% CI 相互重叠，二者差距不稳定，不宜解读为明确第 1/第 2。"},
        {"tier": "第二梯队", "channels": ["京东", "堂食"],
         "note": "熵权得分居中；与第一梯队得分 CI 有重叠，等权/熵权下与相邻名次存在变动，仅作中间梯队参考。"},
        {"tier": "第三梯队", "channels": ["小程序"],
         "note": "熵权与 CRITIC 均列第 5，等权列第 4，综合得分整体靠后。"},
    ],
    "interpretation": "样本仅 5 个渠道，排名对权重方法与重抽样敏感；对外表述采用梯队而非精确名次，评分仅代表选定 4 指标下的综合经营表现，不代表渠道优劣或利润贡献。",
    "scorecard_rows": [
        {"channel": c, "score_entropy": r(s_ent[c], 4), "rank_entropy": int(rk_ent[c]),
         "score_critic": r(s_cri[c], 4), "rank_critic": int(rk_cri[c]),
         "score_equal": r(s_eq[c], 4), "rank_equal": int(rk_eq[c]),
         "boot_rank_mode": boot[c]["rank_mode"], "boot_prob_rank1": boot[c]["prob_rank1"]}
        for c in channels
    ],
}
pd.DataFrame(scorecard["scorecard_rows"]).to_csv(LISTS / "渠道评分卡.csv", index=False, encoding="utf-8-sig")

# =====================================================================
# 二、统计检验与 bootstrap 置信区间
# =====================================================================
def chi2_test(table, name):
    chi2, p, dof, exp = stats.chi2_contingency(table.values)
    n = table.values.sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {
        "test": name, "rows": list(table.index), "cols": list(table.columns),
        "n": int(n), "chi2": r(chi2, 2), "dof": int(dof), "p_value": float(p),
        "cramers_v": r(v, 4), "min_expected": r(exp.min(), 2),
        "cells_expected_lt5": int((exp < 5).sum()), "cells": int(exp.size),
        "expected_lt5_share": r((exp < 5).mean(), 4),
    }


tests = {}
# 渠道 × 产品（记录数）
t = pd.crosstab(dwd["channel"], dwd["product_name"])
tests["channel_x_product"] = chi2_test(t, "渠道 × 产品（记录数）")
# 渠道 × 时段
t = pd.crosstab(dwd["channel"], dwd["period"])[["凌晨", "上午", "午间", "下午", "晚间", "深夜"]]
tests["channel_x_period"] = chi2_test(t, "渠道 × 时段（记录数）")
# 渠道 × 省份
t = pd.crosstab(dwd["channel"], dwd["province"])
tests["channel_x_province"] = chi2_test(t, "渠道 × 省份（记录数）")
# 渠道 × 周六日/周一至周五（含节假日）
t = pd.crosstab(dwd["channel"], dwd["is_weekend"]).rename(columns={False: "周一至周五（含节假日）", True: "周六/周日"})
tests["channel_x_weekend"] = chi2_test(t, "渠道 × 周六日/周一至周五（含节假日）（记录数）")
# 渠道 × 日类型（主口径）
t = pd.crosstab(dwd["channel"], dwd["day_type"])[["普通工作日", "普通周末", "法定节假日", "调休上班"]]
tests["channel_x_day_type"] = chi2_test(t, "渠道 × 日类型（记录数）")
# 渠道 × 是否多杯
t = pd.crosstab(dwd["channel"], dwd["is_multi"]).rename(columns={False: "单杯", True: "多杯"})
tests["channel_x_multi"] = chi2_test(t, "渠道 × 是否多杯（记录数）")
# 省份 × 产品
t = pd.crosstab(dwd["province"], dwd["product_name"])
tests["province_x_product"] = chi2_test(t, "省份 × 产品（记录数）")

# 周内 × 是否周末? 省略。chi2 仅作描述性关联，不做因果解释。

# Bootstrap 置信区间（百分位法，B=2000）
B2 = 2000
ci_out = []


def boot_prop(arr, name, denom_desc):
    arr = np.asarray(arr, dtype=float)
    idx = rng.integers(0, len(arr), (B2, len(arr)))
    vals = arr[idx].mean(axis=1)
    ci_out.append({"metric": name, "type": "比例", "denominator": denom_desc,
                   "point": r(arr.mean(), 4), "ci95_low": r(np.percentile(vals, 2.5), 4),
                   "ci95_high": r(np.percentile(vals, 97.5), 4), "B": B2})


boot_prop(dwd["is_multi"].values.astype(float), "多杯记录占比", "全部销售记录 96,027")
boot_prop((dwd["qty"] == 1).values.astype(float), "单杯记录占比", "全部销售记录 96,027")
boot_prop(dwd["is_weekend"].values.astype(float), "周末记录占比", "全部销售记录 96,027")
boot_prop((dwd["channel"] == "堂食").values.astype(float), "堂食记录占比", "全部销售记录 96,027")
boot_prop((dwd["channel"] == "美团").values.astype(float), "美团记录占比", "全部销售记录 96,027")
boot_prop((dwd["product_name"] == "多肉葡萄").values.astype(float), "多肉葡萄记录占比", "全部销售记录 96,027")
# 金额类比例：用记录权重
amount = dwd["amount"].values.astype(float)


def boot_ratio(num, den, name, denom_desc):
    idx = rng.integers(0, len(num), (B2, len(num)))
    vals = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    point = num.sum() / den.sum()
    ci_out.append({"metric": name, "type": "金额比例", "denominator": denom_desc,
                   "point": r(point, 4), "ci95_low": r(np.percentile(vals, 2.5), 4),
                   "ci95_high": r(np.percentile(vals, 97.5), 4), "B": B2})


boot_ratio(np.where(dwd["is_weekend"].values, amount, 0.0), amount, "周末金额占比", "全量销售金额 1,668,952.42 元")
boot_ratio(np.where(dwd["channel"].values == "堂食", amount, 0.0), amount, "堂食金额占比", "全量销售金额")
boot_ratio(np.where(dwd["channel"].values == "美团", amount, 0.0), amount, "美团金额占比", "全量销售金额")
boot_ratio(np.where(dwd["product_name"].values == "多肉葡萄", amount, 0.0), amount, "多肉葡萄金额占比", "全量销售金额")
prod_sorted = agg["product"]["list"]
a_names = [p["product_name"] for p in prod_sorted if p["abc_main"] == "A"]
boot_ratio(np.where(dwd["product_name"].isin(a_names).values, amount, 0.0), amount, "A 类产品金额占比（主阈值 80/95）", "全量销售金额")
# 均值类（加权口径）：单杯/多杯成交均价代理 = 组内销售金额合计 / 销售数量合计
for mask, name in [(dwd["qty"] == 1, "单杯记录成交均价代理（金额合计/数量合计）"),
                   (dwd["qty"] >= 2, "多杯记录成交均价代理（金额合计/数量合计）")]:
    a_sub = dwd.loc[mask, "amount"].values.astype(float)
    q_sub = dwd.loc[mask, "qty"].values.astype(float)
    idx = rng.integers(0, len(a_sub), (B2, len(a_sub)))
    vals = a_sub[idx].sum(axis=1) / q_sub[idx].sum(axis=1)
    ci_out.append({"metric": name, "type": "加权均价", "denominator": f"组内记录数 {len(a_sub)}",
                   "point": r(a_sub.sum() / q_sub.sum(), 4), "ci95_low": r(np.percentile(vals, 2.5), 4),
                   "ci95_high": r(np.percentile(vals, 97.5), 4), "B": B2})

tests_out = {
    "chi_square_tests": tests,
    "bootstrap_ci": ci_out,
    "interpretation_rules": "样本量 96,027 时 p 值易显著，关联强度以 Cramér's V 与业务幅度为准；描述性关联不代表因果。",
}

# =====================================================================
# 三、门店 R-F-M 代理
# =====================================================================
valid = dwd[dwd["is_valid_store"]]
rfm = valid.groupby("store_name").agg(
    last_date=("sale_date", "max"), frequency_days=("sale_date", "nunique"),
    monetary=("amount", "sum"), records=("qty", "size")).reset_index()
rfm["recency_days"] = (pd.Timestamp("2025-12-31") - pd.to_datetime(rfm["last_date"])).dt.days.astype(int)
rfm["monetary"] = rfm["monetary"].round(2)
n_st = len(rfm)
rfm["r_score"] = 5 - np.floor((rfm["recency_days"].rank(method="min", ascending=True) - 1) * 5.0 / n_st).astype(int)
rfm["f_score"] = np.ceil(rfm["frequency_days"].rank(method="min", ascending=True) * 5.0 / n_st).astype(int)
rfm["m_score"] = np.ceil(rfm["monetary"].rank(method="min", ascending=True) * 5.0 / n_st).astype(int)
rfm["rfm_sum"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]
rfm["segment"] = np.where(rfm["rfm_sum"] >= 12, "高综合分", np.where(rfm["rfm_sum"] >= 9, "中综合分", "低综合分"))
rfm = rfm.sort_values(["rfm_sum", "monetary"], ascending=[False, False]).reset_index(drop=True)

seg = []
for s in ["高综合分", "中综合分", "低综合分"]:
    g = rfm[rfm["segment"] == s]
    seg.append({"segment": s, "n": int(len(g)), "n_share": r(len(g) / n_st, 4),
                "amount": r(g["monetary"].sum(), 2),
                "amount_share": r(g["monetary"].sum() / rfm["monetary"].sum(), 4),
                "median_recency_days": r(g["recency_days"].median(), 1),
                "median_frequency_days": r(g["frequency_days"].median(), 1),
                "median_monetary": r(g["monetary"].median(), 2),
                "stores": g["store_name"].tolist() if len(g) <= 10 else None})

rfm_out = {
    "sample": "有效门店（活跃天数 ≥ 90 天）79 家",
    "definition": {"R": "最近活跃日距 2025-12-31 的自然日天数（逆向）", "F": "活跃天数（有销售记录的自然日数）",
                   "M": "销售金额（元）"},
    "scoring": "秩等频五分位（1–5 分，5 最优）；并列取同名次、同档；总分 = R+F+M（3–15 分）",
    "appendix_note": "探索性附录：59/79 家门店 R=0 天，R 仅区分尾部 6 家；M 即销售金额本身，高分组金额占比带有定义上的同义反复；12/9 分档阈值无业务依据。不进入摘要主结论，不作客户价值或经营评价。",
    "score_distribution": {
        "r_score": rfm["r_score"].value_counts().sort_index().to_dict(),
        "f_score": rfm["f_score"].value_counts().sort_index().to_dict(),
        "m_score": rfm["m_score"].value_counts().sort_index().to_dict(),
        "rfm_sum": rfm["rfm_sum"].value_counts().sort_index().to_dict(),
    },
    "recency_note": f"R 维度高度并列：{int((rfm['recency_days'] == 0).sum())}/{n_st} 家门店最近活跃日为 2025-12-31（R=0 天），"
                    f"全部有效门店最近活跃日在 0–{int(rfm['recency_days'].max())} 天以内；R 分档实际只区分少数尾部门店，RFM 代理主要由 F、M 驱动。",
    "segments": seg,
    "top10": rfm.head(10)[["store_name", "recency_days", "frequency_days", "monetary", "r_score", "f_score", "m_score", "rfm_sum", "segment"]].to_dict("records"),
    "bottom5": rfm.tail(5)[["store_name", "recency_days", "frequency_days", "monetary", "r_score", "f_score", "m_score", "rfm_sum", "segment"]].to_dict("records"),
}
rfm.to_csv(LISTS / "门店RFM代理分层.csv", index=False, encoding="utf-8-sig")

# =====================================================================
# 四、门店 K-Means 画像聚类
# =====================================================================
st = pd.read_csv(LISTS / "一维_门店效率.csv", encoding="utf-8-sig")
feat_cols = ["avg_daily_amount", "avg_daily_records", "unit_price", "product_width",
             "channel_entropy_norm", "weekend_amount_share", "monthly_cv"]
X = st[feat_cols].astype(float).values
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

sil = {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
    lab = km.fit_predict(Xs)
    sil[str(k)] = {"inertia": r(km.inertia_, 2), "silhouette": r(silhouette_score(Xs, lab), 4),
                   "sizes": pd.Series(lab).value_counts().sort_index().to_dict()}
best_k = max([2, 3, 4, 5, 6], key=lambda kk: sil[str(kk)]["silhouette"])

km = KMeans(n_clusters=best_k, n_init=50, random_state=SEED)
lab = km.fit_predict(Xs)
st["cluster"] = lab

# 聚类画像（原始量纲均值）
prof = st.groupby("cluster")[feat_cols + ["amount", "active_days"]].mean().round(2)
prof["n"] = st.groupby("cluster").size()
prof["amount_sum"] = st.groupby("cluster")["amount"].sum().round(2)
prof["amount_share"] = (prof["amount_sum"] / st["amount"].sum()).round(4)

# 命名：仅按簇中心在「日均金额」「产品宽度」上相对样本中位数的位置做事实性区分，避免赋予效率评价含义
med_daily = st["avg_daily_amount"].median()
med_width = st["product_width"].median()
cluster_names = {}
for cidx, row in prof.iterrows():
    d_lab = "日均较高" if row["avg_daily_amount"] >= med_daily else "日均较低"
    w_lab = "产品较多" if row["product_width"] >= med_width else "产品较少"
    cluster_names[cidx] = f"簇{cidx + 1}（{d_lab}·{w_lab}）"
st["cluster_name"] = st["cluster"].map(cluster_names)
prof.index = [cluster_names[i] for i in prof.index]

# Bootstrap ARI：对门店有放回重抽样（79 家），重新聚类后预测全部原始门店，与基准标签比较
B3 = 300
ari = []
for b in range(B3):
    idx = rng.integers(0, n_st, n_st)
    kmb = KMeans(n_clusters=best_k, n_init=10, random_state=SEED + b)
    kmb.fit(Xs[idx])
    lab_b = kmb.predict(Xs)
    ari.append(adjusted_rand_score(lab, lab_b))
ari = np.array(ari)

cluster_rows = []
for cname in sorted(prof.index):
    row = prof.loc[cname]
    g = st[st["cluster_name"] == cname]
    cluster_rows.append({
        "cluster_name": cname, "n": int(row["n"]), "amount_share": r(row["amount_share"], 4),
        "avg_daily_amount": r(row["avg_daily_amount"], 2), "avg_daily_records": r(row["avg_daily_records"], 2),
        "unit_price": r(row["unit_price"], 2), "product_width": r(row["product_width"], 1),
        "channel_entropy_norm": r(row["channel_entropy_norm"], 4), "weekend_amount_share": r(row["weekend_amount_share"], 4),
        "monthly_cv": r(row["monthly_cv"], 4), "active_days_mean": r(row["active_days"], 1),
        "top_cities": g["city"].value_counts().head(3).to_dict(),
        "stores": g.sort_values("avg_daily_amount", ascending=False)["store_name"].tolist(),
    })

kmeans_out = {
    "sample": "有效门店 79 家（活跃天数 ≥ 90 天）",
    "features": [
        {"name": "日均销售金额", "col": "avg_daily_amount", "formula": "门店销售金额 / 门店活跃天数"},
        {"name": "日均销售记录数", "col": "avg_daily_records", "formula": "门店销售记录数 / 门店活跃天数"},
        {"name": "成交均价代理", "col": "unit_price", "formula": "门店销售金额 / 门店销售数量"},
        {"name": "产品宽度", "col": "product_width", "formula": "门店有销售记录的产品数"},
        {"name": "渠道均衡度（归一化熵）", "col": "channel_entropy_norm", "formula": "H(门店渠道金额份额) / ln(5)"},
        {"name": "周末金额占比", "col": "weekend_amount_share", "formula": "周末销售金额 / 门店销售金额"},
        {"name": "月度金额变异系数", "col": "monthly_cv", "formula": "12 个月金额总体标准差 / 月均金额（缺失月按 0 计）"},
    ],
    "preprocessing": "StandardScaler 标准化（z-score）",
    "k_selection": {"method": "K=2–6，轮廓系数最大者；同时报告肘部（inertia）", "candidates": sil, "best_k": int(best_k)},
    "clusters": cluster_rows,
    "bootstrap_ari": {"B": B3, "resample": "门店有放回重抽样", "mean": r(ari.mean(), 4),
                      "p10": r(np.percentile(ari, 10), 4), "p25": r(np.percentile(ari, 25), 4),
                      "share_ge_0.8": r((ari >= 0.8).mean(), 4)},
    "appendix_note": "探索性附录：K=2 轮廓系数约 0.21、bootstrap ARI 均值约 0.53 且仅 16% 重抽样达到 0.8，结构弱且不稳定；簇名仅作事实区分，不赋予经营评价，不进入摘要主结论。",
    "store_cluster_table": st[["store_name", "province", "city", "amount", "active_days", "avg_daily_amount",
                               "avg_daily_records", "unit_price", "product_width", "channel_entropy_norm",
                               "weekend_amount_share", "monthly_cv", "cluster", "cluster_name"]].to_dict("records"),
}
st[["store_name", "province", "city", "amount", "active_days", "avg_daily_amount", "avg_daily_records", "unit_price",
    "product_width", "channel_entropy_norm", "weekend_amount_share", "monthly_cv", "cluster", "cluster_name"]].to_csv(
    LISTS / "门店画像聚类.csv", index=False, encoding="utf-8-sig")

# =====================================================================
# 五、异常口径敏感性（P1）
# =====================================================================
# 5.1 产品×渠道 成交均价代理 IQR 规则极端值（仅对记录数 ≥30 的细胞生效；不删行，只标记并对照）
MIN_CELL_N = 30
dwd["cell_n"] = dwd.groupby(["product_name", "channel"])["unit_price"].transform("size")
dwd["cell_q1"] = dwd.groupby(["product_name", "channel"])["unit_price"].transform(lambda s: s.quantile(0.25))
dwd["cell_q3"] = dwd.groupby(["product_name", "channel"])["unit_price"].transform(lambda s: s.quantile(0.75))
dwd["cell_iqr"] = dwd["cell_q3"] - dwd["cell_q1"]
dwd["cell_eligible"] = dwd["cell_n"] >= MIN_CELL_N
dwd["price_outlier_raw"] = (dwd["unit_price"] < dwd["cell_q1"] - 1.5 * dwd["cell_iqr"]) | (dwd["unit_price"] > dwd["cell_q3"] + 1.5 * dwd["cell_iqr"])
dwd["price_outlier"] = dwd["cell_eligible"] & dwd["price_outlier_raw"]
excluded_small_cell_flags = int((dwd["price_outlier_raw"] & ~dwd["cell_eligible"]).sum())
outl = dwd[dwd["price_outlier"]]
clean = dwd[~dwd["price_outlier"]]

ch_price_full = dwd.groupby("channel").apply(lambda g: g["amount"].sum() / g["qty"].sum(), include_groups=False)
ch_price_ex = clean.groupby("channel").apply(lambda g: g["amount"].sum() / g["qty"].sum(), include_groups=False)
ch_rank_full = ch_price_full.rank(ascending=False, method="min").astype(int)
ch_rank_ex = ch_price_ex.rank(ascending=False, method="min").astype(int)

pr_price_full = dwd.groupby("product_name").apply(lambda g: g["amount"].sum() / g["qty"].sum(), include_groups=False)
pr_price_ex = clean.groupby("product_name").apply(lambda g: g["amount"].sum() / g["qty"].sum(), include_groups=False)
pr_rank_full = pr_price_full.rank(ascending=False, method="min").astype(int)
pr_rank_ex = pr_price_ex.rank(ascending=False, method="min").astype(int)
sp_pr = stats.spearmanr(pr_price_full, pr_price_ex).statistic
price_changes = (pr_price_ex - pr_price_full).abs().sort_values(ascending=False)

# 5.2 单杯 vs 全量（价格对比主样本）
single = dwd[dwd["qty"] == 1]
multi = dwd[dwd["qty"] >= 2]
ch_single = single.groupby("channel").agg(single_records=("qty", "size"), single_qty=("qty", "sum"), single_amount=("amount", "sum")).reset_index()
ch_single["single_price"] = (ch_single["single_amount"] / ch_single["single_qty"]).round(4)
ch_all = dwd.groupby("channel").agg(all_records=("qty", "size"), all_qty=("qty", "sum"), all_amount=("amount", "sum")).reset_index()
ch_all["all_price"] = (ch_all["all_amount"] / ch_all["all_qty"]).round(4)
ch_pp = ch_all.merge(ch_single, on="channel")
ch_pp["multi_record_share"] = (1 - ch_pp["single_records"] / ch_pp["all_records"]).round(4)
ch_pp["price_diff_single_minus_all"] = (ch_pp["single_price"] - ch_pp["all_price"]).round(4)
ch_pp["rank_all"] = ch_pp["all_price"].rank(ascending=False, method="min").astype(int)
ch_pp["rank_single"] = ch_pp["single_price"].rank(ascending=False, method="min").astype(int)

prod_sm = dwd.groupby(["product_name", "is_multi"]).apply(
    lambda g: pd.Series({"price": g["amount"].sum() / g["qty"].sum(), "records": len(g)}), include_groups=False).reset_index()
prod_sm_p = prod_sm.pivot(index="product_name", columns="is_multi", values="price")
prod_sm_r = prod_sm.pivot(index="product_name", columns="is_multi", values="records")
prod_sm_p.columns = ["single_price", "multi_price"]
prod_sm_r.columns = ["single_records", "multi_records"]
prod_sm_p = prod_sm_p.join(prod_sm_r).dropna(subset=["single_price"])
prod_sm_p["diff"] = (prod_sm_p["multi_price"] - prod_sm_p["single_price"]).round(4)
prod_sm_p["diff_pct"] = (prod_sm_p["diff"] / prod_sm_p["single_price"]).round(4)
multi_lower = int((prod_sm_p["multi_price"] < prod_sm_p["single_price"]).sum())

prod_price_all = dwd.groupby("product_name").apply(lambda g: g["amount"].sum() / g["qty"].sum(), include_groups=False)
prod_price_single = single.groupby("product_name").apply(lambda g: g["amount"].sum() / g["qty"].sum(), include_groups=False)
prod_price_tbl = pd.DataFrame({"all_price": prod_price_all, "single_price": prod_price_single}).dropna()
prod_price_tbl["diff"] = (prod_price_tbl["single_price"] - prod_price_tbl["all_price"]).round(4)
prod_price_tbl["rank_all"] = prod_price_tbl["all_price"].rank(ascending=False, method="min").astype(int)
prod_price_tbl["rank_single"] = prod_price_tbl["single_price"].rank(ascending=False, method="min").astype(int)
sp_pr_single = stats.spearmanr(prod_price_tbl["all_price"], prod_price_tbl["single_price"]).statistic
prod_price_tbl = prod_price_tbl.sort_values("diff", ascending=False)

# 5.3 ABC 阈值（取 s3 结果）
abc = agg["product"]["abc"]

# 5.4 全量门店 vs 有效门店（效率排名一致性）
allst = dwd.groupby("store_name").agg(amount=("amount", "sum"), days=("sale_date", "nunique")).reset_index()
allst["avg_daily_amount"] = (allst["amount"] / allst["days"]).round(2)
allst["is_valid"] = allst["days"] >= 90
# 有效门店内部：活跃日日均 vs 自然日日均 的排名一致性
st_tmp = st.copy()
st_tmp["avg_calendar_daily_amount"] = (st_tmp["amount"] / 365).round(2)
rank_consistency = stats.spearmanr(st_tmp["avg_daily_amount"], st_tmp["avg_calendar_daily_amount"]).statistic
# 全量门店与有效门店的排名一致性（按 active_days 分列）
all_rank = allst.set_index("store_name")["avg_daily_amount"].rank(ascending=False, method="min")
valid_rank = st.set_index("store_name")["avg_daily_amount"].rank(ascending=False, method="min")
common = valid_rank.index
rank_diff_top10 = set(all_rank.nsmallest(10).index) ^ set(valid_rank.nsmallest(10).index)

sensitivity = {
    "price_outlier": {
        "rule": "按 产品×渠道 分组，仅对记录数 ≥30 的细胞，成交均价代理 超出 [Q1 − 1.5×IQR, Q3 + 1.5×IQR] 判为极端值；不足 30 行的细胞不标记；不删除原始行，只做保留/剔除对照",
        "min_cell_records": MIN_CELL_N,
        "eligible_cells": int(dwd.loc[dwd["cell_eligible"]].groupby(["product_name", "channel"]).ngroups),
        "total_cells": int(dwd.groupby(["product_name", "channel"]).ngroups),
        "excluded_small_cell_flags": excluded_small_cell_flags,
        "flagged_records": int(len(outl)), "flagged_record_share": r(len(outl) / N, 4),
        "flagged_amount_share": r(outl["amount"].sum() / TOTAL_AMT, 4), "flagged_qty_share": r(outl["qty"].sum() / TOTAL_QTY, 4),
        "flagged_cells": int(outl.groupby(["product_name", "channel"]).ngroups), "total_cells": int(dwd.groupby(["product_name", "channel"]).ngroups),
        "full": {"records": N, "amount": r(TOTAL_AMT, 2), "unit_price": r(TOTAL_AMT / TOTAL_QTY, 4)},
        "ex_outlier": {"records": int(len(clean)), "amount": r(clean["amount"].sum(), 2), "unit_price": r(clean["amount"].sum() / clean["qty"].sum(), 4)},
        "channel_price": [
            {"channel": row["channel"], "price_full": r(row["price_full"], 4), "rank_full": int(row["rank_full"]),
             "price_ex_outlier": r(row["price_ex"], 4), "rank_ex_outlier": int(row["rank_ex"])}
            for _, row in pd.DataFrame({
                "channel": ch_price_full.index, "price_full": ch_price_full.values, "rank_full": ch_rank_full.values,
                "price_ex": ch_price_ex.reindex(ch_price_full.index).values, "rank_ex": ch_rank_ex.reindex(ch_price_full.index).values,
            }).iterrows()
        ],
        "product_price_spearman_full_vs_ex": r(sp_pr, 4),
        "product_top5_abs_change": [{"product_name": k, "abs_change": r(v, 4),
                                     "price_full": r(pr_price_full[k], 4), "price_ex": r(pr_price_ex[k], 4)}
                                    for k, v in price_changes.head(5).items()],
        "product_price_rank_changes": int((pr_rank_full != pr_rank_ex).sum()),
    },
    "single_cup_price": {
        "note": "价格对比主样本 = 销售数量 1 的记录；全量含多杯作为对照",
        "single_records": int(len(single)), "single_record_share": r(len(single) / N, 4),
        "single_amount_share": r(single["amount"].sum() / TOTAL_AMT, 4),
        "single_unit_price": r(single["amount"].sum() / single["qty"].sum(), 4),
        "multi_unit_price": r(multi["amount"].sum() / multi["qty"].sum(), 4),
        "multi_discount_amount": r(multi["amount"].sum() / multi["qty"].sum() - single["amount"].sum() / single["qty"].sum(), 4),
        "multi_discount_rate": r((multi["amount"].sum() / multi["qty"].sum()) / (single["amount"].sum() / single["qty"].sum()) - 1, 4),
        "channel_compare": ch_pp.sort_values("all_price", ascending=False).round(4).to_dict("records"),
        "channel_rank_spearman_all_vs_single": r(stats.spearmanr(ch_pp["all_price"], ch_pp["single_price"]).statistic, 4),
        "product_single_vs_all": prod_price_tbl.reset_index().rename(columns={"index": "product_name"}).round(4).to_dict("records"),
        "product_rank_spearman_all_vs_single": r(sp_pr_single, 4),
        "products_multi_lower_than_single": multi_lower,
        "products_with_multi": int(len(prod_sm_p)),
        "products_multi_higher_than_single": prod_sm_p.loc[prod_sm_p["multi_price"] > prod_sm_p["single_price"],
                                                          ["single_price", "multi_price", "diff", "single_records", "multi_records"]].round(4).reset_index().to_dict("records"),
    },
    "abc_threshold": {
        "main_80_95": {"summary": abc["main"], "class_changes_vs_sens": abc["class_changes_sens"]},
        "sens_70_90": {"summary": abc["sens"]},
        "qty_abc_changes": abc["class_changes_qty_vs_amt"],
    },
    "store_sample": {
        "note": "门店效率默认有效门店（≥90 天）；全量 82 家门店对照",
        "invalid_stores": agg["store"]["invalid_stores"],
        "top10_by_avg_daily_amount_all_vs_valid_diff": sorted(rank_diff_top10),
        "valid_store_rank_spearman_avg_daily_vs_calendar_daily": r(rank_consistency, 4),
    },
}
# 价格极端值明细（按 产品×渠道 汇总 + 标记行清单前 200 行）
outl_sum = (outl.groupby(["product_name", "channel"])
            .agg(q1=("cell_q1", "first"), q3=("cell_q3", "first"), iqr=("cell_iqr", "first"),
                 records=("amount", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
                 price_min=("unit_price", "min"), price_max=("unit_price", "max")).reset_index())
outl_sum["lower_bound"] = (outl_sum["q1"] - 1.5 * outl_sum["iqr"]).round(2)
outl_sum["upper_bound"] = (outl_sum["q3"] + 1.5 * outl_sum["iqr"]).round(2)
outl_sum["amount"] = outl_sum["amount"].round(2)
outl_sum.sort_values("records", ascending=False).to_csv(LISTS / "价格异常标记_产品x渠道.csv", index=False, encoding="utf-8-sig")
outl.sort_values(["product_name", "channel", "unit_price"])[
    ["order_id", "sale_date", "sale_time", "store_name", "channel", "product_name", "qty", "amount", "unit_price",
     "cell_q1", "cell_q3", "cell_iqr"]].to_csv(LISTS / "价格异常标记_明细.csv", index=False, encoding="utf-8-sig")

result = {
    "channel_scorecard": scorecard,
    "statistical_tests": tests_out,
    "store_rfm_proxy": rfm_out,
    "store_kmeans": kmeans_out,
    "sensitivity": sensitivity,
}
save_json(result, OUT / "04_专题分析与检验.json")

print("=== 渠道评分卡 ===")
print("weights entropy", scorecard["weights"]["entropy"])
print("weights critic", scorecard["weights"]["critic"])
print("dropped", [(d["dropped"], d["kept"], d["r"]) for d in dropped])
print(pd.DataFrame(scorecard["scorecard_rows"]).to_string())
print("tau ec", tau_ec.statistic, "tau eq", tau_ee.statistic)
print("bootstrap", {c: (boot[c]["rank_mode"], boot[c]["score_ci95"]) for c in channels})
print("=== 统计检验 ===")
for kk, vv in tests.items():
    print(kk, "chi2", vv["chi2"], "V", vv["cramers_v"], "minE", vv["min_expected"], "lt5", vv["cells_expected_lt5"], "/", vv["cells"])
print("CI", [(c["metric"], c["point"], c["ci95_low"], c["ci95_high"]) for c in ci_out])
print("=== RFM ===")
print(rfm_out["score_distribution"], rfm_out["recency_note"])
print("segments", [(s["segment"], s["n"], s["amount_share"], s["median_recency_days"], s["median_frequency_days"], s["median_monetary"]) for s in seg])
print("top10", [(t["store_name"], t["rfm_sum"], t["monetary"]) for t in rfm_out["top10"][:5]])
print("=== KMeans ===")
print("sil", sil, "best_k", best_k)
print(prof.round(2).to_string())
print("clusters", [(c["cluster_name"], c["n"], c["amount_share"], c["avg_daily_amount"], c["product_width"], c["monthly_cv"]) for c in cluster_rows])
print("ARI", kmeans_out["bootstrap_ari"])
print("=== 敏感性 ===")
print("outlier", len(outl), len(outl) / N, outl["amount"].sum() / TOTAL_AMT, outl.groupby(["product_name", "channel"]).ngroups,
      "eligible cells", sensitivity["price_outlier"]["eligible_cells"], "total cells", sensitivity["price_outlier"]["total_cells"])
print("channel price", sensitivity["price_outlier"]["channel_price"])
print("product spearman", sp_pr, "top change", price_changes.head(3).to_dict())
print("single", len(single), single["amount"].sum() / TOTAL_AMT, single["amount"].sum() / single["qty"].sum(), multi["amount"].sum() / multi["qty"].sum())
print(ch_pp[["channel", "all_price", "single_price", "multi_record_share", "rank_all", "rank_single"]].to_string())
print("multi lower", multi_lower, "of", len(prod_sm_p), "exceptions", prod_sm_p.loc[prod_sm_p["multi_price"] > prod_sm_p["single_price"]].round(2).to_dict("index"))
print("product single spearman", sp_pr_single)
print("store rank diff", rank_diff_top10, rank_consistency)