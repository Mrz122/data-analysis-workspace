# -*- coding: utf-8 -*-
"""项目 11 深入分析 · 单一入口（数据分析练习 · Olist 公开数据集）

目的（承接项目 11 背景）：97% 客户只买一次，增长的第二曲线在复购；但 RFM 只能做事后分层。
本脚本以“复购能否被提前识别、由什么驱动、履约—评价链是否是杠杆”为主线，分四阶段：

  阶段 1（H1 复购结构）：首单→二单的生存分析（Kaplan-Meier + Cox）
      问：复购间隔多长？谁更容易复购？→ 有稳定结构，但个体区分度弱。
  阶段 2（H2 履约—评价链）：交付/延迟/运费 → 评价 → 180 天复购
      问：履约问题是否经由评价拖累复购？→ 前半段很强（IPW ATT −1.70 分），后半段几乎为零
      （评价/延迟对复购无显著解释），原假设在复购端不成立。
  阶段 3（H3 低分归因）：葡语评论文本 NLP
      问：低分具体在抱怨什么？→ 物流主题约一半，给出可监控的运营标签。
  阶段 4（继续分析，得到最终结果）：复购到底由什么驱动、能预测到什么程度？
      问：既然履约—评价不是杠杆，购前特征能预测多少？购后体验有没有增量？复购去向哪里？
      → 购前特征（品类、多品购物车、分期、金额、交付时长）把 5 折 OOF AUC 提到约 0.61，
        购后体验特征零增量；Top10% 风险组复购率约 5.0%（lift 1.79），仅捕获 17.9% 复购者；
        复购者约 45% 留在同品类（独立性基线约 21%）。结论：复购是“品类/购物篮结构”主导，
        个体排序只有轻度价值；履约应作为服务 KPI，而不是复购杠杆。

产出：
  out/10_生存分析.json      out/11_履约与评价.json
  out/12_评价NLP.json       out/13_复购驱动.json
  figs/fig_survival_km.png  figs/fig_survival_forest.png  figs/fig_fulfillment_chain.png
  figs/fig_nlp_topics.png   figs/fig_repeat_drivers.png

用法：python 09_深入分析/deep_analysis.py
（Notebook 直接 import 本模块的阶段函数，逻辑与脚本完全同源，避免两份代码漂移。）
"""
import os
import re
import json
import html
import warnings
import unicodedata

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import statsmodels.api as sm
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import multivariate_logrank_test
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _common import (load_clean_orders, first_order_table, order_reviews,
                     HORIZONS, COHORT_CUTOFF, SNAP, OUT, FIG, PALETTE)

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def pct(x):
    return round(float(x) * 100, 2)


# =====================================================================
# 阶段 1：H1 首单→二单生存分析（Kaplan-Meier + Cox）
# =====================================================================
def _add_survival_bands(first):
    f = first.copy()
    top_states = f["state"].value_counts().head(10).index
    f["state_grp"] = np.where(f["state"].isin(top_states), f["state"], "Outros")
    top_cats = f["category"].value_counts().head(8).index
    f["cat_grp"] = np.where(f["category"].isin(top_cats), f["category"], "Outros")
    f["aov_band"] = pd.cut(f["amount"], bins=[0, 100, 200, np.inf],
                           labels=["<100", "100~200", "≥200"], right=False)
    f["freight_band"] = pd.cut(f["freight_share"], bins=[-0.001, 0.10, 0.20, 0.30, 1.0],
                               labels=["<10%", "10%~20%", "20%~30%", "≥30%"], right=False)

    def review_band(x):
        if pd.isna(x):
            return "无评价"
        if x <= 2:
            return "1~2 分"
        if x < 4:
            return "3 分"
        return "4~5 分"

    f["review_band"] = f["review_score"].map(review_band)
    return f, top_cats


def stage1_survival(clean, first):
    """返回阶段 1 结果字典（JSON 可序列化）。"""
    f, top_cats = _add_survival_bands(first)
    R = {}
    R["sample"] = {
        "customers": int(len(f)),
        "events": int(f["event"].sum()),
        "event_rate": round(float(f["event"].mean()), 4),
        "censored": int((1 - f["event"]).sum()),
        "median_follow_up_days": round(float(f["time"].median()), 1),
        "max_follow_up_days": round(float(f["time"].max()), 1),
        "horizons_days": {"6m": 180, "12m": 365, "18m": 540},
        "event_definition": "首单之后、购买时间严格更晚的下一笔 delivered 订单；同一时间戳拆单不计复购",
        "censoring": "管理删失于快照日 2018-09-01",
    }

    def km_row(name, g):
        kmf = KaplanMeierFitter().fit(g["time"], g["event"])
        s = 1 - kmf.survival_function_at_times(list(HORIZONS)).values  # 累计复购率
        return {"group": str(name), "customers": int(len(g)), "events": int(g["event"].sum()),
                "repurchase_6m_pct": round(float(s[0] * 100), 2),
                "repurchase_12m_pct": round(float(s[1] * 100), 2),
                "repurchase_18m_pct": round(float(s[2] * 100), 2)}

    R["groups"] = {}
    R["logrank_p"] = {}
    for col in ["region", "state_grp", "aov_band", "freight_band", "review_band", "cat_grp"]:
        rows = [km_row(k, g) for k, g in f.groupby(col, observed=True)]
        if col in ["region", "state_grp"]:
            rows = sorted(rows, key=lambda d: -d["customers"])
        else:
            rows = sorted(rows, key=lambda d: d["group"])
        R["groups"][col] = rows
        R["logrank_p"][col] = float(multivariate_logrank_test(f["time"], f["event"], f[col]).p_value)
    R["logrank_p_display"] = {
        col: ("<0.0001" if p < 1e-4 else f"{p:.4f}") for col, p in R["logrank_p"].items()
    }

    kmf = KaplanMeierFitter().fit(f["time"], f["event"])
    s_all = 1 - kmf.survival_function_at_times(list(HORIZONS)).values
    R["km_overall"] = {
        "repurchase_6m_pct": round(float(s_all[0] * 100), 2),
        "repurchase_12m_pct": round(float(s_all[1] * 100), 2),
        "repurchase_18m_pct": round(float(s_all[2] * 100), 2),
    }

    coh = f[f["purchase_ts"] <= COHORT_CUTOFF].copy()
    coh["rep180"] = ((coh["event"] == 1) & (coh["dur_event"] <= 180)).astype(int)
    R["naive_180d_cohort"] = {
        "definition": "首单购买日 <= 2018-02-28（满 180 天随访），首单后 180 天内是否复购",
        "n": int(len(coh)), "repeat_180d": int(coh["rep180"].sum()),
        "rate_pct": round(float(coh["rep180"].mean() * 100), 2),
    }

    # ---------- Cox PH ----------
    cox = f.dropna(subset=["review_score", "delivery_days", "amount", "freight_share"]).copy()
    cox["log2_aov"] = np.log2(cox["amount"])
    cox["freight_share_10pp"] = cox["freight_share"] * 10
    cox["delivery_days_10"] = cox["delivery_days"] / 10
    coef_cols = ["log2_aov", "freight_share_10pp", "delivery_days_10", "late", "review_score"]

    REF_STATE = "SP"
    ref_cat = str(top_cats[0])  # 首单量最大的品类（cama_mesa_banho）作参照
    d_state = pd.get_dummies(cox["state_grp"], prefix="state", dtype=float)
    d_cat = pd.get_dummies(cox["cat_grp"], prefix="cat", dtype=float)
    assert f"state_{REF_STATE}" in d_state and f"cat_{ref_cat}" in d_cat
    d_state = d_state.drop(columns=[f"state_{REF_STATE}"])
    d_cat = d_cat.drop(columns=[f"cat_{ref_cat}"])
    X = pd.concat([cox[coef_cols + ["time", "event"]], d_state, d_cat], axis=1)

    cph = CoxPHFitter()
    cph.fit(X, duration_col="time", event_col="event")
    summ = cph.summary.copy()
    LABELS = {
        "log2_aov": "首单金额（log2，每翻倍）", "freight_share_10pp": "运费占比（每 +10pp）",
        "delivery_days_10": "交付时长（每 +10 天）", "late": "首单延迟交付（是 vs 否）",
        "review_score": "首单评价（每 +1 分）",
    }

    def term_label(t):
        if t in LABELS:
            return LABELS[t]
        if t.startswith("state_"):
            return "州：" + t.replace("state_", "") + f" vs {REF_STATE}"
        if t.startswith("cat_"):
            return "品类：" + t.replace("cat_", "") + " vs " + ref_cat
        return t

    terms = []
    for t, r in summ.iterrows():
        terms.append({
            "term": t, "label": term_label(t),
            "coef": round(float(r["coef"]), 4),
            "hr": round(float(r["exp(coef)"]), 3),
            "ci_low": round(float(r["exp(coef) lower 95%"]), 3),
            "ci_high": round(float(r["exp(coef) upper 95%"]), 3),
            "p": float(r["p"]),
        })
    R["cox"] = {
        "n": int(len(cox)), "events": int(cox["event"].sum()),
        "concordance_index": round(float(cph.concordance_index_), 4),
        "log_likelihood_ratio_p": float(cph.log_likelihood_ratio_test().p_value),
        "reference": {"state": REF_STATE, "category": ref_cat},
        "scales": {"log2_aov": "每翻倍", "freight_share_10pp": "每 +10 个百分点",
                   "delivery_days_10": "每 +10 天", "review_score": "每 +1 分", "late": "0/1"},
        "terms": terms,
    }
    R["first_order_top_categories"] = [str(c) for c in top_cats]
    return R


def plot_survival_km(first, R):
    f, _ = _add_survival_bands(first)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [("region", "按区域"), ("aov_band", "按首单客单价档"),
              ("freight_band", "按首单运费占比档"), ("review_band", "按首单评价档")]
    colors = PALETTE
    for ax, (col, title) in zip(axes.ravel(), panels):
        groups = sorted(f[col].dropna().unique(),
                        key=lambda k: -int((f[col] == k).sum()))
        for i, k in enumerate(groups):
            g = f[f[col] == k]
            if len(g) < 50:
                continue
            km = KaplanMeierFitter().fit(g["time"], g["event"])
            sf = km.survival_function_.reset_index()
            ax.plot(sf.iloc[:, 0], (1 - sf.iloc[:, 1]) * 100,
                    label="%s（n=%s）" % (k, format(len(g), ",")),
                    color=colors[i % len(colors)], lw=1.8)
        ptext = R["logrank_p_display"][col]
        ax.set_title("%s｜log-rank p%s" % (title, ptext if ptext.startswith("<") else "=" + ptext), fontsize=11)
        ax.set_xlabel("首单后天数")
        ax.set_ylabel("累计复购率（%）")
        ax.set_xlim(0, 540)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("首单→二单累计复购率（Kaplan-Meier，删失于 2018-09-01）", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_survival_km.png"), dpi=150, bbox_inches="tight")
    return fig


def plot_survival_forest(R):
    terms = R["cox"]["terms"]
    key = ["review_score", "late", "delivery_days_10", "freight_share_10pp", "log2_aov"] + \
          [t for t in [x["term"] for x in terms] if t.startswith("state_")]
    sub = pd.DataFrame([x for x in terms if x["term"] in key]).sort_values("hr")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(sub) + 1.5))
    y = np.arange(len(sub))
    ax.errorbar(sub["hr"], y, xerr=[sub["hr"] - sub["ci_low"], sub["ci_high"] - sub["hr"]],
                fmt="o", color="#4C78A8", ecolor="#9DB8D2", capsize=3, ms=5)
    ax.axvline(1, color="#888", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("风险比 HR（对数刻度，<1 复购更慢）")
    ax.set_title("Cox 比例风险模型：首单后复购风险因素（HR 与 95% CI）", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_survival_forest.png"), dpi=150, bbox_inches="tight")
    return fig


# =====================================================================
# 阶段 2：H2 履约—评价—复购因果链
# =====================================================================
def _key_labels_fulfillment():
    return {
        "late": "延迟交付（是 vs 否）", "delivery_days_10": "交付时长（每 +10 天）",
        "log2_amount": "订单金额（log2，每翻倍）", "freight_share_10pp": "运费占比（每 +10pp）",
        "item_cnt": "商品件数（截尾 10）",
    }


def stage2_fulfillment(clean, first):
    """返回阶段 2 结果字典（JSON 可序列化）。"""
    R = {}
    KEY_LABELS = _key_labels_fulfillment()

    # ================= A. 订单层：履约 → 评价 =================
    d = clean.dropna(subset=["delivery_days", "estimated_ts"]).copy()
    orders_dropped_missing_time = int(len(clean) - len(d))
    d["log2_amount"] = np.log2(d["amount"].clip(lower=1))
    d["freight_share_10pp"] = d["freight_share"] * 10
    d["delivery_days_10"] = d["delivery_days"] / 10
    d["late"] = d["late"].astype(int)
    d["low_review"] = (d["review_score"] <= 2).astype(float)
    d.loc[d["review_score"].isna(), "low_review"] = np.nan
    d["high_review"] = (d["review_score"] >= 4).astype(float)
    d.loc[d["review_score"].isna(), "high_review"] = np.nan
    d["dlv_bucket"] = pd.cut(d["delivery_days"], bins=[0, 3, 7, 14, 21, np.inf],
                             labels=["≤3 天", "4~7 天", "8~14 天", "15~21 天", ">21 天"], right=True)

    top_cats = d["category"].value_counts().head(10).index
    d["cat_grp"] = np.where(d["category"].isin(top_cats), d["category"], "Outros")

    def low_pct(g):
        return pct(g["review_score"].dropna().le(2).mean())

    def high_pct(g):
        return pct(g["review_score"].dropna().ge(4).mean())

    R["fulfillment"] = {
        "orders": int(len(d)),
        "orders_input": int(len(clean)),
        "orders_dropped_missing_time": orders_dropped_missing_time,
        "sample_note": "清洗后 delivered 订单 %d 单中剔除缺交付天数或承诺时间的 %d 单，履约分析样本 %d 单"
                       % (len(clean), orders_dropped_missing_time, len(d)),
        "orders_with_review": int(d["review_score"].notna().sum()),
        "delivery_days": {
            "mean": round(float(d["delivery_days"].mean()), 2),
            "median": round(float(d["delivery_days"].median()), 2),
            "p90": round(float(d["delivery_days"].quantile(0.90)), 2),
            "p99": round(float(d["delivery_days"].quantile(0.99)), 2),
        },
        "late_rate_pct": pct(d["late"].mean()),
        "by_late": [],
        "delivery_buckets": [],
        "by_freight_band": [],
        "by_region": [],
    }
    for k, g in d.groupby("late"):
        R["fulfillment"]["by_late"].append({
            "late": int(k), "orders": int(len(g)),
            "review_mean": round(float(g["review_score"].mean()), 3),
            "low_review_pct": low_pct(g),
            "high_review_pct": high_pct(g),
        })
    for k, g in d.groupby("dlv_bucket", observed=True):
        R["fulfillment"]["delivery_buckets"].append({
            "bucket": str(k), "orders": int(len(g)), "late_rate_pct": pct(g["late"].mean()),
            "review_mean": round(float(g["review_score"].mean()), 3),
            "low_review_pct": low_pct(g),
        })
    d["freight_band"] = pd.cut(d["freight_share"], bins=[-0.001, 0.10, 0.20, 0.30, 1.0],
                               labels=["<10%", "10%~20%", "20%~30%", "≥30%"], right=False)
    for k, g in d.groupby("freight_band", observed=True):
        R["fulfillment"]["by_freight_band"].append({
            "band": str(k), "orders": int(len(g)),
            "review_mean": round(float(g["review_score"].mean()), 3),
            "low_review_pct": low_pct(g),
            "late_rate_pct": pct(g["late"].mean()),
        })
    for k, g in d.groupby("region"):
        R["fulfillment"]["by_region"].append({
            "region": str(k), "orders": int(len(g)),
            "late_rate_pct": pct(g["late"].mean()),
            "delivery_days_median": round(float(g["delivery_days"].median()), 1),
            "review_mean": round(float(g["review_score"].mean()), 3),
            "low_review_pct": low_pct(g),
        })

    # ---------- 回归设计矩阵 ----------
    reg = d.dropna(subset=["review_score", "category", "pay_type", "region", "amount",
                           "freight_share", "item_cnt"]).copy()
    dummies = pd.get_dummies(reg[["region", "cat_grp", "pay_type"]].astype(str), drop_first=True, dtype=float)
    num = reg[["late", "delivery_days_10", "log2_amount", "freight_share_10pp", "item_cnt"]].astype(float)
    num["item_cnt"] = num["item_cnt"].clip(upper=10)
    X = sm.add_constant(pd.concat([num, dummies], axis=1))
    y = reg["review_score"].astype(float)

    def tidy_model(res, cols=None):
        out = []
        conf = res.conf_int()
        for name in res.params.index:
            if cols is not None and name not in cols:
                continue
            out.append({
                "term": name, "label": KEY_LABELS.get(name, name),
                "coef": round(float(res.params[name]), 4),
                "se": round(float(res.bse[name]), 4),
                "p": float(res.pvalues[name]),
                "ci_low": round(float(conf.loc[name, 0]), 4),
                "ci_high": round(float(conf.loc[name, 1]), 4),
            })
        return out

    ols = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": reg["customer_unique_id"].astype(str)})
    R["ols_review"] = {
        "n": int(len(reg)), "clusters": int(reg["customer_unique_id"].nunique()),
        "r2": round(float(ols.rsquared), 4),
        "outcome": "review_score（1~5 连续）", "covariates": "region + category(top10+其他) + pay_type 固定效应",
        "se_method": "按 customer_unique_id 聚类稳健标准误",
        "key_terms": tidy_model(ols, list(KEY_LABELS.keys())),
    }

    logit_low = sm.Logit(reg["low_review"].astype(float), X).fit(
        disp=0, maxiter=200, cov_type="cluster",
        cov_kwds={"groups": reg["customer_unique_id"].astype(str)})
    low_tidy = tidy_model(logit_low, list(KEY_LABELS.keys()))
    for t in low_tidy:
        t["or"] = round(float(np.exp(t["coef"])), 3)
        t["or_ci_low"] = round(float(np.exp(t["ci_low"])), 3)
        t["or_ci_high"] = round(float(np.exp(t["ci_high"])), 3)
    R["logit_low_review"] = {
        "n": int(len(reg)), "events": int(reg["low_review"].sum()),
        "clusters": int(reg["customer_unique_id"].nunique()),
        "outcome": "低分评价（review_score ≤ 2）", "pseudo_r2": round(float(logit_low.prsquared), 4),
        "se_method": "按 customer_unique_id 聚类稳健标准误",
        "key_terms": low_tidy,
    }

    # ---------- 倾向得分 IPW：延迟交付对评价的 ATT ----------
    ps_cols = ["log2_amount", "freight_share_10pp", "item_cnt", "installments"]
    ps_base = reg.copy()
    ps_base["installments_c"] = ps_base["installments"].clip(upper=12)
    ps_base["month_s"] = ps_base["month"].astype(str)
    ps_dummies = pd.get_dummies(ps_base[["region", "cat_grp", "pay_type", "month_s"]].astype(str),
                                drop_first=True, dtype=float)
    ps_X = pd.concat([ps_base[ps_cols + ["installments_c"]].astype(float), ps_dummies], axis=1)
    ps_X = sm.add_constant(ps_X)
    ps_model = sm.Logit(ps_base["late"].astype(float), ps_X).fit(disp=0, maxiter=200)
    ps = ps_model.predict(ps_X)
    ps_auc = roc_auc_score(ps_base["late"], ps)

    def smd(a, b, w_a=None, w_b=None):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if w_a is None:
            ma, mb = a.mean(), b.mean()
        else:
            ma, mb = np.average(a, weights=w_a), np.average(b, weights=w_b)
        if w_a is None:
            va, vb = a.var(ddof=1), b.var(ddof=1)
        else:
            va = np.average((a - ma) ** 2, weights=w_a)
            vb = np.average((b - mb) ** 2, weights=w_b)
        return float((ma - mb) / np.sqrt((va + vb) / 2)) if (va + vb) > 0 else 0.0

    t = ps_base["late"].values == 1
    ps_clip = np.clip(ps.values, 0.01, 0.99)
    w = np.where(t, 1.0, ps_clip / (1 - ps_clip))
    # 按组归一化权重，避免数值漂移
    w_norm = np.where(t, w / w[t].sum() * t.sum(), w / w[~t].sum() * (~t).sum())

    bal = []
    for c in ["log2_amount", "freight_share_10pp", "item_cnt", "installments_c"]:
        bal.append({
            "covariate": c,
            "smd_before": round(smd(ps_base.loc[t, c], ps_base.loc[~t, c]), 3),
            "smd_after": round(smd(ps_base.loc[t, c], ps_base.loc[~t, c],
                                   w_norm[t], w_norm[~t]), 3),
        })

    def att(y_col):
        yv = ps_base[y_col].astype(float).values
        mt, mc = np.average(yv[t], weights=w_norm[t]), np.average(yv[~t], weights=w_norm[~t])
        mt0, mc0 = yv[t].mean(), yv[~t].mean()
        return {
            "treated_mean": round(float(mt0), 3), "control_mean": round(float(mc0), 3),
            "raw_diff": round(float(mt0 - mc0), 3),
            "att": round(float(mt - mc), 3),
            "treated_mean_w": round(float(mt), 3), "control_mean_w": round(float(mc), 3),
        }

    R["propensity_ipw"] = {
        "n": int(len(ps_base)), "treated": int(t.sum()), "control": int((~t).sum()),
        "propensity_auc": round(float(ps_auc), 4),
        "propensity_quantiles": {str(q): round(float(ps.quantile(q)), 4) for q in [0.01, 0.1, 0.5, 0.9, 0.99]},
        "overlap_share_0.05_0.95_pct": pct(((ps >= 0.05) & (ps <= 0.95)).mean()),
        "balance": bal,
        "att_review_score": att("review_score"),
        "att_low_review": att("low_review"),
        "att_high_review": att("high_review"),
        "covariates": "region + category(top10+其他) + pay_type + month 固定效应 + log2_amount + freight_share + item_cnt + installments",
    }

    # ================= B. 首单队列：评价 / 履约 → 180 天复购 =================
    f = first.copy()
    f["repeat_180"] = ((f["event"] == 1) & (f["dur_event"] <= HORIZONS[0])).astype(int)
    coh = f[f["purchase_ts"] <= COHORT_CUTOFF].copy()
    coh["review_band"] = np.select(
        [coh["review_score"].isna(), coh["review_score"] <= 2, coh["review_score"] < 4],
        ["无评价", "1~2 分", "3 分"], default="4~5 分")
    coh["log2_amount"] = np.log2(coh["amount"].clip(lower=1))
    coh["freight_share_10pp"] = coh["freight_share"] * 10
    coh["delivery_days_10"] = coh["delivery_days"] / 10
    coh["quarter"] = coh["purchase_ts"].dt.to_period("Q").astype(str)

    R["repeat_180d_cohort"] = {
        "definition": "首单日 <= 2018-02-28（满 180 天随访），首单后 180 天内是否有严格更晚的第二笔订单",
        "n": int(len(coh)), "repeat_180d": int(coh["repeat_180"].sum()),
        "rate_pct": pct(coh["repeat_180"].mean()),
        "by_review": [],
        "by_late": [],
        "by_delivery": [],
        "by_freight": [],
    }
    for k in ["1~2 分", "3 分", "4~5 分", "无评价"]:
        g = coh[coh["review_band"] == k]
        R["repeat_180d_cohort"]["by_review"].append({
            "review_band": k, "n": int(len(g)), "repeat": int(g["repeat_180"].sum()),
            "repeat_pct": pct(g["repeat_180"].mean()),
        })
    for k, g in coh.groupby("late"):
        R["repeat_180d_cohort"]["by_late"].append({
            "late": int(k), "n": int(len(g)), "repeat": int(g["repeat_180"].sum()),
            "repeat_pct": pct(g["repeat_180"].mean()),
        })
    coh["dlv_bucket"] = pd.cut(coh["delivery_days"], bins=[0, 3, 7, 14, 21, np.inf],
                               labels=["≤3 天", "4~7 天", "8~14 天", "15~21 天", ">21 天"], right=True)
    for k, g in coh.groupby("dlv_bucket", observed=True):
        R["repeat_180d_cohort"]["by_delivery"].append({
            "bucket": str(k), "n": int(len(g)), "repeat_pct": pct(g["repeat_180"].mean()),
        })
    coh["freight_band"] = pd.cut(coh["freight_share"], bins=[-0.001, 0.10, 0.20, 0.30, 1.0],
                                 labels=["<10%", "10%~20%", "20%~30%", "≥30%"], right=False)
    for k, g in coh.groupby("freight_band", observed=True):
        R["repeat_180d_cohort"]["by_freight"].append({
            "band": str(k), "n": int(len(g)), "repeat_pct": pct(g["repeat_180"].mean()),
        })

    # Logit：首单队列（有评价、有交付天数、有状态/品类）
    rco = coh.dropna(subset=["review_score", "delivery_days", "estimated_ts", "category",
                             "region", "amount", "freight_share"]).copy()
    rco_top_cats = rco["category"].value_counts().head(8).index
    rco["cat_grp"] = np.where(rco["category"].isin(rco_top_cats), rco["category"], "Outros")
    rdum = pd.get_dummies(rco[["region", "cat_grp", "pay_type", "quarter"]].astype(str),
                          drop_first=True, dtype=float)
    rnum = rco[["late", "delivery_days_10", "log2_amount", "freight_share_10pp", "item_cnt"]].astype(float)
    rnum["item_cnt"] = rnum["item_cnt"].clip(upper=10)
    rnum["review_score"] = rco["review_score"].astype(float)
    X_no = sm.add_constant(pd.concat([rnum.drop(columns=["review_score"]), rdum], axis=1))
    X_with = sm.add_constant(pd.concat([rnum, rdum], axis=1))
    y_rep = rco["repeat_180"].astype(float)

    fit_no = sm.Logit(y_rep, X_no).fit(disp=0, maxiter=200)
    fit_with = sm.Logit(y_rep, X_with).fit(disp=0, maxiter=200)

    def logit_terms(fit, cols):
        conf = fit.conf_int()
        out = []
        for c in cols:
            coef = float(fit.params[c])
            out.append({
                "term": c, "label": KEY_LABELS.get(c, c),
                "coef": round(coef, 4), "or": round(float(np.exp(coef)), 3),
                "or_ci_low": round(float(np.exp(conf.loc[c, 0])), 3),
                "or_ci_high": round(float(np.exp(conf.loc[c, 1])), 3),
                "p": float(fit.pvalues[c]),
            })
        return out

    R["repeat_180d_cohort"]["logit"] = {
        "n": int(len(rco)), "events": int(y_rep.sum()),
        "outcome": "首单后 180 天内复购（0/1）",
        "covariates": "region + category(top8+其他) + pay_type + 首单季度固定效应 + item_cnt（截尾 10）",
        "no_review": {"pseudo_r2": round(float(fit_no.prsquared), 4),
                      "terms": logit_terms(fit_no, ["late", "delivery_days_10", "log2_amount", "freight_share_10pp", "item_cnt"])},
        "with_review": {"pseudo_r2": round(float(fit_with.prsquared), 4),
                        "terms": logit_terms(fit_with, ["review_score", "late", "delivery_days_10", "log2_amount", "freight_share_10pp", "item_cnt"])},
    }
    return R


def plot_fulfillment(R):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    b = pd.DataFrame(R["fulfillment"]["delivery_buckets"])
    axes[0].bar(b["bucket"], b["review_mean"], color=PALETTE[0])
    axes[0].set_ylim(0, 5)
    axes[0].set_title("交付时长 vs 平均评分")
    axes[0].set_ylabel("平均 review_score")
    axes[0].tick_params(axis="x", rotation=15)
    for i, v in enumerate(b["review_mean"]):
        axes[0].text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=9)

    lb = pd.DataFrame(R["fulfillment"]["by_late"])
    axes[1].bar(["准时", "延迟"], lb["low_review_pct"], color=[PALETTE[2], PALETTE[3]])
    axes[1].set_title("延迟交付 vs 低分评价占比（≤2 分）")
    axes[1].set_ylabel("低分评价占比（%）")
    for i, v in enumerate(lb["low_review_pct"]):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)

    rv = pd.DataFrame(R["repeat_180d_cohort"]["by_review"])
    axes[2].bar(rv["review_band"], rv["repeat_pct"], color=PALETTE[5])
    axes[2].set_title("首单评价 vs 首单后 180 天复购率")
    axes[2].set_ylabel("复购率（%）")
    for i, v in enumerate(rv["repeat_pct"]):
        axes[2].text(i, v + 0.05, f"{v:.2f}%", ha="center", fontsize=9)
    fig.suptitle("履约 → 评价 → 复购：三段证据", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_fulfillment_chain.png"), dpi=150, bbox_inches="tight")
    return fig


# =====================================================================
# 阶段 3：H3 葡语评论文本 NLP（覆盖 → 情感 → 差评主题）
# =====================================================================
STOP = set("""
a o as os um uma uns umas de do da dos das em no na nos nas por pelo pela pelos pelas
para com sem sobre entre ate apos antes depois durante e ou mas que se como quando onde
qual quais quem cujo cuja cujos cujas isso isto aquilo este esta estes estas esse essa
esses essas aquele aquela aqueles aquelas eu tu ele ela nos vos eles elas me te
lhe lhes meu minha meus minhas teu tua teus tuas seu sua seus suas nosso nossa
ser sou es somos sois sao era eras eramos eram foi fui foram fomos seja sejam
estar estou esta estamos estao estava estavam estive esteve estado tem tenho tens
temos tive teve tinham ha havia houve ter sido sendo
muito muita muitos muitas pouco pouca poucos poucas mais menos mesmo mesma mesmos
mesmas tambem so apenas ja ainda agora hoje ontem amanha aqui ali la ai
nao nunca jamais todo toda todos todas outro outra outros outras cada algum alguma
alguns algumas nenhum nenhuma qualquer quaisquer
fazer feito faz fez fazem fiz faca favor
""".split())
STOP -= {"nao", "nunca", "jamais", "sem"}


def clean_text(s):
    if not isinstance(s, str):
        return ""
    s = html.unescape(s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z\s]", " ", s)
    toks = [t for t in s.split() if len(t) > 1 and t not in STOP]
    return " ".join(toks)


def stage3_nlp(clean):
    """返回阶段 3 结果字典（JSON 可序列化）。"""
    rv = order_reviews(clean)
    R = {}
    R["coverage"] = {
        "reviews_on_clean_orders": int(len(rv)),
        "orders_with_review": int(rv["order_id"].nunique()),
        "with_comment": int(rv["has_text"].sum()),
        "orders_with_comment": int(rv.loc[rv["has_text"], "order_id"].nunique()),
        "by_score": [],
    }
    for sc, g in rv.groupby(rv["review_score"].round(0).astype(int)):
        R["coverage"]["by_score"].append({
            "score": int(sc), "reviews": int(len(g)),
            "with_comment_pct": round(float(g["has_text"].mean() * 100), 2),
            "comment_median_chars": int(g.loc[g["has_text"], "msg"].str.len().median()) if g["has_text"].any() else 0,
        })

    # ---------- 情感分类：1~2 分（负向） vs 4~5 分（正向） ----------
    sp = rv[rv["has_text"] & (rv["review_score"] != 3)].copy()
    sp["text"] = sp["msg"].map(clean_text)
    sp = sp[sp["text"].str.len() > 0].copy()
    sp["neg"] = (sp["review_score"] <= 2).astype(int)
    X_txt = sp["text"].values
    y = sp["neg"].values
    Xtr, Xte, ytr, yte = train_test_split(X_txt, y, test_size=0.2, random_state=42, stratify=y)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.6, sublinear_tf=True, max_features=30000)
    Xtr_v = vec.fit_transform(Xtr)
    Xte_v = vec.transform(Xte)
    clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", solver="liblinear")
    clf.fit(Xtr_v, ytr)
    prob = clf.predict_proba(Xte_v)[:, 1]
    pred = clf.predict(Xte_v)
    prec, rec, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", pos_label=1)
    cv_auc = cross_val_score(clf, vec.transform(X_txt), y, cv=5, scoring="roc_auc")
    names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    neg_idx = np.argsort(coefs)[::-1][:25]
    pos_idx = np.argsort(coefs)[:25]
    neg_top = names[neg_idx]
    pos_top = names[pos_idx]
    neg_vals = coefs[neg_idx]
    R["sentiment"] = {
        "label": "负向 = review_score ≤ 2；正向 = review_score ≥ 4（3 分剔除）",
        "docs": int(len(sp)), "negative": int(y.sum()), "positive": int((1 - y).sum()),
        "test_docs": int(len(yte)),
        "accuracy": round(float(accuracy_score(yte, pred)), 4),
        "auc": round(float(roc_auc_score(yte, prob)), 4),
        "cv5_auc_mean": round(float(cv_auc.mean()), 4),
        "cv5_auc_std": round(float(cv_auc.std()), 4),
        "precision_neg": round(float(prec), 4),
        "recall_neg": round(float(rec), 4),
        "f1_neg": round(float(f1), 4),
        "top_negative_terms": [str(x) for x in neg_top[:20]],
        "top_positive_terms": [str(x) for x in pos_top[:20]],
        "top_negative_coefs": [round(float(v), 3) for v in neg_vals[:20]],
    }

    # ---------- 差评主题：NMF（k=6，unigram） ----------
    negdf = rv[rv["has_text"] & (rv["review_score"] <= 2)].copy()
    negdf["text"] = negdf["msg"].map(clean_text)
    negdf = negdf[negdf["text"].str.len() > 0].copy()
    vec_n = TfidfVectorizer(ngram_range=(1, 1), min_df=5, max_df=0.5, sublinear_tf=True, max_features=6000)
    Xn = vec_n.fit_transform(negdf["text"].values)
    K = 6
    nmf = NMF(n_components=K, random_state=42, init="nndsvda", max_iter=400)
    W = nmf.fit_transform(Xn)
    H = nmf.components_
    terms = np.array(vec_n.get_feature_names_out())
    negdf["topic"] = W.argmax(axis=1)
    topics = []
    for k in range(K):
        top = terms[np.argsort(H[k])[::-1][:15]]
        g = negdf[negdf["topic"] == k]
        topics.append({
            "topic": int(k),
            "share_pct": round(float(len(g) / len(negdf) * 100), 2),
            "docs": int(len(g)),
            "top_terms": [str(x) for x in top],
            "mean_score": round(float(g["review_score"].mean()), 2),
            "late_rate_pct": round(float(g["late"].mean() * 100), 2),
            "delivery_days_median": round(float(g["delivery_days"].median()), 1),
        })
    R["negative_topics"] = {
        "method": "TF-IDF（unigram, min_df=5, max_df=0.5）+ NMF k=6, random_state=42",
        "docs": int(len(negdf)),
        "overall_late_rate_pct": round(float(negdf["late"].mean() * 100), 2),
        "overall_delivery_days_median": round(float(negdf["delivery_days"].median()), 1),
        "topics": topics,
        "reconstruction_err": round(float(nmf.reconstruction_err_), 4),
    }
    return R


def plot_nlp(R):
    topics = R["negative_topics"]["topics"]
    K = len(topics)
    neg_terms = R["sentiment"]["top_negative_terms"][:12]
    neg_vals = R["sentiment"]["top_negative_coefs"][:12]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    tp = pd.DataFrame(topics).sort_values("topic")
    colors = PALETTE[:K]
    axes[0].bar(tp["topic"].astype(str), tp["share_pct"], color=colors)
    axes[0].set_title("差评（1~2 分 + 有文本）NMF 主题占比")
    axes[0].set_xlabel("主题编号")
    axes[0].set_ylabel("评论占比（%）")
    for i, v in enumerate(tp["share_pct"]):
        axes[0].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)
    for i, k in enumerate(tp["topic"].astype(int)):
        axes[0].annotate(", ".join(topics[k]["top_terms"][:3]), (i, tp["share_pct"].iloc[i] + 1.8),
                         ha="center", fontsize=7, rotation=0)
    ypos = np.arange(len(neg_vals))
    axes[1].barh(ypos, neg_vals, color="#E45756")
    axes[1].set_yticks(ypos)
    axes[1].set_yticklabels([str(x) for x in neg_terms], fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("逻辑回归系数（越大越指向负向）")
    axes[1].set_title("负向情感判别词 Top12（逻辑回归系数最大）")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_nlp_topics.png"), dpi=150, bbox_inches="tight")
    return fig


# =====================================================================
# 阶段 4：继续分析——复购驱动与可预测性上限
# =====================================================================
STAGE4_NUM = {
    "log2_amount": "首单金额（log2，每翻倍）",
    "freight_share_10pp": "运费占比（每 +10pp）",
    "item_cnt_c": "商品件数（截尾 10）",
    "n_products_c": "不同商品数（截尾 10）",
    "installments_c": "分期数（截尾 12）",
    "promised_days": "承诺时效（每 +1 天）",
    "delivery_days_10": "交付时长（每 +10 天）",
    "late": "延迟交付（是 vs 否）",
    "review_imp": "首单评价（每 +1 分，缺失取中位数）",
    "has_review": "有评价（是 vs 否）",
}
STAGE4_FEAT_LABELS = {
    "cat_grp": "品类", "state_grp": "州", "pay_type": "支付方式", "purchase_quarter": "首单季度",
    "log2_amount": "金额(log2)", "freight_share_10pp": "运费占比(+10pp)",
    "item_cnt_c": "商品件数", "n_products_c": "不同商品数", "installments_c": "分期数",
    "promised_days": "承诺时效", "delivery_days_10": "交付时长(+10 天)",
    "late": "延迟交付", "review_imp": "评价分(缺失中位数)", "has_review": "有评价",
}
REF_CAT4 = "cama_mesa_banho"
REF_STATE4 = "SP"
REF_PAY4 = "credit_card"
REF_Q4 = "2017Q1"


def _prepare_stage4(clean, first):
    f = first.copy()
    f["repeat_180"] = ((f["event"] == 1) & (f["dur_event"] <= HORIZONS[0])).astype(int)
    coh = f[f["purchase_ts"] <= COHORT_CUTOFF].copy()
    m = coh[coh["delivery_days"].notna()].copy()
    top_cats = m["category"].value_counts().head(8).index
    m["cat_grp"] = np.where(m["category"].isin(top_cats), m["category"], "Outros")
    top_states = m["state"].value_counts().head(10).index
    m["state_grp"] = np.where(m["state"].isin(top_states), m["state"], "Outros")
    m["purchase_quarter"] = m["purchase_ts"].dt.to_period("Q").astype(str)
    m["log2_amount"] = np.log2(m["amount"].clip(lower=1))
    m["freight_share_10pp"] = m["freight_share"] * 10
    m["delivery_days_10"] = m["delivery_days"] / 10
    m["item_cnt_c"] = m["item_cnt"].fillna(1).clip(upper=10)
    m["n_products_c"] = m["n_products"].fillna(1).clip(upper=10)
    m["installments_c"] = m["installments"].fillna(1).clip(upper=12)
    m["has_review"] = m["review_score"].notna().astype(int)
    m["review_imp"] = m["review_score"].fillna(m["review_score"].median())
    return ["cat_grp", "state_grp", "pay_type", "purchase_quarter"], m


def _sklearn_pipeline(model_type, cat_cols, num_cols):
    if model_type == "logit":
        num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", num_pipe, num_cols),
        ])
        clf = LogisticRegression(max_iter=2000, C=0.5)
    else:
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", SimpleImputer(strategy="median"), num_cols),
        ])
        clf = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=30, l2_regularization=1.0, random_state=42)
    return Pipeline([("pre", pre), ("clf", clf)])


def _cv_metrics(X, y, pipe, seed=42):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        pipe.fit(X.iloc[tr], y[tr])
        oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]
    auc = float(roc_auc_score(y, oof))
    ap = float(average_precision_score(y, oof))
    k = int(np.ceil(0.10 * len(y)))
    top = np.argsort(-oof)[:k]
    base = float(y.mean())
    top_rate = float(y[top].mean())
    return {
        "auc": round(auc, 4), "ap": round(ap, 4),
        "lift_top10": round(top_rate / base, 2),
        "capture_top10_pct": round(float(y[top].sum() / y.sum() * 100), 1),
        "_oof": oof,
    }


def _stage4_label(t):
    if t in STAGE4_NUM:
        return STAGE4_NUM[t]
    for prefix, cn, ref in [("cat_grp_", "品类：", REF_CAT4),
                            ("state_grp_", "州：", REF_STATE4),
                            ("pay_type_", "支付方式：", REF_PAY4),
                            ("purchase_quarter_", "首单季度：", REF_Q4)]:
        if t.startswith(prefix):
            return f"{cn}{t[len(prefix):]} vs {ref}"
    return t


def stage4_drivers(clean, first):
    """阶段 4：复购驱动与可预测性上限（继续分析，给出最终结果）。"""
    cat_cols, m = _prepare_stage4(clean, first)
    f = first.copy()
    buy_num = ["log2_amount", "freight_share_10pp", "item_cnt_c", "n_products_c",
               "installments_c", "promised_days"]
    post_num = ["delivery_days_10", "late", "review_imp", "has_review"]
    all_num = buy_num + post_num
    feats_buy = cat_cols + buy_num
    feats_post = cat_cols + all_num
    y = m["repeat_180"].astype(int).values
    R = {}

    # ---------- 0 样本与设计 ----------
    R["sample"] = {
        "target": "首单后 180 天内复购（0/1，严格晚于首单购买时间）",
        "cohort": "首单购买日 <= 2018-02-28（满 180 天随访），且有交付时长（缺失 2 单剔除）",
        "n": int(len(m)), "events": int(y.sum()), "rate_pct": pct(y.mean()),
        "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)，报告 out-of-fold 指标",
        "cat_cols": cat_cols, "buy_num": buy_num, "post_num": post_num,
        "categorical_collapse": "品类取首单量 Top8 + Outros；州取 Top10 + Outros；季度按首单购买季度",
        "missing_handling": "评价缺失用训练集中位数填补并保留 has_review 指示；其余数值无缺失",
        "reference_groups_logit": {"category": REF_CAT4, "state": REF_STATE4,
                                   "pay_type": REF_PAY4, "purchase_quarter": REF_Q4},
    }

    # ---------- 1 描述：品类、购物篮、分期、月份、延迟×评价 ----------
    cat_stat = (m.groupby("cat_grp")
                .agg(n=("repeat_180", "size"), repeat=("repeat_180", "sum"),
                     rate=("repeat_180", "mean"))
                .sort_values("rate", ascending=False))
    R["repeat_by_category"] = [
        {"category": str(k), "n": int(r["n"]), "repeat": int(r["repeat"]),
         "repeat_pct": round(float(r["rate"] * 100), 2)}
        for k, r in cat_stat.iterrows()
    ]
    high_repeat_cats = [str(k) for k, r in cat_stat.iterrows()
                        if k != "Outros" and r["rate"] > y.mean()]
    R["high_repeat_categories"] = high_repeat_cats

    multi_prod = (m["n_products_c"] >= 2)
    multi_item = (m["item_cnt_c"] >= 2)
    basket = np.select(
        [~multi_prod & ~multi_item, ~multi_prod & multi_item, multi_prod & multi_item],
        ["单品·1件", "单品·多件", "多品·多件"], default="多品·多件")
    m["basket"] = basket
    R["repeat_by_basket"] = []
    for k in ["单品·1件", "单品·多件", "多品·多件"]:
        g = m[m["basket"] == k]
        R["repeat_by_basket"].append({
            "basket": k, "n": int(len(g)), "repeat": int(g["repeat_180"].sum()),
            "repeat_pct": pct(g["repeat_180"].mean()),
        })

    inst_band = pd.cut(m["installments_c"], bins=[0, 1, 2, 3, 6, np.inf],
                       labels=["1 期", "2 期", "3 期", "4~6 期", "7+ 期"], right=True)
    R["repeat_by_installments"] = []
    for k, g in m.groupby(inst_band, observed=True):
        R["repeat_by_installments"].append({
            "band": str(k), "n": int(len(g)),
            "repeat_pct": pct(g["repeat_180"].mean()),
            "median_amount": round(float(g["amount"].median()), 1),
        })

    month = m["purchase_ts"].dt.to_period("M").astype(str)
    R["repeat_by_month"] = []
    for k, g in m.groupby(month):
        R["repeat_by_month"].append({
            "month": str(k), "n": int(len(g)),
            "repeat_pct": pct(g["repeat_180"].mean()),
        })

    review_band = np.select(
        [m["review_score"].isna(), m["review_score"] <= 2, m["review_score"] < 4],
        ["无评价", "1~2 分", "3 分"], default="4~5 分")
    R["repeat_by_late_review"] = []
    for rb in ["1~2 分", "3 分", "4~5 分", "无评价"]:
        for late_v in [0, 1]:
            g = m[(review_band == rb) & (m["late"] == late_v)]
            if len(g) == 0:
                continue
            R["repeat_by_late_review"].append({
                "review_band": rb, "late": int(late_v), "n": int(len(g)),
                "repeat_pct": pct(g["repeat_180"].mean()),
            })

    # ---------- 2 预测上限：5 折 OOF 模型比较 ----------
    X = m[feats_post].copy()
    model_specs = [
        ("L_amount_only", "仅金额（逻辑回归）", "logit", ["log2_amount"]),
        ("L_buy", "购前特征（逻辑回归）", "logit", feats_buy),
        ("L_buy_post", "购前+购后体验（逻辑回归）", "logit", feats_post),
        ("GBDT_buy", "购前特征（GBDT）", "gbdt", feats_buy),
        ("GBDT_buy_post", "购前+购后体验（GBDT）", "gbdt", feats_post),
    ]
    models = []
    oof_store = {}
    for name, label, mtype, feats in model_specs:
        num_c = [f for f in feats if f in all_num]
        cat_c = [f for f in feats if f in cat_cols]
        pipe = _sklearn_pipeline(mtype, cat_c, num_c)
        res = _cv_metrics(X[feats], y, pipe)
        oof_store[name] = res.pop("_oof")
        models.append({"name": name, "label": label, "model": mtype,
                       "features": list(feats), "auc": res["auc"], "ap": res["ap"],
                       "lift_top10": res["lift_top10"],
                       "capture_top10_pct": res["capture_top10_pct"]})
    R["model_comparison"] = models

    # ---------- 3 OOF 十分位（用购前逻辑回归 L_buy） ----------
    d = pd.DataFrame({"y": y, "p": oof_store["L_buy"]})
    d["decile"] = pd.qcut(d["p"].rank(method="first", ascending=False), 10, labels=False) + 1
    dec_rows = []
    base_rate = float(y.mean())
    for dec, g in d.groupby("decile"):
        dec_rows.append({
            "decile": int(dec), "n": int(len(g)), "repeats": int(g["y"].sum()),
            "repeat_pct": round(float(g["y"].mean() * 100), 2),
            "lift": round(float(g["y"].mean() / base_rate), 2),
            "capture_pct": round(float(g["y"].sum() / y.sum() * 100), 1),
        })
    R["deciles_L_buy"] = dec_rows

    # ---------- 4 GBDT 置换重要性（单折 holdout，稳健性） ----------
    pipe_g = _sklearn_pipeline("gbdt", cat_cols, all_num)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr, te = next(skf.split(X, y))
    pipe_g.fit(X.iloc[tr], y[tr])
    pi = permutation_importance(pipe_g, X.iloc[te], y[te], scoring="roc_auc",
                                n_repeats=10, random_state=42)
    perm = []
    for i, feat in enumerate(feats_post):
        perm.append({
            "feature": feat, "label": STAGE4_FEAT_LABELS.get(feat, feat),
            "importance": round(float(pi.importances_mean[i]), 4),
            "std": round(float(pi.importances_std[i]), 4),
        })
    perm = sorted(perm, key=lambda r: -r["importance"])
    R["permutation_importance"] = {
        "method": "GBDT（购前+购后特征）在 5 折首折 holdout 上的 AUC 置换重要性（n_repeats=10, random_state=42）",
        "holdout_auc": round(float(roc_auc_score(y[te], pipe_g.predict_proba(X.iloc[te])[:, 1])), 4),
        "features": perm,
    }

    # ---------- 5 扩展 Logit（显式参照组，完整样本 n=55,215） ----------
    def design(num_cols, cat_cols_use, extra=None):
        parts = [m[num_cols].astype(float)]
        if extra is not None:
            parts.append(extra.astype(float))
        dums = pd.get_dummies(m[cat_cols_use].astype(str), dtype=float)
        refs = {"cat_grp": f"cat_grp_{REF_CAT4}", "state_grp": f"state_grp_{REF_STATE4}",
                "pay_type": f"pay_type_{REF_PAY4}", "purchase_quarter": f"purchase_quarter_{REF_Q4}"}
        drop = [refs[c] for c in cat_cols_use if refs[c] in dums.columns]
        dums = dums.drop(columns=drop)
        parts.append(dums)
        return sm.add_constant(pd.concat(parts, axis=1))

    def tidy_fit(fit):
        conf = fit.conf_int()
        out = []
        for name in fit.params.index:
            if name == "const":
                continue
            coef = float(fit.params[name])
            out.append({
                "term": name, "label": _stage4_label(name),
                "coef": round(coef, 4), "or": round(float(np.exp(coef)), 3),
                "or_ci_low": round(float(np.exp(conf.loc[name, 0])), 3),
                "or_ci_high": round(float(np.exp(conf.loc[name, 1])), 3),
                "p": float(fit.pvalues[name]),
            })
        return out

    X_full = design(all_num, cat_cols)
    fit_full = sm.Logit(y, X_full).fit(disp=0, maxiter=300)
    X_buy = design(buy_num, cat_cols)
    fit_buy = sm.Logit(y, X_buy).fit(disp=0, maxiter=300)
    R["logit_full"] = {
        "n": int(len(m)), "events": int(y.sum()),
        "outcome": "首单后 180 天内复购（0/1）",
        "numeric_controls": "购前：log2_amount, freight_share_10pp, item_cnt_c, n_products_c, installments_c, promised_days；"
                            "购后：delivery_days_10, late, review_imp, has_review",
        "fixed_effects": "品类(top8+Outros) + 州(top10+Outros) + 支付方式 + 首单季度；参照组见 reference_groups_logit",
        "converged": bool(fit_full.mle_retvals["converged"]),
        "pseudo_r2": round(float(fit_full.prsquared), 4),
        "in_sample_auc": round(float(roc_auc_score(y, fit_full.predict(X_full))), 4),
        "terms": tidy_fit(fit_full),
    }
    R["logit_buy_only"] = {
        "numeric_controls": "购前 6 项 + 同一组固定效应（不含购后体验）",
        "converged": bool(fit_buy.mle_retvals["converged"]),
        "pseudo_r2": round(float(fit_buy.prsquared), 4),
        "in_sample_auc": round(float(roc_auc_score(y, fit_buy.predict(X_buy))), 4),
        "key_terms": [t for t in tidy_fit(fit_buy) if t["term"] in buy_num],
    }

    # ---------- 6 复购去向：二单品类转移（严格匹配 t2，全部 2,551 事件） ----------
    ev = f[f["event"] == 1][["customer_unique_id", "t2", "category"]].rename(columns={"category": "cat_first"})
    sec = (clean[["customer_unique_id", "purchase_ts", "category", "order_id"]]
           .merge(ev, left_on=["customer_unique_id", "purchase_ts"],
                  right_on=["customer_unique_id", "t2"], how="inner")
           .sort_values(["customer_unique_id", "order_id"])
           .drop_duplicates("customer_unique_id"))
    known = sec[sec["cat_first"].notna() & sec["category"].notna()].copy()
    # 独立性基线必须与 same（原始品类相等）同一粒度：Σ_c p1(c)·p2(c)
    known["same"] = known["cat_first"] == known["category"]
    top8_first = f["category"].value_counts().head(8).index

    def g_cat(s):
        return np.where(s.isin(top8_first), s, "Outros")

    known["g1"] = g_cat(known["cat_first"])
    known["g2"] = g_cat(known["category"])
    p1 = known["cat_first"].value_counts(normalize=True)
    p2 = known["category"].value_counts(normalize=True)
    expected_same = float((p1 * p2.reindex(p1.index).fillna(0)).sum() * 100)
    R["category_transition"] = {
        "events": int(len(ev)), "matched_second_orders": int(len(sec)),
        "known_category_pairs": int(len(known)),
        "excluded_missing_category": int(len(sec) - len(known)),
        "same_category_pct": round(float(known["same"].mean() * 100), 2),
        "expected_same_pct_if_independent": round(expected_same, 2),
        "baseline_granularity": "原始品类粒度（%d 类）：Σ_c p1(c)·p2(c)，与同品类判定同粒度"
                                % known["category"].nunique(),
        "top8_first_categories": [str(c) for c in top8_first],
        "by_first_category": [],
        "top_pairs": [],
    }
    for k, g in known.groupby("g1"):
        R["category_transition"]["by_first_category"].append({
            "category": str(k), "n": int(len(g)),
            "same_pct": round(float(g["same"].mean() * 100), 1),
        })
    R["category_transition"]["by_first_category"].sort(key=lambda r: -r["n"])
    pairs = known.groupby(["g1", "g2"]).size().sort_values(ascending=False).head(12)
    R["category_transition"]["top_pairs"] = [
        {"from": str(a), "to": str(b), "n": int(v)} for (a, b), v in pairs.items()
    ]

    # ---------- 7 异质性：延迟交付的伤害集中在谁身上？ ----------
    m["high_repeat_cat"] = m["cat_grp"].isin(high_repeat_cats).astype(int)
    m["multi_product"] = (m["n_products_c"] >= 2).astype(int)
    m["high_aov"] = (m["amount"] >= m["amount"].median()).astype(int)
    strata_defs = [
        ("全样本", np.ones(len(m), dtype=bool)),
        ("高复购品类（%s）" % "、".join(high_repeat_cats), m["high_repeat_cat"].values == 1),
        ("其他品类", m["high_repeat_cat"].values == 0),
        ("多品订单（≥2 个不同商品）", m["multi_product"].values == 1),
        ("单品订单", m["multi_product"].values == 0),
        ("较高客单价（≥中位数 %.1f）" % m["amount"].median(), m["high_aov"].values == 1),
        ("较低客单价（<中位数）", m["high_aov"].values == 0),
    ]
    R["late_heterogeneity"] = []
    for sname, mask in strata_defs:
        g = m[mask]
        on = g[g["late"] == 0]
        lt = g[g["late"] == 1]
        r_on = float(on["repeat_180"].mean() * 100)
        r_lt = float(lt["repeat_180"].mean() * 100)
        R["late_heterogeneity"].append({
            "stratum": sname, "n": int(len(g)),
            "ontime_n": int(len(on)), "ontime_repeat_pct": round(r_on, 2),
            "late_n": int(len(lt)), "late_repeat_pct": round(r_lt, 2),
            "diff_pp": round(r_lt - r_on, 2),
        })

    inter = []
    tests = [
        ("late × 高复购品类", m["high_repeat_cat"], True),
        ("late × 多品订单", m["multi_product"], False),
        ("late × 较高客单价", m["high_aov"], False),
    ]
    for tname, flag, drop_cat in tests:
        num_ctrl = ["late", "delivery_days_10", "log2_amount", "freight_share_10pp",
                    "item_cnt_c", "installments_c", "review_imp", "has_review", "promised_days"]
        if not drop_cat:
            num_ctrl = num_ctrl + ["n_products_c"]
        cat_use = ["state_grp", "pay_type", "purchase_quarter"] + ([] if drop_cat else ["cat_grp"])
        extra = pd.DataFrame({
            "flag": flag.astype(float).values,
            "late_x_flag": (m["late"].astype(float).values * flag.astype(float).values),
        }, index=m.index)
        Xi = design(num_ctrl, cat_use, extra=extra)
        fit_i = sm.Logit(y, Xi).fit(disp=0, maxiter=300)
        coef = float(fit_i.params["late_x_flag"])
        ci = fit_i.conf_int().loc["late_x_flag"]
        inter.append({
            "interaction": tname,
            "or": round(float(np.exp(coef)), 3),
            "or_ci_low": round(float(np.exp(ci[0])), 3),
            "or_ci_high": round(float(np.exp(ci[1])), 3),
            "p": float(fit_i.pvalues["late_x_flag"]),
            "converged": bool(fit_i.mle_retvals["converged"]),
        })
    R["late_interaction_tests"] = {
        "method": "Logit：复购 ~ late + flag + late×flag + 数值控制变量 + 州/支付/季度固定效应；"
                  "高复购品类分层不放品类哑变量，多品分层不放不同商品数（避免与 flag 共线）",
        "tests": inter,
    }
    return R


def plot_repeat_drivers(R):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # A 模型 AUC 对比
    mc = pd.DataFrame(R["model_comparison"])
    names = {"L_amount_only": "仅金额\n(逻辑回归)", "L_buy": "购前特征\n(逻辑回归)",
             "L_buy_post": "购前+购后\n(逻辑回归)", "GBDT_buy": "购前特征\n(GBDT)",
             "GBDT_buy_post": "购前+购后\n(GBDT)"}
    labels = [names[n] for n in mc["name"]]
    cols = [PALETTE[1] if n == "L_amount_only" else (PALETTE[0] if "post" in n else PALETTE[2])
            for n in mc["name"]]
    axes[0].bar(range(len(mc)), mc["auc"], color=cols)
    axes[0].set_ylim(0.5, 0.65)
    axes[0].axhline(0.5, color="#888", ls="--", lw=1)
    axes[0].set_xticks(range(len(mc)))
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("5 折 OOF AUC")
    axes[0].set_title("① 复购预测：模型上限约 0.61")
    for i, v in enumerate(mc["auc"]):
        axes[0].text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # B 十分位复购率
    dec = pd.DataFrame(R["deciles_L_buy"])
    base_rate = float(R["sample"]["rate_pct"])
    axes[1].bar(dec["decile"].astype(str), dec["repeat_pct"], color=PALETTE[4])
    axes[1].axhline(base_rate, color="#E45756", ls="--", lw=1.2, label=f"总体 {base_rate:.2f}%")
    axes[1].set_xlabel("OOF 风险十分位（1 = 最高风险）")
    axes[1].set_ylabel("实际 180 天复购率（%）")
    axes[1].set_title("② Top10% 风险组复购率约 5.0%（lift 1.79）")
    for i, v in enumerate(dec["repeat_pct"]):
        axes[1].text(i, v + 0.08, f"{v:.1f}", ha="center", fontsize=8)
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(axis="y", alpha=0.25)

    # C 同品类复购占比
    tr = pd.DataFrame(R["category_transition"]["by_first_category"]).sort_values("same_pct")
    axes[2].barh(tr["category"], tr["same_pct"], color=PALETTE[0])
    overall_same = R["category_transition"]["same_category_pct"]
    axes[2].axvline(overall_same, color="#E45756", ls="--", lw=1.2,
                    label=f"全体 {overall_same:.1f}%")
    axes[2].set_xlabel("二单仍为同一品类占比（%）")
    axes[2].set_title("③ 二单品类去向：约 45% 留在同品类")
    axes[2].set_xlim(0, 75)
    for i, v in enumerate(tr["same_pct"]):
        axes[2].text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=8)
    axes[2].legend(fontsize=8, frameon=False, loc="lower right")
    axes[2].grid(axis="x", alpha=0.25)

    fig.suptitle("阶段 4：复购由什么驱动、能预测到什么程度", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_repeat_drivers.png"), dpi=150, bbox_inches="tight")
    return fig


# =====================================================================
# 入口：串起四阶段，写 JSON 与图
# =====================================================================
def run_all(save=True):
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    clean = load_clean_orders()
    first = first_order_table(clean)

    R1 = stage1_survival(clean, first)
    R2 = stage2_fulfillment(clean, first)
    R3 = stage3_nlp(clean)
    R4 = stage4_drivers(clean, first)

    if save:
        for fname, R in [("10_生存分析.json", R1), ("11_履约与评价.json", R2),
                         ("12_评价NLP.json", R3), ("13_复购驱动.json", R4)]:
            with open(os.path.join(OUT, fname), "w", encoding="utf-8") as fh:
                json.dump(R, fh, ensure_ascii=False, indent=1)
        for fn, args in [(plot_survival_km, (first, R1)), (plot_survival_forest, (R1,)),
                         (plot_fulfillment, (R2,)), (plot_nlp, (R3,)),
                         (plot_repeat_drivers, (R4,))]:
            fig = fn(*args)
            plt.close(fig)
    return R1, R2, R3, R4


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    matplotlib.use("Agg")
    R1, R2, R3, R4 = run_all(save=True)

    print("=== 阶段 1 生存分析 ===")
    print("sample:", R1["sample"]["customers"], "events:", R1["sample"]["events"],
          "KM 6/12/18m:", R1["km_overall"])
    print("naive 180d:", R1["naive_180d_cohort"]["rate_pct"], "% | Cox C-index:",
          R1["cox"]["concordance_index"])
    for t in R1["cox"]["terms"]:
        if not t["term"].startswith("cat_"):
            print("   Cox", t["label"], "HR", t["hr"], t["ci_low"], t["ci_high"], "p", round(t["p"], 4))

    print("\n=== 阶段 2 履约—评价—复购 ===")
    print("延迟率 %.2f%% | 延迟评价 %.2f vs 准时 %.2f | 低分率 %.2f%% vs %.2f%%" % (
        R2["fulfillment"]["late_rate_pct"],
        R2["fulfillment"]["by_late"][1]["review_mean"], R2["fulfillment"]["by_late"][0]["review_mean"],
        R2["fulfillment"]["by_late"][1]["low_review_pct"], R2["fulfillment"]["by_late"][0]["low_review_pct"]))
    print("IPW ATT review_score:", R2["propensity_ipw"]["att_review_score"]["att"],
          "| low review ATT:", R2["propensity_ipw"]["att_low_review"]["att"],
          "| propensity AUC:", R2["propensity_ipw"]["propensity_auc"])
    print("180d cohort n=%s repeat=%.2f%% | logit pseudoR2 no/with review: %.4f / %.4f" % (
        R2["repeat_180d_cohort"]["n"], R2["repeat_180d_cohort"]["rate_pct"],
        R2["repeat_180d_cohort"]["logit"]["no_review"]["pseudo_r2"],
        R2["repeat_180d_cohort"]["logit"]["with_review"]["pseudo_r2"]))
    for t in R2["repeat_180d_cohort"]["logit"]["with_review"]["terms"]:
        print("   repeat logit", t["label"], "OR", t["or"], t["or_ci_low"], t["or_ci_high"], "p", round(t["p"], 4))

    print("\n=== 阶段 3 评价 NLP ===")
    print("reviews:", R3["coverage"]["reviews_on_clean_orders"],
          "with_comment:", R3["coverage"]["with_comment"])
    s = R3["sentiment"]
    print("sentiment AUC %.4f (cv5 %.4f±%.4f) acc %.4f recall_neg %.4f" % (
        s["auc"], s["cv5_auc_mean"], s["cv5_auc_std"], s["accuracy"], s["recall_neg"]))
    print("neg terms:", s["top_negative_terms"][:10])
    for t in R3["negative_topics"]["topics"]:
        print("   topic", t["topic"], f'{t["share_pct"]}%', t["top_terms"][:6], "late%", t["late_rate_pct"])

    print("\n=== 阶段 4 复购驱动与预测上限 ===")
    print("sample n=%s events=%s rate=%.2f%%" % (R4["sample"]["n"], R4["sample"]["events"], R4["sample"]["rate_pct"]))
    print("high repeat cats:", R4["high_repeat_categories"])
    for r in R4["repeat_by_category"]:
        print("   cat", r["category"], r["n"], f'{r["repeat_pct"]}%')
    for r in R4["repeat_by_basket"]:
        print("   basket", r["basket"], r["n"], f'{r["repeat_pct"]}%')
    for r in R4["repeat_by_installments"]:
        print("   inst", r["band"], r["n"], f'{r["repeat_pct"]}%', "median amt", r["median_amount"])
    print("models:")
    for r in R4["model_comparison"]:
        print("   %-16s AUC %.4f AP %.4f lift %.2f capture %.1f%%" % (
            r["name"], r["auc"], r["ap"], r["lift_top10"], r["capture_top10_pct"]))
    print("perm importance:")
    for r in R4["permutation_importance"]["features"]:
        print("   %-22s %.4f ± %.4f" % (r["label"], r["importance"], r["std"]))
    print("logit full pseudoR2 %.4f AUC %.4f | buy-only %.4f / %.4f" % (
        R4["logit_full"]["pseudo_r2"], R4["logit_full"]["in_sample_auc"],
        R4["logit_buy_only"]["pseudo_r2"], R4["logit_buy_only"]["in_sample_auc"]))
    for t in R4["logit_full"]["terms"]:
        if t["term"] in STAGE4_NUM or t["term"].startswith("cat_grp_"):
            print("   %-34s OR %.3f (%.3f-%.3f) p %.4g" % (
                t["label"], t["or"], t["or_ci_low"], t["or_ci_high"], t["p"]))
    tr = R4["category_transition"]
    print("transition: events %s same %.2f%% (indep baseline %.2f%%)" % (
        tr["events"], tr["same_category_pct"], tr["expected_same_pct_if_independent"]))
    for r in tr["by_first_category"]:
        print("   ", r["category"], r["n"], f'{r["same_pct"]}%')
    print("late heterogeneity:")
    for r in R4["late_heterogeneity"]:
        print("   %-38s ontime %.2f%% late %.2f%% diff %.2fpp (n=%s/%s)" % (
            r["stratum"], r["ontime_repeat_pct"], r["late_repeat_pct"], r["diff_pp"], r["ontime_n"], r["late_n"]))
    for r in R4["late_interaction_tests"]["tests"]:
        print("   ", r["interaction"], "OR", r["or"], r["or_ci_low"], r["or_ci_high"], "p", round(r["p"], 4), "conv", r["converged"])
    print("\n已写出 out/10~13 JSON 与 figs/*.png")


if __name__ == "__main__":
    main()
