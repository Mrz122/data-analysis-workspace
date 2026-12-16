# -*- coding: utf-8 -*-
"""S2d 业务差异检验：关键分层的两比例 z 检验 + 分类卡方 + 控制变量 Logistic 回归。

产出 out/09_业务差异检验.json
说明：全部为横截面观察性关联；Logistic 使用 HC1 稳健标准误但仍是关联不是因果，
无时间轴无法确认时序先后，也不做多重检验校正后的确证结论。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency, norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
f = pd.read_parquet(OUT / "data" / "features_auto.parquet")
f["Credit_level"] = np.where(f["unrated"] == 1, -1, f["credit_level_clean"])
y = f["loan_default"].to_numpy()


def two_prop(name, mask_a, mask_b):
    pa_ = np.asarray(mask_a, dtype=bool)
    pb_ = np.asarray(mask_b, dtype=bool)
    na, nb = int(pa_.sum()), int(pb_.sum())
    xa, xb = int(y[pa_].sum()), int(y[pb_].sum())
    p1, p2 = xa / na, xb / nb
    diff = p1 - p2
    ph = (xa + xb) / (na + nb)
    se0 = np.sqrt(ph * (1 - ph) * (1 / na + 1 / nb))
    z = diff / se0 if se0 > 0 else np.nan
    p_z = float(2 * norm.sf(abs(z))) if np.isfinite(z) else None
    se = np.sqrt(p1 * (1 - p1) / na + p2 * (1 - p2) / nb)
    ci = [diff - 1.96 * se, diff + 1.96 * se]
    chi2, p_chi, _, _ = chi2_contingency([[xa, na - xa], [xb, nb - xb]], correction=False)
    return {
        "test": name,
        "group_a": {"rows": na, "positives": xa, "rate": round(p1, 4)},
        "group_b": {"rows": nb, "positives": xb, "rate": round(p2, 4)},
        "diff_pp": round(diff * 100, 2),
        "risk_ratio": round(p1 / p2, 2) if p2 else None,
        "ci95_diff_pp": [round(ci[0] * 100, 2), round(ci[1] * 100, 2)],
        "z": round(float(z), 2) if np.isfinite(z) else None,
        "p_value_z": None if p_z is None else float(f"{p_z:.4g}"),
        "chi2": round(float(chi2), 2),
        "p_value_chi2": float(f"{p_chi:.4g}"),
        "significant_0.05": bool(p_z is not None and p_z < 0.05),
    }


tests = [
    two_prop("LTV 高（>0.823）vs 低（≤0.64）", f["ltv"] > 0.823, f["ltv"] <= 0.64),
    two_prop("有逾期记录 vs 无逾期记录", f["has_overdue"] == 1, f["has_overdue"] == 0),
    two_prop("近 6 月有违约记录 vs 无", f["has_recent_default"] == 1, f["has_recent_default"] == 0),
    two_prop("有征信记录 vs 无征信记录", f["has_credit_record"] == 1, f["has_credit_record"] == 0),
    two_prop("就业类型 0 vs 1", f["employment_type"] == 0, f["employment_type"] == 1),
    two_prop("额度使用率 Q5（>0.946）vs Q1（≤0.333）",
             (f["utilization"] > 0.946), (f["utilization"] <= 0.333)),
    two_prop("信用等级低档（1-5）vs 高档（10-13）",
             f["credit_level_clean"].between(1, 5), f["credit_level_clean"].between(10, 13)),
    two_prop("有查询记录 vs 无查询记录", f["enquirie_no"] > 0, f["enquirie_no"] == 0),
    two_prop("高 LTV(>0.82) 且无征信记录 vs 中低 LTV 且有征信记录",
             (f["ltv"] > 0.82) & (f["has_credit_record"] == 0),
             (f["ltv"] <= 0.82) & (f["has_credit_record"] == 1)),
]

# ---------- 分类卡方（粗分类） ----------
chi_tests = []
for col, label in [("Credit_level", "Credit_level（-1 与 1-13）"),
                   ("employment_type", "employment_type"),
                   ("area_id", "area_id（22 类）")]:
    ct = pd.crosstab(f[col], f["loan_default"])
    chi2, p, dof, _ = chi2_contingency(ct)
    nn = ct.to_numpy().sum()
    k = min(ct.shape) - 1
    chi_tests.append({
        "variable": label, "levels": int(ct.shape[0]),
        "chi2": round(float(chi2), 2), "dof": int(dof),
        "p_value": float(f"{p:.4g}"),
        "cramers_v": round(float(np.sqrt(chi2 / (nn * k))), 4),
    })

# ---------- 控制变量 Logistic 回归（HC1 稳健标准误） ----------
print("logit ...")


def zs(x):
    x = np.asarray(x, dtype=float)
    return (x - np.nanmean(x)) / np.nanstd(x)


util = f["utilization"].to_numpy(dtype=float)
util_med = float(np.nanmedian(util))
active_share = f["active_share"].to_numpy(dtype=float)
active_med = float(np.nanmedian(active_share))
d = pd.DataFrame({
    "label": y,
    "ltv_z": zs(f["ltv"].to_numpy(dtype=float)),
    "utilization_z": zs(np.where(np.isnan(util), util_med, util)),
    "util_missing": np.isnan(util).astype(int),
    "disbursed_log_z": zs(np.log1p(f["disbursed_amount"].to_numpy(dtype=float))),
    "no_credit_record": (f["has_credit_record"] == 0).astype(int).to_numpy(),
    "credit_history_z": zs(f["credit_history_clean"].fillna(f["credit_history_clean"].median()).to_numpy(dtype=float)),
    "credit_level_z": zs(f["credit_level_clean"].fillna(f["credit_level_clean"].median()).to_numpy(dtype=float)),
    "unrated": f["unrated"].to_numpy(dtype=int),
    "log_enquiry_z": zs(np.log1p(f["enquirie_no"].to_numpy(dtype=float))),
    "log_new_loan_z": zs(np.log1p(f["recent_new_loan_no"].to_numpy(dtype=float))),
    "log_overdue_z": zs(np.log1p(f["total_overdue_no"].to_numpy(dtype=float))),
    "has_recent_default": f["has_recent_default"].to_numpy(dtype=int),
    "log_loan_count_z": zs(np.log1p(f["total_loan_no"].to_numpy(dtype=float))),
    "active_share_z": zs(np.where(np.isnan(active_share), active_med, active_share)),
    "active_share_missing": np.isnan(active_share).astype(int),
    "age_z": zs(f["age"].to_numpy(dtype=float)),
    "employment_type": pd.Categorical(f["employment_type"].astype(str), categories=["0", "1", "2"]),
    "area_id": pd.Categorical(f["area_id"].astype(str)),
})
formula = (
    "label ~ ltv_z + utilization_z + util_missing + disbursed_log_z + no_credit_record + "
    "credit_history_z + credit_level_z + unrated + log_enquiry_z + "
    "log_new_loan_z + log_overdue_z + has_recent_default + "
    "log_loan_count_z + active_share_z + active_share_missing + age_z + "
    "C(employment_type) + C(area_id)"
)
res = smf.glm(formula, data=d, family=sm.families.Binomial()).fit(cov_type="HC1", maxiter=200)
conf = res.conf_int()
coefs = []
for name in res.params.index:
    if name == "Intercept":
        continue
    coefs.append({
        "term": name,
        "odds_ratio": round(float(np.exp(res.params[name])), 4),
        "ci95_or": [round(float(np.exp(conf.loc[name, 0])), 4),
                    round(float(np.exp(conf.loc[name, 1])), 4)],
        "p_value": float(f"{res.pvalues[name]:.4g}"),
    })
key_terms = ("ltv_z", "utilization_z", "no_credit_record", "credit_history_z", "credit_level_z",
             "log_enquiry_z", "log_overdue_z", "has_recent_default", "log_loan_count_z", "age_z")
key_or = {c["term"]: c for c in coefs if c["term"] in key_terms}

rep = {
    "base": {"rows": int(len(f)), "positives": int(y.sum()), "rate": round(float(y.mean()), 4)},
    "two_proportion_tests": tests,
    "multiple_testing_note": (
        f"共 {len(tests)} 个探索性两比例检验，p 值为未校正双侧值；"
        f"Bonferroni 阈值约 {0.05 / len(tests):.4f}；结果用于方向/量级判断，不作确证性结论"
    ),
    "chi_square_tests": chi_tests,
    "controlled_logit": {
        "formula": formula,
        "n_obs": int(res.nobs),
        "pseudo_r2_mcfadden": round(float(1 - res.deviance / res.null_deviance), 4),
        "converged": bool(getattr(res, "converged", True)),
        "se_type": "HC1 异方差稳健标准误",
        "key_terms": key_or,
        "coefficients": coefs,
        "note": (
            "横截面观察 Logistic 回归：连续变量按 1 SD 标准化后报告 OR；"
            "utilization 与 active_share 缺失用全样本中位数填补并加缺失指示（非缺失随机假设）；"
            "控制 LTV、放款额、征信记录/历史/等级、近6月查询与新贷、逾期历史、账户数、年龄、就业类型、区域固定效应；"
            "不放入 credit_score 与 has_overdue 是因为它们分别与信用等级/逾期笔数高度重合，避免重复计权；"
            "no_credit_record 与 unrated 99% 重合（98,747 行同时命中），条件 OR 可能因共线反向或不显著，只作控制不单独解读；"
            "HC1 只修正异方差，未做用户聚类/时间聚类（一行一客户、无时间轴）；"
            "系数是关联不是因果，且逾期字段可能与标签同期观测，不能解读为时间先后"
        ),
    },
    "caveat": "所有检验只用于把分层描述从均值对比升级为带不确定性的关联，不能当作因果效应或准入策略的直接依据",
    "runtime_seconds": round(time.time() - t0, 1),
}
save_json(rep, OUT / "09_业务差异检验.json")
print("saved 09_业务差异检验.json in %.1fs" % (time.time() - t0))
print("tests", [(t["test"], t["diff_pp"], t["ci95_diff_pp"], t["p_value_z"]) for t in tests])
print("logit pseudo r2", rep["controlled_logit"]["pseudo_r2_mcfadden"], "converged", rep["controlled_logit"]["converged"])
print("key OR", [(k, v["odds_ratio"], v["ci95_or"], v["p_value"]) for k, v in key_or.items()])
