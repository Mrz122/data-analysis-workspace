# -*- coding: utf-8 -*-
"""S2d 业务差异检验：分组核销率差异的显著性检验 + 控制变量 Logistic 回归。

产出 out/11_业务差异检验.json
说明：均为观察性数据的关联检验，不是因果效应；p 值为探索性、未做多重检验校正。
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
from paths import OUT, DATA  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
feat = pd.read_parquet(DATA / "features_coupon.parquet")
feat["merchant_rows"] = feat.groupby("Merchant_id")["label"].transform("size")


def two_prop(name, mask_a, mask_b):
    """两组核销率差：两比例 z 检验（双侧）+ 差值 95% CI + 卡方检验。"""
    y = feat["label"].to_numpy()
    pa_ = mask_a.to_numpy()
    pb_ = mask_b.to_numpy()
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
        "p_value_z": None if p_z is None else round(p_z, 4),
        "chi2": round(float(chi2), 2),
        "p_value_chi2": round(float(p_chi), 4),
    }


tests = [
    two_prop("券类型：直接折扣 vs 满减",
             feat["is_full"] == 0, feat["is_full"] == 1),
    two_prop("满减门槛：≤50 元 vs >50 元",
             (feat["is_full"] == 1) & (feat["full_amt"] <= 50),
             (feat["is_full"] == 1) & (feat["full_amt"] > 50)),
    two_prop("用户历史：有消费记录 vs 无消费记录",
             feat["u_prior_consume_days"] > 0, feat["u_prior_consume_days"] == 0),
    two_prop("距离：0 档（<500m）vs 1 档",
             feat["Distance"] == 0, feat["Distance"] == 1),
    two_prop("商户规模：≥1000 行 vs <10 行",
             feat["merchant_rows"] >= 1000, feat["merchant_rows"] < 10),
]
for t in tests:
    t["significant_0.05"] = bool(t["p_value_z"] is not None and t["p_value_z"] < 0.05)

# 控制变量 Logistic 回归（全样本、月份固定效应、距离分类变量）
print("logit ...")
d = pd.DataFrame({
    "label": feat["label"].to_numpy(),
    "is_full": feat["is_full"].to_numpy(),
    "discount_ratio": feat["discount_ratio"].to_numpy(),
    "log_full_amt": np.log1p(feat["full_amt"].fillna(0).to_numpy()),
    "distance_cat": pd.Categorical(
        feat["Distance"].fillna(-1).astype(int).astype(str).replace({"-1": "缺失"}),
        categories=["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "缺失"],
    ),
    "u_has_consume": (feat["u_prior_consume_days"] > 0).astype(int).to_numpy(),
    "log_u_consume_days": np.log1p(feat["u_prior_consume_days"].to_numpy()),
    "log_u_received": np.log1p(feat["u_prior_received"].to_numpy()),
    "log_m_received": np.log1p(feat["m_prior_received"].to_numpy()),
    "log_c_received": np.log1p(feat["c_prior_received"].to_numpy()),
    "month_cat": pd.Categorical(feat["month"].astype(str), categories=[str(m) for m in range(1, 7)]),
})
formula = (
    "label ~ is_full + discount_ratio + log_full_amt + C(distance_cat) + "
    "u_has_consume + log_u_consume_days + log_u_received + log_m_received + "
    "log_c_received + C(month_cat)"
)
res = smf.glm(formula, data=d, family=sm.families.Binomial()).fit()
conf = res.conf_int()
coefs = []
for name in res.params.index:
    if name == "Intercept":
        continue
    coefs.append({
        "term": name,
        "odds_ratio": round(float(np.exp(res.params[name])), 4),
        "ci95_or": [round(float(np.exp(conf.loc[name, 0])), 4), round(float(np.exp(conf.loc[name, 1])), 4)],
        "p_value": float(f"{res.pvalues[name]:.4g}"),
    })

rep = {
    "base": {
        "rows": int(len(feat)), "positives": int(feat["label"].sum()),
        "rate": round(float(feat["label"].mean()), 4),
    },
    "two_proportion_tests": tests,
    "multiple_testing_note": (
        f"共 {len(tests)} 个探索性两比例检验，p 值为未校正双侧值；"
        f"Bonferroni 阈值约 {0.05 / len(tests):.4f}"
    ),
    "controlled_logit": {
        "formula": formula,
        "n_obs": int(res.nobs),
        "pseudo_r2_mcfadden": round(float(1 - res.deviance / res.null_deviance), 4),
        "converged": bool(res.converged),
        "coefficients": coefs,
        "note": (
            "全样本观察性 Logistic 回归：控制券类型、门槛、自付比例、距离（含缺失类）、"
            "月固定效应及用户/商户/券历史计数；系数为关联不是因果，且未纳入用户/商户随机效应；"
            "使用全样本（含验证窗）且默认按行独立估计标准误、未做用户/商户聚类稳健 SE，"
            "p 值与 OR 置信区间偏乐观，仅用于判断方向与量级；"
            "is_full 与 discount_ratio 跨券类型业务含义不同，二者系数不作折扣力度效应解读"
        ),
    },
    "caveat": "所有检验只用于把业务结构描述从「均值对比」升级为「带不确定性的关联」，仍不能当作因果效应",
    "runtime_seconds": round(time.time() - t0, 1),
}
save_json(rep, OUT / "11_业务差异检验.json")
print("saved 11_业务差异检验.json in %.1fs" % (time.time() - t0))
for t in tests:
    print(t["test"], t["group_a"]["rate"], t["group_b"]["rate"], "diff_pp", t["diff_pp"],
          "CI", t["ci95_diff_pp"], "p", t["p_value_z"])
print("logit pseudo r2", rep["controlled_logit"]["pseudo_r2_mcfadden"], "converged", rep["controlled_logit"]["converged"])
print("logit key", [(c["term"], c["odds_ratio"], c["p_value"]) for c in coefs
                   if c["term"] in ("is_full", "u_has_consume", "log_u_consume_days", "log_c_received")])
