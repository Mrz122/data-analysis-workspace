# -*- coding: utf-8 -*-
"""S2 风险结构分析：多账龄/征信历史、信用等级、人口与区域、机构离散度的违约率分层。

产出 out/02_风险结构.json
说明：均为横截面观察性关联，描述性为主；显著性检验见 out/09_业务差异检验.json。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT  # noqa: E402
from data import load_raw  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
df = load_raw()
y = df["loan_default"]
base_rate = float(y.mean())
n_total = len(df)


def summarize_group(df_, col, name, order=None):
    g = df_.groupby(col, observed=True)["loan_default"].agg(["count", "sum", "mean"]).reset_index()
    if order is not None:
        keys = [str(x) for x in order]
        g["_key"] = g[col].astype(str)
        g["_o"] = g["_key"].map({k: i for i, k in enumerate(keys)}).fillna(999)
        g = g.sort_values("_o").drop(columns=["_o"])
    rows = []
    for _, r in g.iterrows():
        val = r["_key"] if order is not None else r[col]
        if hasattr(val, "item"):
            val = val.item()
        rows.append({
            name: val,
            "rows": int(r["count"]),
            "positives": int(r["sum"]),
            "default_rate": round(float(r["mean"]), 4),
            "lift": round(float(r["mean"] / base_rate), 2) if base_rate else None,
            "row_share": round(float(r["count"] / n_total), 4),
        })
    return rows


def binned(df_, col, bins, labels, name):
    s = pd.cut(df_[col], bins=bins, labels=labels, right=True, include_lowest=True)
    return summarize_group(df_.assign(_bin=s), "_bin", name, order=labels)


def cat_test(df_, col):
    ct = pd.crosstab(df_[col], df_["loan_default"])
    chi2, p, dof, _ = chi2_contingency(ct)
    n = ct.to_numpy().sum()
    k = min(ct.shape) - 1
    v = np.sqrt(chi2 / (n * k)) if n and k > 0 else np.nan
    return {
        "chi2": round(float(chi2), 2), "dof": int(dof),
        "p_value": float(f"{p:.4g}"), "cramers_v": round(float(v), 4),
        "note": "粗分类卡方；高基数类（area/branch/supplier）存在小期望频数，p 值仅供描述",
    }


rep = {
    "base": {"rows": n_total, "positives": int(y.sum()), "default_rate": round(base_rate, 4)},
    "credit_record_missing": {
        "zero_placeholder_rows": {
            "credit_score==0": int((df["credit_score"] == 0).sum()),
            "credit_history==0": int((df["credit_history"] == 0).sum()),
            "average_age==0": int((df["average_age"] == 0).sum()),
            "Credit_level==-1": int((df["Credit_level"] == -1).sum()),
        },
        "by_has_credit_record": summarize_group(
            df.assign(_has=(df["credit_score"] > 0).astype(int)), "_has", "has_credit_score"),
        "by_unrated": summarize_group(
            df.assign(_u=(df["Credit_level"] == -1).astype(int)), "_u", "unrated"),
        "interpretation": (
            "约一半客户 credit_score/credit_history/average_age 同时为 0（无征信记录，占位值不是真实 0 分）；"
            "无记录组违约率高于有记录组，但差异约 2.5pp；该组不能按信用分连续解释，需单独冷启动策略"
        ),
    },
    "credit_score_bins": binned(
        df, "credit_score",
        [-1, 0, 100, 300, 500, 650, 750, 900],
        ["0_无记录", "(0,100]", "(100,300]", "(300,500]", "(500,650]", "(650,750]", "(750,900]"],
        "credit_score_bin"),
    "credit_history_bins": binned(
        df, "credit_history",
        [-1, 0, 12, 24, 48, 72, 120],
        ["0_无记录", "1-12", "13-24", "25-48", "49-72", "73-120"],
        "credit_history_bin"),
    "average_age_bins": binned(
        df, "average_age",
        [-1, 0, 24, 48, 72, 120],
        ["0_无记录", "1-24", "25-48", "49-72", "73-120"],
        "average_age_bin"),
    "credit_level": summarize_group(
        df.assign(_cl=df["Credit_level"].astype(str)), "_cl", "Credit_level",
        order=[str(i) for i in range(-1, 14)]),
    "employment_type": summarize_group(df, "employment_type", "employment_type"),
    "age_bins": binned(
        df, "age", [17, 25, 30, 35, 40, 45, 50, 55, 60, 70],
        ["18-25", "26-30", "31-35", "36-40", "41-45", "46-50", "51-55", "56-60", "61-69"],
        "age_bin"),
    "id_flags": {
        "Driving_flag": summarize_group(df, "Driving_flag", "Driving_flag"),
        "passport_flag": summarize_group(df, "passport_flag", "passport_flag"),
        "note": "mobileno_flag/idcard_flag 为常量全 1，无区分度",
    },
    "area": {
        "n_areas": int(df["area_id"].nunique()),
        "chi2_test": cat_test(df, "area_id"),
        "all_areas": summarize_group(df, "area_id", "area_id"),
        "areas_count_ge_500": summarize_group(
            df[df.groupby("area_id")["loan_default"].transform("size") >= 500],
            "area_id", "area_id"),
    },
    "channel_dispersion": {},
    "univariate_auc": [],
}
rep["area"]["all_areas"] = sorted(rep["area"]["all_areas"], key=lambda r: -r["default_rate"])

# ---------- 区域/分支/供应商/员工离散度 ----------
for col, label in [("branch_id", "branch"), ("supplier_id", "supplier"),
                   ("employee_code_id", "employee"), ("manufacturer_id", "manufacturer")]:
    g = df.groupby(col)["loan_default"].agg(["count", "sum", "mean"]).reset_index()
    big = g[g["count"] >= 500].sort_values("mean")
    rep["channel_dispersion"][label] = {
        "n_entities": int(len(g)),
        "entities_share_count_ge_500": round(float((g["count"] >= 500).mean()), 4),
        "rows_share_count_ge_500": round(float(g.loc[g["count"] >= 500, "count"].sum() / n_total), 4),
        "n_entities_ge_500": int(len(big)),
        "ge500_rate_min": round(float(big["mean"].min()), 4) if len(big) else None,
        "ge500_rate_max": round(float(big["mean"].max()), 4) if len(big) else None,
        "ge500_lowest5": [
            {"id": int(r[col]), "rows": int(r["count"]), "default_rate": round(float(r["mean"]), 4)}
            for _, r in big.head(5).iterrows()
        ],
        "ge500_highest5": [
            {"id": int(r[col]), "rows": int(r["count"]), "default_rate": round(float(r["mean"]), 4)}
            for _, r in big.tail(5).iterrows()
        ],
        "chi2_test": cat_test(df, col) if col != "supplier_id" else {
            "note": "supplier 2,935 个取值，卡方期望频数过小，不做卡方；看 >=500 行实体的率区间即可",
        },
        "note": (
            f"{label} 仅用于业务离散度审计，不进主模型；小样本实体违约率波动大，"
            "默认避免按 ID 做硬规则"
        ),
    }

# ---------- 单变量 AUC（数值列，识别信号强弱） ----------
rows = []
for c in df.columns:
    s = df[c]
    if c in ("customer_id", "loan_default") or not pd.api.types.is_numeric_dtype(s):
        continue
    if s.nunique() <= 2:
        continue
    x = s.replace([np.inf, -np.inf], np.nan)
    if x.dropna().nunique() < 2:
        continue
    auc = float(roc_auc_score(y, x.fillna(x.median())))
    rows.append({"feature": c, "auc": round(auc, 4), "abs_lift": round(abs(auc - 0.5), 4)})
rep["univariate_auc"] = sorted(rows, key=lambda r: -r["abs_lift"])

rep["notes"] = [
    "所有分层默认率均为横截面关联，不能作因果解释；无时间轴，不能验证时间稳定性",
    "credit_score/history/average_age 的 0 是无记录占位，应单独看「0_无记录」档而非并入连续轴",
    "Credit_level 违约率并非严格单调（等级 1-5 高、10/12/13 低、11 回升），仅作分层参考",
    "单变量 AUC 最高约 0.57（LTV），整体信号偏弱，模型增益有限，主模型预期 AUC 0.65 左右",
]
rep["runtime_seconds"] = round(time.time() - t0, 1)
save_json(rep, OUT / "02_风险结构.json")
print("saved 02_风险结构.json in %.1fs" % (time.time() - t0))
print("base", rep["base"])
print("credit score bins", [(r["credit_score_bin"], r["default_rate"]) for r in rep["credit_score_bins"]])
print("credit history bins", [(r["credit_history_bin"], r["default_rate"]) for r in rep["credit_history_bins"]])
print("top univariate", [(r["feature"], r["auc"]) for r in rep["univariate_auc"][:5]])
print("branch ge500 range", rep["channel_dispersion"]["branch"]["ge500_rate_min"], rep["channel_dispersion"]["branch"]["ge500_rate_max"])
