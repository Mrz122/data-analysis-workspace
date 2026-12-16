# -*- coding: utf-8 -*-
"""S1 数据勘探：规模、目标分布、缺失/常列、占位与哨兵值、会计恒等式、比率口径与时间轴。

产出 out/01_数据勘探.json
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT  # noqa: E402
from data import load_raw  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
df = load_raw()
y = df["loan_default"]
n = len(df)

# ---------- 基础规模与缺失 ----------
dtype_counts = df.dtypes.astype(str).value_counts().to_dict()
missing_cells = int(df.isna().sum().sum())
dup_rows = int(df.duplicated().sum())
col_profile = []
for c in df.columns:
    s = df[c]
    prof = {
        "name": c,
        "dtype": str(s.dtype),
        "nunique": int(s.nunique()),
        "missing": int(s.isna().sum()),
        "zeros": int((s == 0).sum()),
        "zero_share": round(float((s == 0).mean()), 4),
    }
    if pd.api.types.is_numeric_dtype(s):
        sf = s.replace([np.inf, -np.inf], np.nan)
        prof.update({
            "inf_or_neginf": int(np.isinf(s.to_numpy(dtype=float)).sum()),
            "min": float(sf.min()), "max": float(sf.max()), "mean": round(float(sf.mean()), 4),
            "p01": round(float(sf.quantile(0.01)), 4), "p50": round(float(sf.quantile(0.50)), 4),
            "p99": round(float(sf.quantile(0.99)), 4),
            "negative": int((s < 0).sum()),
        })
    col_profile.append(prof)

const_cols = [c for c in df.columns if df[c].nunique() <= 1]
const_info = {c: {"unique_value": df[c].iloc[0]} for c in const_cols}

# ---------- 占位值 / 哨兵 / 异常 ----------
quality = {
    "zero_placeholder": {
        "credit_score==0": int((df["credit_score"] == 0).sum()),
        "credit_history==0": int((df["credit_history"] == 0).sum()),
        "average_age==0": int((df["average_age"] == 0).sum()),
        "main_account_tenure==0": int((df["main_account_tenure"] == 0).sum()),
        "sub_account_tenure==0": int((df["sub_account_tenure"] == 0).sum()),
        "last_six_month_new_loan_no==0": int((df["last_six_month_new_loan_no"] == 0).sum()),
        "enquirie_no==0": int((df["enquirie_no"] == 0).sum()),
    },
    "zero_placeholder_share": {},
    "Credit_level==-1": {"rows": int((df["Credit_level"] == -1).sum()),
                         "share": round(float((df["Credit_level"] == -1).mean()), 4)},
    "sentinel_1e9": {c: int((df[c] == 10 ** 9).sum()) for c in df.columns
                     if pd.api.types.is_numeric_dtype(df[c]) and (df[c] == 10 ** 9).any()},
    "negative_outstanding": {
        "rows": int((df["total_outstanding_loan"] < 0).sum()),
        "share": round(float((df["total_outstanding_loan"] < 0).mean()), 4),
        "min": float(df["total_outstanding_loan"].min()),
        "default_rate_in_negative_rows": round(float(y[df["total_outstanding_loan"] < 0].mean()), 4),
    },
    "infinite_ratio_values": {
        c: int(np.isinf(df[c].to_numpy(dtype=float)).sum())
        for c in ["outstanding_disburse_ratio", "disburse_to_sactioned_ratio",
                  "active_to_inactive_act_ratio", "ltv", "loan_to_asset_ratio"]
    },
    "zero_placeholder_consistency": {
        "credit_score==0 & credit_history==0": int(((df["credit_score"] == 0) & (df["credit_history"] == 0)).sum()),
        "credit_score==0 & average_age==0": int(((df["credit_score"] == 0) & (df["average_age"] == 0)).sum()),
        "credit_score==0 & main_account_loan_no==0": int(((df["credit_score"] == 0) & (df["main_account_loan_no"] == 0)).sum()),
    },
    "tenure_vs_amount_identity": {
        "main_account_tenure == main_account_disbursed_loan": round(float(np.isclose(
            df["main_account_tenure"], df["main_account_disbursed_loan"], rtol=1e-3, atol=1e-3).mean()), 4),
        "main_account_tenure == main_account_sanction_loan": round(float(np.isclose(
            df["main_account_tenure"], df["main_account_sanction_loan"], rtol=1e-3, atol=1e-3).mean()), 4),
        "sub_account_tenure == sub_account_disbursed_loan": round(float(np.isclose(
            df["sub_account_tenure"], df["sub_account_disbursed_loan"], rtol=1e-3, atol=1e-3).mean()), 4),
        "main_account_tenure > 1000 rows": int((df["main_account_tenure"] > 1000).sum()),
        "sub_account_tenure > 1000 rows": int((df["sub_account_tenure"] > 1000).sum()),
        "note": "字段说明为还款期数，但实测取值像金额（主账户 72.89% 等于放款额）且含 1e9 哨兵，弃用该列",
    },
    "ltv_vs_loan_to_asset_ratio": {
        "corr": round(float(df["ltv"].corr(df["loan_to_asset_ratio"])), 4),
        "equal_100x_share": round(float(np.isclose(df["ltv"], 100 * df["loan_to_asset_ratio"],
                                                     rtol=1e-3, atol=0.5).mean()), 4),
        "diff_ltv_over_100_minus_ratio_mean": round(float((df["ltv"] / 100 - df["loan_to_asset_ratio"]).mean()), 4),
        "diff_min": round(float((df["ltv"] / 100 - df["loan_to_asset_ratio"]).min()), 4),
        "diff_max": round(float((df["ltv"] / 100 - df["loan_to_asset_ratio"]).max()), 4),
        "note": "ltv 显著高于 100×loan_to_asset_ratio（平均高约 2.3pp，疑似含附加费用），二者选 loan_to_asset_ratio 作为 LTV 代理",
    },
}
quality["zero_placeholder_share"] = {
    k: round(v / n, 4) for k, v in quality["zero_placeholder"].items()
}

# ---------- 会计恒等式 ----------
def eq_rate(a, b, tol=1e-6):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.isclose(a, b, rtol=tol, atol=tol, equal_nan=True).mean())


identities = []


def add_ident(name, lhs, rhs, note=""):
    r = eq_rate(lhs, rhs)
    mismatch = int(round((1 - r) * n))
    identities.append({
        "name": name, "agreement_rate": round(r, 4), "mismatch_rows": mismatch, "note": note,
    })


add_ident("total_account_loan_no = main_account_loan_no + sub_account_loan_no",
          df["total_account_loan_no"], df["main_account_loan_no"] + df["sub_account_loan_no"])
add_ident("total_overdue_no = main_overdue + sub_overdue",
          df["total_overdue_no"], df["main_account_overdue_no"] + df["sub_account_overdue_no"])
add_ident("total_monthly_payment = main + sub",
          df["total_monthly_payment"], df["main_account_monthly_payment"] + df["sub_account_monthly_payment"])
add_ident("total_sanction_loan = main + sub",
          df["total_sanction_loan"], df["main_account_sanction_loan"] + df["sub_account_sanction_loan"])
add_ident("total_disbursed_loan = main + sub",
          df["total_disbursed_loan"], df["main_account_disbursed_loan"] + df["sub_account_disbursed_loan"])
add_ident("total_outstanding_loan = main + sub",
          df["total_outstanding_loan"], df["main_account_outstanding_loan"] + df["sub_account_outstanding_loan"])
add_ident("total_inactive_loan_no = main_inactive + sub_inactive",
          df["total_inactive_loan_no"], df["main_account_inactive_loan_no"] + df["sub_account_inactive_loan_no"],
          "不一致；非活跃笔数改用主+子自算")
add_ident("total_account_loan_no = main_active + sub_active",
          df["total_account_loan_no"], df["main_account_active_loan_no"] + df["sub_account_active_loan_no"],
          "不成立，说明 total_account_loan_no 是全量申请/存量笔数而非活跃笔数（字段说明有误）")
add_ident("loan_to_asset_ratio = disbursed_amount / asset_cost",
          df["loan_to_asset_ratio"], df["disbursed_amount"] / df["asset_cost"])
add_ident("age = 2019 - year_of_birth", df["age"], 2019 - df["year_of_birth"])
add_ident("total_disbursed_loan = disbursed_amount",
          df["total_disbursed_loan"], df["disbursed_amount"],
          "仅 1/199,717 行相等：total_* 是客户历史累计口径，disbursed_amount 是当前本笔放款额")

# ---------- 比率列口径审计 ----------
ratio_audit = []


def add_ratio(name, desc_formula, actual, calc, mask, tol=0.011, note=""):
    sub_actual = actual[mask].to_numpy(dtype=float)
    sub_calc = calc[mask].to_numpy(dtype=float)
    finite = np.isfinite(sub_actual) & np.isfinite(sub_calc)
    agree = np.isclose(sub_actual[finite], sub_calc[finite], rtol=0.02, atol=tol).mean() if finite.any() else None
    ratio_audit.append({
        "column": name,
        "description_formula": desc_formula,
        "tested_rows": int(mask.sum()),
        "finite_rows": int(finite.sum()),
        "agreement_share": round(float(agree), 4) if agree is not None else None,
        "infinite_rows": int(np.isinf(actual.to_numpy(dtype=float)).sum()),
        "sample_actual_mean": round(float(actual[mask].mean()), 4) if mask.any() else None,
        "sample_calc_mean": round(float(np.nanmean(sub_calc)), 4) if mask.any() else None,
        "note": note,
    })


add_ratio("outstanding_disburse_ratio", "total_disbursed_loan / total_outstanding_loan",
          df["outstanding_disburse_ratio"], df["total_disbursed_loan"] / df["total_outstanding_loan"],
          (df["total_outstanding_loan"] > 0) & (df["total_disbursed_loan"] > 0),
          note="数值保留两位小数；分母为 0 时多为 1.0 或 4 万+ 哨兵值")
add_ratio("disburse_to_sactioned_ratio", "total_disbursed_loan / total_sanction_loan",
          df["disburse_to_sactioned_ratio"], df["total_disbursed_loan"] / df["total_sanction_loan"],
          (df["total_sanction_loan"] > 0) & (df["total_sanction_loan"] < 10 ** 8),
          note="保留两位小数；分母为 0 时有哨兵值，1e9 授信行需排除")
add_ratio("active_to_inactive_act_ratio", "total_account_loan_no / total_inactive_loan_no",
          df["active_to_inactive_act_ratio"], df["total_account_loan_no"] / df["total_inactive_loan_no"],
          (df["total_inactive_loan_no"] > 0),
          note="与字段说明公式不一致（且 total_inactive_loan_no 自身不可加），弃用")

# ---------- 标签与逾期历史的同源检查 ----------
overlap = {}
for c in ["total_overdue_no", "main_account_overdue_no", "sub_account_overdue_no",
          "last_six_month_defaulted_no"]:
    flag = df[c] > 0
    consistency = float((flag == (y == 1)).mean())
    overlap[c] = {
        "flag_rows": int(flag.sum()),
        "flag_share": round(float(flag.mean()), 4),
        "agreement_with_label": round(consistency, 4),
        "defaulters_with_flag_0": int(((y == 1) & ~flag).sum()),
        "non_defaulters_with_flag": int(((y == 0) & flag).sum()),
        "default_rate_flag_1": round(float(y[flag].mean()), 4) if flag.any() else None,
        "default_rate_flag_0": round(float(y[~flag].mean()), 4) if (~flag).any() else None,
    }

# ---------- 时间轴检查 ----------
time_axis = {
    "disbursed_date_nunique": int(df["disbursed_date"].nunique()),
    "disbursed_date_values": [int(v) for v in sorted(df["disbursed_date"].unique())[:10]],
    "has_month_day_granularity": False,
    "conclusion": "disbursed_date 恒为 2019，无月份/日粒度，也无多期快照 → 不能做时间切分、不能计算真实滚动率",
}

# ---------- 类别离散度（供业务分析参考） ----------
area_g = df.groupby("area_id")["loan_default"].agg(["count", "mean"]).reset_index()
area_g["mean"] = area_g["mean"].round(4)
area_g = area_g.sort_values("count", ascending=False)

rep = {
    "dataset": {
        "file": "数据源/车贷违约_天池87219/data.csv",
        "rows": int(n),
        "cols": int(df.shape[1]),
        "dtype_counts": dtype_counts,
        "missing_cells": missing_cells,
        "duplicate_rows": dup_rows,
        "customer_id_unique": int(df["customer_id"].nunique()),
        "customer_id_is_unique": bool(df["customer_id"].nunique() == n),
    },
    "target": {
        "name": "loan_default",
        "definition_from_des": "1 = customer is overdue, 0 = not overdue",
        "positives": int(y.sum()),
        "negatives": int((1 - y).sum()),
        "positive_rate": round(float(y.mean()), 4),
        "imbalance_note": "正例率 17.74%，属中等不平衡；不做重采样，使用原始分布建模并看 AUC/PR-AUC/KS/校准",
    },
    "constant_columns": const_info,
    "columns_profile": col_profile,
    "quality_audit": quality,
    "accounting_identities": identities,
    "ratio_column_audit": ratio_audit,
    "overlap_with_overdue_history": overlap,
    "time_axis": time_axis,
    "area_summary": {
        "n_areas": int(df["area_id"].nunique()),
        "top_by_count": area_g.head(8).to_dict("records"),
        "target_rate_min": {"area_id": int(area_g.sort_values("mean").iloc[0]["area_id"]),
                            "rate": float(area_g.sort_values("mean").iloc[0]["mean"]),
                            "count": int(area_g.sort_values("mean").iloc[0]["count"])},
        "target_rate_max": {"area_id": int(area_g.sort_values("mean").iloc[-1]["area_id"]),
                            "rate": float(area_g.sort_values("mean").iloc[-1]["mean"]),
                            "count": int(area_g.sort_values("mean").iloc[-1]["count"])},
    },
    "field_semantics_notes": [
        "字段说明中没有『核销额』字段：sanction_loan 是授信/批准额度（sanctioned），disbursed_loan 是放款额，outstanding_loan 是未结清余额；若业务口径的『核销额』指坏账核销金额，本数据集无法支持",
        "total_* 字段为跨账户汇总；但 total_sanction/disbursed/outstanding 与当前笔 disbursed_amount 不同口径（仅约 0.0005% 相等），当前笔金额用 disbursed_amount/asset_cost",
        "disbursed_date 仅到年份且恒为 2019；无申请日、账期、还款计划、月末状态快照，滚动率所需的期初期末状态迁移数据缺失",
    ],
    "runtime_seconds": round(time.time() - t0, 1),
}
save_json(rep, OUT / "01_数据勘探.json")
print("saved 01_数据勘探.json in %.1fs" % (time.time() - t0))
print("rows", n, "cols", df.shape[1], "target_rate", rep["target"]["positive_rate"],
      "missing", missing_cells, "dup", dup_rows)
print("const cols", const_cols)
print("identities mismatch:", [(i["name"], i["mismatch_rows"]) for i in identities if i["mismatch_rows"] > 0][:6])
print("ratio audit:", [(r["column"], r["agreement_share"]) for r in ratio_audit])
print("time:", time_axis["disbursed_date_values"])
