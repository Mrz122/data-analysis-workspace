# -*- coding: utf-8 -*-
"""S2b 额度使用与逾期关系：LTV / 额度使用率 / 逾期笔数 / 账户结构 vs 违约率，含交叉热力表。

产出 out/03_额度使用与逾期.json
说明：静态横截面分析；无时间轴，不能把逾期笔数分档写成滚动率。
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
base = float(y.mean())
n_total = len(df)


def q_table(s, name, q=5, labels_prefix="Q"):
    valid = s.replace([np.inf, -np.inf], np.nan)
    try:
        cat = pd.qcut(valid, q, duplicates="drop")
    except Exception:
        cat = pd.cut(valid, q)
    g = df.assign(_b=cat).groupby("_b", observed=True)["loan_default"].agg(["count", "sum", "mean"]).reset_index()
    rows = []
    for _, r in g.iterrows():
        rows.append({
            "bin": str(r["_b"]),
            "rows": int(r["count"]),
            "positives": int(r["sum"]),
            "default_rate": round(float(r["mean"]), 4),
            "lift": round(float(r["mean"] / base), 2),
        })
    return rows


def cat_table(col, labels=None):
    if labels is None:
        s = df[col]
    else:
        s = df[col].map(labels)
    d = df.loc[s.notna()].assign(_b=s[s.notna()].astype(str))
    g = d.groupby("_b")["loan_default"].agg(["count", "sum", "mean"]).reset_index()
    return [{
        "bin": r["_b"], "rows": int(r["count"]), "positives": int(r["sum"]),
        "default_rate": round(float(r["mean"]), 4),
        "lift": round(float(r["mean"] / base), 2),
        "row_share": round(float(r["count"] / n_total), 4),
    } for _, r in g.iterrows()]


# ---------- 额度使用口径 ----------
df["ltv_proxy"] = df["loan_to_asset_ratio"]
df["utilization_raw"] = np.where(df["total_disbursed_loan"] > 0,
                                  df["total_outstanding_loan"] / df["total_disbursed_loan"], np.nan)
df["utilization_clean"] = np.where(
    (df["total_disbursed_loan"] > 0) & (df["total_outstanding_loan"] >= 0),
    df["total_outstanding_loan"] / df["total_disbursed_loan"], np.nan)
df["utilization_cap"] = df["utilization_clean"].clip(0, 5)
df["ltv_bin"] = pd.cut(
    df["ltv_proxy"], [0.09, 0.64, 0.718, 0.769, 0.823, 2.0],
    labels=["Q1_低LTV(≤0.64)", "Q2(0.64,0.718]", "Q3(0.718,0.769]", "Q4(0.769,0.823]", "Q5_高LTV(>0.823)"],
    include_lowest=True)
df["util_bin"] = pd.cut(
    df["utilization_cap"], [-0.001, 0.333, 0.595, 0.785, 0.946, 5.0],
    labels=["Q1_≤0.333", "Q2(0.333,0.595]", "Q3(0.595,0.785]", "Q4(0.785,0.946]", "Q5_>0.946"],
    include_lowest=True)

# LTV × 额度使用率 交叉表：违约率与行数
cross = df.dropna(subset=["ltv_bin", "util_bin"]).groupby(["ltv_bin", "util_bin"], observed=True)["loan_default"].agg(
    ["count", "mean"]).reset_index()
cross_rows = [{
    "ltv_bin": str(r["ltv_bin"]), "util_bin": str(r["util_bin"]),
    "rows": int(r["count"]), "default_rate": round(float(r["mean"]), 4),
} for _, r in cross.iterrows()]

# 逾期状态与金额/笔数
overdue_tbl = []
for c in ["total_overdue_no", "main_account_overdue_no", "sub_account_overdue_no",
          "last_six_month_defaulted_no", "last_six_month_new_loan_no", "enquirie_no"]:
    s = df[c].clip(upper=5)
    g = df.assign(_b=s.astype(str)).groupby("_b")["loan_default"].agg(["count", "sum", "mean"]).reset_index()
    overdue_tbl.append({
        "feature": c,
        "bins": [{
            "value": r["_b"], "rows": int(r["count"]), "default_rate": round(float(r["mean"]), 4),
            "lift": round(float(r["mean"] / base), 2),
        } for _, r in g.iterrows()],
    })

# 主/子账户与活跃/非活跃结构
df["sub_account_present"] = (df["sub_account_loan_no"] > 0).astype(int)
df["main_active_present"] = (df["main_account_active_loan_no"] > 0).astype(int)
df["main_inactive_present"] = (df["main_account_inactive_loan_no"] > 0).astype(int)
df["total_loan_bucket"] = pd.cut(df["total_account_loan_no"], [-1, 0, 1, 2, 4, 10, 1000],
                                 labels=["0笔", "1笔", "2笔", "3-4笔", "5-10笔", ">10笔"])

rep = {
    "base": {"rows": n_total, "default_rate": round(base, 4)},
    "ltv": {
        "definition": "loan_to_asset_ratio = disbursed_amount / asset_cost（与字段 ltv 同源但更简洁；实测一致率 100%）",
        "quintiles": q_table(df["ltv_proxy"], "ltv"),
        "binned": cat_table("ltv_bin", {v: v for v in df["ltv_bin"].cat.categories}),
        "spread_q5_minus_q1_pp": None,
    },
    "utilization": {
        "definition": "total_outstanding_loan / total_disbursed_loan（截断 0-5；仅在历史累计放款 total_disbursed_loan>0 时定义，负未结清额排除）",
        "coverage_rows": int(df["utilization_clean"].notna().sum()),
        "negative_outstanding_rows": int((df["total_outstanding_loan"] < 0).sum()),
        "zero_disbursed_rows": int((df["total_disbursed_loan"] <= 0).sum()),
        "quintiles": q_table(df["utilization_cap"], "utilization"),
        "binned": cat_table("util_bin", {v: v for v in df["util_bin"].cat.categories}),
        "note": "total_disbursed_loan>0 的 82,790 行（41.45%）可定义使用率；其中 331 行未结清额为负被排除后，本表分档/分位基于 82,459 行（41.29%）。其余 116,927 行（58.55%）total_disbursed_loan=0（无历史放款/新客），使用率未定义而非真实 0；建模时负未结清截断为 0 并保留 82,790 行、缺失加指示。使用率与违约率仅弱正相关（分档 Q5 18.15% vs Q1 15.85%，+2.30pp，非单调）",
    },
    "ltv_x_utilization": {
        "cells": cross_rows,
        "note": "LTV 五档 × 使用率五档；每格为行数与违约率，用于静态风险矩阵",
    },
    "overdue_and_bureau_counts": overdue_tbl,
    "account_structure": {
        "by_sub_account_present": cat_table("sub_account_present"),
        "by_main_active_present": cat_table("main_active_present"),
        "by_main_inactive_present": cat_table("main_inactive_present"),
        "by_total_loan_count": cat_table("total_loan_bucket"),
        "active_share_quintiles": q_table(
            pd.Series((df["main_account_active_loan_no"] + df["sub_account_active_loan_no"]) /
                      df["total_account_loan_no"].replace(0, np.nan)), "active_share"),
    },
    "negative_outstanding_rows": {
        "rows": int((df["total_outstanding_loan"] < 0).sum()),
        "default_rate": round(float(y[df["total_outstanding_loan"] < 0].mean()), 4),
        "note": "负未结清额疑似冲正/退款或录入异常，单列 negative_outstanding 标记并截断为 0，不能当正常余额使用",
    },
    "key_findings": [
        "LTV（放款/车价）是数值特征里最强单变量信号：Q1 违约率 12.03% → Q5 21.99%",
        "逾期历史存在但弱：有逾期记录者违约率 21.4%-24.0%，无逾期 17.1%-17.7%；不是标签副本",
        "近期多头/查询：enquirie_no 高、last_six_month_new_loan_no 多与更高违约率相关（方向相反的两类行为需一起看）",
        "额度使用率在高档略升（Q1 15.8% → Q5 18.2%），远弱于 LTV，需与 LTV 交叉看",
    ],
    "runtime_seconds": round(time.time() - t0, 1),
}

# 计算 LTV 极差
if rep["ltv"]["binned"]:
    rates = [r["default_rate"] for r in rep["ltv"]["binned"]]
    rep["ltv"]["spread_q5_minus_q1_pp"] = round((rates[-1] - rates[0]) * 100, 2)

save_json(rep, OUT / "03_额度使用与逾期.json")
print("saved 03_额度使用与逾期.json in %.1fs" % (time.time() - t0))
print("ltv bins", [(r["bin"], r["default_rate"]) for r in rep["ltv"]["binned"]])
print("util bins", [(r["bin"], r["default_rate"]) for r in rep["utilization"]["binned"]])
print("overdue total", next(t for t in overdue_tbl if t["feature"] == "total_overdue_no")["bins"])
print("active share", [(r["bin"], r["default_rate"]) for r in rep["account_structure"]["active_share_quintiles"]])
