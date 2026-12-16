# -*- coding: utf-8 -*-
"""评估指标：全局 AUC、官方口径（按 Coupon_id 分组 AUC 均值）、Top-K 投放指标。"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def grouped_auc(y_true, y_score, groups):
    """官方评测口径：每个 coupon_id 单独算 AUC，再对所有 coupon_id 取平均。

    只有同时含正负样本的 coupon 分组才可计算 AUC；同时返回有效组数、组覆盖行数占比、
    按组内行数加权的均值，以及大组敏感性（组内 >=10 行 / >=2 正例）。
    """
    df = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(y_score), "g": np.asarray(groups)})
    total_groups = int(df["g"].nunique())
    rows, pos_list = [], []
    covered_rows = 0
    for _, sub in df.groupby("g", sort=False):
        y = sub["y"].values
        pos = int(y.sum())
        if pos == 0 or pos == len(y):
            continue
        rows.append((float(roc_auc_score(y, sub["s"].values)), len(sub), pos))
        covered_rows += len(sub)
    n_used = len(rows)
    aucs = np.array([r[0] for r in rows])
    ns = np.array([r[1] for r in rows])
    ps = np.array([r[2] for r in rows])

    def _macro(mask):
        return round(float(aucs[mask].mean()), 4) if mask.any() else None

    return {
        "official_group_auc_macro": round(float(aucs.mean()), 4) if n_used else float("nan"),
        "group_auc_weighted": round(float(np.average(aucs, weights=ns)), 4) if n_used else float("nan"),
        "group_auc_median": round(float(np.median(aucs)), 4) if n_used else float("nan"),
        "group_auc_p25_p75": [round(float(np.quantile(aucs, 0.25)), 4), round(float(np.quantile(aucs, 0.75)), 4)] if n_used else None,
        "n_groups_total": total_groups,
        "n_groups_used": int(n_used),
        "row_cover_used_groups": round(covered_rows / len(df), 4) if len(df) else None,
        "used_group_size_median": float(np.median(ns)) if n_used else None,
        "used_group_share_size_lt5": round(float((ns < 5).mean()), 4) if n_used else None,
        "macro_groups_size_ge10": _macro(ns >= 10),
        "n_groups_size_ge10": int((ns >= 10).sum()),
        "macro_groups_pos_ge2": _macro(ps >= 2),
        "n_groups_pos_ge2": int((ps >= 2).sum()),
        "macro_groups_size_ge10_pos_ge2": _macro((ns >= 10) & (ps >= 2)),
        "n_groups_size_ge10_pos_ge2": int(((ns >= 10) & (ps >= 2)).sum()),
    }


def topk_table(y_true, score, ks=(0.05, 0.10, 0.20, 0.30, 0.50)):
    y = np.asarray(y_true)
    s = np.asarray(score)
    n = len(y)
    total_pos = int(y.sum())
    base = total_pos / n if n else float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    cum = np.cumsum(ys)
    rows = []
    for k in ks:
        m = max(1, int(round(k * n)))
        m = min(m, n)
        pos_in = int(cum[m - 1])
        prec = pos_in / m
        rows.append({
            "top_pct": k,
            "budget_rows": m,
            "precision": round(prec, 4),
            "lift": round(prec / base, 2) if base else None,
            "capture": round(pos_in / total_pos, 4) if total_pos else None,
        })
    return rows
