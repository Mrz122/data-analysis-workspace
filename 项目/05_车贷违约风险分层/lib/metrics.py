# -*- coding: utf-8 -*-
"""评估指标：AUC / KS / PR-AUC / Brier / ECE、Top-K、风险十分位、阈值与准入拒绝表。"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def ks_stat(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.max(tpr - fpr))


def ece_score(y, p, n_bins=10):
    """等频分箱 ECE：按预测概率分位切 n_bins 箱，sum |avg_p - avg_y| * n_bin / n。"""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    q = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    q[0] = -np.inf
    q[-1] = np.inf
    bins = np.clip(np.searchsorted(q[1:-1], p, side="right"), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += abs(p[m].mean() - y[m].mean()) * m.mean()
    return float(ece)


def compute_metrics(y, p, probabilistic=True):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    out = {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "ks": round(ks_stat(y, p), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "base_rate": round(float(y.mean()), 4),
    }
    if probabilistic:
        out.update({
            "brier": round(float(brier_score_loss(y, p)), 4),
            "ece_10bin_equal_freq": round(ece_score(y, p, 10), 4),
            "logloss": round(float(-np.mean(y * np.log(np.clip(p, 1e-12, 1)) +
                                             (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))), 4),
            "mean_pred": round(float(p.mean()), 4),
        })
    else:
        out.update({"brier": None, "ece_10bin_equal_freq": None, "logloss": None, "mean_pred": None})
    return out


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
        m = max(1, min(int(round(k * n)), n))
        pos_in = int(cum[m - 1])
        prec = pos_in / m
        rows.append({
            "top_pct": k,
            "rows": m,
            "positives": pos_in,
            "precision": round(prec, 4),
            "lift": round(prec / base, 2) if base else None,
            "capture": round(pos_in / total_pos, 4) if total_pos else None,
        })
    return rows


def risk_deciles(y_true, score):
    """按预测风险从高到低分 10 组（D1 最高风险 10%）。"""
    y = np.asarray(y_true)
    s = np.asarray(score)
    n = len(y)
    base = y.mean()
    order = np.argsort(-s, kind="mergesort")
    yd, sd = y[order], s[order]
    rows = []
    total_pos = int(y.sum())
    cum_pos = 0
    for i in range(10):
        lo = int(round(i * n / 10))
        hi = int(round((i + 1) * n / 10))
        yy, ss = yd[lo:hi], sd[lo:hi]
        pos = int(yy.sum())
        cum_pos += pos
        rows.append({
            "decile": f"D{i + 1}",
            "rows": int(hi - lo),
            "positives": pos,
            "default_rate": round(float(yy.mean()), 4),
            "lift": round(float(yy.mean() / base), 2) if base else None,
            "capture": round(pos / total_pos, 4) if total_pos else None,
            "cum_capture": round(cum_pos / total_pos, 4) if total_pos else None,
            "score_max": round(float(ss.max()), 4),
            "score_min": round(float(ss.min()), 4),
            "score_mean": round(float(ss.mean()), 4),
        })
    return rows


def threshold_table(y_true, score, thresholds):
    y = np.asarray(y_true)
    s = np.asarray(score)
    n = len(y)
    base = y.mean()
    total_pos = int(y.sum())
    rows = []
    for t in thresholds:
        sel = s >= t
        m = int(sel.sum())
        pos = int(y[sel].sum()) if m else 0
        prec = pos / m if m else 0.0
        rows.append({
            "threshold": t,
            "flagged_rows": m,
            "flagged_share": round(m / n, 4),
            "precision_default_rate": round(float(prec), 4),
            "recall": round(pos / total_pos, 4) if total_pos else None,
            "lift": round(float(prec / base), 2) if base and m else None,
        })
    return rows


def reject_worst_table(y_true, score, shares=(0.05, 0.10, 0.20, 0.30, 0.40, 0.50)):
    """准入视角：按分数从高到低拒绝最差 share 比例，剩余通过人群的违约率与拦截率。"""
    y = np.asarray(y_true)
    s = np.asarray(score)
    n = len(y)
    base = y.mean()
    total_pos = int(y.sum())
    order = np.argsort(-s, kind="mergesort")
    yd = y[order]
    rows = []
    for share in shares:
        m = min(int(round(share * n)), n - 1)
        rejected_pos = int(yd[:m].sum())
        approved = yd[m:]
        app_rate = float(approved.mean()) if len(approved) else float("nan")
        rows.append({
            "reject_share": share,
            "reject_rows": m,
            "reject_score_cutoff": round(float(s[order][m]), 4) if m < n else None,
            "bad_capture": round(rejected_pos / total_pos, 4) if total_pos else None,
            "reject_precision": round(float(yd[:m].mean()), 4) if m else None,
            "approved_default_rate": round(app_rate, 4),
            "approved_default_drop_pp": round((base - app_rate) * 100, 2),
            "approved_relative_drop": round((base - app_rate) / base, 4) if base else None,
            "approved_share": round(1 - m / n, 4),
        })
    return rows


def calibration_table(y, p, n_bins=10):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    q = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    q[0] = -np.inf
    q[-1] = np.inf
    bins = np.clip(np.searchsorted(q[1:-1], p, side="right"), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append({
                "bin": b + 1,
                "rows": int(m.sum()),
                "mean_pred": round(float(p[m].mean()), 4),
                "observed_rate": round(float(y[m].mean()), 4),
                "gap_pp": round(float((y[m].mean() - p[m].mean()) * 100), 2),
            })
    return rows
