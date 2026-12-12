# -*- coding: utf-8 -*-
"""统一评估口径：AUC / KS / Top-K 提升与捕获率。"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def auc_ks(y_true, score):
    y_true = np.asarray(y_true).ravel()
    score = np.asarray(score).ravel()
    auc = roc_auc_score(y_true, score)
    fpr, tpr, _ = roc_curve(y_true, score)
    ks = float(np.max(tpr - fpr))
    return float(auc), ks


def topk_table(y_true, score, fracs=(0.01, 0.05, 0.10, 0.20, 0.30)):
    """按分数降序取前 frac 比例，返回提升度（相对基准正例率）与捕获率。"""
    y_true = np.asarray(y_true).ravel()
    score = np.asarray(score).ravel()
    n = len(y_true)
    base = y_true.mean()
    order = np.argsort(-score)
    y_sorted = y_true[order]
    cum = np.cumsum(y_sorted)
    out = {}
    for f in fracs:
        k = max(int(round(n * f)), 1)
        cap = cum[k - 1] / max(y_true.sum(), 1)
        prec = cum[k - 1] / k
        out[f"{int(f * 100)}%"] = {
            "k": int(k),
            "precision": round(float(prec), 4),
            "lift": round(float(prec / base), 3),
            "capture": round(float(cap), 4),
        }
    out["base_rate"] = round(float(base), 4)
    return out


def decile_table(y_true, score, bins=10):
    """十分位单调性：第 1 档为分数最高。"""
    y_true = np.asarray(y_true).ravel()
    score = np.asarray(score).ravel()
    order = np.argsort(-score)
    parts = np.array_split(order, bins)
    base = y_true.mean()
    rows = []
    for i, idx in enumerate(parts, 1):
        r = y_true[idx].mean()
        rows.append({"decile": i, "n": int(len(idx)), "pos_rate": round(float(r), 4),
                     "lift": round(float(r / base), 3)})
    return rows
