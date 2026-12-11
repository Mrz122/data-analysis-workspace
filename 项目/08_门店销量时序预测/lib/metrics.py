# -*- coding: utf-8 -*-
"""评估指标：点预测 / 相对指标 / 区间指标 / markdown 输出。

WAPE 用全局总量做分母（按销量加权），不对序列取平均——后者在零膨胀数据上会被
大量小序列的百分比误差主导。
"""
import numpy as np
import pandas as pd


def metrics(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    err = p - y
    denom = np.abs(y).sum()
    return {
        "WAPE": float(np.abs(err).sum() / denom) if denom else np.nan,
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "BIAS": float(err.sum() / denom) if denom else np.nan,
        "n": int(len(y)),
    }


def wape(y_true, y_pred):
    y = np.asarray(y_true, float)
    s = np.abs(y).sum()
    return float(np.abs(np.asarray(y_pred, float) - y).sum() / s) if s else np.nan


def mase(y_true, y_pred, y_hist, season=7):
    """分母 = 样本内季节朴素的平均绝对误差，跨序列可比。"""
    h = np.asarray(y_hist, float)
    if len(h) <= season:
        return np.nan
    naive = np.abs(h[season:] - h[:-season]).mean()
    if not naive:
        return np.nan
    return float(np.abs(np.asarray(y_true) - np.asarray(y_pred)).mean() / naive)


def pinball(y, pred, q):
    d = np.asarray(y, float) - np.asarray(pred, float)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def coverage(y, lo, hi):
    y = np.asarray(y, float)
    return float(np.mean((y >= lo) & (y <= hi)))


def winkler(y, lo, hi, alpha=0.2):
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    w = hi - lo
    pen = np.where(y < lo, 2 / alpha * (lo - y),
                   np.where(y > hi, 2 / alpha * (y - hi), 0.0))
    return float(np.mean(w + pen))


def md(df, floatfmt="{:,.2f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pct(x, d=2):
    return f"{x * 100:.{d}f}%"


def _num(v, d=0):
    """整数原样输出，避免 2017 被格式化成 2,017。"""
    return f"{int(round(v)):,}" if d == 0 else f"{v:,.{d}f}"


def _pv(pv):
    return "< 0.001" if pv < 0.001 else f"{pv:.3f}"
