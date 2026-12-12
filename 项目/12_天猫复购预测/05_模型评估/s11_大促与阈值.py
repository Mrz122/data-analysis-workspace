# -*- coding: utf-8 -*-
"""s11 · 大促与阈值：把「大促须重定阈值」从一句话变成一份可执行 SOP。

三个问题：
1. 大促窗（11-01~11-11）模型性能下降至何种程度、下降集中在哪一段（分档观察）；
2. 若不重定会损失多少：沿用常规「Top10%」触达，大促期少覆盖多少用户；
3. 重定方法：先验偏移校正（无需标签，可上线）与 Platt 重校准（需上月标签）
   分别使 Brier 下降多少，并给出「目标捕获率 → 触达量」对照表。

输出：out/10_大促与阈值.json
运行：python 05_模型评估/s11_大促与阈值.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from metrics import auc_ks  # noqa: E402
from paths import DATA, MAIN_WINDOW, OUT  # noqa: E402

FRACS = (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30)
TARGETS = (0.30, 0.40, 0.45, 0.50, 0.60)


def prior_shift(p: np.ndarray, pi_train: float, pi_new: float, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    num = p * (pi_new / pi_train)
    den = num + (1 - p) * ((1 - pi_new) / (1 - pi_train))
    return num / den


def reach_table(y: np.ndarray, score: np.ndarray) -> dict:
    n = len(y)
    order = np.argsort(-score)
    cum = np.cumsum(y[order])
    tot = max(y.sum(), 1)
    out = {}
    for f in FRACS:
        k = max(int(round(n * f)), 1)
        out[f"{int(round(f * 100))}%"] = {
            "k": int(k),
            "precision": round(float(cum[k - 1] / k), 4),
            "capture": round(float(cum[k - 1] / tot), 4),
            "persons_per_1k": round(float(cum[k - 1] / k * 1000), 1),
        }
    return out


def frac_for_capture(y: np.ndarray, score: np.ndarray, target: float) -> dict:
    n = len(y)
    order = np.argsort(-score)
    cum = np.cumsum(y[order])
    tot = max(y.sum(), 1)
    need = int(np.ceil(target * tot))
    idx = int(np.searchsorted(cum, need))
    k = min(idx + 1, n)
    return {"target_capture": target, "frac": round(k / n, 4), "k": int(k),
            "persons_per_1k": round(float(cum[k - 1] / k * 1000), 1)}


def main():
    df = pd.read_parquet(os.path.join(DATA, f"feat_{MAIN_WINDOW}.parquet"),
                         columns=["user_id", "seller_id", "key", "label"])
    oof = pd.read_parquet(os.path.join(DATA, "oof_W10.parquet"))
    df = df.merge(oof[["key", "score"]], on="key", how="left")
    lab = pd.read_parquet(os.path.join(DATA, "label_pairs.parquet"))
    promo_keys = set(lab.loc[lab["period"] == "PROMO_1111", "key"].tolist())

    y_reg = df["label"].to_numpy().astype(np.int8)
    y_pro = df["key"].isin(promo_keys).to_numpy().astype(np.int8)
    p = df["score"].to_numpy()

    res = {"regular": {"rows": int(len(df)), "pos_rate": round(float(y_reg.mean()), 4),
                       "auc": round(float(roc_auc_score(y_reg, p)), 4),
                       "brier": round(float(brier_score_loss(y_reg, p)), 6),
                       "reach": reach_table(y_reg, p)},
           "promo": {"rows": int(len(df)), "pos_rate": round(float(y_pro.mean()), 4),
                     "auc": round(float(roc_auc_score(y_pro, p)), 4),
                     "brier": round(float(brier_score_loss(y_pro, p)), 6),
                     "reach": reach_table(y_pro, p)}}

    # ---------- 劣化定位：分档看大促 A UC 掉在哪 ----------
    dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False) + 1
    bands = []
    order = np.argsort(-p)
    parts = np.array_split(order, 10)
    for i, idx in enumerate(parts, 1):
        bands.append({"band": i, "n": int(len(idx)),
                      "regular_rate": round(float(y_reg[idx].mean()), 4),
                      "promo_rate": round(float(y_pro[idx].mean()), 4),
                      "promo_overall": round(float(y_pro[idx].mean() / max(y_pro.mean(), 1e-9)), 3)})
    res["band_compare"] = bands
    res["auc_drop"] = round(float(res["regular"]["auc"] - res["promo"]["auc"]), 4)
    res["capture_drop_top10"] = round(float(res["regular"]["reach"]["10%"]["capture"]
                                            - res["promo"]["reach"]["10%"]["capture"]), 4)

    # ---------- 不重定的代价 ----------
    r10 = res["promo"]["reach"]["10%"]
    reg10 = res["regular"]["reach"]["10%"]
    need_frac = frac_for_capture(y_pro, p, reg10["capture"])
    res["keep_threshold_cost"] = {
        "promo_persons_per_1k_at_10pct": r10["persons_per_1k"],
        "regular_persons_per_1k_at_10pct": reg10["persons_per_1k"],
        "lost_persons_per_1k": round(reg10["persons_per_1k"] - r10["persons_per_1k"], 1),
        "need_frac_to_hold_capture": need_frac}

    # ---------- 重校准：先验偏移 vs Platt ----------
    pi_tr, pi_new = float(y_reg.mean()), float(y_pro.mean())
    p_shift = prior_shift(p, pi_tr, pi_new)
    platt_reg = LogisticRegression(C=1e6, solver="lbfgs").fit(p.reshape(-1, 1), y_reg)
    p_platt = platt_reg.predict_proba(p.reshape(-1, 1))[:, 1]
    platt_oracle = LogisticRegression(C=1e6, solver="lbfgs").fit(p.reshape(-1, 1), y_pro)
    p_oracle = platt_oracle.predict_proba(p.reshape(-1, 1))[:, 1]

    res["recalibration"] = {
        "prior_train": round(pi_tr, 4), "prior_promo": round(pi_new, 4),
        "raw": {"brier": res["promo"]["brier"], "mean_pred": round(float(p.mean()), 4),
                "actual": round(pi_new, 4)},
        "prior_shift": {"brier": round(float(brier_score_loss(y_pro, p_shift)), 6),
                        "mean_pred": round(float(p_shift.mean()), 4), "needs_labels": False},
        "platt_from_regular": {"brier": round(float(brier_score_loss(y_pro, p_platt)), 6),
                               "mean_pred": round(float(p_platt.mean()), 4), "needs_labels": True,
                               "coef": round(float(platt_reg.coef_[0][0]), 4),
                               "intercept": round(float(platt_reg.intercept_[0]), 4)},
        "platt_on_promo_oracle": {"brier": round(float(brier_score_loss(y_pro, p_oracle)), 6),
                                  "note": "仅作上限参考，实际不可用（用了当期标签）"},
    }

    # ---------- 阈值 SOP：目标捕获率 → 触达量 ----------
    res["sop"] = {
        "regular": [frac_for_capture(y_reg, p, t) for t in TARGETS],
        "promo": [frac_for_capture(y_pro, p, t) for t in TARGETS],
    }
    res["sop_note"] = ("常规期按「覆盖 50% 复购」需触达约 "
                       f"{next(x['frac'] for x in res['sop']['regular'] if x['target_capture'] == 0.50):.1%}；"
                       "大促期同样覆盖率需触达更多，故 SOP 应改为「先定覆盖目标、再反推触达量」，而不是固定 Top-K 比例")

    with open(os.path.join(OUT, "10_大促与阈值.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)

    print("regular", json.dumps(res["regular"], ensure_ascii=False))
    print("promo", json.dumps(res["promo"], ensure_ascii=False))
    print("auc_drop", res["auc_drop"], "capture_drop_top10", res["capture_drop_top10"])
    print("keep_threshold_cost", json.dumps(res["keep_threshold_cost"], ensure_ascii=False))
    print("recal", json.dumps(res["recalibration"], ensure_ascii=False))
    print("sop promo", json.dumps(res["sop"]["promo"], ensure_ascii=False))


if __name__ == "__main__":
    main()
