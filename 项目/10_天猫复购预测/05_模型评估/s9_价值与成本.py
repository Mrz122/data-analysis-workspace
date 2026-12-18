# -*- coding: utf-8 -*-
"""s9 · 价值与成本：把「人数口径」补成「价值口径 + 钱的口径」。

补的是锐评里的两处硬伤：
1. 只判「是否再买一次」，不判「买多少」——本数据无价格字段，退一步用
   「标签窗内该对的购买次数」作为价值代理（次数 ≈ 件数 ≈ 价值的单调代理）；
2. 「投放效果」只停在排序层——补一层「每千次触达」的净收益与盈亏平衡核销率。

口径纪律：
- 次数 y_cnt 只在标签窗（1001~1031）统计，绝不进入任何特征；
- 件数加权 AUC：正例按 y_cnt 加权、负例权重 1，衡量「排序是否把高价值对排前面」；
- 成本矩阵中的客单价为**假设参数**（本数据无价格），全部结果按参数化输出，
  任何结论都要带上假设，不得当成实测值。

输出：out/08_价值与成本.json
运行：python 05_模型评估/s9_价值与成本.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from metrics import auc_ks  # noqa: E402
from paths import DATA, MAIN_WINDOW, OUT, WINDOWS  # noqa: E402

FRACS = (0.01, 0.05, 0.10, 0.20, 0.30)
AOV = (80, 120, 200)          # 假设客单价（元/件）
GM = (0.20, 0.30, 0.40)       # 假设毛利率
COUPON = (5, 10, 20, 30)      # 假设券面（元）
REDEEM = (0.20, 0.35, 0.50, 0.70)
BUDGET_N = 1000               # 以「每千次触达」为单位


def value_counts(df: pd.DataFrame, buy: pd.DataFrame, lab_win) -> pd.Series:
    lo, hi = lab_win
    sel = buy[(buy["time_stamp"] >= lo) & (buy["time_stamp"] <= hi)]
    cnt = sel.groupby(["user_id", "seller_id"]).size().rename("y_cnt")
    return cnt


def topk_dual(y: np.ndarray, y_cnt: np.ndarray, score: np.ndarray) -> dict:
    n = len(y)
    order = np.argsort(-score)
    ys, cs = y[order], y_cnt[order]
    cum_p = np.cumsum(ys)
    cum_c = np.cumsum(cs)
    tot_p, tot_c = ys.sum(), cs.sum()
    base_p, base_c = tot_p / n, tot_c / n
    out = {}
    for f in FRACS:
        k = max(int(round(n * f)), 1)
        out[f"{int(f * 100)}%"] = {
            "k": int(k),
            "person_capture": round(float(cum_p[k - 1] / tot_p), 4),
            "count_capture": round(float(cum_c[k - 1] / tot_c), 4),
            "person_precision": round(float(cum_p[k - 1] / k), 4),
            "count_per_pair": round(float(cum_c[k - 1] / k), 3),
            "person_lift": round(float((cum_p[k - 1] / k) / base_p), 3),
            "count_lift": round(float((cum_c[k - 1] / k) / base_c), 3),
        }
    out["base"] = {"pos_rate": round(float(base_p), 4), "count_per_pair": round(float(base_c), 3)}
    return out


def per_1k(t: dict, frac: str) -> dict:
    r = t[frac]
    return {"persons": round(r["person_precision"] * BUDGET_N, 1),
            "counts": round(r["count_per_pair"] * BUDGET_N, 1)}


def main():
    df = pd.read_parquet(os.path.join(DATA, f"feat_{MAIN_WINDOW}.parquet"))
    oof = pd.read_parquet(os.path.join(DATA, "oof_W10.parquet"))
    buy = pd.read_parquet(os.path.join(DATA, "buy_all.parquet"))

    cnt = value_counts(df, buy, WINDOWS[-1]["label"])
    df = df.merge(cnt.reset_index(), on=["user_id", "seller_id"], how="left")
    df["y_cnt"] = df["y_cnt"].fillna(0).astype("int16")
    # 对齐 OOF 分数
    key2score = dict(zip(oof["key"].to_numpy(), oof["score"].to_numpy()))
    df["score"] = df["key"].map(key2score)

    y = df["label"].to_numpy().astype(np.int8)
    y_cnt = df["y_cnt"].to_numpy().astype(np.int32)
    score = df["score"].to_numpy()

    res = {"main_W10": {
        "rows": int(len(df)),
        "persons": int(y.sum()),
        "person_rate": round(float(y.mean()), 4),
        "counts": int(y_cnt.sum()),
        "count_per_pair": round(float(y_cnt.mean()), 3),
        "positives_with_multi": int((y_cnt > 1).sum()),
        "multi_share_of_pos": round(float((y_cnt > 1).sum() / max(y.sum(), 1)), 4),
    }}

    # ---------- 件数加权 AUC：排序是否对高价值对更友好 ----------
    auc_person, ks_person = auc_ks(y, score)
    w = np.where(y == 1, y_cnt, 1).astype(np.float64)
    auc_cnt = float(roc_auc_score(y, score, sample_weight=w))
    res["auc"] = {"person_weighted": round(auc_person, 4), "count_weighted": round(auc_cnt, 4),
                  "ks_person": round(ks_person, 4),
                  "note": "件数加权 AUC 略高说明高价值对更靠前；差异小说明排序对价值不敏感"}

    # ---------- 双口径 Top-K ----------
    tk_model = topk_dual(y, y_cnt, score)
    b1 = df["s_repeat_pair_rate"].fillna(0).to_numpy()
    b4 = 0.5 * rankdata(df["p_buy_cnt"].to_numpy()) + 0.5 * rankdata(-df["p_last_lag"].to_numpy())
    tk_b1 = topk_dual(y, y_cnt, b1)
    tk_b4 = topk_dual(y, y_cnt, b4)
    res["topk_dual"] = {"model": tk_model, "B1_商家先验": tk_b1, "B4_频次+近期": tk_b4}
    res["per_1k_top10"] = {"model": per_1k(tk_model, "10%"),
                           "B1_商家先验": per_1k(tk_b1, "10%"),
                           "B4_频次+近期": per_1k(tk_b4, "10%")}
    res["per_1k_top10"]["增量_模型vsB4"] = {
        "persons": round(res["per_1k_top10"]["model"]["persons"] - res["per_1k_top10"]["B4_频次+近期"]["persons"], 1),
        "counts": round(res["per_1k_top10"]["model"]["counts"] - res["per_1k_top10"]["B4_频次+近期"]["counts"], 1)}

    # ---------- 触达量—价值曲线：每多放 10% 触达，边际件数怎么衰减 ----------
    n = len(y)
    order = np.argsort(-score)
    cum_c = np.cumsum(y_cnt[order])
    cum_p = np.cumsum(y[order])
    curve = []
    prev_c, prev_p, prev_k = 0, 0, 0
    for frac in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        k = int(round(n * frac))
        d_c = (cum_c[k - 1] - prev_c) / (k - prev_k) * BUDGET_N
        d_p = (cum_p[k - 1] - prev_p) / (k - prev_k) * BUDGET_N
        curve.append({"to_frac": frac, "k": int(k),
                      "marginal_persons_per_1k": round(float(d_p), 1),
                      "marginal_counts_per_1k": round(float(d_c), 1),
                      "cum_capture_person": round(float(cum_p[k - 1] / max(y.sum(), 1)), 4),
                      "cum_capture_count": round(float(cum_c[k - 1] / max(y_cnt.sum(), 1)), 4)})
        prev_c, prev_p, prev_k = cum_c[k - 1], cum_p[k - 1], k
    res["marginal_curve"] = curve

    # ---------- 成本—收益矩阵（参数化，非实测） ----------
    dq = res["per_1k_top10"]["增量_模型vsB4"]["counts"]
    dn = res["per_1k_top10"]["增量_模型vsB4"]["persons"]
    matrix, breakeven = [], []
    for a in AOV:
        for g in GM:
            row = {"aov": a, "gross_margin": g,
                   "gross_per_1k": round(dq * a * g, 1)}
            for r in COUPON:
                row[f"net_c035_r{r}"] = round(dq * a * g - BUDGET_N * 0.35 * r, 1)
            matrix.append(row)
            for r in COUPON:
                breakeven.append({"aov": a, "gross_margin": g, "coupon": r,
                                  "breakeven_redeem": round(dq * a * g / (BUDGET_N * r), 4)})
    res["cost_benefit"] = {
        "assumption": {"aov_yuan": list(AOV), "gross_margin": list(GM), "coupon_yuan": list(COUPON),
                       "redeem_rate_for_net": 0.35, "unit": "每千次触达（元）",
                       "delta_basis": f"模型 vs B4 规则：每千次多 {dn} 人、{dq} 件"},
        "net_matrix": matrix, "breakeven_redeem": breakeven,
        "note": "本数据无价格与券字段，客单价/毛利率/核销率均为假设；结论只用于给决策者算盈亏平衡，不得当实测投放结果"}
    res["redeem_sensitivity"] = [
        {"redeem": c, "net_aov120_gm030_r10": round(dq * 120 * 0.30 - BUDGET_N * c * 10, 1),
         "net_aov120_gm030_r20": round(dq * 120 * 0.30 - BUDGET_N * c * 20, 1)}
        for c in REDEEM]

    with open(os.path.join(OUT, "08_价值与成本.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)

    print("rows", res["main_W10"]["rows"], "persons", res["main_W10"]["persons"], "counts", res["main_W10"]["counts"])
    print("multi_share_of_pos", res["main_W10"]["multi_share_of_pos"])
    print("AUC person", res["auc"]["person_weighted"], "count-weighted", res["auc"]["count_weighted"])
    print("top10 model", json.dumps(tk_model["10%"], ensure_ascii=False))
    print("top10 B4   ", json.dumps(tk_b4["10%"], ensure_ascii=False))
    print("per1k", json.dumps(res["per_1k_top10"], ensure_ascii=False))
    print("marginal", json.dumps(curve, ensure_ascii=False))


if __name__ == "__main__":
    main()
