# -*- coding: utf-8 -*-
"""s10 · 商家口径：把「前 2% 商家贡献 49% 复购」从规模统计改成质量统计。

锐评指出：按「正例数」排序必然选出大商家，这是规模效应，不是复购质量。
本脚本给三条曲线对照：
- 按正例数排序（原口径，规模效应）；
- 按原始正例率排序（会被 1/1=100% 的小商家污染，说明为什么不能直接用）；
- 按贝叶斯收缩后的正例率排序（向全局 3.72% 收缩，小样本商家被拉回均值）。

收缩公式：rate_hat = (n_pos + k * prior) / (n_cand + k)，k 为伪计数，做 k 敏感性。

输出：out/09_商家口径.json
运行：python 05_模型评估/s10_商家口径.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from paths import DATA, MAIN_WINDOW, OUT  # noqa: E402

KS = (50, 100, 200, 500)
CUTS = (0.01, 0.02, 0.05, 0.10)


def cumulative(df: pd.DataFrame, sort_col: str, ascending: bool = False) -> dict:
    d = df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)
    n = len(d)
    cum_pos = d["n_pos"].cumsum().to_numpy()
    cum_cand = d["n_cand"].cumsum().to_numpy()
    tot_pos, tot_cand = d["n_pos"].sum(), d["n_cand"].sum()
    out = {}
    for c in CUTS:
        k = max(int(round(n * c)), 1)
        out[f"top{int(c * 100)}%"] = {
            "sellers": k,
            "pos_share": round(float(cum_pos[k - 1] / tot_pos), 4),
            "cand_share": round(float(cum_cand[k - 1] / tot_cand), 4),
            "pos_rate_within": round(float(cum_pos[k - 1] / cum_cand[k - 1]), 4),
        }
    return out


def main():
    df = pd.read_parquet(os.path.join(DATA, f"feat_{MAIN_WINDOW}.parquet"),
                         columns=["seller_id", "label"])
    prior = float(df["label"].mean())
    g = (df.groupby("seller_id", as_index=False)
           .agg(n_cand=("label", "size"), n_pos=("label", "sum")))
    g["pos_rate"] = g["n_pos"] / g["n_cand"]
    for k in KS:
        g[f"shrunk_k{k}"] = (g["n_pos"] + k * prior) / (g["n_cand"] + k)

    res = {
        "sellers": int(len(g)),
        "prior": round(prior, 4),
        "dist": {
            "n_cand_median": int(g["n_cand"].median()),
            "n_cand_p90": int(g["n_cand"].quantile(0.90)),
            "n_cand_max": int(g["n_cand"].max()),
            "rate_raw_std": round(float(g["pos_rate"].std()), 4),
            "rate_shrunk200_std": round(float(g["shrunk_k200"].std()), 4),
            "tiny_sellers_le5": int((g["n_cand"] <= 5).sum()),
            "tiny_sellers_rate_100pct": int(((g["n_cand"] <= 5) & (g["pos_rate"] == 1)).sum()),
        },
        "curves": {
            "by_pos_count": cumulative(g, "n_pos"),
            "by_rate_raw": cumulative(g, "pos_rate"),
            "by_rate_shrunk": cumulative(g, "shrunk_k200"),
            "by_n_cand": cumulative(g, "n_cand"),
        },
        "k_sensitivity": {
            f"k{k}": cumulative(g, f"shrunk_k{k}")["top2%"] for k in KS
        },
    }

    # 高正例率商家榜（限样本 ≥200，避免小样本噪声）
    big = g[g["n_cand"] >= 200].sort_values("shrunk_k200", ascending=False).head(20)
    res["top_sellers_min200"] = [
        {"seller_id": int(r.seller_id), "n_cand": int(r.n_cand), "n_pos": int(r.n_pos),
         "pos_rate": round(float(r.pos_rate), 4), "shrunk": round(float(r.shrunk_k200), 4)}
        for r in big.itertuples()]

    # 大商家（正例数前 2%）的收缩后正例率分布，用于说明「规模≠质量」
    top2 = g.sort_values("n_pos", ascending=False).head(max(int(round(len(g) * 0.02)), 1))
    res["top2_by_count_profile"] = {
        "n_sellers": int(len(top2)),
        "pos_share": res["curves"]["by_pos_count"]["top2%"]["pos_share"],
        "cand_share": res["curves"]["by_pos_count"]["top2%"]["cand_share"],
        "pos_rate_mean": round(float(top2["pos_rate"].mean()), 4),
        "pos_rate_p25": round(float(top2["pos_rate"].quantile(0.25)), 4),
        "pos_rate_p75": round(float(top2["pos_rate"].quantile(0.75)), 4),
        "share_of_top2_above_prior": round(float((top2["pos_rate"] > prior).mean()), 4),
    }

    # 商家层可解释性：正例率十分位与「实际复购率」的关系（等频分箱，按收缩率）
    g2 = g.copy()
    g2["band"] = pd.qcut(g2["shrunk_k200"], 10, labels=False) + 1
    band = (g2.groupby("band", as_index=False)
              .agg(sellers=("seller_id", "size"), n_cand=("n_cand", "sum"),
                   n_pos=("n_pos", "sum"), shrunk=("shrunk_k200", "mean")))
    band["actual_rate"] = band["n_pos"] / band["n_cand"]
    res["band_deciles"] = [
        {"band": int(r.band), "sellers": int(r.sellers), "cand_share": round(float(r.n_cand / band["n_cand"].sum()), 4),
         "actual_rate": round(float(r.actual_rate), 4), "shrunk": round(float(r.shrunk), 4)}
        for r in band.itertuples()]

    with open(os.path.join(OUT, "09_商家口径.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)

    print("sellers", res["sellers"], "prior", res["prior"])
    print("dist", json.dumps(res["dist"], ensure_ascii=False))
    print("by_pos_count top2", json.dumps(res["curves"]["by_pos_count"]["top2%"], ensure_ascii=False))
    print("by_rate_raw top2 ", json.dumps(res["curves"]["by_rate_raw"]["top2%"], ensure_ascii=False))
    print("by_rate_shrunk top2", json.dumps(res["curves"]["by_rate_shrunk"]["top2%"], ensure_ascii=False))
    print("top2_by_count_profile", json.dumps(res["top2_by_count_profile"], ensure_ascii=False))
    print("bands", json.dumps(res["band_deciles"], ensure_ascii=False))


if __name__ == "__main__":
    main()
