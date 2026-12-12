# -*- coding: utf-8 -*-
"""s14 · 价值加权排序：把「谁更可能买」升级成「谁更可能买、且买得多」。

两段式：
1. 概率层 p —— 复用 s4 的 OOF 分数（AUC 0.8217），不重训、不改口径；
2. 强度层 μ —— 泊松回归预测「若复购，会买几件」（目标为标签窗内购买次数，
   含 0，Poisson 天然处理零膨胀；同样按 user_id 分组五折，OOF 打分）；
3. 价值分 v = p × μ，比较同样触达量下的人数捕获率与件数捕获率。

这一步回答的是「按人数排」还是「按价值排」——投放预算该按哪个组织。

输出：out/14_价值排序.json、out/data/oof_cnt_W10.parquet
运行：python 05_模型评估/s14_价值排序.py
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from paths import DATA, MAIN_WINDOW, OUT, WINDOWS  # noqa: E402

DROP = ["user_id", "seller_id", "key", "label", "y_cnt"]
CATS = ["age_range", "gender"]
PARAMS = dict(objective="poisson", metric="poisson", learning_rate=0.05, num_leaves=31,
              min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, num_threads=0, verbose=-1, seed=42)
ROUNDS = 300


def main():
    df = pd.read_parquet(os.path.join(DATA, f"feat_{MAIN_WINDOW}.parquet"))
    oof = pd.read_parquet(os.path.join(DATA, "oof_W10.parquet"))
    buy = pd.read_parquet(os.path.join(DATA, "buy_all.parquet"))
    lo, hi = WINDOWS[-1]["label"]
    sel = buy[(buy["time_stamp"] >= lo) & (buy["time_stamp"] <= hi)]
    cnt = sel.groupby(["user_id", "seller_id"]).size().rename("y_cnt").reset_index()
    df = df.merge(cnt, on=["user_id", "seller_id"], how="left")
    df["y_cnt"] = df["y_cnt"].fillna(0).astype("float32")
    df = df.merge(oof[["key", "score"]], on="key", how="left")

    feats = [c for c in df.columns if c not in DROP + ["score"]]
    y_cnt = df["y_cnt"].to_numpy()
    mu = np.zeros(len(df))
    gkf = GroupKFold(n_splits=5)
    for tr, va in gkf.split(df, y_cnt, groups=df["user_id"].to_numpy()):
        dtr = lgb.Dataset(df[feats].iloc[tr], label=y_cnt[tr], categorical_feature=CATS)
        dva = lgb.Dataset(df[feats].iloc[va], label=y_cnt[va], categorical_feature=CATS, reference=dtr)
        b = lgb.train(PARAMS, dtr, num_boost_round=ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        mu[va] = b.predict(df[feats].iloc[va], num_iteration=b.best_iteration)

    out = df[["user_id", "seller_id", "key", "label", "y_cnt"]].copy()
    out["p"] = df["score"].to_numpy()
    out["mu"] = mu
    out["v"] = out["p"] * out["mu"]
    out.to_parquet(os.path.join(DATA, "oof_cnt_W10.parquet"), index=False)

    y = df["label"].to_numpy()
    p = df["score"].to_numpy()
    v = out["v"].to_numpy()

    def dual(score):
        n, order = len(y), np.argsort(-score)
        ys, cs = y[order], y_cnt[order]
        cp, cc = np.cumsum(ys), np.cumsum(cs)
        res = {}
        for f in (0.05, 0.10, 0.20):
            k = max(int(round(n * f)), 1)
            res[f"{int(f * 100)}%"] = {
                "persons_per_1k": round(float(cp[k - 1] / k * 1000), 1),
                "counts_per_1k": round(float(cc[k - 1] / k * 1000), 1),
                "person_capture": round(float(cp[k - 1] / ys.sum()), 4),
                "count_capture": round(float(cc[k - 1] / cs.sum()), 4)}
        return res

    by_p, by_v = dual(p), dual(v)
    res = {"rows": int(len(df)),
           "mu_stats": {"mean_on_pos": round(float(mu[y == 1].mean()), 3),
                        "mean_on_neg": round(float(mu[y == 0].mean()), 3)},
           "by_probability": by_p, "by_value": by_v,
           "delta_at_10pct": {
               "counts_per_1k": round(by_v["10%"]["counts_per_1k"] - by_p["10%"]["counts_per_1k"], 1),
               "persons_per_1k": round(by_v["10%"]["persons_per_1k"] - by_p["10%"]["persons_per_1k"], 1),
               "count_capture": round(by_v["10%"]["count_capture"] - by_p["10%"]["count_capture"], 4),
               "person_capture": round(by_v["10%"]["person_capture"] - by_p["10%"]["person_capture"], 4)},
           "spearman_p_mu": round(float(pd.Series(p).corr(pd.Series(mu), method="spearman")), 4),
           "verdict": None}
    d = res["delta_at_10pct"]
    res["verdict"] = ("按价值排序在同样触达量下多拿件数、少拿人数，"
                      f"件数捕获 {d['count_capture'] * 100:+.2f}pp、人数捕获 {d['person_capture'] * 100:+.2f}pp，"
                      "证明「按人数排」与「按价值排」是两条不同的预算线，投放目标决定用哪条"
                      if d["count_capture"] > 0 else
                      "价值排序未提升件数捕获，说明当前分数已隐含价值信息，保持人数口径即可")

    with open(os.path.join(OUT, "14_价值排序.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
