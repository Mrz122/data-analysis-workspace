# -*- coding: utf-8 -*-
"""s13 · 偏好基线：给「商品偏好预测」补一条真正公平的对照组。

原口径的基线是「所有用户都猜最热门品类」（15.44%），这对模型天然有利。
与 s7 严格同 cohort、同标签定义，再加一条零模型基线：
「猜这个用户自己在观察期买得最多的 top20 品类」。
若模型打不过它，18.48% 就不能当独立建模成果写进文档。

cohort：与 s7 一致——观察期在候选池内、且下月在 top20 品类中有购买的用户（56,830 级）；
标签：下月购买件数最多的 top20 品类（不含「其他」桶）。

输出：out/13_偏好基线.json
运行：python 05_模型评估/s13_偏好基线.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from paths import DATA, MAIN_WINDOW, OUT  # noqa: E402

TOP_N_CATS = 20
OBS = (501, 930)
LAB = (1001, 1031)


def main():
    df = pd.read_parquet(os.path.join(DATA, f"feat_{MAIN_WINDOW}.parquet"), columns=["user_id"])
    users = df["user_id"].drop_duplicates()
    buy = pd.read_parquet(os.path.join(DATA, "buy_all.parquet"))
    obs = buy[(buy["time_stamp"] >= OBS[0]) & (buy["time_stamp"] <= OBS[1])]
    lab = buy[(buy["time_stamp"] >= LAB[0]) & (buy["time_stamp"] <= LAB[1])]
    top_cats = obs["cat_id"].value_counts().head(TOP_N_CATS).index.tolist()
    cats_map = {c: i for i, c in enumerate(sorted(top_cats))}

    # 标签：与 s7 同定义（仅 top20，不含其他桶）
    nxt = lab[lab["cat_id"].isin(top_cats)]
    target = (nxt.groupby(["user_id", "cat_id"]).size().reset_index(name="n")
                 .sort_values("n").drop_duplicates("user_id", keep="last")
                 .set_index("user_id")["cat_id"])
    target = target.reindex(users).dropna()
    y = target.map(cats_map).astype(int)
    cohort = y.index
    popular = int(pd.Series(y).value_counts().idxmax())

    # 基线 1：猜用户观察期买得最多的 top20 品类（同 cohort）
    oc = (obs[obs["cat_id"].isin(top_cats) & obs["user_id"].isin(cohort)]
          .groupby(["user_id", "cat_id"]).size().rename("n").reset_index())
    oc["cls"] = oc["cat_id"].map(cats_map)
    oc = oc.sort_values(["user_id", "n"], ascending=[True, False])
    oc["rank"] = oc.groupby("user_id").cumcount()
    pred1 = oc[oc["rank"] == 0].set_index("user_id")["cls"]
    pred3 = oc[oc["rank"] < 3].groupby("user_id")["cls"].apply(list)
    has_hist = pred1.index

    p1 = pred1.reindex(cohort).fillna(popular).astype(int)
    acc1 = float((p1.to_numpy() == y.to_numpy()).mean())
    p3 = [pred3.get(u, [popular]) for u in cohort]
    acc3 = float(np.mean([yy in row for yy, row in zip(y.to_numpy(), p3)]))
    baseline_popularity = float(pd.Series(y).value_counts(normalize=True).max())
    assert popular == int(pd.Series(y).value_counts().idxmax())

    # 仅在「有历史主品类」的子集上复核一次（剔除以热门类兜底的部分）
    sub = y.index.isin(has_hist)
    acc1_sub = float((p1[sub].to_numpy() == y[sub].to_numpy()).mean())
    acc3_sub = float(np.mean([yy in row for yy, row in zip(y[sub].to_numpy(), [pred3.get(u, [popular]) for u in y.index[sub]])]))

    with open(os.path.join(OUT, "06_复刻实验.json"), encoding="utf-8") as fh:
        pref = json.load(fh)["preference"]
    assert pref["users"] == len(cohort), (pref["users"], len(cohort))

    res = {"users": int(len(cohort)), "n_classes": len(cats_map),
           "baseline_popularity": round(baseline_popularity, 4),
           "baseline_self_history": {
               "acc_top1": round(acc1, 4), "acc_top3": round(acc3, 4),
               "users_with_history": int(len(has_hist)),
               "acc_top1_on_history_subset": round(acc1_sub, 4),
               "acc_top3_on_history_subset": round(acc3_sub, 4)},
           "model": {"acc_top1": pref["acc_top1"], "acc_top3": pref["acc_top3"],
                     "macro_f1": pref["macro_f1"]},
           "delta_vs_self_history": {"top1": round(pref["acc_top1"] - acc1, 4),
                                     "top3": round(pref["acc_top3"] - acc3, 4)},
           "delta_vs_popularity": {"top1": round(pref["acc_top1"] - baseline_popularity, 4),
                                   "top3": round(pref["acc_top3"] - baseline_popularity, 4)}}
    d1, d3 = res["delta_vs_self_history"]["top1"], res["delta_vs_self_history"]["top3"]
    res["verdict"] = ("模型未跑赢「猜用户自己的历史主品类」基线，Top1/Top3 均落后："
                      "该任务应降级为「带个人历史先验的品类倾向排序」，不作为独立建模成果"
                      if d1 < 0 and d3 < 0 else
                      "模型在个人历史基线上仍有增益，可保留，但必须同时报告这条基线")

    with open(os.path.join(OUT, "13_偏好基线.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
