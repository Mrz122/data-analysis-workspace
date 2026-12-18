# -*- coding: utf-8 -*-
"""s5 · 分层与业务落地：RFM 八分群 × 模型打分，量化触达预算的分配效率。

口径说明：
- 数据集无价格字段，M 只能是「该商家购买件数」的消费深度代理，不是金额；
- 分层在候选池（观察期内在该店买过的用户×商家对）内部按分位打分，属相对分层；
- 预算分配以「每 1,000 次触达换来的复购人数」计量，不折算金额，避免无价格数据下的臆造。

输出：out/05_分层与预算.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from metrics import auc_ks, topk_table  # noqa: E402
from paths import DATA, MAIN_WINDOW, OUT  # noqa: E402

SEG_ORDER = ["重要价值", "重要保持", "重要发展", "一般价值", "重要挽留", "一般保持", "一般发展", "一般挽留"]


def q5(x, reverse=False):
    r = rankdata(x, method="average") / len(x)
    if reverse:  # 值越小越好：R 类
        r = 1 - r
    s = np.ceil(r * 5).clip(1, 5).astype(int)
    return s


def seg_name(r, f, m):
    hi = lambda v: v >= 4  # noqa: E731
    if hi(r) and hi(f) and hi(m):
        return "重要价值"
    if not hi(r) and hi(f) and hi(m):
        return "重要保持"
    if hi(r) and not hi(f) and hi(m):
        return "重要发展"
    if hi(r) and hi(f) and not hi(m):
        return "一般价值"
    if not hi(r) and not hi(f) and hi(m):
        return "重要挽留"
    if not hi(r) and hi(f) and not hi(m):
        return "一般保持"
    if hi(r) and not hi(f) and not hi(m):
        return "一般发展"
    return "一般挽留"


def main():
    df = pd.read_parquet(os.path.join(DATA, f"feat_{MAIN_WINDOW}.parquet"))
    oof = pd.read_parquet(os.path.join(DATA, "oof_W10.parquet"))
    df = df.merge(oof[["user_id", "seller_id", "score"]], on=["user_id", "seller_id"], how="left")
    y = df["label"].to_numpy()
    df["R"] = q5(df["p_last_lag"].to_numpy(), reverse=True)
    df["F"] = q5(df["p_buy_cnt"].to_numpy())
    df["M"] = q5(df["p_buy_items"].to_numpy())
    df["seg"] = [seg_name(r, f, m) for r, f, m in zip(df["R"], df["F"], df["M"])]

    base = float(y.mean())
    n = len(df)

    # 段级画像
    seg_rows = []
    for s in SEG_ORDER:
        d = df[df["seg"] == s]
        if not len(d):
            continue
        yy = d["label"].to_numpy()
        # 段内模型 top10%
        k = max(int(round(len(d) * 0.10)), 1)
        top = d.nlargest(k, "score")["label"].to_numpy()
        rule = 0.5 * rankdata(d["p_buy_cnt"]) + 0.5 * rankdata(-d["p_last_lag"])
        top_rule = d.assign(_r=rule).nlargest(k, "_r")["label"].to_numpy()
        seg_rows.append({
            "seg": s, "n": int(len(d)), "share": round(len(d) / n, 4),
            "pos_rate": round(float(yy.mean()), 4),
            "lift": round(float(yy.mean() / base), 3),
            "positives": int(yy.sum()),
            "pos_share": round(float(yy.sum() / y.sum()), 4),
            "avg_score": round(float(d["score"].mean()), 4),
            "avg_R": round(float(d["R"].mean()), 2),
            "avg_F": round(float(d["F"].mean()), 2),
            "avg_M": round(float(d["M"].mean()), 2),
            "seg_top10_precision": round(float(top.mean()), 4),
            "seg_top10_lift": round(float(top.mean() / base), 3),
            "seg_top10_lift_in_seg": round(float(top.mean() / max(yy.mean(), 1e-9)), 3),
            "rule_top10_lift_in_seg": round(float(top_rule.mean() / max(yy.mean(), 1e-9)), 3),
        })

    # 全局三种触达分配（同样 10% 预算）
    k10 = max(int(round(n * 0.10)), 1)
    m_top = df.nlargest(k10, "score")
    rule_all = 0.5 * rankdata(df["p_buy_cnt"]) + 0.5 * rankdata(-df["p_last_lag"])
    r_top = df.assign(_r=rule_all).nlargest(k10, "_r")

    # RFM 优先序分配：按段正例率降序填满 10%
    seg_sorted = sorted(seg_rows, key=lambda x: -x["pos_rate"])
    budget, picked = k10, []
    for s in seg_sorted:
        d = df[df["seg"] == s["seg"]]
        if budget <= 0:
            break
        take = min(budget, len(d))
        picked.append(d.nlargest(take, "score"))
        budget -= take
    rfm_top = pd.concat(picked)

    alloc = {}
    for tag, sub in (("模型_全局Top10", m_top), ("规则_全局Top10", r_top), ("RFM优先_段内模型序", rfm_top)):
        yy = sub["label"].to_numpy()
        alloc[tag] = {"n": int(len(sub)), "positives": int(yy.sum()),
                      "precision": round(float(yy.mean()), 4),
                      "lift": round(float(yy.mean() / base), 3),
                      "capture": round(float(yy.sum() / y.sum()), 4),
                      "per_1000_repurchase": int(round(float(yy.mean()) * 1000))}

    # 商家集中度：候选池与正例在头部商家上的占比
    s_pos = df.groupby("seller_id")["label"].agg(["size", "sum"]).sort_values("sum", ascending=False)
    top_sellers = {"top100_candidate_share": round(float(s_pos["size"].head(100).sum() / n), 4),
                   "top100_positive_share": round(float(s_pos["sum"].head(100).sum() / y.sum()), 4),
                   "n_sellers": int(len(s_pos))}

    # 模型相对规则在相同预算下的增量
    delta = alloc["模型_全局Top10"]["capture"] - alloc["规则_全局Top10"]["capture"]

    res = {"base_rate": round(base, 4), "rows": int(n),
           "segments": seg_rows, "allocation": alloc,
           "model_vs_rule_capture_gap": round(float(delta), 4),
           "seller_concentration": top_sellers,
           "auc": round(auc_ks(y, df["score"].fillna(0))[0], 4)}
    with open(os.path.join(OUT, "05_分层与预算.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)

    for r in seg_rows:
        print(r["seg"], r["n"], r["pos_rate"], r["seg_top10_lift_in_seg"])
    print(json.dumps(alloc, ensure_ascii=False, indent=1))
    print("gap", round(float(delta), 4), top_sellers)


if __name__ == "__main__":
    main()
