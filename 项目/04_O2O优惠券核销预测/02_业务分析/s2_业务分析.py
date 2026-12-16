# -*- coding: utf-8 -*-
"""S2 业务侧分析：券结构、距离、用户历史（严格前置）、商户规模、时间与线上行为。

产出 out/02_业务分析.json；全部核销率均为「组内核销行 / 组内领券行」。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT  # noqa: E402
from data import load_offline, load_online, build_coupon_base, parse_discount  # noqa: E402
from features import build_history_features  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
off = load_offline()
cp = build_coupon_base(off)
hist = build_history_features(cp, off)
hist.index = cp.index

rep = {"base": {
    "coupon_rows": int(len(cp)),
    "positive": int(cp["label"].sum()),
    "negative": int((cp["label"] == 0).sum()),
    "out_of_window": int(cp["out_of_window"].sum()),
    "redemption_rate": round(float(cp["label"].mean()), 4),
}}


def group_stats(df, col, name_col):
    g = df.groupby(col, observed=True)["label"].agg(["size", "sum", "mean"]).reset_index()
    g["share"] = g["size"] / len(df)
    g["pos_share"] = g["sum"] / df["label"].sum()
    return [
        {name_col: str(r[col]), "rows": int(r["size"]), "share": round(float(r["share"]), 4),
         "positives": int(r["sum"]), "pos_share": round(float(r["pos_share"]), 4),
         "rate": round(float(r["mean"]), 4)}
        for _, r in g.iterrows()
    ]


# ---------- 1. 券结构：类型 / 满减门槛 / 自付比例 ----------
rep["discount_type"] = [
    {"类型": "满减(满x减y)", "rows": int((cp["is_full"] == 1).sum()),
     "share": round(float((cp["is_full"] == 1).mean()), 4),
     "rate": round(float(cp.loc[cp["is_full"] == 1, "label"].mean()), 4),
     "平均自付比例": round(float(cp.loc[cp["is_full"] == 1, "discount_ratio"].mean()), 4)},
    {"类型": "直接折扣", "rows": int((cp["is_full"] == 0).sum()),
     "share": round(float((cp["is_full"] == 0).mean()), 4),
     "rate": round(float(cp.loc[cp["is_full"] == 0, "label"].mean()), 4),
     "平均自付比例": round(float(cp.loc[cp["is_full"] == 0, "discount_ratio"].mean()), 4)},
]

cp["full_bucket"] = pd.cut(cp["full_amt"], bins=[0, 50, 100, 200, 300, 1e9],
                           labels=["≤50元", "51-100元", "101-200元", "201-300元", ">300元"])
full = cp[cp["is_full"] == 1].copy()
g = full.groupby("full_bucket", observed=False).agg(
    rows=("label", "size"), pos=("label", "sum"), rate=("label", "mean"), reduce=("reduce_amt", "mean"))
rep["full_amount_bucket"] = [
    {"门槛档": str(idx), "rows": int(r["rows"]), "share": round(float(r["rows"] / len(full)), 4),
     "positives": int(r["pos"]), "rate": round(float(r["rate"]), 4), "平均减额": round(float(r["reduce"]), 2)}
    for idx, r in g.iterrows() if r["rows"] > 0
]

ratio_bucket = pd.cut(cp["discount_ratio"], bins=[-0.01, 0.5, 0.7, 0.9, 1.0],
                      labels=["≤5折(自付≤50%)", "5-7折", "7-9折", ">9折(自付>90%)"])
cp["ratio_bucket"] = ratio_bucket
rep["discount_ratio_bucket"] = [
    {"自付比例档": str(x["ratio_bucket"]), "rows": int(x["size"]), "share": round(float(x["size"] / len(cp)), 4),
     "positives": int(x["sum"]), "rate": round(float(x["mean"]), 4)}
    for _, x in cp.groupby("ratio_bucket", observed=False)["label"].agg(["size", "sum", "mean"]).reset_index().iterrows()
]

# ---------- 2. 距离 ----------
dist = cp["Distance"].fillna(-1).astype(int)
g = cp.groupby(dist)["label"].agg(["size", "sum", "mean"]).reset_index(names="distance")
rep["distance"] = [
    {"distance": ("缺失" if r["distance"] == -1 else int(r["distance"])), "rows": int(r["size"]),
     "share": round(float(r["size"] / len(cp)), 4), "positives": int(r["sum"]), "rate": round(float(r["mean"]), 4)}
    for _, r in g.iterrows()
]
r0 = float(cp.loc[cp["Distance"] == 0, "label"].mean())
r1 = float(cp.loc[cp["Distance"] == 1, "label"].mean())
r10 = float(cp.loc[cp["Distance"] == 10, "label"].mean())
rep["distance_key"] = {
    "d0_rate": round(r0, 4), "d1_rate": round(r1, 4), "d10_rate": round(r10, 4),
    "d0_to_d1_drop_pct": round((r1 / r0 - 1) * 100, 1),
    "d0_vs_d10_multiple": round(r0 / r10, 2),
}

# ---------- 3. 用户历史活跃度（严格前置：领券日之前） ----------
u_days = hist["u_prior_consume_days"].astype(int)
u_bucket = pd.cut(u_days, bins=[-1, 0, 3, 10, 30, 1e9],
                  labels=["无消费", "1-3天", "4-10天", "11-30天", ">30天"])
tmp_days = pd.DataFrame({"bucket": u_bucket, "label": cp["label"].values})
g = tmp_days.groupby("bucket", observed=False)["label"].agg(["size", "sum", "mean"]).reset_index()
rep["user_prior_consume_days"] = [
    {"领券前消费天数": str(r["bucket"]), "rows": int(r["size"]), "share": round(float(r["size"] / len(cp)), 4),
     "positives": int(r["sum"]), "rate": round(float(r["mean"]), 4)}
    for _, r in g.iterrows()
]
rate_none = float(tmp_days.loc[tmp_days["bucket"] == "无消费", "label"].mean())
rate_high = float(tmp_days.loc[tmp_days["bucket"] == ">30天", "label"].mean())

u_recv = hist["u_prior_received"].astype(int)
u_recv_bucket = pd.cut(u_recv, bins=[-1, 0, 1, 3, 8, 1e9],
                       labels=["0次", "1次", "2-3次", "4-8次", ">8次"])
tmp = pd.DataFrame({"bucket": u_recv_bucket, "label": cp["label"].values})
g = tmp.groupby("bucket", observed=False)["label"].agg(["size", "sum", "mean"]).reset_index()
rep["user_prior_received"] = [
    {"领券前领券次数": str(r["bucket"]), "rows": int(r["size"]), "share": round(float(r["size"] / len(cp)), 4),
     "positives": int(r["sum"]), "pos_share": round(float(r["sum"] / cp["label"].sum()), 4),
     "rate": round(float(r["mean"]), 4)}
    for _, r in g.iterrows()
]
rep["user_history_key"] = {
    "no_history_row_share": round(float((u_days == 0).mean()), 4),
    "no_history_rate": round(rate_none, 4),
    "gt30d_rate": round(rate_high, 4),
    "gt30d_vs_none_multiple": round(rate_high / rate_none, 1),
    "no_history_positive_share": round(float(cp.loc[u_days == 0, "label"].sum() / cp["label"].sum()), 4),
}

# ---------- 4. 商户投放规模与效率 ----------
merch_total = cp.groupby("Merchant_id").size().rename("m_total")
cp2 = cp.join(merch_total, on="Merchant_id")
cp2["merch_tier"] = pd.cut(cp2["m_total"], bins=[0, 9, 29, 99, 299, 999, 1e9],
                           labels=["<10", "10-29", "30-99", "100-299", "300-999", "≥1000"])
m_level = cp2.groupby("Merchant_id").agg(total=("label", "size"), rate=("label", "mean"))
rep["merchant_tier"] = []
for tier, sub in cp2.groupby("merch_tier", observed=False):
    if len(sub) == 0:
        continue
    mids = sub["Merchant_id"].unique()
    rep["merchant_tier"].append({
        "商户档": str(tier),
        "商户数": int(len(mids)),
        "发券行数": int(len(sub)),
        "发券占比": round(float(len(sub) / len(cp2)), 4),
        "核销率_行加权": round(float(sub["label"].mean()), 4),
        "核销率_商户简单平均": round(float(m_level.loc[mids, "rate"].mean()), 4),
        "正例占比": round(float(sub["label"].sum() / cp2["label"].sum()), 4),
    })
top_m = int((merch_total >= 1000).sum())
top_share = float(merch_total[merch_total >= 1000].sum() / len(cp))
rep["merchant_key"] = {
    "n_merchants": int(cp["Merchant_id"].nunique()),
    "ge1000_merchants": top_m,
    "ge1000_row_share": round(top_share, 4),
    "ge1000_weighted_rate": round(float(cp2.loc[cp2["merch_tier"] == "≥1000", "label"].mean()), 4),
    "lt10_weighted_rate": round(float(cp2.loc[cp2["merch_tier"] == "<10", "label"].mean()), 4),
}

# ---------- 5. 时间维度 + 窗口完整性 ----------
rep["month"] = [
    {"month": int(m), "rows": int(r["size"]), "rate": round(float(r["mean"]), 4)}
    for m, r in cp.groupby("month")["label"].agg(["size", "mean"]).iterrows()
]
rep["weekday"] = [
    {"weekday": int(d), "rows": int(r["size"]), "rate": round(float(r["mean"]), 4)}
    for d, r in cp.groupby("weekday")["label"].agg(["size", "mean"]).iterrows()
]
recv_max = int(cp["Date_received"].max())
rep["window_check"] = {
    "date_received_max": recv_max,
    "date_max": int(cp["Date"].max()),
    "rows_after_0615": int((cp["Date_received"] > 20160615).sum()),
    "note": "领券止于 6/15、消费止于 6/30，15 日窗口完整，无数据边界截断",
}

# ---------- 6. 线上行为表（背景补充） ----------
on = load_online()
on_cp = on[on["Coupon_id"].notna()]
on_disc = parse_discount(on_cp["Discount_rate"].dropna())
rep["online"] = {
    "rows": int(len(on)),
    "action_rows": {str(k): int(v) for k, v in on["Action"].value_counts().sort_index().items()},
    "action_share": {str(k): round(float(v), 4) for k, v in on["Action"].value_counts(normalize=True).sort_index().items()},
    "coupon_rows": int(len(on_cp)),
    "coupon_fixed_rows": int((on["Coupon_id"] == "fixed").sum()),
    "coupon_rows_by_action": {str(k): int(v) for k, v in on_cp["Action"].value_counts().sort_index().items()},
    "discount_type_rows": {"满减": int((on_disc["is_full"] == 1).sum()),
                           "direct_discount": int((on_disc["is_full"] == 0).sum())},
    "unique_users": int(on["User_id"].nunique()),
    "unique_merchants": int(on["Merchant_id"].nunique()),
}

save_json(rep, OUT / "02_业务分析.json")
print("saved 02_业务分析.json in %.1fs" % (time.time() - t0))
print("base", rep["base"])
print("full bucket", [(x["门槛档"], x["rows"], x["rate"]) for x in rep["full_amount_bucket"]])
print("dist key", rep["distance_key"])
print("user prior days", [(x["领券前消费天数"], x["rows"], x["rate"]) for x in rep["user_prior_consume_days"]])
print("user prior recv", [(x["领券前领券次数"], x["rows"], x["rate"]) for x in rep["user_prior_received"]])
print("merchant key", rep["merchant_key"])
print("month", [(x["month"], x["rate"]) for x in rep["month"]])
print("window", rep["window_check"])
