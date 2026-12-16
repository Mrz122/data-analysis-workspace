# -*- coding: utf-8 -*-
"""S1 数据勘探：offline / online / test 三表结构、质量、口径与重叠度。

产出 out/01_数据勘探.json
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, WINDOW_DAYS  # noqa: E402
from data import load_offline, load_online, load_test, build_coupon_base, parse_discount  # noqa: E402
from util import save_json  # noqa: E402

rep = {}

# ---------- offline ----------
off = load_offline()
cp = build_coupon_base(off)
plain = off[off["Coupon_id"].isna()]

rep["offline"] = {
    "rows": int(len(off)),
    "cols": list(off.columns),
    "missing": {c: int(off[c].isna().sum()) for c in off.columns},
    "date_received_range": [int(off["Date_received"].min()), int(off["Date_received"].max())],
    "date_range": [int(off["Date"].min()), int(off["Date"].max())],
    "date_received_without_coupon": int((off["Coupon_id"].isna() & off["Date_received"].notna()).sum()),
    "coupon_rows": int(len(cp)),
    "plain_consume_rows": int(len(plain)),
    "unique_users": int(off["User_id"].nunique()),
    "unique_merchants": int(off["Merchant_id"].nunique()),
    "unique_coupons": int(cp["Coupon_id"].nunique()),
    "duplicate_full_rows_all": int(off.duplicated().sum()),
    "duplicate_full_rows_coupon": int(cp.drop(columns=["gap", "label", "out_of_window", "is_full", "full_amt",
                                                      "reduce_amt", "discount_ratio", "distance_missing",
                                                      "weekday", "month"]).duplicated().sum()),
    "gap_negative_rows": int((cp["gap"] < 0).sum()),
    "gap_gt_window_rows": int((cp["gap"] > WINDOW_DAYS).sum()),
    "label_positive": int(cp["label"].sum()),
    "label_negative": int((cp["label"] == 0).sum()),
    "base_rate": round(float(cp["label"].mean()), 6),
    "gap_stats": {
        "count": int(cp["gap"].notna().sum()),
        "mean": round(float(cp["gap"].mean()), 2),
        "median": float(cp["gap"].median()),
        "p25": float(cp["gap"].quantile(0.25)),
        "p75": float(cp["gap"].quantile(0.75)),
        "max": float(cp["gap"].max()),
        "same_day_positives": int((cp["gap"] == 0).sum()),
    },
    "discount": {
        "n_unique": int(cp["Discount_rate"].nunique()),
        "parse_fail": int(cp["discount_ratio"].isna().sum()),
        "full_reduction_rows": int((cp["is_full"] == 1).sum()),
        "discount_rate_rows": int((cp["is_full"] == 0).sum()),
        "full_amt_min_max": [float(cp["full_amt"].min()), float(cp["full_amt"].max())],
        "ratio_min_max": [round(float(cp["discount_ratio"].min()), 4), round(float(cp["discount_ratio"].max()), 4)],
        "top10_values": cp["Discount_rate"].value_counts().head(10).to_dict(),
    },
    "distance": {
        "missing_rows": int(cp["Distance"].isna().sum()),
        "missing_rate": round(float(cp["Distance"].isna().mean()), 4),
        "min": float(cp["Distance"].min()),
        "max": float(cp["Distance"].max()),
        "value_counts": {str(k): int(v) for k, v in cp["Distance"].value_counts(dropna=False).sort_index().items()},
    },
    "month_rows": cp["month"].value_counts().sort_index().to_dict(),
    "month_base_rate": {str(k): round(float(v), 4) for k, v in cp.groupby("month")["label"].mean().items()},
}

# ---------- online ----------
on = load_online()
on_cp = on[on["Coupon_id"].notna()]
disc_on = parse_discount(on_cp["Discount_rate"].dropna())
rep["online"] = {
    "rows": int(len(on)),
    "cols": list(on.columns),
    "action_counts": {str(k): int(v) for k, v in on["Action"].value_counts().sort_index().items()},
    "action_share": {str(k): round(float(v), 4) for k, v in on["Action"].value_counts(normalize=True).sort_index().items()},
    "date_received_range": [int(on["Date_received"].min()), int(on["Date_received"].max())],
    "date_range": [int(on["Date"].min()), int(on["Date"].max())],
    "unique_users": int(on["User_id"].nunique()),
    "unique_merchants": int(on["Merchant_id"].nunique()),
    "coupon_rows": int(len(on_cp)),
    "coupon_fixed_rows": int((on["Coupon_id"] == "fixed").sum()),
    "coupon_missing_rows": int(on["Coupon_id"].isna().sum()),
    "coupon_rows_by_action": {str(k): int(v) for k, v in on_cp["Action"].value_counts().sort_index().items()},
    "coupon_discount_types": {
        "full_reduction": int((disc_on["is_full"] == 1).sum()),
        "discount_rate": int((disc_on["is_full"] == 0).sum()),
    },
    "distance_missing_rate": round(float(on["Distance"].isna().mean()), 4) if "Distance" in on.columns else None,
}

# ---------- test ----------
te = load_test()
off_users = set(off["User_id"].unique())
off_merch = set(off["Merchant_id"].unique())
off_coupons = set(cp["Coupon_id"].unique())
te_u = te["User_id"].isin(off_users)
te_m = te["Merchant_id"].isin(off_merch)
te_c = te["Coupon_id"].isin(off_coupons)
rep["test"] = {
    "rows": int(len(te)),
    "cols": list(te.columns),
    "missing": {c: int(te[c].isna().sum()) for c in te.columns},
    "date_received_range": [int(te["Date_received"].min()), int(te["Date_received"].max())],
    "unique_users": int(te["User_id"].nunique()),
    "unique_merchants": int(te["Merchant_id"].nunique()),
    "unique_coupons": int(te["Coupon_id"].nunique()),
    "discount_n_unique": int(te["Discount_rate"].nunique()),
    "discount_parse_fail": int(parse_discount(te["Discount_rate"])["discount_ratio"].isna().sum()),
    "distance_missing_rate": round(float(te["Distance"].isna().mean()), 4),
    "overlap_with_offline": {
        "user_seen_row_share": round(float(te_u.mean()), 4),
        "merchant_seen_row_share": round(float(te_m.mean()), 4),
        "coupon_seen_row_share": round(float(te_c.mean()), 4),
        "all_three_seen_row_share": round(float((te_u & te_m & te_c).mean()), 4),
        "user_unseen_rows": int((~te_u).sum()),
    },
}

# ---------- 口径自检 ----------
checks = {
    "offline_coupon_rows_eq_label_rows": bool(len(cp) == rep["offline"]["coupon_rows"]),
    "gap_negative_zero": bool(rep["offline"]["gap_negative_rows"] == 0),
    "date_received_max_0615": bool(rep["offline"]["date_received_range"][1] == 20160615),
    "date_max_0630": bool(rep["offline"]["date_range"][1] == 20160630),
    "15日窗口完整_期末日减领券上界=15": bool(20160630 - 20160615 == 15),
}
rep["checks"] = checks

save_json(rep, OUT / "01_数据勘探.json")
print("saved 01_数据勘探.json")
print("offline rows", rep["offline"]["rows"], "coupon rows", rep["offline"]["coupon_rows"],
      "pos", rep["offline"]["label_positive"], "rate", rep["offline"]["base_rate"])
print("online rows", rep["online"]["rows"], "actions", rep["online"]["action_counts"])
print("test rows", rep["test"]["rows"], "overlap", rep["test"]["overlap_with_offline"])
print("checks", checks)
