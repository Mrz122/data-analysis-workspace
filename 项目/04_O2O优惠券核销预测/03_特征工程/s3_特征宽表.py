# -*- coding: utf-8 -*-
"""S3 特征工程：静态券面 + 距离 + 时间 + 严格前置实体历史特征，落盘宽表与日志。

产出:
  out/data/features_coupon.parquet（不入库）
  out/03_特征工程.json
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA, TRAIN_END  # noqa: E402
from data import load_offline, build_coupon_base  # noqa: E402
from features import (build_history_features, ABLATION, MAIN_FEATURES,  # noqa: E402
                      FEATURES_STATIC, FEATURES_TIME, FEATURES_USER,
                      FEATURES_MERCHANT, FEATURES_COUPON, FEATURES_UM)
from util import save_json  # noqa: E402

t0 = time.time()
off = load_offline()
cp = build_coupon_base(off)
hist = build_history_features(cp, off)

cols_keep = ["User_id", "Merchant_id", "Coupon_id", "Date_received", "month", "label", "gap"]
feat = pd.concat([cp[cols_keep].reset_index(drop=True), cp[FEATURES_STATIC + FEATURES_TIME].reset_index(drop=True),
                  hist.reset_index(drop=True)], axis=1)

train_mask = feat["Date_received"] <= TRAIN_END
valid_mask = ~train_mask

rep = {
    "rows": int(len(feat)),
    "train_rows": int(train_mask.sum()),
    "valid_rows": int(valid_mask.sum()),
    "train_date_range": [int(feat.loc[train_mask, "Date_received"].min()), int(feat.loc[train_mask, "Date_received"].max())],
    "valid_date_range": [int(feat.loc[valid_mask, "Date_received"].min()), int(feat.loc[valid_mask, "Date_received"].max())],
    "train_positive": int(feat.loc[train_mask, "label"].sum()),
    "valid_positive": int(feat.loc[valid_mask, "label"].sum()),
    "train_rate": round(float(feat.loc[train_mask, "label"].mean()), 4),
    "valid_rate": round(float(feat.loc[valid_mask, "label"].mean()), 4),
    "feature_groups": {
        "静态券面与距离": FEATURES_STATIC,
        "时间": FEATURES_TIME,
        "用户历史": FEATURES_USER,
        "商户历史": FEATURES_MERCHANT,
        "券历史": FEATURES_COUPON,
        "用户×商户历史": FEATURES_UM,
    },
    "ablation_configs": {k: v for k, v in ABLATION.items()},
    "n_features_main": len(MAIN_FEATURES),
    "missing_rate": {c: round(float(feat[c].isna().mean()), 4) for c in MAIN_FEATURES},
    "cold_start_share": {
        "u_prior_received_eq0": round(float((feat["u_prior_received"] == 0).mean()), 4),
        "m_prior_received_eq0": round(float((feat["m_prior_received"] == 0).mean()), 4),
        "c_prior_received_eq0": round(float((feat["c_prior_received"] == 0).mean()), 4),
        "um_prior_received_eq0": round(float((feat["um_prior_received"] == 0).mean()), 4),
        "valid_c_prior_received_eq0": round(float((feat.loc[valid_mask, "c_prior_received"] == 0).mean()), 4),
        "valid_u_prior_received_eq0": round(float((feat.loc[valid_mask, "u_prior_received"] == 0).mean()), 4),
        "valid_u_prior_consume_days_eq0": round(float((feat.loc[valid_mask, "u_prior_consume_days"] == 0).mean()), 4),
    },
    "feature_means": {
        c: {"train": round(float(feat.loc[train_mask, c].mean()), 4),
            "valid": round(float(feat.loc[valid_mask, c].mean()), 4)}
        for c in MAIN_FEATURES
    },
    "leakage_guards": [
        "Date（核销日期）与 label 同源，不进特征",
        "历史特征全部 prior-only：领券历史按 Date_received < 当前日；消费/核销事件按 Date < 当前日（allow_exact_matches=False）",
        "不使用 User_id / Merchant_id / Coupon_id 数值作为特征（只用于实体历史聚合的键）",
        "切分按领券日时间序，验证窗晚于训练窗",
    ],
    "elapsed_s": round(time.time() - t0, 1),
}

feat.to_parquet(DATA / "features_coupon.parquet", index=False)
save_json(rep, OUT / "03_特征工程.json")
print("saved features_coupon.parquet", feat.shape, "and 03_特征工程.json in %.1fs" % (time.time() - t0))
print("train", rep["train_rows"], "rate", rep["train_rate"], "valid", rep["valid_rows"], "rate", rep["valid_rate"])
print("cold start", rep["cold_start_share"])
