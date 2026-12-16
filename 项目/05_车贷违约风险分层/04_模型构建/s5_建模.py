# -*- coding: utf-8 -*-
"""S5 主模型：LightGBM 5 折分层 OOF + 特征组消融 + 十分位/阈值/校准/分群评估。

产出 out/07_主模型评估.json + out/data/oof_scores.parquet
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA, SEED  # noqa: E402
from features import MAIN_FEATURES, ABLATION  # noqa: E402
from modeling import (LGB_PARAMS, LR_C, make_folds, fit_lgb_cv, load_features)  # noqa: E402
from metrics import (calibration_table, compute_metrics, ks_stat, risk_deciles,
                     threshold_table, topk_table)  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
f = load_features()
y = f["loan_default"].to_numpy()
folds = make_folds(y)

print("train main lgbm ...")
main_oof, main_folds, gains = fit_lgb_cv(f[MAIN_FEATURES], y, folds, return_gain=True)

# 特征组消融（同一 5 折、同一参数）
ablation_rows = []
for name, cols in ABLATION.items():
    if name == "D_全量主模型":
        oof, fa = main_oof, main_folds
    else:
        print("ablation", name)
        oof, fa = fit_lgb_cv(f[cols], y, folds)
    ab = compute_metrics(y, oof)
    tk = topk_table(y, oof, ks=(0.10, 0.20))
    ablation_rows.append({
        "model": name,
        "n_features": len(cols),
        "metrics": ab,
        "fold_auc": fa,
        "fold_auc_min": round(float(np.min(fa)), 4),
        "fold_auc_max": round(float(np.max(fa)), 4),
        "top10_precision": tk[0]["precision"],
        "top10_lift": tk[0]["lift"],
        "top20_precision": tk[1]["precision"],
    })

# 平均 gain 重要性（5 折）
gain_df = pd.concat(gains, axis=1).fillna(0.0)
gain_mean = gain_df.mean(axis=1).sort_values(ascending=False)
gain_total = float(gain_mean.sum())
importance = [{
    "feature": idx,
    "gain": round(float(v), 1),
    "gain_share": round(float(v / gain_total), 4) if gain_total else None,
    "rank": i + 1,
} for i, (idx, v) in enumerate(gain_mean.items())]

# 主模型详细评估
main_metrics = compute_metrics(y, main_oof)
topk = topk_table(y, main_oof)
deciles = risk_deciles(y, main_oof)
thresholds = [0.10, 0.15, 0.1774, 0.20, 0.25, 0.30, 0.40, 0.50]
thr = threshold_table(y, main_oof, thresholds)
calib = calibration_table(y, main_oof, 10)


def seg_rows(df_seg, name):
    out = []
    for key, sub in df_seg.groupby(name, observed=True):
        yy = sub["label"].to_numpy()
        ss = sub["lgb_score"].to_numpy()
        auc = round(float(roc_auc_score(yy, ss)), 4) if 0 < yy.sum() < len(yy) else None
        tk = topk_table(yy, ss, ks=(0.10,))[0] if len(yy) >= 50 else None
        out.append({
            "segment": str(key),
            "rows": int(len(sub)),
            "row_share": round(float(len(sub) / len(df_seg)), 4),
            "positives": int(yy.sum()),
            "default_rate": round(float(yy.mean()), 4),
            "auc": auc,
            "ks": round(ks_stat(yy, ss), 4) if auc is not None else None,
            "top10_precision": tk["precision"] if tk else None,
            "top10_lift": tk["lift"] if tk else None,
        })
    return out


sc = pd.DataFrame({
    "label": y, "lgb_score": main_oof,
    "credit_history_band": np.where(f["has_credit_record"] == 0, "无征信记录", "有征信记录"),
    "unrated": np.where(f["unrated"] == 1, "未评级", "已评级"),
    "overdue_band": np.where(f["has_overdue"] == 1, "有逾期记录", "无逾期记录"),
    "employment": f["employment_type"].map({0: "0_其他/未分类", 1: "1_受雇", 2: "2_自营"}),
    "ltv_band": np.where(f["ltv"] > 0.80, "高LTV(>0.80)", "中低LTV(≤0.80)"),
    "util_history": np.where(f["utilization"].isna(), "无历史放款(使用率缺失)", "有历史放款(使用率可算)"),
    "age_band": pd.cut(f["age"], [17, 25, 35, 45, 70],
                       labels=["18-25", "26-35", "36-45", "46-69"]).astype(str),
})

segments = {}
for col in ["credit_history_band", "unrated", "overdue_band", "employment",
            "ltv_band", "util_history", "age_band"]:
    segments[col] = seg_rows(sc, col)

# 落盘 OOF 分数与展示字段
base = pd.read_parquet(DATA / "oof_baselines.parquet")
out_df = base.merge(f[["customer_id", "has_credit_record", "unrated", "has_overdue",
                       "employment_type", "area_id", "branch_id", "supplier_id",
                       "ltv", "utilization", "disbursed_amount", "asset_cost",
                       "total_overdue_no", "has_recent_default",
                       "credit_score_clean", "credit_history_clean", "credit_level_clean",
                       "age", "has_sub_account", "active_no", "inactive_no"]],
                    on="customer_id", how="left")
out_df["lgb_score"] = main_oof
out_df.to_parquet(DATA / "oof_scores.parquet", index=False)

rep = {
    "protocol": {
        "rows": int(len(f)),
        "folds": 5,
        "seed": SEED,
        "base_rate": round(float(y.mean()), 4),
        "main_model": "LightGBM_全量39维",
        "params": LGB_PARAMS,
        "logistic_reference": f"Logistic C={LR_C}（见 out/06_基线模型.json）",
        "no_time_axis": "disbursed_date 恒为 2019，无法做时间外验证；5 折分层 OOF 是唯一评估协议，指标偏乐观风险仅在无时间漂移前提下成立",
    },
    "ablation": ablation_rows,
    "main": {
        "metrics": main_metrics,
        "fold_auc": main_folds,
        "topk": topk,
        "risk_deciles": deciles,
        "thresholds": thr,
        "calibration": calib,
        "segments": segments,
        "importance_gain": importance[:25],
        "importance_note": "5 折平均 split gain；高相关特征会分摊 gain，不能把 gain 份额当作独立贡献，独立贡献看 out/08 置换重要性",
    },
    "runtime_seconds": round(time.time() - t0, 1),
}
save_json(rep, OUT / "07_主模型评估.json")
print("saved 07_主模型评估.json in %.1fs" % (time.time() - t0))
print("main metrics", main_metrics)
print("ablation", [(a["model"], a["metrics"]["auc"], a["metrics"]["pr_auc"]) for a in ablation_rows])
print("top10", topk[1])
print("deciles D1/D10", deciles[0]["default_rate"], deciles[-1]["default_rate"])
print("importance top8", [(x["feature"], x["gain_share"]) for x in importance[:8]])
