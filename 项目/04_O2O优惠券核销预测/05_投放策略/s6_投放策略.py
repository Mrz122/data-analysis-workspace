# -*- coding: utf-8 -*-
"""S6 投放策略：预算—命中表、阈值方案、分位动作表、冷启动与测试集风险。

产出 out/06_投放策略.json
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA  # noqa: E402
from metrics import topk_table  # noqa: E402
from util import save_json  # noqa: E402

valid = pd.read_parquet(DATA / "valid_scores.parquet")
eval_ = json.load(open(OUT / "05_模型评估.json", encoding="utf-8"))
explore = json.load(open(OUT / "01_数据勘探.json", encoding="utf-8"))
base_rate = float(valid["label"].mean())
y = valid["label"].to_numpy()
s = valid["score"].to_numpy()

rep = {
    "valid_rows": int(len(valid)),
    "valid_positives": int(y.sum()),
    "base_rate": round(base_rate, 4),
}

# 1) 预算档：每千次触达的命中人数 / 增量命中 / 捕获率
budget = []
for r in eval_["main"]["topk"]:
    prec = r["precision"]
    budget.append({
        "top_pct": r["top_pct"], "budget_rows": r["budget_rows"],
        "precision": prec, "lift": r["lift"], "capture": r["capture"],
        "hits_per_1000": round(prec * 1000, 1),
        "incremental_hits_per_1000": round((prec - base_rate) * 1000, 1),
        "rule_distance_lift": r["rule_distance_lift"],
        "rule_distance_precision": r["rule_distance_precision"],
    })
rep["budget_table"] = budget

# 2) 阈值方案表
thresholds = [0.03, 0.05, eval_["main"]["threshold_precision_2x"]["threshold"], 0.10, 0.15, 0.20, 0.30, 0.50]
thresholds = sorted(set(round(float(t), 4) for t in thresholds))
tt = []
for t in thresholds:
    sel = s >= t
    n = int(sel.sum())
    if n == 0:
        continue
    p = float(y[sel].mean())
    rec = float(y[sel].sum() / y.sum())
    tt.append({
        "threshold": t, "reach_rows": n, "reach_share": round(n / len(y), 4),
        "precision": round(p, 4), "lift": round(p / base_rate, 2), "recall": round(rec, 4),
    })
rep["threshold_table"] = tt

# 3) 分位动作建议（按十分位）
action_map = {
    1: "重点投放（模型高分 10%，精确率约 4.3× 基线）",
    2: "常规投放（次高分 10%，精确率约 1.9× 基线）",
    3: "观察/限额投放",
    4: "观察/限额投放",
    5: "仅零成本触达",
    6: "仅零成本触达",
    7: "仅零成本触达",
    8: "不投券（改用非补贴触达）",
    9: "不投券（改用非补贴触达）",
    10: "不投券（改用非补贴触达）",
}
rep["decile_actions"] = [
    {"decile": d["decile"], "rows": d["rows"], "score_min": d["score_min"], "score_max": d["score_max"],
     "actual_rate": d["actual_rate"], "lift": d["lift"], "capture_share": d["capture_share"],
     "action": action_map[d["decile"]]}
    for d in eval_["main"]["deciles"]
]

# 4) 冷启动 / 无历史人群
seg = valid[(valid["u_prior_consume_days"] == 0) & (valid["u_prior_received"] == 0)]
seg_rate = float(seg["label"].mean())
seg_auc = float(roc_auc_score(seg["label"], seg["score"])) if seg["label"].nunique() == 2 else None
seg_tk = topk_table(seg["label"].to_numpy(), seg["score"].to_numpy(), (0.10,))[0]
rep["cold_start"] = {
    "segment": "领券前无消费且无领券历史",
    "rows": int(len(seg)),
    "share": round(float(len(seg) / len(valid)), 4),
    "rate": round(seg_rate, 4),
    "auc": round(seg_auc, 4) if seg_auc is not None else None,
    "top10_precision": seg_tk["precision"],
    "top10_lift": seg_tk["lift"],
    "fallback": "模型仍可用（AUC/ lift 见上）；若上线要求可解释规则，退回距离≤500m + 券门槛≤50 元兜底",
}
rep["coupon_cold_start_valid"] = {
    "share": round(float((valid["c_prior_received"] == 0).mean()), 4),
    "rate": round(float(valid.loc[valid["c_prior_received"] == 0, "label"].mean()), 4),
    "top10_lift": next(x["top10_lift"] for x in eval_["segments"] if x["segment"] == "券模板无历史"),
}

# 5) 测试集结构风险（来自 01_数据勘探）
ov = explore["test"]["overlap_with_offline"]
rep["test_set_risk"] = {
    "test_rows": explore["test"]["rows"],
    "user_seen_row_share": ov["user_seen_row_share"],
    "merchant_seen_row_share": ov["merchant_seen_row_share"],
    "coupon_seen_row_share": ov["coupon_seen_row_share"],
    "note": "测试集用户/商户几乎全部在历史出现，但券模板仅 16.36% 有历史（验证窗为 85.14% 有历史）→ 券历史特征 c_* 在测试集大面积缺失；主模型对券模板历史依赖高，上线前需用券模板无历史验证子群（AUC 见 segments）确认退化可控",
}

save_json(rep, OUT / "06_投放策略.json")
print("saved 06_投放策略.json")
print("budget", [(b["top_pct"], b["hits_per_1000"], b["incremental_hits_per_1000"]) for b in budget])
print("thresholds", [(t["threshold"], t["reach_share"], t["precision"], t["recall"]) for t in tt])
print("cold_start", rep["cold_start"])
print("coupon_cold_valid", rep["coupon_cold_start_valid"])
print("test risk", rep["test_set_risk"])
