# -*- coding: utf-8 -*-
"""S6 风险分层与准入策略：十分位、阈值档、拒绝最差 K%、冷启动无征信子群兜底。

产出 out/10_风险分层与准入策略.json
边界：无成本/收益/回收率字段，不做 ROI/利润/盈亏平衡；策略为风险分层建议，不是已上线规则。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA  # noqa: E402
from metrics import (compute_metrics, reject_worst_table, risk_deciles,
                     threshold_table, topk_table)  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
oof = pd.read_parquet(DATA / "oof_scores.parquet")
y = oof["label"].to_numpy()
s = oof["lgb_score"].to_numpy()
base = float(y.mean())

deciles = risk_deciles(y, s)
band_actions = {
    "D1": "高风险：建议拒绝或强制人工复核 + 补充抵押/担保；如放款需加强贷后监控",
    "D2": "高风险：人工复核 + 降额或提高首付；限制营销活动",
    "D3": "中高风险：标准审核 + 降额观察；补充收入/用途核验",
    "D4": "中高风险：标准审核，关注 LTV 与逾期历史",
    "D5": "中等风险：常规审批，按标准额度执行",
    "D6": "中等风险：常规审批",
    "D7": "中低风险：常规/快速审批",
    "D8": "低风险：快速通道",
    "D9": "低风险：快速通道 + 可考虑标准优惠",
    "D10": "极低风险：快速通道（仍需满足基本准入）",
}
for drow in deciles:
    drow["suggested_action"] = band_actions[drow["decile"]]

thresholds = [0.10, 0.15, 0.1774, 0.20, 0.25, 0.30, 0.40, 0.50]
thr = threshold_table(y, s, thresholds)
reject = reject_worst_table(y, s)

# 冷启动/无征信记录子群
no_cred = oof["has_credit_record"] == 0
sub = oof[no_cred]
ys, ss = sub["label"].to_numpy(), sub["lgb_score"].to_numpy()
cold = {
    "name": "无征信记录子群（credit_score<=0 且 credit_history<=0，占位值口径）",
    "rows": int(no_cred.sum()),
    "row_share": round(float(no_cred.mean()), 4),
    "default_rate": round(float(ys.mean()), 4),
    "model_metrics": compute_metrics(ys, ss),
    "top10": topk_table(ys, ss, ks=(0.10, 0.20))[0],
    "fallback_rule_ltv_gt_0p82": None,
}
# 兜底规则：无征信记录子群内 LTV>0.82 或 有逾期记录 => 高风险
fb_mask = ((sub["ltv"] > 0.82) | (sub["has_overdue"] == 1)).to_numpy()
if fb_mask.sum() > 0:
    cold["fallback_rule_ltv_gt_0p82"] = {
        "definition": "无征信记录时退回：LTV>0.82 或 有逾期记录 → 高风险（人工复核）",
        "flag_rows": int(fb_mask.sum()),
        "flag_share_in_segment": round(float(fb_mask.mean()), 4),
        "flag_precision": round(float(ys[fb_mask].mean()), 4),
        "flag_capture": round(float(ys[fb_mask].sum() / ys.sum()), 4) if ys.sum() else None,
        "lift_vs_segment": round(float(ys[fb_mask].mean() / ys.mean()), 2) if ys.mean() else None,
        "unflagged_default_rate": round(float(ys[~fb_mask].mean()), 4) if (~fb_mask).any() else None,
    }

# 无征信记录 vs 有记录 策略对照
seg_policy = []
for name, mask in [("有征信记录", ~no_cred), ("无征信记录", no_cred)]:
    yy, ssg = oof.loc[mask, "label"].to_numpy(), oof.loc[mask, "lgb_score"].to_numpy()
    seg_policy.append({
        "segment": name,
        "rows": int(mask.sum()),
        "share": round(float(mask.mean()), 4),
        "default_rate": round(float(yy.mean()), 4),
        "auc": round(float(roc_auc_score(yy, ssg)), 4),
        "top10_precision": topk_table(yy, ssg, ks=(0.10,))[0]["precision"],
        "top10_lift": topk_table(yy, ssg, ks=(0.10,))[0]["lift"],
        "recommendation": (
            "模型分数可直接用于排序，按 D1-D10 分档配置审批" if name == "有征信记录"
            else "模型仍可用但缺征信信号：分数仅作辅助，叠加 LTV/逾期/就业等可解释规则，并单独监控分数漂移"
        ),
    })

# 高 LTV 与有逾期组合分层（静态业务规则矩阵）
grid = []
for ltv_hi in [0, 1]:
    for ov in [0, 1]:
        lo = (oof["ltv"] > 0.82) == bool(ltv_hi)
        oo = (oof["has_overdue"] == 1) == bool(ov)
        m = lo & oo
        grid.append({
            "ltv_gt_0.82": bool(ltv_hi), "has_overdue": bool(ov),
            "rows": int(m.sum()), "row_share": round(float(m.mean()), 4),
            "default_rate": round(float(y[m].mean()), 4),
            "lift": round(float(y[m].mean() / base), 2),
        })

rep = {
    "base": {"rows": int(len(y)), "default_rate": round(base, 4)},
    "risk_deciles": deciles,
    "thresholds": thr,
    "reject_worst": reject,
    "cold_start_no_credit_record": cold,
    "segment_policy": seg_policy,
    "static_rule_grid_ltv_overdue": grid,
    "notes": [
        "分数来自 5 折 OOF LightGBM；阈值与分档基于同一横截面 OOF，上线新样本需按实际分布重新校准/重定阈值",
        "无成本、利息、LGD、回收率字段：不做 ROI/利润/盈亏平衡计算，拒绝/通过建议只是风险排序分层",
        "无时间轴：无法验证跨期稳定性或滚动表现；上线前需补时间外验证与 A/B 或影子运行",
        "概率阈值 0.50 仅触达极少数高分段，不能用于全量准入；准入建议用拒绝最差 K% 或十分位/分位阈值",
        "冷启动无征信记录占约一半样本，模型 AUC 可能低于有记录组，需结合可解释规则并单独监控",
    ],
    "runtime_seconds": round(time.time() - t0, 1),
}
save_json(rep, OUT / "10_风险分层与准入策略.json")
print("saved 10_风险分层与准入策略.json in %.1fs" % (time.time() - t0))
print("deciles", [(d["decile"], d["default_rate"], d["lift"], d["capture"]) for d in deciles])
print("reject", [(r["reject_share"], r["bad_capture"], r["approved_default_rate"]) for r in reject])
print("cold", cold["rows"], cold["default_rate"], cold["model_metrics"]["auc"], cold["fallback_rule_ltv_gt_0p82"])
