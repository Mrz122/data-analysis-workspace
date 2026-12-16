# -*- coding: utf-8 -*-
"""S4 基线模型：静态规则（LTV、LTV+逾期）与 Logistic 回归 5 折 OOF 基线。

产出 out/06_基线模型.json + out/data/oof_baselines.parquet
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA, SEED  # noqa: E402
from features import MAIN_FEATURES  # noqa: E402
from modeling import make_folds, fit_lr_cv, load_features  # noqa: E402
from metrics import compute_metrics, topk_table  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
f = load_features()
y = f["loan_default"].to_numpy()
folds = make_folds(y)

# 静态规则（不训练，直接按确定性打分排序）
rule_ltv = f["ltv"].fillna(f["ltv"].median()).to_numpy()
rule_combo = (
    rule_ltv
    + 0.10 * f["has_overdue"].to_numpy()
    + 0.02 * np.clip(f["enquirie_no"].to_numpy(), 0, 10)
)

print("logistic baseline ...")
lr_oof, lr_folds = fit_lr_cv(f[MAIN_FEATURES], y, folds)

rows = []
for name, desc, score, is_prob in [
    ("rule_ltv", "静态规则：仅按 LTV（loan_to_asset_ratio）降序", rule_ltv, False),
    ("rule_ltv_overdue_enquiry", "静态规则：LTV + 0.10×有逾期 + 0.02×min(查询次数,10)", rule_combo, False),
    ("logistic_full", "Logistic 回归（39 维全量特征，5 折 OOF，折内中位数填补+缺失指示+标准化+one-hot，C=0.5）", lr_oof, True),
]:
    met = compute_metrics(y, score, probabilistic=is_prob)
    rows.append({
        "model": name,
        "description": desc,
        "metrics": met,
        "topk": topk_table(y, score),
    })

pd.DataFrame({
    "customer_id": f["customer_id"].to_numpy(),
    "label": y,
    "rule_ltv": rule_ltv,
    "rule_combo": rule_combo,
    "lr_score": lr_oof,
}).to_parquet(DATA / "oof_baselines.parquet", index=False)

rep = {
    "protocol": {
        "rows": int(len(f)),
        "folds": 5,
        "seed": SEED,
        "base_rate": round(float(y.mean()), 4),
        "note": "无时间轴，全部为分层 5 折交叉验证 OOF；规则基线不打分拟合，直接在同一批 199,717 行上评估",
    },
    "models": rows,
    "folds_auc": {"logistic_full": lr_folds},
    "runtime_seconds": round(time.time() - t0, 1),
}
save_json(rep, OUT / "06_基线模型.json")
print("saved 06_基线模型.json in %.1fs" % (time.time() - t0))
for r in rows:
    print(r["model"], r["metrics"]["auc"], r["metrics"]["ks"], r["metrics"]["pr_auc"],
          "top10", r["topk"][1]["precision"], r["topk"][1]["lift"])
