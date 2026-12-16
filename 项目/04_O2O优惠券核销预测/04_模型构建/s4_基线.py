# -*- coding: utf-8 -*-
"""S4 基线：验证窗上的零模型 / 距离规则 / 业务组合规则 Top-K 对照。

产出 out/04_基线.json
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA, TRAIN_END  # noqa: E402
from metrics import topk_table  # noqa: E402
from util import save_json  # noqa: E402

feat = pd.read_parquet(DATA / "features_coupon.parquet")
valid = feat[feat["Date_received"] > TRAIN_END].reset_index(drop=True)
y = valid["label"].to_numpy()
n, pos = len(y), int(y.sum())
base = pos / n
ks = (0.05, 0.10, 0.20, 0.30, 0.50)

# 规则 1：距离近优先（缺失放最后）
score_dist = -valid["Distance"].fillna(11.0).to_numpy(dtype="float64")
# 规则 2：业务组合规则（领券前有消费 > 领券史 > 距离近）
score_biz = (10.0 * (valid["u_prior_consume_days"] > 0).astype(float)
             + 5.0 * (valid["u_prior_received"] > 0).astype(float)
             - valid["Distance"].fillna(11.0).astype(float))

rep = {
    "valid_rows": int(n),
    "valid_positives": int(pos),
    "valid_base_rate": round(float(base), 4),
    "date_range": [int(valid["Date_received"].min()), int(valid["Date_received"].max())],
    "rules": {
        "距离近优先": {"topk": topk_table(y, score_dist, ks)},
        "业务组合规则": {"topk": topk_table(y, score_biz, ks)},
    },
    "random_baseline": {"precision": round(float(base), 4), "lift": 1.0},
}
save_json(rep, OUT / "04_基线.json")
print("saved 04_基线.json")
print("valid", n, "pos", pos, "base", round(base, 4))
for k, v in rep["rules"].items():
    print(k, [(r["top_pct"], r["precision"], r["lift"], r["capture"]) for r in v["topk"]])
