# -*- coding: utf-8 -*-
"""S3 特征工程：占位/哨兵清洗、占位标记、自算比率、特征集与消融定义，落盘宽表。

产出 out/05_特征工程.json + out/data/features_auto.parquet
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA  # noqa: E402
from data import load_raw  # noqa: E402
from features import build_features, MAIN_FEATURES, ABLATION, CAT_COLS  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
df = load_raw()
f, meta = build_features(df)
f.to_parquet(DATA / "features_auto.parquet", index=False)

profile = []
for c in MAIN_FEATURES:
    s = f[c]
    sf = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
    profile.append({
        "feature": c,
        "dtype": str(s.dtype),
        "missing": int(sf.isna().sum()),
        "missing_share": round(float(sf.isna().mean()), 4),
        "nunique": int(s.nunique()),
        "min": float(sf.min()) if sf.notna().any() else None,
        "p50": round(float(sf.median()), 4) if sf.notna().any() else None,
        "max": float(sf.max()) if sf.notna().any() else None,
    })

rep = {
    "rows": int(len(f)),
    "cols_saved": int(f.shape[1]),
    "parquet": "out/data/features_auto.parquet",
    "meta": meta,
    "feature_profile": profile,
    "target": {
        "positives": int(f["loan_default"].sum()),
        "rate": round(float(f["loan_default"].mean()), 4),
    },
    "notes": [
        "未做任何目标编码 / 监督编码，避免在无时间外验证时引入泄漏",
        "连续特征在树模型中按缺失值原生处理；Logistic 基线用折内中位数填补 + 标准化（fit 仅在训练折）",
        "类别列 area_id / employment_type / manufacturer_id 以 one-hot（Logistic）或类别特征（LightGBM）处理",
        "无时间轴：不存在时间切分；全部评估用 5 折分层交叉验证 OOF",
    ],
    "runtime_seconds": round(time.time() - t0, 1),
}
save_json(rep, OUT / "05_特征工程.json")
print("saved 05_特征工程.json in %.1fs" % (time.time() - t0))
print("rows", len(f), "saved cols", f.shape[1], "main features", len(MAIN_FEATURES))
print("feature sets", {k: len(v) for k, v in ABLATION.items()})
print("missing top", sorted([(p["feature"], p["missing_share"]) for p in profile], key=lambda x: -x[1])[:8])
