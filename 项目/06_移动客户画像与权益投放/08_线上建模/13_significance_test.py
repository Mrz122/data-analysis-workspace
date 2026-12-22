# -*- coding: utf-8 -*-
"""测试集验证 + 配对显著性：24f 单模（HistGBDT 校准）vs v2.1 融合。

外部依赖（未随仓库交付，不可在本仓库内独立复现，仅作留档）：
  - AutoML_Studio 工程（pipeline/scorer.py）：本机位于仓库根目录 AutoML_Studio/（已 gitignore），
    可用环境变量 AUTOML_STUDIO_PIPELINE 覆盖其 pipeline 目录；
  - 线上 WorkBuddy 应用 host、sharecode 与 job id（见下方常量）。

配对 bootstrap（同一批行、同一目标，重采样 3000 次）：
  ΔAUC 的 95% 区间是否含 0；双侧 p = 2×min(尾部概率)。
业务侧：Top5% 命中率的 Wilson 95% 区间，与基准率 24.66% 比较（lift 区间）。
"""
import io
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import brier_score_loss, roc_auc_score

BASE = "https://automl-studio.app.workbuddy.host"
SHARE = "QUV4ZX3EPN"
JOB = "20261112-145213-ee4da8"
ROOT = str(pathlib.Path(__file__).resolve().parent)
PIPELINE = os.environ.get("AUTOML_STUDIO_PIPELINE",
                           str(pathlib.Path(__file__).resolve().parents[3] / "AutoML_Studio" / "pipeline"))
sys.path.insert(0, PIPELINE)
import joblib  # noqa: E402
import scorer  # noqa: E402

d24 = pd.read_csv(f"{ROOT}/out/ext_scored_24f.csv")
raw = pd.read_csv(f"{ROOT}/train/score_holdout_test.csv")
print("行序一致(与原始表):", d24["用户编码"].tolist() == raw["用户编码"].tolist())

s = requests.Session()
s.get(f"{BASE}/?sharecode={SHARE}", timeout=30)
bundle = joblib.load(io.BytesIO(s.get(f"{BASE}/api/model/{JOB}", timeout=180).content))
pred, proba = scorer._score_arrays(bundle, raw)
scores = {"24f单模": d24["score"].values, "v2.1融合": proba[:, 1]}
y = d24["label"].values.astype(int)
base = y.mean()
print(f"\nn={len(y):,} 正例率={base:.4f}")
for k, v in scores.items():
    print(f"  {k}: AUC={roc_auc_score(y, v):.6f} Brier={brier_score_loss(y, v):.5f} "
          f"均值={v.mean():.4f}")

rng = np.random.default_rng(42)
reps = 3000
names = list(scores)
idx_all = np.arange(len(y))
boot = {f"{a}−{b}": [] for i, a in enumerate(names) for b in names[i + 1:]}
for _ in range(reps):
    ii = rng.choice(idx_all, len(y), replace=True)
    yy = y[ii]
    if yy.min() == yy.max():
        continue
    aucs = {k: roc_auc_score(yy, v[ii]) for k, v in scores.items()}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            boot[f"{a}−{b}"].append(aucs[a] - aucs[b])

print("\n配对 bootstrap（3000 次，95% 区间 / 双侧 p）:")
for k, arr in boot.items():
    arr = np.array(arr)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p = 2 * min((arr <= 0).mean(), (arr >= 0).mean())
    p = min(max(p, 1 / (len(arr) + 1)), 1.0)
    print(f"  {k}: Δ={arr.mean():+.5f}  95%CI [{lo:+.5f}, {hi:+.5f}]  p={p:.4f}"
          f"  {'显著' if lo > 0 or hi < 0 else '不显著'}")


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


print("\n业务侧（Top5% 名单，n=2,498）:")
for k in ("24f单模", "v2.1融合"):
    order = np.argsort(-scores[k])[:2498]
    hit = y[order].mean()
    lo, hi = wilson(int(y[order].sum()), 2498)
    print(f"  {k}: 命中 {hit:.4f}  lift {hit / base:.2f}×  "
          f"Wilson95% [{lo:.4f}, {hi:.4f}]  lift区间 [{lo / base:.2f}, {hi / base:.2f}]"
          f"  {'>基准显著' if lo > base else '未超基准'}")
print(f"  常数预测 Brier = {base * (1 - base):.5f}")
