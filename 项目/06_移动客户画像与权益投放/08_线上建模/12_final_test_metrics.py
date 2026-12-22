# -*- coding: utf-8 -*-
"""用线上 bundle 在本地复算最终模型的测试批全指标（含 Top-K）。

外部依赖（未随仓库交付，不可在本仓库内独立复现，仅作留档）：
  - AutoML_Studio 工程（pipeline/scorer.py）：本机位于仓库根目录 AutoML_Studio/（已 gitignore），
    可用环境变量 AUTOML_STUDIO_PIPELINE 覆盖其 pipeline 目录；
  - 线上 WorkBuddy 应用 host、sharecode 与 job id（见下方常量）。
"""
import io
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parent
BASE = "https://automl-studio.app.workbuddy.host"
SHARE = "QUV4ZX3EPN"
JOB = "20261112-145213-ee4da8"
EXT = str(ROOT / "train" / "score_holdout_test.csv")
PIPELINE = os.environ.get("AUTOML_STUDIO_PIPELINE",
                           str(ROOT.parents[2] / "AutoML_Studio" / "pipeline"))
sys.path.insert(0, PIPELINE)

import joblib  # noqa: E402
import scorer  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve  # noqa: E402

s = requests.Session()
s.get(f"{BASE}/?sharecode={SHARE}", timeout=30)
r = s.get(f"{BASE}/api/model/{JOB}", timeout=180)
print("model download:", r.status_code, len(r.content), "bytes")
if r.status_code != 200:
    sys.exit(1)
bundle = joblib.load(io.BytesIO(r.content))
print("版本:", bundle.get("version"), "| 成员:", [m["name"] for m in bundle["members"]],
      "| 特征:", len(bundle["members"][0].get("columns") or []))

df = pd.read_csv(EXT)
pred, proba = scorer._score_arrays(bundle, df)
y = (df["label"].values == 1).astype(int) if df["label"].dtype != object else \
    (df["label"] == 1).astype(int).values
score = proba[:, 1] if proba is not None else pred

auc = roc_auc_score(y, score)
ap = average_precision_score(y, score)
fpr, tpr, _ = roc_curve(y, score)
ks = float(np.max(tpr - fpr))
order = np.argsort(-score)
base = float(y.mean())
print(f"\n测试批 n={len(y):,} 正例率={base:.4f} 概率均值={score.mean():.4f}")
print(f"AUC {auc:.6f} | AP {ap:.4f} | KS {ks:.4f}")
print("Top-K（命中率 / lift）：")
for k in (0.01, 0.05, 0.10, 0.20):
    n = int(len(y) * k)
    hit = float(y[order[:n]].mean())
    print(f"  Top{k:>4.0%}: {hit:.4f}  lift {hit / base:.2f}×  (n={n:,})")
print("阈值操作点：")
for thr in (0.5, round(2 * base, 3)):
    p = score >= thr
    print(f"  thr={thr}: 触达 {p.mean():.4f} 召回 {float((p & (y == 1)).sum() / y.sum()):.4f} "
          f"精确率 {float(y[p].mean()) if p.any() else 0:.4f}")
# 预算约束下的最优操作点（Top-K 覆盖率）
print("按触达比例配置（业务可用口径）：")
for share in (0.05, 0.10, 0.20, 0.30):
    n = int(len(y) * share)
    hit = float(y[order[:n]].mean())
    rec = float(y[order[:n]].sum() / y.sum())
    print(f"  触达 {share:>4.0%}: 名单精确率 {hit:.4f}  lift {hit / base:.2f}×  召回 {rec:.4f}")
