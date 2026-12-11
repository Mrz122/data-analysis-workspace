# -*- coding: utf-8 -*-
"""计时对照：v4 全量 301 维 × 默认参数 五折 CV（对照 RFE 缩维 15~24s，把「约减半」从估计变成实测）
运行：python 13_timing_baseline.py  产出：../output/timing_baseline.txt
"""
import importlib.util
import os
import time

import pandas as pd

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
KEY, TARGET, N_RECENT = "SK_ID_CURR", "TARGET", 5000

_spec = importlib.util.spec_from_file_location(
    "hc_eval", os.path.join(_here, "05_eval_feature_batches.py"))
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)
_spec9 = importlib.util.spec_from_file_location(
    "hc_opt", os.path.join(_here, "09_optuna_lgbm.py"))
hc9 = importlib.util.module_from_spec(_spec9)
_spec9.loader.exec_module(hc9)

df = hc.preprocess(pd.read_csv(os.path.join(_root, "output", "wide_table_v4.csv")))
recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
eval_idx = df.index.difference(recent)
X = df.loc[eval_idx].drop(columns=[TARGET, KEY])
yv = df.loc[eval_idx, TARGET].to_numpy()
print(f"[计时] 全量 {X.shape[1]} 维 × 默认参数 × 5 折（2000轮/ES100，折内早停）", flush=True)
t0 = time.time()
oof = hc9.cv_oof(X, yv, hc.PARAMS, 5, 2000, 100)
total = time.time() - t0
from sklearn.metrics import roc_auc_score
auc = roc_auc_score(yv, oof)
lines = [f"全量 301 维 × 默认参数：总耗时 {total:.1f}s，单折均值 {total/5:.1f}s，"
         f"OOF AUC {auc:.5f}",
         "（对照：RFE 缩维 72~170 维/折，单折 15~24s —— 07 号实验实测）"]
print("\n".join(lines))
with open(os.path.join(_root, "output", "timing_baseline.txt"), "w",
          encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
