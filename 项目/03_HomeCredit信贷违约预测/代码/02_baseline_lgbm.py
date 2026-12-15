# -*- coding: utf-8 -*-
# =============================================================================
# 02 基线模型：LightGBM 五折 CV，产出第一个可写入文档的实测 AUC
#
# 输入 output/wide_table.csv（01 产出）；产出五折 OOF AUC + 特征重要性 Top30
# 实测基线（138 维清洗后口径）= 0.77156 —— 文档"0.77156 → 0.78935"的起点
#
# 【审阅版说明】原件为函数结构；此处展开为直线代码，逻辑一致。
# 【协议注】本骨架用"验证折早停"（早期协议，带轻微乐观偏置）；文档引用的
# 0.77156 一律以 05_eval_feature_batches.py 的折内早停协议为准（绝对值约低
# 0.0003~0.0006，不影响任何批次结论的方向）。详见 07_全链路审计与评估协议修正.md
# =============================================================================
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

# ---------- 0. 路径与常量 ----------
TARGET = "TARGET"
KEY = "SK_ID_CURR"

HERE = os.path.dirname(os.path.abspath(__file__))
WIDE_PATH = os.path.join(HERE, "output", "wide_table.csv")
OUT_DIR = os.path.join(HERE, "output")

# ---------- 1. 读宽表 + 最小预处理 ----------
df = pd.read_csv(WIDE_PATH)

# 哨兵处理已在 00/01 完成；老版本宽表可能没做，这里加 guard 防重复覆盖
# （不加 guard 的话，重复运行会把 ANOM 标记列清成全 0）
if "DAYS_EMPLOYED" in df.columns and "DAYS_EMPLOYED_ANOM" not in df.columns:
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df.loc[df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan

# 类别列转 category：LightGBM 原生支持类别特征，不需要 one-hot
for c in df.select_dtypes(include="object").columns:
    df[c] = df[c].astype("category")

y = df[TARGET]
X = df.drop(columns=[TARGET, KEY])     # 主键不进模型
print(f"训练数据: {len(df):,} 行 x {X.shape[1]} 维, 违约率 {y.mean():.2%}")

# ---------- 2. LightGBM 参数（默认量级，先立基线再谈调优） ----------
params = dict(objective="binary", metric="auc", learning_rate=0.05,
              num_leaves=31, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, min_data_in_leaf=100, verbose=-1, seed=42)

# ---------- 3. 五折分层 CV：每折预测自己的留出段，拼成 OOF ----------
# OOF（out-of-fold）= 每个样本只在"没见过它"的模型下被预测一次，可以公平算整体 AUC
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)   # 分层：每折违约率一致
oof = np.zeros(len(df))
for fold, (tr, va) in enumerate(skf.split(X, y), 1):
    model = lgb.train(params, lgb.Dataset(X.iloc[tr], y.iloc[tr]),
                      num_boost_round=2000,
                      valid_sets=[lgb.Dataset(X.iloc[va], y.iloc[va])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[va] = model.predict(X.iloc[va], num_iteration=model.best_iteration)
    print(f"fold {fold}: AUC = {roc_auc_score(y.iloc[va], oof[va]):.5f}")

auc = roc_auc_score(y, oof)
print(f"五折 OOF AUC = {auc:.5f}  ← 实测后才可写入结论条目")

# ---------- 4. 特征重要性 Top30 落盘（后续特征工程的方向依据） ----------
imp = (pd.Series(model.feature_importance("gain"), index=X.columns)
       .sort_values(ascending=False).head(30))
imp.to_csv(os.path.join(OUT_DIR, "feature_importance_top30.csv"),
           header=["gain"], encoding="utf-8-sig")
print("特征重要性 Top30 -> feature_importance_top30.csv")
