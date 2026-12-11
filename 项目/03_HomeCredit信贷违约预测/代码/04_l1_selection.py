# -*- coding: utf-8 -*-
# =============================================================================
# 04 L1 特征筛选对照（工程简化版，仅留档；最终生产方案改用 07 号折内 RFE）
#
# 思路：用 L1 逻辑回归的稀疏系数当"特征打分器"——在最近 5000 个申请上拟合，
# 系数非零 = 保留该特征；再用 LightGBM 同口径 CV 对比筛选前后的 AUC。
# 防乐观偏置：筛选用最近 5000，评估集 = 其余约 29.7 万，两段完全不重叠。
#
# 【审阅版说明】原件为函数结构且支持 C 值扫描；本审阅版展开为直线代码、
# C 固定 0.1，便于阅读。两点口径说明：
#   1) 严格做法是"折内筛选"（每折只用训练段筛选，验证折不参与）——本脚本
#      用最近 5000 单独筛选是工程简化，且该对照从未正式出数（文档未引用任何 L1 数字）；
#   2) 最终采用的严格方案见 05_特征工程优化\07_rfe_feature_selection.py（折内 RFE）。
# =============================================================================
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

# ---------- 0. 路径与常量 ----------
TARGET = "TARGET"
KEY = "SK_ID_CURR"
N_RECENT = 5000          # 筛选集大小：最近 5000 个申请
C_L1 = 0.1               # L1 正则强度（越小筛得越狠）

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output")
V2_PATH = os.path.join(OUT_DIR, "wide_table_v2.csv")    # 161 维（含窗口特征）
BASE_PATH = os.path.join(OUT_DIR, "wide_table.csv")     # 139 维基线（对照用）

PARAMS = dict(objective="binary", metric="auc", learning_rate=0.05,
              num_leaves=31, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, min_data_in_leaf=100, verbose=-1, seed=42)

# ---------- 1. 读入 v2 宽表 + 预处理（与 02 同一套 guard） ----------
df = pd.read_csv(V2_PATH)
if "DAYS_EMPLOYED" in df.columns and "DAYS_EMPLOYED_ANOM" not in df.columns:
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df.loc[df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan
for c in df.select_dtypes(include="object").columns:
    df[c] = df[c].astype("category")

y = df[TARGET]
X = df.drop(columns=[TARGET, KEY])
cat_cols = X.select_dtypes(include="category").columns.tolist()

# ---------- 2. 划分筛选集 / 评估集 ----------
# DAYS_ID_PUBLISH 为负值天数（证件更新距今天数），越接近 0 越新 → 降序取最近 5000
recent_idx = X.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
eval_idx = X.index.difference(recent_idx)
Xe, ye = X.loc[eval_idx], y.loc[eval_idx]
print(f"筛选子集违约率: {y.loc[recent_idx].mean():.4%} vs 总体 {y.mean():.4%} (n={N_RECENT})")
print(f"评估集: {len(Xe):,} 行（已剔除筛选集，无乐观偏置）")

# ---------- 3. L1 筛选：只在最近 5000 上拟合 ----------
# 数值列做中位数填充 + 标准化（LR 对量纲敏感）；类别列不进 L1，直接留给 LGBM
num = X.select_dtypes(exclude="category")
Xr = num.loc[recent_idx]
Xr = Xr.fillna(Xr.median())                    # 用筛选集自身中位数，不碰评估集（防泄漏）
scaler = StandardScaler().fit(Xr)
lr = LogisticRegression(penalty="l1", C=C_L1, solver="liblinear",
                        max_iter=1000, random_state=42)
lr.fit(scaler.transform(Xr), y.loc[recent_idx])
coefs = pd.Series(lr.coef_[0], index=num.columns)
keep = coefs[coefs != 0].index.tolist()        # 系数非零 = 保留
print(f"L1(C={C_L1}) 保留 {len(keep)}/{num.shape[1]} 个数值特征")

# ---------- 4. 同口径 CV 对比（同一评估集、同一五折划分） ----------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 4a 全特征（161 维，含窗口特征）
oof = np.zeros(len(Xe))
for tr, va in skf.split(Xe, ye):
    m = lgb.train(PARAMS, lgb.Dataset(Xe.iloc[tr], ye.iloc[tr]),
                  num_boost_round=2000,
                  valid_sets=[lgb.Dataset(Xe.iloc[va], ye.iloc[va])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[va] = m.predict(Xe.iloc[va], num_iteration=m.best_iteration)
auc_full = roc_auc_score(ye, oof)
print(f"全特征({Xe.shape[1]}维) 五折 OOF AUC = {auc_full:.5f}")

# 4b L1 筛选后（数值列取 keep 子集，类别列全保留）
Xk = Xe[keep + cat_cols]
oof = np.zeros(len(Xk))
for tr, va in skf.split(Xk, ye):
    m = lgb.train(PARAMS, lgb.Dataset(Xk.iloc[tr], ye.iloc[tr]),
                  num_boost_round=2000,
                  valid_sets=[lgb.Dataset(Xk.iloc[va], ye.iloc[va])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[va] = m.predict(Xk.iloc[va], num_iteration=m.best_iteration)
auc_l1 = roc_auc_score(ye, oof)
print(f"L1筛选({len(keep)}+{len(cat_cols)}维) 五折 OOF AUC = {auc_l1:.5f}"
      f"（较全特征 {auc_l1 - auc_full:+.5f}）")

# 4c 同评估集上的 139 维基线（窗口特征净增益的同口径对照）
auc_base = None
if os.path.exists(BASE_PATH):
    base_df = pd.read_csv(BASE_PATH)
    if "DAYS_EMPLOYED" in base_df.columns and "DAYS_EMPLOYED_ANOM" not in base_df.columns:
        base_df["DAYS_EMPLOYED_ANOM"] = (base_df["DAYS_EMPLOYED"] == 365243).astype(int)
        base_df.loc[base_df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan
    for c in base_df.select_dtypes(include="object").columns:
        base_df[c] = base_df[c].astype("category")
    Xb = base_df.drop(columns=[TARGET, KEY]).loc[eval_idx]
    oof = np.zeros(len(Xb))
    for tr, va in skf.split(Xb, ye):
        m = lgb.train(PARAMS, lgb.Dataset(Xb.iloc[tr], ye.iloc[tr]),
                      num_boost_round=2000,
                      valid_sets=[lgb.Dataset(Xb.iloc[va], ye.iloc[va])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(Xb.iloc[va], num_iteration=m.best_iteration)
    auc_base = roc_auc_score(ye, oof)
    print(f"基线({Xb.shape[1]}维, 同评估集) 五折 OOF AUC = {auc_base:.5f}")

# ---------- 5. 结论落盘 ----------
lines = ["=" * 56,
         f"筛选样本: 最近 {N_RECENT} 个申请 (DAYS_ID_PUBLISH 降序)",
         f"评估样本: {len(Xe):,}（已剔除筛选集，无乐观偏置）",
         "-" * 56,
         f"全特征 AUC: {auc_full:.5f}",
         f"L1(C={C_L1}) 保留 {len(keep)}/{num.shape[1]} 数值特征, AUC {auc_l1:.5f}"
         f"（较全特征 {auc_l1 - auc_full:+.5f}）"]
if auc_base is not None:
    lines.append(f"基线(同评估集) AUC: {auc_base:.5f}（窗口特征净增益 {auc_full - auc_base:+.5f}）")
lines.append("-" * 56)
lines.append("注：L1 用「最近 5000 样本」筛选属工程简化；严格做法是折内筛选，")
lines.append("    最终方案见 07_rfe_feature_selection.py（折内 RFE）。本对照未正式出数。")
report = "\n".join(lines)
print("\n" + report)

os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "l1_auc_comparison.txt"), "w", encoding="utf-8") as f:
    f.write(report)
pd.Series(keep, name="feature").to_csv(
    os.path.join(OUT_DIR, f"l1_features_C{C_L1}.csv"), index=False)
print("-> l1_auc_comparison.txt / l1_features_C0.1.csv")
