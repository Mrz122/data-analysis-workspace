# -*- coding: utf-8 -*-
"""现行口径（99,998 行）模型效应验证 · 落盘 model_cv_verify.txt

两档特征口径：
  13 维（实时可用，去掉会话结束才可知的 total_pages_visited）
  14 维（事后归因，含 total_pages_visited）

输出：
  测试集 AUC、5 折 CV AUC（均值±标准差）、样本量、正例率
  重叠/未见拆分：测试集按“特征组合是否在训练集出现过”切两段分别算 AUC
    —— 用来解释 14 维的高 AUC 有多少来自“见过的人”（重叠），13 维实时口径的诚实上限是多少

运行：python _verify_13dim.py
依赖：pandas / numpy / scikit-learn / xgboost
"""
import os
import sys
import platform
import warnings

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "model_cv_verify.txt")

lines = []
def say(s=""):
    print(s)
    lines.append(s)

df = pd.read_csv(os.path.join(HERE, "用户行为分析.csv"))
df_clean = df[df["age"] <= 100].copy()
df_clean["converted"] = df_clean["confirmation_page"]

le = LabelEncoder()
df_clean["sex_enc"] = le.fit_transform(df_clean["sex"])
df_clean["device_enc"] = le.fit_transform(df_clean["device"])
df_clean["os_enc"] = le.fit_transform(df_clean["operative_system"])
df_clean["source_enc"] = le.fit_transform(df_clean["source"])
df_clean["is_mobile"] = (df_clean["device"] == "mobile").astype(int)
df_clean["is_ios"] = (df_clean["operative_system"] == "iOS").astype(int)
df_clean["is_direct"] = (df_clean["source"] == "Direct").astype(int)
df_clean["is_female"] = (df_clean["sex"] == "Female").astype(int)
df_clean["device_os_enc"] = df_clean["device_enc"] * 10 + df_clean["os_enc"]
df_clean["market_target_enc"] = df_clean.groupby("market")["converted"].transform("mean")

y = df_clean["converted"]

say("模型效应验证 · 现行全量口径")
say("=" * 52)
say(f"运行时间      : {pd.Timestamp.now():%Y-%m-%d %H:%M:%S}")
say(f"Python        : {platform.python_version()} / pandas {pd.__version__} / numpy {np.__version__}")
say(f"scikit-learn  : {sklearn.__version__} / xgboost {xgboost.__version__}")
say(f"样本          : {len(df_clean):,} 行（原始 {len(df):,} 行，剔除 age>100 共 {len(df) - len(df_clean)} 行）")
say(f"正例率        : {y.mean() * 100:.4f}%（{int(y.sum()):,} / {len(y):,}）")
say("清洗口径      : 不整行去重；'0' 占位值保留为未知，不填众数")
say()

base13 = ["new_user", "age", "sex_enc", "market", "device_enc", "os_enc",
          "source_enc", "is_mobile", "is_ios", "is_direct", "is_female",
          "device_os_enc", "market_target_enc"]
base14 = base13 + ["total_pages_visited"]

# 重叠判定用的原始口径键（不用派生编码，避免把 target 编码当身份）
KEY13 = ["new_user", "age", "sex", "market", "device", "operative_system", "source"]
KEY14 = KEY13 + ["total_pages_visited"]


def run(X, tag, keys):
    X_tr, X_te, y_tr, y_te, k_tr, k_te = train_test_split(
        X, y, df_clean[keys], test_size=0.2, random_state=42, stratify=y)
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                      subsample=0.8, colsample_bytree=0.8,
                      scale_pos_weight=spw, random_state=42, n_jobs=-1,
                      eval_metric="logloss")
    m.fit(X_tr, y_tr)
    p_te = m.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, p_te)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                      subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                      random_state=42, n_jobs=-1, eval_metric="logloss"),
        X, y, cv=cv, scoring="roc_auc")

    # 重叠/未见拆分
    tr_keys = set(map(tuple, k_tr.astype(str).values))
    seen = np.array([tuple(r) in tr_keys for r in k_te.astype(str).values])
    seg = []
    for name, mask in (("重叠（特征组合训练集出现过）", seen), ("未见（训练集没出现过）", ~seen)):
        if mask.sum() > 50 and y_te[mask].nunique() == 2:
            seg.append((name, int(mask.sum()), roc_auc_score(y_te[mask], p_te[mask])))
        else:
            seg.append((name, int(mask.sum()), float("nan")))

    say(f"[{tag}] 特征数={X.shape[1]}")
    say(f"  测试集 AUC      : {auc:.4f}（n={len(y_te):,}，正例率 {y_te.mean()*100:.4f}%）")
    say(f"  5 折 CV AUC     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}"
        f"（各折 {' / '.join(f'{s:.4f}' for s in cv_scores)}）")
    for name, n, a in seg:
        say(f"  {name}: n={n:,}（{n/len(y_te)*100:.1f}%），AUC={a:.4f}")
    say()
    return auc, cv_scores.mean(), cv_scores.std()


run(df_clean[base13], "13 维 · 实时可用（进站即知）", KEY13)
run(df_clean[base14], "14 维 · 事后归因（含浏览深度）", KEY14)

say("口径说明：")
say("  · 13 维仍含 market_target_enc（按市场算的目标编码），属全样本编码，严格说带轻微泄漏，")
say("    因此 13 维 AUC 应视为“实时可用口径的上限”，不是纯净的线上可部署值。")
say("  · 14 维含 total_pages_visited，只有会话结束才知道，只能用于事后归因/分层，不能用于进站实时干预。")
say("  · 重叠段 AUC 高、未见段 AUC 低，说明模型有一部分是在“认人”（同质会话），")
say("    跨到没见过的特征组合上判别力会掉——这是本数据集没有 user_id、只能做截面归因的直接后果。")

with open(LOG, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"\n[OK] 已写入 {LOG}")
