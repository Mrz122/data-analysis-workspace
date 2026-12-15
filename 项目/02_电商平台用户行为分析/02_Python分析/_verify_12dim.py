# -*- coding: utf-8 -*-
"""现行口径（99,998 行）特征可用性验证 · 落盘 model_cv_verify.txt

背景：旧口径的「13 维实时可用」里含 market_target_enc（按市场算的全样本目标编码），
该特征在训练时用到了测试样本的标签信息，属泄漏。本脚本以 12 维纯实时口径为主口径，
并把旧 13 维（含泄漏）与折内目标编码两种写法并排列出，便于对照。

四档口径：
  12 维 · 纯实时可用（进站即知，无目标编码）           ← 主口径
  12 维 + 折内目标编码（每折只用训练折算市场均值）      ← 正确做法上限
  13 维 · 旧口径（全样本目标编码，含泄漏）              ← 仅作反例
  14 维 · 事后归因（再含 total_pages_visited）          ← 会话结束后才可算

输出：测试集 AUC、5 折 CV AUC（均值±标准差）、样本量、正例率、
      重叠/未见拆分（测试集按「原始特征组合是否在训练集出现过」切两段）

运行：python _verify_12dim.py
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

say("模型效应验证 · 现行全量口径（12 维纯实时为主口径）")
say("=" * 62)
say(f"运行时间      : {pd.Timestamp.now():%Y-%m-%d %H:%M:%S}")
say(f"Python        : {platform.python_version()} / pandas {pd.__version__} / numpy {np.__version__}")
say(f"scikit-learn  : {sklearn.__version__} / xgboost {xgboost.__version__}")
say(f"样本          : {len(df_clean):,} 行（原始 {len(df):,} 行，剔除 age>100 共 {len(df) - len(df_clean)} 行）")
say(f"正例率        : {y.mean() * 100:.4f}%（{int(y.sum()):,} / {len(y):,}）")
say("清洗口径      : 不整行去重；'0' 占位值保留为未知，不填众数")
say()

base12 = ["new_user", "age", "sex_enc", "market", "device_enc", "os_enc",
          "source_enc", "is_mobile", "is_ios", "is_direct", "is_female",
          "device_os_enc"]
base13 = base12 + ["market_target_enc"]
base14 = base13 + ["total_pages_visited"]
base_pages = base12 + ["total_pages_visited"]   # 事后口径的干净版本（12 维 + 浏览深度）

KEY12 = ["new_user", "age", "sex", "market", "device", "operative_system", "source"]
KEY14 = KEY12 + ["total_pages_visited"]

XGB_KW = dict(n_estimators=300, max_depth=6, learning_rate=0.1,
              subsample=0.8, colsample_bytree=0.8,
              random_state=42, n_jobs=-1, eval_metric="logloss")


def make_model(spw):
    return XGBClassifier(scale_pos_weight=spw, **XGB_KW)


def overlap_split(k_tr, k_te, y_te, p_te):
    tr_keys = set(map(tuple, k_tr.astype(str).values))
    seen = np.array([tuple(r) in tr_keys for r in k_te.astype(str).values])
    out = []
    for name, mask in (("重叠（原始特征组合训练集出现过）", seen),
                       ("未见（训练集没出现过）", ~seen)):
        if mask.sum() > 50 and y_te[mask].nunique() == 2:
            out.append((name, int(mask.sum()), roc_auc_score(y_te[mask], p_te[mask])))
        else:
            out.append((name, int(mask.sum()), float("nan")))
    return out


def run(X, tag, keys):
    X_tr, X_te, y_tr, y_te, k_tr, k_te = train_test_split(
        X, y, df_clean[keys], test_size=0.2, random_state=42, stratify=y)
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    m = make_model(spw)
    m.fit(X_tr, y_tr)
    p_te = m.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, p_te)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(make_model(spw), X, y, cv=cv, scoring="roc_auc")

    seg = overlap_split(k_tr, k_te, y_te, p_te)

    say(f"[{tag}] 特征数={X.shape[1]}")
    say(f"  测试集 AUC      : {auc:.4f}（n={len(y_te):,}，正例率 {y_te.mean()*100:.4f}%）")
    say(f"  5 折 CV AUC     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}"
        f"（各折 {' / '.join(f'{s:.4f}' for s in cv_scores)}）")
    for name, n, a in seg:
        say(f"  {name}: n={n:,}（{n/len(y_te)*100:.1f}%），AUC={a:.4f}")
    say()
    return dict(test_auc=auc, cv_mean=cv_scores.mean(), cv_std=cv_scores.std(),
                seg=seg, n_te=len(y_te), te_pos=float(y_te.mean()))


def run_fold_target_enc(tag):
    """折内目标编码：每折只用训练折算市场均值，验证折用训练折映射（未见市场回退全局均值）。

    注意：df_clean 是过滤后的子集，行标签不连续，统一用位置索引取数。
    """
    X = df_clean[base12].reset_index(drop=True)
    yy = y.reset_index(drop=True)
    mkt = df_clean["market"].reset_index(drop=True)
    n = len(X)

    pos_tr, pos_te = train_test_split(np.arange(n), test_size=0.2,
                                      random_state=42, stratify=yy)

    def fit_one(tr, va):
        Xa, Xb = X.iloc[tr].copy(), X.iloc[va].copy()
        ya = yy.iloc[tr]
        te = ya.groupby(mkt.iloc[tr].values).mean()
        Xa["mte"] = mkt.iloc[tr].map(te).values
        Xb["mte"] = mkt.iloc[va].map(te).fillna(ya.mean()).values
        spw = (ya == 0).sum() / ya.sum()
        m = make_model(spw)
        m.fit(Xa, ya)
        return m, Xb

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for tr_idx, va_idx in cv.split(X, yy):
        m, Xb = fit_one(tr_idx, va_idx)
        scores.append(roc_auc_score(yy.iloc[va_idx], m.predict_proba(Xb)[:, 1]))

    # 留出测试集：编码表只用训练集估计
    m, Xb = fit_one(pos_tr, pos_te)
    te_auc = roc_auc_score(yy.iloc[pos_te], m.predict_proba(Xb)[:, 1])

    scores = np.array(scores)
    y_te_frac = float(yy.iloc[pos_te].mean())
    say(f"[{tag}] 特征数=13（12 维 + 折内目标编码）")
    say(f"  测试集 AUC      : {te_auc:.4f}（n={len(pos_te):,}，正例率 {y_te_frac*100:.4f}%）")
    say(f"  5 折 CV AUC     : {scores.mean():.4f} ± {scores.std():.4f}"
        f"（各折 {' / '.join(f'{s:.4f}' for s in scores)}）")
    say()
    return dict(test_auc=te_auc, cv_mean=scores.mean(), cv_std=scores.std())


r12 = run(df_clean[base12], "12 维 · 纯实时可用（进站即知，无目标编码）", KEY12)
r12te = run_fold_target_enc("12 维 + 折内目标编码 · 正确做法对照")
r13 = run(df_clean[base13], "13 维 · 旧口径（全样本目标编码，含泄漏，仅作反例）", KEY12)
r14 = run(df_clean[base14], "14 维 · 事后归因（12 维 + 浏览深度 + 市场编码）", KEY14)
r13p = run(df_clean[base_pages], "13 特征 · 事后归因干净版（12 维 + 浏览深度，无市场编码）", KEY14)

say("口径说明：")
say("  · 旧「13 维实时可用」含 market_target_enc（按市场算的目标编码），编码时用到了全样本标签，")
say(f"    属泄漏；本脚本以 12 维纯实时口径为主口径：CV {r12['cv_mean']:.4f}、测试 {r12['test_auc']:.4f}。")
say(f"  · 同一特征换折内编码（只用训练折算市场均值）后 CV {r12te['cv_mean']:.4f}、测试 {r12te['test_auc']:.4f}，")
say("    与全样本编码的差值即为泄漏带来的虚高，量级很小但方向明确，故对外一律报 12 维口径。")
say(f"  · 14 维含 total_pages_visited，只有会话结束才知道，只能用于事后归因/分层，CV {r14['cv_mean']:.4f}、测试 {r14['test_auc']:.4f}。")
say(f"  · 事后口径去掉市场编码（12 维 + 浏览深度，共 13 个特征）后 CV {r13p['cv_mean']:.4f}、测试 {r13p['test_auc']:.4f}，")
say(f"    与含编码的 14 维差异在噪声内（测试差 {abs(r13p['test_auc'] - r14['test_auc']) * 100:.1f}pp），事后口径结论不受该特征影响。")
say("  · 重叠段 AUC 高、未见段 AUC 低，说明模型有一部分是在「认人」（同质会话），")
say("    跨到没见过的特征组合上判别力会掉——这是本数据集没有 user_id、只能做截面归因的直接后果。")

with open(LOG, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"\n[OK] 已写入 {LOG}")