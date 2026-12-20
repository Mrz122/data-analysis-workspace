# -*- coding: utf-8 -*-
"""S5 探索性建模（P2，仅作附页，不进入主结论）：

A. 多杯记录识别分类（目标是否多杯；禁止使用数量、金额作为特征）
B. 有效门店日销售预测（门店 × 日期，滞后/滚动特征）

输出：out/05_探索建模.json、out/lists/多杯识别_模型对比.csv、门店日销预测_模型对比.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, mean_absolute_error, precision_score, recall_score,
                             roc_auc_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import silhouette_score  # noqa: F401  (保持依赖显式)

warnings.filterwarnings("ignore")

import lightgbm as lgb  # noqa: E402
import xgboost as xgb  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))

from paths import DWD_PARQUET, OUT, SEED  # noqa: E402
from util import load_json, save_json  # noqa: E402

LISTS = OUT / "lists"
dwd = pd.read_parquet(DWD_PARQUET)
dwd["sale_date"] = dwd["sale_date"].astype(str)
dim_date = pd.read_parquet(DWD_PARQUET.parent / "dim_date.parquet")
rng = np.random.default_rng(SEED)


def r(x, n=4):
    return None if x is None else round(float(x), n)


# =====================================================================
# A. 多杯记录识别分类
# =====================================================================
def ece_score(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    pts = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi if i < bins - 1 else p <= hi)
        if m.sum() == 0:
            pts.append({"bin_low": r(lo, 2), "bin_high": r(hi, 2), "n": 0, "mean_pred": None, "mean_obs": None})
            continue
        ece += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
        pts.append({"bin_low": r(lo, 2), "bin_high": r(hi, 2), "n": int(m.sum()),
                    "mean_pred": r(p[m].mean(), 4), "mean_obs": r(y[m].mean(), 4)})
    return float(ece), pts


def cls_metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    top_n = max(1, int(len(p) * 0.10))
    prev = y.mean()
    ece, pts = ece_score(y, p)
    if len(np.unique(p)) <= 1:
        top_prec = top_rec = top_lift = None
    else:
        order = np.argsort(-p, kind="stable")[:top_n]
        top_prec = r(y[order].mean(), 4)
        top_rec = r(y[order].sum() / y.sum(), 4)
        top_lift = r(y[order].mean() / prev, 3)
    return {
        "n": int(len(y)), "prevalence": r(prev, 4),
        "roc_auc": r(roc_auc_score(y, p), 4), "pr_auc": r(average_precision_score(y, p), 4),
        "brier": r(brier_score_loss(y, p), 4), "ece_10bin": r(ece, 4),
        "precision_at_0.5": r(precision_score(y, yhat, zero_division=0), 4),
        "recall_at_0.5": r(recall_score(y, yhat, zero_division=0), 4),
        "f1_at_0.5": r(f1_score(y, yhat, zero_division=0), 4),
        "accuracy_at_0.5": r(accuracy_score(y, yhat), 4),
        "top10pct_precision": top_prec,
        "top10pct_recall": top_rec,
        "top10pct_lift": top_lift,
        "calibration_bins": pts,
    }


df = dwd.copy()
df["label"] = df["is_multi"].astype(int)
df["period"] = pd.Categorical(df["period"], categories=["凌晨", "上午", "午间", "下午", "晚间", "深夜"])
df["weekday"] = df["weekday"].astype(int)
df["is_weekend_i"] = df["is_weekend"].astype(int)
df["is_holiday_i"] = df["is_holiday"].astype(int)
df["month_num"] = df["month_num"].astype(int)

cat_cols = ["store_name", "product_name", "channel", "period"]
num_cols = ["month_num", "weekday", "hour", "is_weekend_i", "is_holiday_i"]
feat_cols = cat_cols + num_cols

train = df[df["month_num"] <= 8].reset_index(drop=True)
valid = df[df["month_num"].isin([9, 10])].reset_index(drop=True)
test = df[df["month_num"] >= 11].reset_index(drop=True)

Xtr, ytr = train[feat_cols], train["label"].values
Xva, yva = valid[feat_cols], valid["label"].values
Xte, yte = test[feat_cols], test["label"].values

cls_results = []
preds_store = {}


def add_cls(name, p_va, p_te, notes=""):
    preds_store[name] = {"valid": p_va, "test": p_te}
    m_va = cls_metrics(yva, p_va)
    m_te = cls_metrics(yte, p_te)
    cls_results.append({"model": name, "notes": notes, "valid": m_va, "test": m_te})
    print(f"[cls] {name}: valid PR-AUC {m_va['pr_auc']} ROC-AUC {m_va['roc_auc']} Brier {m_va['brier']} | "
          f"test PR-AUC {m_te['pr_auc']} ROC-AUC {m_te['roc_auc']} Brier {m_te['brier']}")


# A1 多数类基线
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(Xtr[num_cols], ytr)
p_va = dummy.predict_proba(Xva[num_cols])[:, 1]
p_te = dummy.predict_proba(Xte[num_cols])[:, 1]
add_cls("多数类基线", p_va, p_te, "始终预测训练集多数类概率（= 训练期多杯占比）")

# 预处理：独热 + 标准化
pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
    ("num", StandardScaler(), num_cols),
])
pre.fit(Xtr)
Xtr_ohe = pre.transform(Xtr)
Xva_ohe = pre.transform(Xva)
Xte_ohe = pre.transform(Xte)

# A2 逻辑回归（class_weight=balanced）
lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
lr.fit(Xtr_ohe, ytr)
p_va = lr.predict_proba(Xva_ohe)[:, 1]
p_te = lr.predict_proba(Xte_ohe)[:, 1]
add_cls("逻辑回归（class_weight=balanced）", p_va, p_te, "独热编码 + 标准化；max_iter=2000")


# A3 SMOTE + 逻辑回归（仅训练折内过采样，验证/测试保持原始分布）
def smote_binary(X, y, k=5, seed=SEED):
    rng_s = np.random.default_rng(seed)
    Xd = X.toarray() if sparse.issparse(X) else np.asarray(X, dtype=float)
    Xmin = Xd[y == 1]
    n_pos = len(Xmin)
    n_neg = int((y == 0).sum())
    need = n_neg - n_pos
    nn = NearestNeighbors(n_neighbors=min(k + 1, n_pos)).fit(Xmin)
    base_idx = rng_s.integers(0, n_pos, need)
    _, nbrs = nn.kneighbors(Xmin[base_idx])
    partner_idx = nbrs[np.arange(need), rng_s.integers(1, nbrs.shape[1], need)]
    lam = rng_s.random(need)[:, None]
    syn = Xmin[base_idx] + lam * (Xmin[partner_idx] - Xmin[base_idx])
    X_new = np.vstack([Xd, syn])
    y_new = np.concatenate([y, np.ones(need, dtype=int)])
    return sparse.csr_matrix(X_new), y_new


X_sm, y_sm = smote_binary(Xtr_ohe, ytr, k=5, seed=SEED)
lr_sm = LogisticRegression(max_iter=2000, random_state=SEED)
lr_sm.fit(X_sm, y_sm)
p_va = lr_sm.predict_proba(Xva_ohe)[:, 1]
p_te = lr_sm.predict_proba(Xte_ohe)[:, 1]
add_cls("逻辑回归 + SMOTE", p_va, p_te,
        f"仅训练折内对少数类插值过采样至 1:1（训练样本 {len(ytr)} → {len(y_sm)}）；验证/测试保持原始分布")

# A4 随机森林（独热输入）
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
rf.fit(Xtr_ohe, ytr)
p_va = rf.predict_proba(Xva_ohe)[:, 1]
p_te = rf.predict_proba(Xte_ohe)[:, 1]
add_cls("随机森林", p_va, p_te, "300 棵树，min_samples_leaf=20，class_weight=balanced_subsample，独热输入")

# A5/A6 LightGBM、XGBoost（类别特征原生处理）
def to_cat_frame(frame):
    out = frame.copy()
    for c in cat_cols:
        out[c] = out[c].astype("category")
    return out


Xtr_c, Xva_c, Xte_c = to_cat_frame(Xtr), to_cat_frame(Xva), to_cat_frame(Xte)
for c in cat_cols:
    cats = Xtr_c[c].cat.categories
    Xva_c[c] = Xva_c[c].cat.set_categories(cats)
    Xte_c[c] = Xte_c[c].cat.set_categories(cats)

lgb_cls = lgb.LGBMClassifier(
    n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
    class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1,
)
lgb_cls.fit(Xtr_c, ytr, categorical_feature=cat_cols)
p_va = lgb_cls.predict_proba(Xva_c)[:, 1]
p_te = lgb_cls.predict_proba(Xte_c)[:, 1]
add_cls("LightGBM", p_va, p_te, "400 棵树，num_leaves=31，class_weight=balanced，类别特征原生处理")
imp_lgb = pd.DataFrame({"feature": feat_cols, "importance_gain": lgb_cls.booster_.feature_importance(importance_type="gain")}).sort_values("importance_gain", ascending=False)

scale_pos = float((ytr == 0).sum() / (ytr == 1).sum())
xgb_cls = xgb.XGBClassifier(
    n_estimators=400, learning_rate=0.05, max_depth=5, min_child_weight=20,
    subsample=0.8, colsample_bytree=0.9, reg_lambda=1.0, scale_pos_weight=scale_pos,
    tree_method="hist", enable_categorical=True, random_state=SEED, n_jobs=-1,
    eval_metric="logloss",
)
xgb_cls.fit(Xtr_c, ytr)
p_va = xgb_cls.predict_proba(Xva_c)[:, 1]
p_te = xgb_cls.predict_proba(Xte_c)[:, 1]
add_cls("XGBoost", p_va, p_te, f"400 棵树，max_depth=5，scale_pos_weight={scale_pos:.2f}，enable_categorical=True")
imp_xgb = pd.DataFrame({"feature": feat_cols, "importance_gain": xgb_cls.feature_importances_}).sort_values("importance_gain", ascending=False)

# 选择最优模型：以验证集 PR-AUC 为主（不平衡场景），测试集只做最终报告
best_cls = max(cls_results, key=lambda x: x["valid"]["pr_auc"])
base_cls = next(x for x in cls_results if x["model"] == "多数类基线")

cls_table = pd.DataFrame([{
    "model": c["model"], "notes": c["notes"],
    "valid_pr_auc": c["valid"]["pr_auc"], "valid_roc_auc": c["valid"]["roc_auc"], "valid_brier": c["valid"]["brier"],
    "test_pr_auc": c["test"]["pr_auc"], "test_roc_auc": c["test"]["roc_auc"], "test_brier": c["test"]["brier"],
    "test_precision_0.5": c["test"]["precision_at_0.5"], "test_recall_0.5": c["test"]["recall_at_0.5"],
    "test_top10pct_precision": c["test"]["top10pct_precision"], "test_top10pct_lift": c["test"]["top10pct_lift"],
} for c in cls_results])
cls_table.to_csv(LISTS / "多杯识别_模型对比.csv", index=False, encoding="utf-8-sig")

_best_test_cls = max(cls_results, key=lambda x: x["test"]["pr_auc"])
classification_out = {
    "task": "多杯记录识别（是否多杯 = 销售数量 ≥ 2）",
    "target": "is_multi（多杯 = 1）",
    "features": {"categorical": cat_cols, "numeric": num_cols,
                 "forbidden": "禁止使用销售数量、销售金额、成交价及任何由其派生的特征，避免目标泄露"},
    "split": {"train": "2025-01 至 2025-08", "valid": "2025-09 至 2025-10", "test": "2025-11 至 2025-12",
              "rule": "按时间切分，不打乱"},
    "split_sizes": {
        "train": {"n": int(len(ytr)), "multi_rate": r(ytr.mean(), 4)},
        "valid": {"n": int(len(yva)), "multi_rate": r(yva.mean(), 4)},
        "test": {"n": int(len(yte)), "multi_rate": r(yte.mean(), 4)},
    },
    "models": cls_results,
    "best_by_valid_pr_auc": best_cls["model"],
    "test_best_pr_auc": {"model": _best_test_cls["model"], "pr_auc": _best_test_cls["test"]["pr_auc"]},
    "selection_caveat": "模型按验证集 PR-AUC 选择；测试集上 RF/LightGBM 的 PR-AUC 与 XGBoost 接近且略高，差异小，不改变“弱区分力”的总体判断，不宣称所选模型测试最优。",
    "gain_vs_baseline_test": {
        "pr_auc_diff": r(best_cls["test"]["pr_auc"] - base_cls["test"]["pr_auc"], 4),
        "roc_auc_diff": r(best_cls["test"]["roc_auc"] - base_cls["test"]["roc_auc"], 4),
        "brier_diff": r(best_cls["test"]["brier"] - base_cls["test"]["brier"], 4),
    },
    "feature_importance_lgbm_top10": imp_lgb.head(10).round(2).to_dict("records"),
    "feature_importance_xgb_top10": imp_xgb.head(10).round(4).to_dict("records"),
    "notes": "分类模型仅作探索性附页；概率不等于因果，不用于定价、促销或运营决策。"
             "SMOTE 仅用于训练集内部对照；验证/测试按原始分布评价。",
}

# =====================================================================
# B. 有效门店日销售预测
# =====================================================================
valid_stores = sorted(dwd.loc[dwd["is_valid_store"], "store_name"].unique())
dates = sorted(dwd["sale_date"].unique())
grid = pd.MultiIndex.from_product([valid_stores, dates], names=["store_name", "sale_date"]).to_frame(index=False)
daily = dwd[dwd["is_valid_store"]].groupby(["store_name", "sale_date"])["amount"].sum().reset_index()
g = grid.merge(daily, on=["store_name", "sale_date"], how="left")
g["amount"] = g["amount"].fillna(0.0)
cal = dim_date[["sale_date", "weekday", "is_weekend", "is_holiday", "is_makeup"]].copy()
g = g.merge(cal, on="sale_date", how="left")
g["sale_dt"] = pd.to_datetime(g["sale_date"])
g["month"] = g["sale_dt"].dt.month
g["day"] = g["sale_dt"].dt.day
g["day_of_year"] = g["sale_dt"].dt.dayofyear
g["is_weekend_i"] = g["is_weekend"].astype(int)
g["is_holiday_i"] = g["is_holiday"].astype(int)
g["is_makeup_i"] = g["is_makeup"].astype(int)
g = g.sort_values(["store_name", "sale_date"]).reset_index(drop=True)

grp = g.groupby("store_name")["amount"]
g["lag_1"] = grp.shift(1)
g["lag_7"] = grp.shift(7)
g["lag_14"] = grp.shift(14)
g["lag_28"] = grp.shift(28)
g["ma_7"] = grp.transform(lambda s: s.shift(1).rolling(7).mean())
g["ma_28"] = grp.transform(lambda s: s.shift(1).rolling(28).mean())
g["ma_7_std"] = grp.transform(lambda s: s.shift(1).rolling(7).std())

zero_share_before = float((g["amount"] == 0).mean())
g_model = g.dropna(subset=["lag_28", "ma_28", "ma_7_std"]).reset_index(drop=True)

fc_cols = ["store_name", "weekday", "month", "day", "day_of_year", "is_weekend_i", "is_holiday_i", "is_makeup_i",
           "lag_1", "lag_7", "lag_14", "lag_28", "ma_7", "ma_28", "ma_7_std"]
tr = g_model[g_model["sale_date"] <= "2025-09-30"].reset_index(drop=True)
va = g_model[(g_model["sale_date"] >= "2025-10-01") & (g_model["sale_date"] <= "2025-10-31")].reset_index(drop=True)
te = g_model[g_model["sale_date"] >= "2025-11-01"].reset_index(drop=True)


def wape_mae_bias(y, yhat):
    y = np.asarray(y, dtype=float)
    yhat = np.clip(np.asarray(yhat, dtype=float), 0, None)
    return {
        "n": int(len(y)), "y_sum": r(y.sum(), 2), "pred_sum": r(yhat.sum(), 2),
        "wape": r(np.abs(y - yhat).sum() / y.sum(), 4),
        "mae": r(np.abs(y - yhat).mean(), 4),
        "rmse": r(np.sqrt(((y - yhat) ** 2).mean()), 4),
        "bias": r((yhat.sum() - y.sum()) / y.sum(), 4),
        "zero_actual_share": r((y == 0).mean(), 4),
    }


fc_results = []


def add_fc(name, p_va, p_te, notes):
    p_va = np.clip(np.asarray(p_va, dtype=float), 0, None)
    p_te = np.clip(np.asarray(p_te, dtype=float), 0, None)
    fc_results.append({"model": name, "notes": notes, "valid": wape_mae_bias(va["amount"], p_va), "test": wape_mae_bias(te["amount"], p_te)})
    print(f"[fc] {name}: valid WAPE {fc_results[-1]['valid']['wape']} MAE {fc_results[-1]['valid']['mae']} bias {fc_results[-1]['valid']['bias']} | "
          f"test WAPE {fc_results[-1]['test']['wape']} MAE {fc_results[-1]['test']['mae']} bias {fc_results[-1]['test']['bias']}")


add_fc("基线：上周同日", va["lag_7"].values, te["lag_7"].values, "预测值 = 7 天前同星期几的销售金额")
add_fc("基线：前 7 日移动平均", va["ma_7"].values, te["ma_7"].values, "预测值 = 前 1–7 日（不含当日）移动平均")
add_fc("基线：前 28 日移动平均", va["ma_28"].values, te["ma_28"].values, "预测值 = 前 1–28 日（不含当日）移动平均")

Xtr_f = tr[fc_cols].copy()
Xva_f = va[fc_cols].copy()
Xte_f = te[fc_cols].copy()
for d in (Xtr_f, Xva_f, Xte_f):
    d["store_name"] = d["store_name"].astype("category")
cats = Xtr_f["store_name"].cat.categories
Xva_f["store_name"] = Xva_f["store_name"].cat.set_categories(cats)
Xte_f["store_name"] = Xte_f["store_name"].cat.set_categories(cats)
ytr_f, yva_f, yte_f = tr["amount"].values, va["amount"].values, te["amount"].values

lgb_reg = lgb.LGBMRegressor(
    objective="regression_l1", n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
    random_state=SEED, n_jobs=-1, verbose=-1,
)
lgb_reg.fit(Xtr_f, ytr_f, categorical_feature=["store_name"])
add_fc("LightGBM 回归（L1）", lgb_reg.predict(Xva_f), lgb_reg.predict(Xte_f), "700 棵树，learning_rate=0.03，objective=regression_l1，门店为类别特征")
imp_reg = pd.DataFrame({"feature": fc_cols, "importance_gain": lgb_reg.booster_.feature_importance(importance_type="gain")}).sort_values("importance_gain", ascending=False)

xgb_reg = xgb.XGBRegressor(
    objective="reg:absoluteerror", n_estimators=700, learning_rate=0.03, max_depth=6, min_child_weight=20,
    subsample=0.8, colsample_bytree=0.9, reg_lambda=1.0,
    tree_method="hist", enable_categorical=True, random_state=SEED, n_jobs=-1,
)
xgb_reg.fit(Xtr_f, ytr_f)
add_fc("XGBoost 回归（L1）", xgb_reg.predict(Xva_f), xgb_reg.predict(Xte_f), "700 棵树，max_depth=6，objective=reg:absoluteerror，enable_categorical=True")

fc_table = pd.DataFrame([{
    "model": c["model"], "notes": c["notes"],
    "valid_wape": c["valid"]["wape"], "valid_mae": c["valid"]["mae"], "valid_bias": c["valid"]["bias"],
    "test_wape": c["test"]["wape"], "test_mae": c["test"]["mae"], "test_bias": c["test"]["bias"],
} for c in fc_results])
fc_table.to_csv(LISTS / "门店日销预测_模型对比.csv", index=False, encoding="utf-8-sig")

best_fc = min(fc_results, key=lambda x: x["valid"]["wape"])
base_fc = fc_results[0]
best_base_fc = min(fc_results[:3], key=lambda x: x["valid"]["wape"])
forecast_out = {
    "task": "有效门店日销售预测（门店 × 日期，金额）",
    "sample": {
        "stores": len(valid_stores), "dates": len(dates), "grid_rows": int(len(g)),
        "missing_days_filled_zero": int(len(g) - len(daily)),
        "missing_day_share": r((len(g) - len(daily)) / len(g), 4),
        "zero_amount_share_in_grid": r(zero_share_before, 4),
        "note": "有效门店（活跃天数 ≥ 90 天）范围内，缺失日期按 0 销售补齐（假设：无记录日 = 当日无销售）；该假设会低估采集稀疏门店的日均水平，结论仅作探索。",
    },
    "features": ["store_name（类别）", "weekday", "month", "day", "day_of_year", "is_weekend", "is_holiday", "is_makeup",
                 "lag_1", "lag_7", "lag_14", "lag_28", "ma_7（前 7 日均值）", "ma_28（前 28 日均值）", "ma_7_std（前 7 日标准差）"],
    "split": {"train": "2025-01-29 至 2025-09-30（前 28 日仅用于构造滞后特征）",
              "valid": "2025-10-01 至 2025-10-31", "test": "2025-11-01 至 2025-12-31",
              "rows": {"train": int(len(tr)), "valid": int(len(va)), "test": int(len(te))}},
    "metrics_definition": {"wape": "Σ|实际−预测| / Σ实际", "mae": "Σ|实际−预测| / n", "bias": "(Σ预测−Σ实际) / Σ实际（正为高估）"},
    "models": fc_results,
    "best_by_valid_wape": best_fc["model"],
    "gain_vs_baseline_test": {
        "baseline": base_fc["model"],
        "wape_diff": r(best_fc["test"]["wape"] - base_fc["test"]["wape"], 4),
        "wape_relative_change": r(best_fc["test"]["wape"] / base_fc["test"]["wape"] - 1, 4),
        "mae_diff": r(best_fc["test"]["mae"] - base_fc["test"]["mae"], 4),
    },
    "gain_vs_best_naive_test": {
        "baseline": best_base_fc["model"],
        "wape_diff": r(best_fc["test"]["wape"] - best_base_fc["test"]["wape"], 4),
        "wape_relative_change": r(best_fc["test"]["wape"] / best_base_fc["test"]["wape"] - 1, 4),
    },
    "feature_importance_lgbm_top10": imp_reg.head(10).round(2).to_dict("records"),
    "notes": "预测为探索性附页，不进入经营主结论；若 WAPE 未稳定优于基线，则只报告无显著增益。",
    "caveats": [
        "缺失门店日按 0 销售补齐（约 17.5% 网格），而缺失日期是停业、无销售还是未采集尚未确认，0 填充可能低估实际日均。",
        "仅做一步预测，并使用真实滞后值（lag/移动平均来自实际历史），属于教学式基线，不构成可上线的滚动预测系统。",
        "所选 LightGBM 测试集存在约 −9.8% 低估偏差；WAPE 相比 28 日移动平均仅改善约 12.5%，价值有限。",
    ],
}

save_json({"classification": classification_out, "forecasting": forecast_out}, OUT / "05_探索建模.json")

print("cls split sizes", classification_out["split_sizes"])
print("cls best", best_cls["model"], classification_out["gain_vs_baseline_test"])
print("cls table"); print(cls_table.to_string())
print("cls lgbm importance top", imp_lgb.head(8).to_dict("records"))
print("fc split", len(tr), len(va), len(te), "missing fill", forecast_out["sample"]["missing_days_filled_zero"], forecast_out["sample"]["missing_day_share"])
print("fc best", best_fc["model"], forecast_out["gain_vs_baseline_test"])
print("fc table"); print(fc_table.to_string())
print("fc imp", imp_reg.head(8).to_dict("records"))