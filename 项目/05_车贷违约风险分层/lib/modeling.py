# -*- coding: utf-8 -*-
"""共享建模函数：折内预处理（缺失中位数/标准化/缺失指示/one-hot）、LightGBM 与 Logistic 5 折 OOF。

协议：全数据 199,717 行，分层 5 折（shuffle, seed=42），无时间轴故不做时间切分；
预处理只在训练折 fit，验证折 transform；OOF 概率用于全部指标与阈值分析。
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from paths import SEED, N_FOLDS
from features import CAT_COLS

LGB_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=10.0,
    random_state=SEED,
    verbose=-1,
    n_jobs=4,
)
LR_C = 0.5


def make_folds(y, n_folds=N_FOLDS, seed=SEED):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def lr_pipeline(num_cols, cat_cols, C=LR_C):
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=3000, C=C, solver="lbfgs"))])


def fit_lr_cv(X, y, folds, cat_cols=None):
    cat_cols = cat_cols or [c for c in CAT_COLS if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    oof = np.zeros(len(y))
    fold_auc = []
    from sklearn.metrics import roc_auc_score
    for tr, va in folds:
        pipe = lr_pipeline(num_cols, cat_cols)
        pipe.fit(X.iloc[tr], y[tr])
        p = pipe.predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        fold_auc.append(round(float(roc_auc_score(y[va], p)), 4))
    return oof, fold_auc


def prep_lgb_frame(X):
    Xc = X.copy()
    for c in CAT_COLS:
        if c in Xc.columns:
            Xc[c] = Xc[c].astype("category")
    return Xc


def fit_lgb_cv(X, y, folds, params=None, cat_cols=None, return_fold_models=False, return_gain=False):
    p = dict(LGB_PARAMS)
    if params:
        p.update(params)
    cat_cols = [c for c in (cat_cols or CAT_COLS) if c in X.columns]
    Xc = prep_lgb_frame(X)
    oof = np.zeros(len(y))
    fold_auc = []
    models = []
    gains = []
    from sklearn.metrics import roc_auc_score
    for tr, va in folds:
        m = lgb.LGBMClassifier(**p)
        m.fit(Xc.iloc[tr], y[tr], categorical_feature=cat_cols if cat_cols else "auto")
        pv = m.predict_proba(Xc.iloc[va])[:, 1]
        oof[va] = pv
        fold_auc.append(round(float(roc_auc_score(y[va], pv)), 4))
        if return_fold_models:
            models.append(m)
        if return_gain:
            booster = m.booster_
            gains.append(pd.Series(booster.feature_importance("gain"), index=booster.feature_name()))
    if return_fold_models and return_gain:
        return oof, fold_auc, models, gains
    if return_fold_models:
        return oof, fold_auc, models
    if return_gain:
        return oof, fold_auc, gains
    return oof, fold_auc


def load_features():
    from paths import OUT
    f = pd.read_parquet(OUT / "data" / "features_auto.parquet")
    return f
