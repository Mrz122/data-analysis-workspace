# -*- coding: utf-8 -*-
"""s4 · 建模：LightGBM + 按用户分组的五折交叉验证，含规则基线对照、跨窗外推、大促窗外推与分组增益。

纪律：
- 折按 user_id 分组，同一用户的多个「用户×商家」样本不跨折，避免同用户泄漏；
- 固定 400 轮、学习率 0.03，不做逐折早停，避免验证折参与迭代次数选择；
- 主指标 OOF AUC，辅以 KS 与 Top-10% 提升；跨窗与大促窗只做一次外部确认，不回调任何参数。

输出：out/04_模型评估.json、out/data/oof_W10.parquet
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from metrics import auc_ks, decile_table, topk_table  # noqa: E402
from paths import DATA, MAIN_WINDOW, OUT, PROMO_LABEL  # noqa: E402

CATS = ["age_range", "gender"]
DROP = ["user_id", "seller_id", "key", "label"]
ID_COLS = ["user_id", "seller_id", "key"]

PARAMS = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=63,
              min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, num_threads=0, verbose=-1, seed=42)
ROUNDS = 400


def load(name):
    return pd.read_parquet(os.path.join(DATA, f"feat_{name}.parquet"))


def feature_cols(df):
    return [c for c in df.columns if c not in DROP]


def train_oof(df, feats, groups_col="user_id", n_splits=5, rounds=ROUNDS):
    y = df["label"].to_numpy()
    X = df[feats]
    oof = np.zeros(len(df), dtype=np.float64)
    gkf = GroupKFold(n_splits=n_splits)
    fold_auc, best_iters = [], []
    for k, (tr, va) in enumerate(gkf.split(X, y, groups=df[groups_col].to_numpy()), 1):
        dtr = lgb.Dataset(X.iloc[tr], label=y[tr], categorical_feature=CATS)
        dva = lgb.Dataset(X.iloc[va], label=y[va], categorical_feature=CATS, reference=dtr)
        booster = lgb.train(PARAMS, dtr, num_boost_round=rounds, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[va] = booster.predict(X.iloc[va], num_iteration=booster.best_iteration)
        a, _ = auc_ks(y[va], oof[va])
        fold_auc.append(round(a, 4))
        best_iters.append(booster.best_iteration)
        if k == 1:
            imp = pd.Series(booster.feature_importance("gain"), index=feats).sort_values(ascending=False)
    return oof, fold_auc, best_iters, imp


def fit_full(df, feats, rounds):
    y = df["label"].to_numpy()
    d = lgb.Dataset(df[feats], label=y, categorical_feature=CATS)
    return lgb.train(PARAMS, d, num_boost_round=rounds)


def main():
    res = {}
    df10 = load(MAIN_WINDOW)
    feats = feature_cols(df10)
    y10 = df10["label"].to_numpy()

    oof, fold_auc, iters, imp = train_oof(df10, feats)
    auc10, ks10 = auc_ks(y10, oof)
    tk = topk_table(y10, oof)
    res["main_W10"] = {
        "rows": int(len(df10)), "pos_rate": round(float(y10.mean()), 4),
        "n_features": len(feats), "folds": 5, "rounds_cap": ROUNDS,
        "fold_auc": fold_auc, "best_iter_per_fold": [int(i) for i in iters],
        "oof_auc": round(auc10, 4), "oof_ks": round(ks10, 4),
        "topk": tk, "deciles": decile_table(y10, oof),
        "importance_top15": {k: round(float(v), 1) for k, v in imp.head(15).items()},
    }
    print("W10 OOF AUC", round(auc10, 4), "KS", round(ks10, 4))

    out = df10[ID_COLS + ["label"]].copy()
    out["score"] = oof
    out.to_parquet(os.path.join(DATA, "oof_W10.parquet"), index=False)

    # ---------- 跨窗外推：W_08 / W_09 同协议，互为外推 ----------
    res["rolling"] = {}
    models = {}
    for name in ("W_08", "W_09"):
        d = load(name)
        f = feature_cols(d)
        o, fa, it, _ = train_oof(d, f)
        a, ks = auc_ks(d["label"].to_numpy(), o)
        res["rolling"][name] = {"rows": int(len(d)), "pos_rate": round(float(d["label"].mean()), 4),
                                "fold_auc": fa, "oof_auc": round(a, 4), "oof_ks": round(ks, 4),
                                "topk": topk_table(d["label"].to_numpy(), o)}
        models[name] = fit_full(d, f, int(np.mean(it)))
        print(name, "OOF AUC", round(a, 4))

    # W_09 训练 → W_10 打分（未来一个月的外推确认）
    for src, tgt in (("W_09", "W_10"), ("W_08", "W_09")):
        d = load(tgt)
        p = models[src].predict(d[feats])
        a, ks = auc_ks(d["label"].to_numpy(), p)
        res.setdefault("transfer", {})[f"{src}->{tgt}"] = {
            "auc": round(a, 4), "ks": round(ks, 4),
            "topk": topk_table(d["label"].to_numpy(), p)}
        print(f"{src}->{tgt} AUC", round(a, 4))

    # ---------- 大促窗（11-01~11-12，含双 11）：只用主模型做一次外推 ----------
    lab = pd.read_parquet(os.path.join(DATA, "label_pairs.parquet"))
    promo = set(lab.loc[lab["period"] == "PROMO_1111", "key"].tolist())
    y_promo = df10["key"].isin(promo).to_numpy().astype(np.int8)
    a, ks = auc_ks(y_promo, oof)
    res["promo_1111"] = {"rows": int(len(df10)), "pos_rate": round(float(y_promo.mean()), 4),
                         "auc_oof_score": round(a, 4), "ks": round(ks, 4),
                         "topk": topk_table(y_promo, oof)}
    print("promo AUC", round(a, 4), "pos_rate", round(float(y_promo.mean()), 4))

    # ---------- 分组增益（单折，仅作归因，不参与选型） ----------
    groups = {
        "G1_用户交易": [c for c in feats if c.startswith(("u_buy", "u_first", "u_last", "u_sellers_per"))],
        "G2_关系交易": [c for c in feats if c.startswith("p_") and c.split("_")[1] in
                        ("buy", "first", "last", "span", "weekend", "n", "avg", "share", "vs", "buys")],
        "G3_商家侧": [c for c in feats if c.startswith("s_")],
        "G4_意图侧": [c for c in feats if c in ("p_browse_cnt", "p_cart_cnt", "p_fav_cnt", "p_intent_nobuy",
                                                "p_conv", "p_buy_per_browse",
                                                "p_browse_days", "p_browse_max_day", "p_browse_max_day_cap",
                                                "p_browse_per_day")],
        "G5_活跃度": [c for c in feats if c.startswith(("u_browse", "u_cart", "u_fav", "u_active",
                                                        "u_buy_per", "u_cart_per", "u_fav_per", "u_sellers_per"))],
    }
    gkf = GroupKFold(n_splits=5)
    tr, va = next(iter(gkf.split(df10, y10, groups=df10["user_id"].to_numpy())))
    base_set = list(dict.fromkeys([c for g in ("G1_用户交易", "G2_关系交易", "G3_商家侧") for c in groups[g]] + CATS))
    ablation = {}
    for tag, cols in [("base_交易+商家+属性", base_set),
                      ("+意图侧", list(dict.fromkeys(base_set + groups["G4_意图侧"]))),
                      ("+活跃度", list(dict.fromkeys(base_set + groups["G5_活跃度"]))),
                      ("全量", feats)]:
        dtr = lgb.Dataset(df10[cols].iloc[tr], label=y10[tr], categorical_feature=CATS)
        dva = lgb.Dataset(df10[cols].iloc[va], label=y10[va], categorical_feature=CATS, reference=dtr)
        b = lgb.train(PARAMS, dtr, num_boost_round=ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        a, ks = auc_ks(y10[va], b.predict(df10[cols].iloc[va], num_iteration=b.best_iteration))
        ablation[tag] = {"n_features": len(cols), "auc": round(a, 4), "ks": round(ks, 4)}
        print("ablation", tag, round(a, 4))
    res["ablation_fold1"] = ablation
    res["feature_groups"] = {k: v for k, v in groups.items()}

    with open(os.path.join(OUT, "04_模型评估.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
