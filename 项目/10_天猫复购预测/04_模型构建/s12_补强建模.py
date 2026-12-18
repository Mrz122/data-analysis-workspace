# -*- coding: utf-8 -*-
"""s12 · 补强建模：同协议下比较「原 58 维 / +25 维形态特征 / +折内商家编码」。

对照设计（严格同折、同参数、同轮数，只改特征）：
  A  base58          —— 主口径 58 维（含 4 维犹豫强度）
  B  base58 + 25 维形态特征（间隔、品类结构、大促临近度）
  C  B + 折内商家目标编码（平滑正例率，k=200，只在训练折算，验证折用训练折统计量）

纪律：
- 折按 user_id 分组；目标编码**绝不用验证折标签**，也不做全量编码；
- 参数与轮数沿用 s4（lr 0.03、num_leaves 63、固定 400 轮、不逐折早停）；
- 只在主窗 W_10 上做三组对照，选定后 W_08/W_09 各跑一次确认，不做回调。

输出：out/12_补强建模.json、out/data/oof2_W10.parquet
运行：python 04_模型构建/s12_补强建模.py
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
DROP = ["user_id", "seller_id", "key", "label", "pair_main_cat", "main_cat"]
TE_K = 200

PARAMS = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=63,
              min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, num_threads=0, verbose=-1, seed=42)
ROUNDS = 400

NEW_COLS = [
    "p_interval_mean", "p_interval_std", "p_interval_cv", "p_last_interval",
    "p_first_interval", "p_n_buy_days", "p_due_ratio", "p_overdue_ratio",
    "p_interval_trend", "p_share_last7", "p_share_last30", "p_due_ratio_user",
    "p_rhythm_vs_user", "p_cat_share", "p_is_main_cat",
    "u_interval_mean", "u_interval_std", "u_interval_cv", "u_last_interval",
    "u_first_interval", "u_n_buy_days", "u_due_ratio", "u_cat_hhi",
    "u_top_cat_share", "days_to_promo",
]


def load2(name):
    return pd.read_parquet(os.path.join(DATA, f"feat2_{name}.parquet"))


def split_cols(df):
    base = [c for c in df.columns if c not in DROP and c not in NEW_COLS]
    new = [c for c in df.columns if c in NEW_COLS]
    assert len(base) == 58, f"主特征应为 58 维，实际 {len(base)}: {base}"
    assert len(new) == len(NEW_COLS), f"新增特征缺失: {set(NEW_COLS) - set(new)}"
    return base, new


def te_table(tr: pd.DataFrame, prior: float, k: int = TE_K) -> pd.Series:
    g = tr.groupby("seller_id")["label"].agg(["size", "sum"])
    return (g["sum"] + k * prior) / (g["size"] + k)


def train_oof(df, feats, use_te=False, n_splits=5, rounds=ROUNDS):
    y = df["label"].to_numpy()
    oof = np.zeros(len(df), dtype=np.float64)
    fold_auc = []
    imp = None
    gkf = GroupKFold(n_splits=n_splits)
    for k, (tr, va) in enumerate(gkf.split(df, y, groups=df["user_id"].to_numpy()), 1):
        dtr_df, dva_df = df.iloc[tr], df.iloc[va]
        cols = list(feats)
        if use_te:
            prior = float(dtr_df["label"].mean())
            tbl = te_table(dtr_df, prior)
            dtr_df = dtr_df.copy()
            dva_df = dva_df.copy()
            dtr_df["s_te"] = dtr_df["seller_id"].map(tbl).astype("float32")
            dva_df["s_te"] = dva_df["seller_id"].map(tbl).astype("float32").fillna(prior)
            cols = cols + ["s_te"]
        dtr = lgb.Dataset(dtr_df[cols], label=dtr_df["label"].to_numpy(), categorical_feature=CATS)
        b = lgb.train(PARAMS, dtr, num_boost_round=rounds)
        oof[va] = b.predict(dva_df[cols])
        a, _ = auc_ks(y[va], oof[va])
        fold_auc.append(round(float(a), 4))
        if k == 1:
            imp = pd.Series(b.feature_importance("gain"), index=cols).sort_values(ascending=False)
    return oof, fold_auc, imp


def fit_full(df, feats, rounds, use_te=False):
    cols = list(feats)
    y = df["label"].to_numpy()
    d = df.copy()
    if use_te:
        tbl = te_table(d, float(y.mean()))
        d["s_te"] = d["seller_id"].map(tbl).astype("float32")
        cols = cols + ["s_te"]
    ds = lgb.Dataset(d[cols], label=y, categorical_feature=CATS)
    return lgb.train(PARAMS, ds, num_boost_round=rounds), cols


def main():
    df = load2(MAIN_WINDOW)
    base, new = split_cols(df)
    y = df["label"].to_numpy()
    res = {"flow": {"base_cols": len(base), "new_cols": len(new), "new_names": new, "te_k": TE_K},
           "configs": {}}

    configs = [("A_base58", base, False), ("B_+形态", base + new, False), ("C_+形态+商家TE", base + new, True)]
    best = None
    for name, cols, use_te in configs:
        oof, fold_auc, imp = train_oof(df, cols, use_te=use_te)
        auc, ks = auc_ks(y, oof)
        res["configs"][name] = {
            "n_features": len(cols) + (1 if use_te else 0),
            "fold_auc": fold_auc, "rounds": ROUNDS,
            "oof_auc": round(float(auc), 4), "oof_ks": round(float(ks), 4),
            "topk": topk_table(y, oof),
            "importance_top20": {k: round(float(v), 1) for k, v in imp.head(20).items()},
        }
        print(name, "AUC", round(auc, 4), "KS", round(ks, 4), "folds", fold_auc)
        if best is None or auc > best[2]:
            best = (name, oof, auc, ks, cols, use_te)

    name, oof, auc, ks, cols, use_te = best
    res["selected"] = name
    res["selected_detail"] = {"oof_auc": round(float(auc), 4), "oof_ks": round(float(ks), 4),
                              "deciles": decile_table(y, oof)}
    out = df[["user_id", "seller_id", "key", "label"]].copy()
    out["score"] = oof
    out.to_parquet(os.path.join(DATA, "oof2_W10.parquet"), index=False)

    # ---------- 稳健性：W_08 / W_09 同配置各跑一次 ----------
    res["rolling"] = {}
    models = {}
    for w in ("W_08", "W_09"):
        d = load2(w)
        b2, n2 = split_cols(d)
        c2 = b2 if name == "A_base58" else b2 + n2
        o, fa, _ = train_oof(d, c2, use_te=use_te)
        a, ksv = auc_ks(d["label"].to_numpy(), o)
        res["rolling"][w] = {"rows": int(len(d)), "pos_rate": round(float(d["label"].mean()), 4),
                             "fold_auc": fa, "oof_auc": round(float(a), 4), "oof_ks": round(float(ksv), 4),
                             "topk": topk_table(d["label"].to_numpy(), o)}
        md, mcols = fit_full(d, c2, ROUNDS, use_te=use_te)
        models[w] = (md, mcols)
        print(w, "AUC", round(a, 4))

    for src, tgt in (("W_09", "W_10"), ("W_08", "W_09")):
        d = load2(tgt)
        md, mcols = models[src]
        dd = d.copy()
        if use_te:
            src_df = pd.read_parquet(os.path.join(DATA, f"feat2_{src}.parquet"), columns=["seller_id", "label"])
            prior_src = float(src_df["label"].mean())
            tbl = te_table(src_df, prior_src)
            dd["s_te"] = dd["seller_id"].map(tbl).astype("float32").fillna(prior_src)
        p = md.predict(dd[mcols])
        a, ksv = auc_ks(d["label"].to_numpy(), p)
        res.setdefault("transfer", {})[f"{src}->{tgt}"] = {
            "auc": round(float(a), 4), "ks": round(float(ksv), 4),
            "topk": topk_table(d["label"].to_numpy(), p)}
        print(f"{src}->{tgt} AUC", round(a, 4))

    # ---------- 大促窗 ----------
    lab = pd.read_parquet(os.path.join(DATA, "label_pairs.parquet"))
    promo = set(lab.loc[lab["period"] == "PROMO_1111", "key"].tolist())
    y_pro = df["key"].isin(promo).to_numpy().astype(np.int8)
    a, ksv = auc_ks(y_pro, oof)
    res["promo"] = {"pos_rate": round(float(y_pro.mean()), 4), "auc": round(float(a), 4),
                    "ks": round(float(ksv), 4), "topk": topk_table(y_pro, oof)}
    print("promo AUC", round(a, 4))

    with open(os.path.join(OUT, "12_补强建模.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print("selected", name)


if __name__ == "__main__":
    main()
