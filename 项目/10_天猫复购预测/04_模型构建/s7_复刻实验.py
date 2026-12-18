# -*- coding: utf-8 -*-
"""s7 · 链路对照实验：把「复购预测 + 商品偏好预测」的六步链路补齐。

链路骨架：
  训练对比随机森林与 LightGBM → 相关性系数 + 特征重要性剔除无效特征 →
  最大深度 / 抽样比例 / 早停迭代抑制过拟合 → 最优模型复购预测准确率 → 输出核心影响因素。

本项目在该骨架上落地，并对三处口径做了显式说明（写进 json 的 caveats）：
  1. 原始分布正例率 3.72%，准确率被多数类支配（全判负 = 96.28%），故同时给 AUC/KS/Top-K；
  2. 早停使用验证折会带来乐观偏置，故并列「固定轮数」与「早停」两套结果；
  3. 平衡集准确率（1:1 抽样）仅作口径对照，不可与原始分布混淆。
本脚本固定使用**旧 54 维对照臂**（主口径 58 维去掉 4 维犹豫强度），
与主模型 58 维（s4）区分，不混用指标；54 维用于对照「筛特征/两模型」流程本身。

输出：out/06_复刻实验.json
"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from metrics import auc_ks  # noqa: E402
from paths import DATA, MAIN_WINDOW, OUT  # noqa: E402

CATS = ["age_range", "gender"]
DROP = ["user_id", "seller_id", "key", "label"]
# 主口径 58 维含 4 维犹豫强度；本对照臂固定剔除这 4 维，得到可复现的旧 54 维口径
LEGACY_DROP = ["p_browse_days", "p_browse_max_day", "p_browse_max_day_cap", "p_browse_per_day"]

LGB_BASE = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=63,
                min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=1.0, num_threads=0, verbose=-1, seed=42)
RF_BASE = dict(n_estimators=120, max_depth=16, min_samples_leaf=100, max_features="sqrt",
               n_jobs=-1, random_state=42)


def acc_at_frac(y, s, frac=0.10):
    """以「触达前 frac 比例」为判定阈值，返回准确率与阈值。"""
    thr = np.quantile(s, 1 - frac)
    pred = (s >= thr).astype(int)
    return float(accuracy_score(y, pred)), float(thr)


def balanced_acc(y, s, frac=0.10, seed=7):
    """1:1 抽样后的准确率（口径对照用，只作比较，不作主指标）。"""
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    neg = rng.choice(neg, size=len(pos), replace=False)
    idx = np.concatenate([pos, neg])
    a, _ = acc_at_frac(y[idx], s[idx], frac)
    return float(a)


def cats_of(cols):
    return [c for c in CATS if c in cols]


def corr_prune(df, feats, thr=0.95):
    X = df[feats].astype("float32")
    X = X.loc[:, X.nunique() > 1]
    kept, dropped = [], []
    corr = X.corr().abs()
    for c in X.columns:
        if all(corr.loc[c, k] <= thr for k in kept):
            kept.append(c)
        else:
            dropped.append(c)
    return kept, dropped


def main():
    t0 = time.time()
    df = pd.read_parquet(os.path.join(DATA, f"feat_{MAIN_WINDOW}.parquet"))
    y = df["label"].to_numpy()
    groups = df["user_id"].to_numpy()
    feats_all = [c for c in df.columns if c not in DROP and c not in LEGACY_DROP]
    assert len(feats_all) == 54, f"旧 54 维对照臂应恰为 54 维，实际 {len(feats_all)}"

    res = {"rows": int(len(df)), "pos_rate": round(float(y.mean()), 4),
           "majority_baseline_acc": round(float(1 - y.mean()), 4),
           "legacy_excluded": LEGACY_DROP, "feature_steps": {}}

    # ---------- 步骤 1：相关性筛除 ----------
    kept_corr, dropped_corr = corr_prune(df, feats_all)
    res["feature_steps"]["1_相关性筛除"] = {"in": len(feats_all), "out": len(kept_corr),
                                            "thr": 0.95, "dropped": dropped_corr}

    # ---------- 步骤 2：特征重要性剔除 ----------
    gkf = GroupKFold(n_splits=5)
    tr, va = next(iter(gkf.split(df, y, groups)))
    dtr = lgb.Dataset(df[kept_corr].iloc[tr], label=y[tr], categorical_feature=cats_of(kept_corr))
    b0 = lgb.train(LGB_BASE, dtr, num_boost_round=300)
    imp = pd.Series(b0.feature_importance("gain"), index=kept_corr)
    share = imp / imp.sum()
    keep_imp = [c for c in kept_corr if share.get(c, 0) >= 0.003]
    a_before, _ = auc_ks(y[va], b0.predict(df[kept_corr].iloc[va]))
    dtr2 = lgb.Dataset(df[keep_imp].iloc[tr], label=y[tr], categorical_feature=cats_of(keep_imp))
    b1 = lgb.train(LGB_BASE, dtr2, num_boost_round=300)
    a_after, _ = auc_ks(y[va], b1.predict(df[keep_imp].iloc[va]))
    res["feature_steps"]["2_重要性剔除"] = {
        "in": len(kept_corr), "out": len(keep_imp), "gain_share_thr": 0.003,
        "dropped": sorted(set(kept_corr) - set(keep_imp)),
        "auc_before": round(a_before, 4), "auc_after": round(a_after, 4)}
    feats = keep_imp if a_after >= a_before - 0.0005 else kept_corr
    res["feature_steps"]["3_最终特征"] = {"n": len(feats), "features": feats}

    # ---------- 步骤 3：两模型 × 五折同折对照 ----------
    def run_model(kind, early_stop=False):
        oof = np.zeros(len(df))
        fold, iters = [], []
        for k, (tr_i, va_i) in enumerate(gkf.split(df, y, groups), 1):
            Xtr, Xva = df[feats].iloc[tr_i], df[feats].iloc[va_i]
            if kind == "lgb":
                d1 = lgb.Dataset(Xtr, label=y[tr_i], categorical_feature=cats_of(feats))
                if early_stop:
                    d2 = lgb.Dataset(Xva, label=y[va_i], categorical_feature=cats_of(feats), reference=d1)
                    m = lgb.train(LGB_BASE, d1, num_boost_round=800, valid_sets=[d2],
                                  callbacks=[lgb.early_stopping(50, verbose=False)])
                    oof[va_i] = m.predict(Xva, num_iteration=m.best_iteration)
                    iters.append(int(m.best_iteration))
                else:
                    m = lgb.train(LGB_BASE, d1, num_boost_round=400)
                    oof[va_i] = m.predict(Xva)
            else:
                m = RandomForestClassifier(**RF_BASE)
                Xtr2 = Xtr.copy()
                Xva2 = Xva.copy()
                for c in cats_of(feats):
                    Xtr2[c] = Xtr2[c].astype("float32")
                    Xva2[c] = Xva2[c].astype("float32")
                m.fit(Xtr2, y[tr_i])
                oof[va_i] = m.predict_proba(Xva2)[:, 1]
            fold.append(round(auc_ks(y[va_i], oof[va_i])[0], 4))
        auc, ks = auc_ks(y, oof)
        acc10, thr = acc_at_frac(y, oof)
        return {"fold_auc": fold, "oof_auc": round(auc, 4), "oof_ks": round(ks, 4),
                "acc_at_top10": round(acc10, 4), "thr_top10": round(thr, 6),
                "balanced_acc_1to1": round(balanced_acc(y, oof), 4),
                "best_iters": iters}, oof

    lgb_fixed, oof_lgb = run_model("lgb", early_stop=False)
    lgb_es, _ = run_model("lgb", early_stop=True)
    rf, oof_rf = run_model("rf")
    res["models"] = {"LightGBM_固定400轮": lgb_fixed,
                     "LightGBM_早停": lgb_es,
                     "随机森林": rf}

    # 阈值 0.5 的准确率（直观展示多数类支配）
    res["acc_at_0.5"] = {"LightGBM": round(float(accuracy_score(y, (oof_lgb >= 0.5).astype(int))), 4),
                         "随机森林": round(float(accuracy_score(y, (oof_rf >= 0.5).astype(int))), 4),
                         "全判负基线": round(float(1 - y.mean()), 4)}

    # 最优模型的重要性（核心影响因素）
    b_final = lgb.train(LGB_BASE, lgb.Dataset(df[feats], label=y, categorical_feature=cats_of(feats)),
                        num_boost_round=400)
    imp_final = pd.Series(b_final.feature_importance("gain"), index=feats).sort_values(ascending=False)
    res["importance_share_top12"] = {k: round(float(v / imp_final.sum()), 4) for k, v in imp_final.head(12).items()}

    # ---------- 步骤 4：商品偏好预测（用户级多分类）----------
    pref = run_preference(df, y)
    res["preference"] = pref
    res["runtime_sec"] = round(time.time() - t0, 1)
    res["caveats"] = [
        "原始分布正例率 %.2f%%，全判负准确率即 %.2f%%，准确率单独看无意义" % (y.mean() * 100, (1 - y.mean()) * 100),
        "早停使用验证折，存在乐观偏置，故与固定轮数并列报告",
        "平衡集准确率（1:1 抽样）仅作口径对照，不可与原始分布混用",
    ]
    with open(os.path.join(OUT, "06_复刻实验.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in ("models", "acc_at_0.5", "importance_share_top12")},
                     ensure_ascii=False, indent=1))
    print("preference", json.dumps(pref, ensure_ascii=False)[:600])


def run_preference(df, y):
    """商品偏好预测：用观察期品类结构预测用户下月的主购品类（top20 类 + 其他）。"""
    buy = pd.read_parquet(os.path.join(DATA, "buy_all.parquet"))
    obs = buy[(buy["time_stamp"] >= 501) & (buy["time_stamp"] <= 930)]
    lab = buy[(buy["time_stamp"] >= 1001) & (buy["time_stamp"] <= 1031)]
    top_cats = (obs["cat_id"].value_counts().head(20).index.tolist())
    users = df[["user_id"]].drop_duplicates()

    share = (obs[obs["cat_id"].isin(top_cats)]
             .pivot_table(index="user_id", columns="cat_id", values="item_id", aggfunc="size")
             .reindex(columns=top_cats).fillna(0))
    share = share.div(share.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    share.columns = [f"share_cat{c}" for c in top_cats]

    nxt = lab[lab["cat_id"].isin(top_cats)]
    target = nxt.groupby(["user_id", "cat_id"]).size().reset_index(name="n").sort_values("n")
    target = target.drop_duplicates("user_id", keep="last").set_index("user_id")["cat_id"]
    target = target.reindex(users["user_id"]).dropna().astype(int)

    X = users.set_index("user_id").join(share, how="left").fillna(0).loc[target.index]
    ufeat = (df.drop_duplicates("user_id").set_index("user_id")
             [["u_buy_cnt", "u_buy_days", "u_buy_sellers", "u_buy_cats", "u_last_buy_lag",
               "u_buy_span", "u_buys_last30", "u_active_days", "age_range", "gender"]])
    X = X.join(ufeat, how="left").fillna(0)
    cats_map = {c: i for i, c in enumerate(sorted(top_cats))}
    y_multi = target.map(cats_map).to_numpy()

    Xm = X.drop(columns=["age_range", "gender"])
    params = dict(objective="multiclass", num_class=len(cats_map), learning_rate=0.05,
                  num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, num_threads=0, verbose=-1, seed=42, metric="multi_logloss")
    gkf = GroupKFold(n_splits=3)
    pred = np.zeros((len(Xm), len(cats_map)))
    for tr_i, va_i in gkf.split(Xm, y_multi, groups=Xm.index.to_numpy()):
        m = lgb.train(params, lgb.Dataset(Xm.iloc[tr_i], label=y_multi[tr_i]), num_boost_round=250)
        pred[va_i] = m.predict(Xm.iloc[va_i])
    top1 = pred.argmax(axis=1)
    top3 = np.argsort(-pred, axis=1)[:, :3]
    acc1 = float((top1 == y_multi).mean())
    acc3 = float(np.mean([yy in row for yy, row in zip(y_multi, top3)]))
    f1 = float(f1_score(y_multi, top1, average="macro"))
    base1 = float(pd.Series(y_multi).value_counts(normalize=True).max())
    return {"users": int(len(Xm)), "n_classes": len(cats_map), "top20_cats": top_cats,
            "acc_top1": round(acc1, 4), "acc_top3": round(acc3, 4),
            "macro_f1": round(f1, 4), "most_frequent_class_acc": round(base1, 4),
            "note": "目标=用户下月购买件数最多的品类（限观察期 top20 品类）；仅覆盖下月有购买的用户"}


if __name__ == "__main__":
    main()

