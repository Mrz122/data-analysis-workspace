# -*- coding: utf-8 -*-
"""s16 · 五折消融 + 配对 bootstrap：特征组唯一归属后的分组增益复核。

与 s4_建模.py 的关系：
- 沿用同一套 LightGBM 参数（num_leaves=63、min_data_in_leaf=200、feature_fraction=0.8、
  bagging_fraction=0.8、seed=42）与 ROUNDS=400、GroupKFold(n_splits=5)；
- 修正 s4 中特征组相互重叠的问题（u_buy_per_browse、u_buy_per_active_day、
  u_sellers_per_buy、p_buy_per_browse 曾同时归属两组），本脚本把每个特征只划到一组；
- 消融由「第 1 折单折」扩为「五折全折」，并在 OOF 预测上做配对 bootstrap 估计
  ΔAUC 均值与 95% 置信区间（同一批重抽样索引同时作用于两组预测）。

产物：
- out/data/oof_ablation_<tag>.parquet（各配置 OOF 预测，断点续跑用；data/ 已被 gitignore）
- out/17_消融五折.json（分组归属、五折 AUC、OOF AUC、bootstrap ΔAUC 与 CI）

运行：python 04_模型构建/s16_消融五折.py
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from metrics import auc_ks  # noqa: E402
from paths import DATA, MAIN_WINDOW, OUT  # noqa: E402

CATS = ["age_range", "gender"]
DROP = ["user_id", "seller_id", "key", "label"]

PARAMS = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=63,
              min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, num_threads=0, verbose=-1, seed=42)
ROUNDS = 400
N_SPLITS = 5
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42

# ---------------------------------------------------------------------------
# 特征组唯一归属（58 维主口径，含 2 维人口属性）。每个特征只出现在一个组。
# ---------------------------------------------------------------------------
GROUPS = {
    "G1_用户交易": [
        "u_buy_cnt", "u_buy_days", "u_buy_items", "u_buy_sellers", "u_buy_cats",
        "u_first_day", "u_last_day", "u_buy_span", "u_last_buy_lag",
        "u_buys_last7", "u_buys_last30", "u_sellers_per_buy",
    ],
    "G2_关系交易": [
        "p_buy_cnt", "p_buy_days", "p_buy_items", "p_buy_cats", "p_buy_brands",
        "p_first_day", "p_last_day", "p_n_weekend", "p_span", "p_last_lag",
        "p_first_lag", "p_weekend_share", "p_avg_interval", "p_buys_last7",
        "p_buys_last30", "p_share_user_buys", "p_share_user_sellers", "p_vs_s_avg",
    ],
    "G3_商家侧": [
        "s_buy_rows", "s_buy_users", "s_items", "s_cats", "s_days",
        "s_repeat_pair_rate", "s_avg_buy_per_user",
    ],
    "G4_意图侧": [
        "p_browse_cnt", "p_cart_cnt", "p_fav_cnt", "p_browse_days",
        "p_browse_max_day", "p_browse_max_day_cap", "p_browse_per_day",
        "p_intent_nobuy", "p_conv", "p_buy_per_browse",
    ],
    "G5_活跃度": [
        "u_browse_cnt", "u_cart_cnt", "u_fav_cnt", "u_active_days",
        "u_last_active_lag", "u_buy_per_active_day", "u_buy_per_browse",
        "u_cart_per_browse", "u_fav_per_browse",
    ],
    "G6_人口属性": ["age_range", "gender"],
}

# 重叠特征的归属裁定（旧 s4 分组中曾同时出现在两组）。
OVERLAP_RESOLUTION = [
    {
        "feature": "p_buy_per_browse",
        "assigned": "G4_意图侧",
        "reason": "店内购买/浏览比是浏览到购买的转化强度指标，分子购买、分母浏览，"
                  "与 G4 的 p_conv、p_intent_nobuy 同属意图转化族；G2 只保留纯交易累计量与时间跨度类。",
    },
    {
        "feature": "u_buy_per_browse",
        "assigned": "G5_活跃度",
        "reason": "全站购买/浏览比是用户整体活跃行为的强度比率，与 G5 的 u_cart_per_browse、"
                  "u_fav_per_browse 同属行为比率族；不计入 G1 的交易累计量。",
    },
    {
        "feature": "u_buy_per_active_day",
        "assigned": "G5_活跃度",
        "reason": "活跃日购买频次以活跃天数为分母，刻画活跃行为密度，归 G5；G1 只保留购买绝对量与时间跨度。",
    },
    {
        "feature": "u_sellers_per_buy",
        "assigned": "G1_用户交易",
        "reason": "每笔购买商家数的分子分母均为交易对象（商家数、购买次数），刻画交易广度/分散度，"
                  "归 G1；不计入 G5 的浏览加购收藏活跃族。",
    },
]

# 消融配置：基准 = 交易 + 商家侧 + 人口属性；再分别叠加意图侧、活跃度；全量 = 五组业务特征 + 属性。
CONFIGS = {
    "base": ["G1_用户交易", "G2_关系交易", "G3_商家侧", "G6_人口属性"],
    "plus_意图侧": ["G1_用户交易", "G2_关系交易", "G3_商家侧", "G6_人口属性", "G4_意图侧"],
    "plus_活跃度": ["G1_用户交易", "G2_关系交易", "G3_商家侧", "G6_人口属性", "G5_活跃度"],
    "全量": ["G1_用户交易", "G2_关系交易", "G3_商家侧", "G4_意图侧", "G5_活跃度", "G6_人口属性"],
}


def features_of(config_groups):
    feats = []
    for g in config_groups:
        feats.extend(GROUPS[g])
    # 保序去重，防分组笔误
    return list(dict.fromkeys(feats))


def rank_auc(y, score):
    """秩和 AUC（平均秩处理并列），与 sklearn roc_auc_score 口径一致。"""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[y == 1].mean() - (n_pos + 1) / 2.0) / n_neg)


def train_config(df, feats, splits):
    """按既定折分组训练，返回 OOF 预测、每折 AUC、每折最优迭代。"""
    y = df["label"].to_numpy()
    X = df[feats]
    oof = np.zeros(len(df), dtype=np.float64)
    fold_auc, best_iters = [], []
    for k, (tr, va) in enumerate(splits, 1):
        dtr = lgb.Dataset(X.iloc[tr], label=y[tr], categorical_feature=CATS)
        dva = lgb.Dataset(X.iloc[va], label=y[va], categorical_feature=CATS, reference=dtr)
        booster = lgb.train(PARAMS, dtr, num_boost_round=ROUNDS, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
        pred = booster.predict(X.iloc[va], num_iteration=booster.best_iteration)
        oof[va] = pred
        fold_auc.append(round(rank_auc(y[va], pred), 4))
        best_iters.append(int(booster.best_iteration))
        print(f"  fold {k} AUC {fold_auc[-1]:.4f} best_iter {best_iters[-1]}", flush=True)
    return oof, fold_auc, best_iters


def paired_bootstrap(y, base_score, alt_score, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    """配对 bootstrap：同一重抽样索引同时作用于两组预测，返回 ΔAUC 均值与 95% CI（pp）。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(n_boot, dtype=np.float64)
    used = 0
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        auc_base = rank_auc(yb, base_score[idx])
        auc_alt = rank_auc(yb, alt_score[idx])
        if np.isnan(auc_base) or np.isnan(auc_alt):
            continue
        deltas[used] = auc_alt - auc_base
        used += 1
    deltas = deltas[:used]
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "bootstrap_n": int(used),
        "delta_mean_pp": round(float(deltas.mean() * 100), 4),
        "ci95_low_pp": round(float(lo * 100), 4),
        "ci95_high_pp": round(float(hi * 100), 4),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
    }


def main():
    df = pd.read_parquet(os.path.join(DATA, f"feat_{MAIN_WINDOW}.parquet"))
    y = df["label"].to_numpy()
    all_feats = [c for c in df.columns if c not in DROP]

    # 归属校验：每个特征恰好出现一次，总数与主口径一致。
    flat = [c for g in GROUPS.values() for c in g]
    assert len(flat) == len(set(flat)), "存在重复归属的特征"
    assert set(flat) == set(all_feats), f"特征集合不一致：缺 {set(all_feats) - set(flat)}，多 {set(flat) - set(all_feats)}"
    print(f"主口径 {len(all_feats)} 维，分组归属校验通过", flush=True)

    gkf = GroupKFold(n_splits=N_SPLITS)
    splits = list(gkf.split(df[all_feats], y, groups=df["user_id"].to_numpy()))

    oof_store = {}
    config_summary = {}
    for tag, groups in CONFIGS.items():
        feats = features_of(groups)
        cache = os.path.join(DATA, f"oof_ablation_{tag}.parquet")
        meta = os.path.join(DATA, f"oof_ablation_{tag}_meta.json")
        if os.path.exists(cache) and os.path.exists(meta):
            cached = pd.read_parquet(cache)
            oof = cached["score"].to_numpy()
            with open(meta, "r", encoding="utf-8") as fh:
                mobj = json.load(fh)
            fold_auc = mobj["fold_auc"]
            best_iters = mobj["best_iter"]
            print(f"[{tag}] 命中缓存 OOF（{len(oof)} 行）", flush=True)
        else:
            print(f"[{tag}] 训练 {len(feats)} 维 × {N_SPLITS} 折", flush=True)
            oof, fold_auc, best_iters = train_config(df, feats, splits)
            out = df[["user_id", "seller_id", "key", "label"]].copy()
            out["score"] = oof
            out.to_parquet(cache, index=False)
            with open(meta, "w", encoding="utf-8") as fh:
                json.dump({"fold_auc": fold_auc, "best_iter": best_iters}, fh)
        oof_store[tag] = oof
        oof_auc, oof_ks = auc_ks(y, oof)
        arr = np.asarray(fold_auc, dtype=float)
        config_summary[tag] = {
            "groups": groups,
            "n_features": len(feats),
            "fold_auc": fold_auc,
            "fold_auc_mean": round(float(arr.mean()), 4),
            "fold_auc_var": round(float(arr.var(ddof=1)), 6),
            "best_iter_per_fold": best_iters,
            "oof_auc": round(oof_auc, 4),
            "oof_ks": round(oof_ks, 4),
        }
        print(f"[{tag}] OOF AUC {oof_auc:.4f} 五折均值 {arr.mean():.4f} 方差 {arr.var(ddof=1):.6f}", flush=True)

    # 配对 bootstrap：以基准为参照，逐配置比较 ΔAUC。
    bootstrap = {}
    base_oof = oof_store["base"]
    for tag in ("plus_意图侧", "plus_活跃度", "全量"):
        bootstrap[tag] = paired_bootstrap(y, base_oof, oof_store[tag])
        print(f"[bootstrap] {tag} ΔAUC {bootstrap[tag]['delta_mean_pp']:+.4f}pp "
              f"95% CI [{bootstrap[tag]['ci95_low_pp']:+.4f}, {bootstrap[tag]['ci95_high_pp']:+.4f}]",
              flush=True)

    result = {
        "meta": {
            "main_window": MAIN_WINDOW,
            "rows": int(len(df)),
            "n_features": len(all_feats),
            "n_splits": N_SPLITS,
            "rounds_cap": ROUNDS,
            "params": PARAMS,
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "note": "消融五折复核；基准为交易+商家侧+人口属性，分别叠加意图侧、活跃度；"
                    "ΔAUC 为相对基准的 OOF AUC 差，配对 bootstrap 同索引重抽样。",
        },
        "group_sizes": {g: len(v) for g, v in GROUPS.items()},
        "feature_groups": GROUPS,
        "overlap_resolution": OVERLAP_RESOLUTION,
        "configs": config_summary,
        "bootstrap_vs_base": bootstrap,
        "comparison_vs_fold1_original": {
            "original_single_fold": {
                "base_交易+商家+属性": {"n_features": 43, "auc": 0.8209, "ks": 0.4828},
                "+意图侧": {"n_features": 52, "auc": 0.8234, "ks": 0.4885},
                "+活跃度": {"n_features": 49, "auc": 0.8214, "ks": 0.4825},
                "全量": {"n_features": 58, "auc": 0.8234, "ks": 0.4893},
            },
            "new_five_fold": {
                "base": {"fold_auc_mean": config_summary["base"]["fold_auc_mean"],
                         "oof_auc": config_summary["base"]["oof_auc"]},
                "plus_意图侧": {"fold_auc_mean": config_summary["plus_意图侧"]["fold_auc_mean"],
                                "oof_auc": config_summary["plus_意图侧"]["oof_auc"]},
                "plus_活跃度": {"fold_auc_mean": config_summary["plus_活跃度"]["fold_auc_mean"],
                                "oof_auc": config_summary["plus_活跃度"]["oof_auc"]},
                "全量": {"fold_auc_mean": config_summary["全量"]["fold_auc_mean"],
                         "oof_auc": config_summary["全量"]["oof_auc"]},
            },
        },
    }

    out_json = os.path.join(OUT, "17_消融五折.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"已写出 {out_json}", flush=True)


if __name__ == "__main__":
    main()
