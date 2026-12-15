# -*- coding: utf-8 -*-
"""s16 · 五折消融 + 配对 bootstrap：特征组唯一归属后的分组增益复核。

与 s4_建模.py 的关系：
- 沿用同一套 LightGBM 参数（num_leaves=63、min_data_in_leaf=200、feature_fraction=0.8、
  bagging_fraction=0.8、seed=42）与 ROUNDS=400 固定轮数（不逐折早停）、GroupKFold(n_splits=5)；
- 特征顺序统一沿用 feat_W_10 原始列序，全量配置与主模型 s4 完全同输入；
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


def features_of(config_groups, all_cols):
    allow = set()
    for g in config_groups:
        allow.update(GROUPS[g])
    # 始终按原始列序取特征，保证全量配置与 s4 主模型同输入顺序（LightGBM 列抽样对顺序敏感）
    return [c for c in all_cols if c in allow]


def rank_auc(y, score):
    """秩和 AUC（平均秩处理并列），与 sklearn roc_auc_score 口径一致。"""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[y == 1].mean() - (n_pos + 1) / 2.0) / n_neg)


def train_config(df, feats, splits):
    """按既定折分组、固定 ROUNDS 轮训练，返回 OOF 预测与每折 AUC。"""
    y = df["label"].to_numpy()
    X = df[feats]
    oof = np.zeros(len(df), dtype=np.float64)
    fold_auc = []
    for k, (tr, va) in enumerate(splits, 1):
        dtr = lgb.Dataset(X.iloc[tr], label=y[tr], categorical_feature=CATS)
        booster = lgb.train(PARAMS, dtr, num_boost_round=ROUNDS)
        pred = booster.predict(X.iloc[va])
        oof[va] = pred
        fold_auc.append(round(rank_auc(y[va], pred), 4))
        print(f"  fold {k} AUC {fold_auc[-1]:.4f}", flush=True)
    return oof, fold_auc


def _prep_weighted_auc(y, score):
    """按分数升序预排：返回顺序索引、排序后标签与同分并列组的位置区间。"""
    order = np.argsort(score, kind="mergesort")
    ys = y[order].astype(np.float64)
    ss = score[order]
    groups = []
    uniq, counts = np.unique(ss, return_counts=True)
    dup = uniq[counts > 1]
    if len(dup):
        left = np.searchsorted(ss, dup, side="left")
        right = np.searchsorted(ss, dup, side="right")
        groups = list(zip(left.tolist(), right.tolist()))
    return order, ys, groups


def _weighted_auc(w, order, ys, groups):
    """带样本重数的秩和 AUC（同分取平均秩），与 roc_auc_score 口径一致。"""
    ws = w[order]
    pos = ws * ys
    neg = ws - pos
    total_pos = pos.sum()
    total_neg = neg.sum()
    if total_pos == 0 or total_neg == 0:
        return float("nan")
    cum = np.cumsum(neg) - neg
    num = float(np.dot(pos, cum))
    for l, r in groups:
        p, q = pos[l:r], neg[l:r]
        pg, qg = p.sum(), q.sum()
        within = np.cumsum(q) - q
        num += 0.5 * pg * qg - float(np.dot(p, within))
    return num / (total_pos * total_neg)


def paired_bootstrap(y, base_score, alt_score, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    """配对 bootstrap：同一重抽样索引同时作用于两组预测，返回 ΔAUC 均值与 95% CI（pp）。

    用排序后的加权秩和 AUC 计算每次重抽样，数学上与 roc_auc_score 等价，
    避免对 100 万行 × 2000 次重复排序。
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    base_prep = _prep_weighted_auc(y, base_score)
    alt_prep = _prep_weighted_auc(y, alt_score)
    deltas = np.empty(n_boot, dtype=np.float64)
    used = 0
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        w = np.bincount(idx, minlength=n).astype(np.float64)
        auc_base = _weighted_auc(w, *base_prep)
        auc_alt = _weighted_auc(w, *alt_prep)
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
    CACHE_VERSION = 2
    for tag, groups in CONFIGS.items():
        feats = features_of(groups, all_feats)
        cache = os.path.join(DATA, f"oof_ablation_{tag}.parquet")
        meta = os.path.join(DATA, f"oof_ablation_{tag}_meta.json")
        cached, mobj = None, None
        if os.path.exists(cache) and os.path.exists(meta):
            with open(meta, "r", encoding="utf-8") as fh:
                mobj = json.load(fh)
            if mobj.get("cache_version") == CACHE_VERSION and mobj.get("rounds") == ROUNDS:
                cached = pd.read_parquet(cache)
        if cached is not None:
            oof = cached["score"].to_numpy()
            fold_auc = mobj["fold_auc"]
            print(f"[{tag}] 命中缓存 OOF（{len(oof)} 行，固定 {ROUNDS} 轮）", flush=True)
        else:
            print(f"[{tag}] 训练 {len(feats)} 维 × {N_SPLITS} 折（固定 {ROUNDS} 轮）", flush=True)
            oof, fold_auc = train_config(df, feats, splits)
            out = df[["user_id", "seller_id", "key", "label"]].copy()
            out["score"] = oof
            out.to_parquet(cache, index=False)
            with open(meta, "w", encoding="utf-8") as fh:
                json.dump({"cache_version": CACHE_VERSION, "rounds": ROUNDS,
                           "fold_auc": fold_auc, "rounds_per_fold": [ROUNDS] * N_SPLITS}, fh)
        oof_store[tag] = oof
        oof_auc, oof_ks = auc_ks(y, oof)
        arr = np.asarray(fold_auc, dtype=float)
        config_summary[tag] = {
            "groups": groups,
            "n_features": len(feats),
            "fold_auc": fold_auc,
            "fold_auc_mean": round(float(arr.mean()), 4),
            "fold_auc_var": round(float(arr.var(ddof=1)), 6),
            "rounds_per_fold": [ROUNDS] * N_SPLITS,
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
            "rounds": ROUNDS,
            "early_stopping": False,
            "params": PARAMS,
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "note": "消融五折复核；基准为交易+商家侧+人口属性，分别叠加意图侧、活跃度；"
                    "固定 400 轮不逐折早停；ΔAUC 为相对基准的 OOF AUC 差，配对 bootstrap 同索引重抽样。",
        },
        "group_sizes": {g: len(v) for g, v in GROUPS.items()},
        "feature_groups": GROUPS,
        "overlap_resolution": OVERLAP_RESOLUTION,
        "configs": config_summary,
        "bootstrap_vs_base": bootstrap,
        "comparison_vs_fold1_original": {
            "old_note": "旧版 s4 单折消融（特征组存在重叠）；仅作方向对照，绝对水位不可与新五折口径横比。",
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
    ev_path = os.path.join(OUT, "04_模型评估.json")
    if os.path.exists(ev_path):
        with open(ev_path, "r", encoding="utf-8") as fh:
            abl = json.load(fh).get("ablation_fold1", {})
        result["comparison_vs_fold1_original"]["original_single_fold"] = abl

    out_json = os.path.join(OUT, "17_消融五折.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"已写出 {out_json}", flush=True)


if __name__ == "__main__":
    main()
