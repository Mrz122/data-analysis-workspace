# -*- coding: utf-8 -*-
"""S5b 稳健性与诊断：bootstrap 区间、配对检验、时间滚动窗口、置换重要性、共线检查。

产出 out/10_稳健性与诊断.json
"""
import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA, TRAIN_END  # noqa: E402
from features import ABLATION, MAIN_FEATURES  # noqa: E402
from metrics import grouped_auc, topk_table  # noqa: E402
from util import save_json  # noqa: E402

P = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=42,
    verbose=-1,
)
N_BOOT_MAIN = 1000
N_BOOT_PAIRED = 500
N_BOOT_GROUP = 1000
SEED = 42
ROLLING_FOLDS = [
    ("W1", 20160320, 20160321, 20160420),
    ("W2", 20160420, 20160421, 20160520),
    ("W3", 20160520, 20160521, 20160615),
]

t0 = time.time()
feat = pd.read_parquet(DATA / "features_coupon.parquet")
train = feat[feat["Date_received"] <= TRAIN_END].reset_index(drop=True)
valid = feat[feat["Date_received"] > TRAIN_END].reset_index(drop=True)
y_tr = train["label"].to_numpy()
y_va = valid["label"].to_numpy()
vs = pd.read_parquet(DATA / "valid_scores.parquet")
score = vs["score"].to_numpy()
assert len(score) == len(valid), (len(score), len(valid))
assert np.array_equal(vs["label"].to_numpy(), valid["label"].to_numpy())

rep_prev = json.load(open(OUT / "05_模型评估.json", encoding="utf-8"))
thr_fixed = float(rep_prev["main"]["threshold_precision_2x"]["threshold"])
base_rate = float(y_va.mean())
n = len(y_va)
m10 = max(1, int(round(0.10 * n)))


def ci_block(point, arr, digits=4):
    arr = np.asarray(arr, dtype=float)
    return {
        "point": round(float(point), digits),
        "boot_mean": round(float(arr.mean()), digits),
        "boot_sd": round(float(arr.std(ddof=1)), digits),
        "ci95": [round(float(np.quantile(arr, 0.025)), digits),
                 round(float(np.quantile(arr, 0.975)), digits)],
    }


def top10_precision(y, s):
    top = np.argpartition(-s, m10 - 1)[:m10]
    return float(y[top].mean())


rep = {
    "protocol": {
        "seed": SEED,
        "bootstrap_main_n": N_BOOT_MAIN,
        "bootstrap_paired_n": N_BOOT_PAIRED,
        "bootstrap_group_n": N_BOOT_GROUP,
        "note": "行级有放回 bootstrap（每次 n=205,246，百分位 95% CI），未按用户聚类，主指标与配对检验区间可能略偏窄；分组 AUC 按 Coupon_id 整组有放回抽样；配对检验共用同一重抽样索引",
    },
}

# ---------- 1. 主模型指标 bootstrap 95% CI ----------
print("bootstrap main ...")
rng = np.random.default_rng(SEED)
boot = {k: [] for k in ("auc_global", "top10_precision", "top10_lift", "top10_capture",
                        "thr_precision", "thr_recall", "thr_reach_share")}
for _ in range(N_BOOT_MAIN):
    idx = rng.integers(0, n, n)
    yb, sb = y_va[idx], score[idx]
    base_b = float(yb.mean())
    boot["auc_global"].append(float(roc_auc_score(yb, sb)))
    top = np.argpartition(-sb, m10 - 1)[:m10]
    prec = float(yb[top].mean())
    boot["top10_precision"].append(prec)
    boot["top10_lift"].append(prec / base_b if base_b else np.nan)
    boot["top10_capture"].append(float(yb[top].sum() / yb.sum()) if yb.sum() else np.nan)
    sel = sb >= thr_fixed
    if sel.any() and yb.sum():
        boot["thr_precision"].append(float(yb[sel].mean()))
        boot["thr_recall"].append(float(yb[sel].sum() / yb.sum()))
        boot["thr_reach_share"].append(float(sel.mean()))
    else:
        boot["thr_precision"].append(np.nan)
        boot["thr_recall"].append(np.nan)
        boot["thr_reach_share"].append(float(sel.mean()))

point_auc = float(roc_auc_score(y_va, score))
point_top10 = topk_table(y_va, score, (0.10,))[0]
sel0 = score >= thr_fixed
point_thr = {
    "precision": float(y_va[sel0].mean()) if sel0.any() else 0.0,
    "recall": float(y_va[sel0].sum() / y_va.sum()) if y_va.sum() else 0.0,
    "reach_share": float(sel0.mean()),
}
rep["main_bootstrap"] = {
    "auc_global": ci_block(point_auc, boot["auc_global"]),
    "top10_precision": ci_block(point_top10["precision"], boot["top10_precision"]),
    "top10_lift": ci_block(point_top10["lift"], boot["top10_lift"], digits=2),
    "top10_capture": ci_block(point_top10["capture"], boot["top10_capture"]),
    "threshold_fixed": thr_fixed,
    "threshold_precision": ci_block(point_thr["precision"], boot["thr_precision"]),
    "threshold_recall": ci_block(point_thr["recall"], boot["thr_recall"]),
    "threshold_reach_share": ci_block(point_thr["reach_share"], boot["thr_reach_share"]),
}

# ---------- 2. 官方分组 AUC 的组级 cluster bootstrap ----------
print("bootstrap group auc ...")
gdf = (pd.DataFrame({"y": y_va, "s": score, "g": valid["Coupon_id"].astype(str).to_numpy()})
       .groupby("g", sort=False)
       .apply(lambda d: pd.Series({
           "n": len(d), "pos": int(d["y"].sum()),
           "auc": float(roc_auc_score(d["y"], d["s"])) if 0 < d["y"].sum() < len(d) else np.nan,
       }), include_groups=False)
       .reset_index())
n_groups_total = len(gdf)
eff = gdf["auc"].notna().to_numpy()
n_g = gdf["n"].to_numpy()
pos_g = gdf["pos"].to_numpy()
auc_g = gdf["auc"].to_numpy()
big = eff & (n_g >= 10) & (pos_g >= 2)
rng_g = np.random.default_rng(SEED + 1)
bg_boot = {"macro": [], "weighted": [], "macro_large": []}
for _ in range(N_BOOT_GROUP):
    pick = rng_g.integers(0, n_groups_total, n_groups_total)
    me = eff[pick]
    mb = big[pick]
    if me.any():
        bg_boot["macro"].append(float(auc_g[pick][me].mean()))
        bg_boot["weighted"].append(float(np.average(auc_g[pick][me], weights=n_g[pick][me])))
    if mb.any():
        bg_boot["macro_large"].append(float(auc_g[pick][mb].mean()))
ga_point = grouped_auc(y_va, score, valid["Coupon_id"].values)
rep["group_auc_bootstrap"] = {
    "official_group_auc_macro": ci_block(ga_point["official_group_auc_macro"], bg_boot["macro"]),
    "group_auc_weighted": ci_block(ga_point["group_auc_weighted"], bg_boot["weighted"]),
    "macro_groups_size_ge10_pos_ge2": ci_block(
        ga_point["macro_groups_size_ge10_pos_ge2"], bg_boot["macro_large"]),
    "n_groups_total": int(n_groups_total),
    "n_groups_used": int(ga_point["n_groups_used"]),
    "n_groups_large": int(big.sum()),
    "note": "组级 cluster bootstrap：按 Coupon_id 整组重抽样，仅统计同时含正负例的组",
}

# ---------- 3. 配对 bootstrap：主模型 vs 静态券面模型 / 业务组合规则 ----------
print("paired bootstrap ...")
clf_a = lgb.LGBMClassifier(**P)
clf_a.fit(train[ABLATION["A_券面距离"]], y_tr)
prob_a = clf_a.predict_proba(valid[ABLATION["A_券面距离"]])[:, 1]
rule_score = (10.0 * (valid["u_prior_consume_days"] > 0).to_numpy()
              + 5.0 * (valid["u_prior_received"] > 0).to_numpy()
              - valid["Distance"].fillna(11.0).to_numpy())
rng_p = np.random.default_rng(SEED + 2)
paired_vals = {"d_auc_A": [], "d_prec_A": [], "d_auc_rule": [], "d_prec_rule": []}
for _ in range(N_BOOT_PAIRED):
    idx = rng_p.integers(0, n, n)
    yb = y_va[idx]
    sm, sa, sr = score[idx], prob_a[idx], rule_score[idx]
    am = float(roc_auc_score(yb, sm))
    aa = float(roc_auc_score(yb, sa))
    ar = float(roc_auc_score(yb, sr))
    paired_vals["d_auc_A"].append(am - aa)
    paired_vals["d_auc_rule"].append(am - ar)
    paired_vals["d_prec_A"].append(top10_precision(yb, sm) - top10_precision(yb, sa))
    paired_vals["d_prec_rule"].append(top10_precision(yb, sm) - top10_precision(yb, sr))


def paired_block(point, arr, digits=4):
    ci = [round(float(np.quantile(arr, 0.025)), digits), round(float(np.quantile(arr, 0.975)), digits)]
    return {
        "point": round(float(point), digits),
        "boot_mean": round(float(np.mean(arr)), digits),
        "ci95": ci,
        "ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
    }


pt_top = topk_table(y_va, score, (0.10,))[0]
pa_top = topk_table(y_va, prob_a, (0.10,))[0]
pr_top = topk_table(y_va, rule_score, (0.10,))[0]
rep["paired_bootstrap"] = {
    "vs_static_model_A": {
        "auc_main": round(point_auc, 4),
        "auc_baseline": round(float(roc_auc_score(y_va, prob_a)), 4),
        "delta_auc": paired_block(point_auc - float(roc_auc_score(y_va, prob_a)), paired_vals["d_auc_A"]),
        "top10_precision_main": pt_top["precision"],
        "top10_precision_baseline": pa_top["precision"],
        "delta_top10_precision": paired_block(
            pt_top["precision"] - pa_top["precision"], paired_vals["d_prec_A"]),
    },
    "vs_business_combo_rule": {
        "top10_precision_main": pt_top["precision"],
        "top10_precision_baseline": pr_top["precision"],
        "delta_auc": paired_block(point_auc - float(roc_auc_score(y_va, rule_score)),
                                  paired_vals["d_auc_rule"]),
        "delta_top10_precision": paired_block(
            pt_top["precision"] - pr_top["precision"], paired_vals["d_prec_rule"]),
    },
    "note": "配对 bootstrap：同一行级重抽样索引同时作用于两组分数；Δ>0 表示主模型更好；A=券面距离 6 维 LightGBM，组合规则=10×有消费+5×有领券历史−距离",
}

# ---------- 4. 时间滚动（扩展训练窗）3 窗复核 ----------
print("rolling windows ...")
roll = []
for name, tr_end, va_start, va_end in ROLLING_FOLDS:
    tr = feat[feat["Date_received"] <= tr_end]
    va = feat[(feat["Date_received"] >= va_start) & (feat["Date_received"] <= va_end)]
    clf = lgb.LGBMClassifier(**P)
    clf.fit(tr[MAIN_FEATURES], tr["label"].to_numpy())
    prob = clf.predict_proba(va[MAIN_FEATURES])[:, 1]
    yv = va["label"].to_numpy()
    ga = grouped_auc(yv, prob, va["Coupon_id"].values)
    tk = topk_table(yv, prob, (0.10,))[0]
    roll.append({
        "window": name,
        "train_range": [int(tr["Date_received"].min()), int(tr_end)],
        "valid_range": [int(va_start), int(va_end)],
        "train_rows": int(len(tr)), "train_rate": round(float(tr["label"].mean()), 4),
        "valid_rows": int(len(va)), "valid_rate": round(float(yv.mean()), 4),
        "auc_global": round(float(roc_auc_score(yv, prob)), 4),
        "official_group_auc_macro": ga["official_group_auc_macro"],
        "top10_precision": tk["precision"], "top10_lift": tk["lift"], "top10_capture": tk["capture"],
    })
    print(name, roll[-1])

roll_auc = [r["auc_global"] for r in roll]
roll_gauc = [r["official_group_auc_macro"] for r in roll]
roll_lift = [r["top10_lift"] for r in roll]
rep["rolling_windows"] = {
    "protocol": "扩展训练窗（expanding）+ 不重叠验证窗，每窗用相同 LightGBM 参数重新训练；不等同于随机 KFold；W3 即主切分，额外独立时间外推证据仅 W1/W2，且扩展训练窗相互包含、彼此重叠",
    "folds": roll,
    "summary": {
        "auc_global": {"mean": round(float(np.mean(roll_auc)), 4),
                       "min": round(float(np.min(roll_auc)), 4),
                       "max": round(float(np.max(roll_auc)), 4)},
        "official_group_auc_macro": {"mean": round(float(np.mean(roll_gauc)), 4),
                                     "min": round(float(np.min(roll_gauc)), 4),
                                     "max": round(float(np.max(roll_gauc)), 4)},
        "top10_lift": {"mean": round(float(np.mean(roll_lift)), 2),
                       "min": round(float(np.min(roll_lift)), 2),
                       "max": round(float(np.max(roll_lift)), 2)},
    },
}

# ---------- 5. 置换重要性（AUC 下降） ----------
print("permutation importance ...")
model_main = joblib.load(DATA / "lgbm_main.pkl")
pi = permutation_importance(
    model_main, valid[MAIN_FEATURES], y_va, scoring="roc_auc",
    n_repeats=5, random_state=SEED, n_jobs=-1,
)
gain_by_feat = {x["feature"]: x for x in rep_prev["main"]["importance"]}
perm = []
for i, feat_name in enumerate(MAIN_FEATURES):
    perm.append({
        "feature": feat_name,
        "auc_drop_mean": round(float(pi.importances_mean[i]), 4),
        "auc_drop_sd": round(float(pi.importances_std[i]), 4),
        "gain_share": gain_by_feat[feat_name]["share"],
        "gain_rank": sorted(gain_by_feat, key=lambda k: -gain_by_feat[k]["gain"]).index(feat_name) + 1,
    })
perm_sorted = sorted(perm, key=lambda x: -x["auc_drop_mean"])
for rank, row in enumerate(perm_sorted, 1):
    row["perm_rank"] = rank
rep["permutation_importance"] = {
    "protocol": "验证窗 205,246 行，打乱单列 5 次，记录 ROC AUC 下降均值；scoring=roc_auc",
    "features": perm_sorted,
    "top10": perm_sorted[:10],
    "note": "置换重要性衡量对全局 AUC 的边际贡献（考虑与其他特征的相关性），与 gain 占比口径不同，不能把 gain 份额直接当独立贡献；仅在验证窗计算、单列打乱 5 次，auc_drop_sd 只反映打乱随机性，不是抽样标准误或置信区间",
}

# ---------- 6. 共线性检查（Spearman 相关） ----------
print("collinearity ...")
corr = feat[MAIN_FEATURES].corr(method="spearman").abs()
pairs = []
cols = list(MAIN_FEATURES)
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        v = corr.iloc[i, j]
        if pd.notna(v):
            pairs.append({"a": cols[i], "b": cols[j], "abs_spearman": round(float(v), 4)})
pairs.sort(key=lambda x: -x["abs_spearman"])
max_corr = {c: round(float(corr.loc[c].drop(c).max()), 4) for c in cols}
rep["collinearity"] = {
    "method": "全样本 1,053,282 行，23 个主特征两两 Spearman 秩相关绝对值",
    "pairs_abs_ge_0_8": int(sum(1 for p in pairs if p["abs_spearman"] >= 0.8)),
    "pairs_abs_ge_0_7": int(sum(1 for p in pairs if p["abs_spearman"] >= 0.7)),
    "top_pairs": pairs[:15],
    "max_abs_corr_by_feature": max_corr,
    "note": "树模型对共线不敏感，但高相关特征会分摊 gain 份额，gain 单项占比不能解读为独立因果贡献；高相关对需结合置换重要性一起看",
}

rep["runtime_seconds"] = round(time.time() - t0, 1)
save_json(rep, OUT / "10_稳健性与诊断.json")
print("saved 10_稳健性与诊断.json in %.1fs" % (time.time() - t0))
print("main bootstrap", {k: v["ci95"] for k, v in rep["main_bootstrap"].items() if isinstance(v, dict)})
print("group bootstrap", {k: v["ci95"] for k, v in rep["group_auc_bootstrap"].items() if isinstance(v, dict)})
print("rolling", [(r["window"], r["auc_global"], r["official_group_auc_macro"], r["top10_lift"]) for r in roll])
print("perm top5", [(x["feature"], x["auc_drop_mean"], x["gain_share"]) for x in perm_sorted[:5]])
print("collinearity >=0.8", rep["collinearity"]["pairs_abs_ge_0_8"], "top3", pairs[:3])
