# -*- coding: utf-8 -*-
"""S5b 稳健性与诊断：bootstrap CI、配对检验、分组稳健性、置换重要性、共线性。

产出 out/08_稳健性与诊断.json
说明：OOF 分数来自 5 折模型；bootstrap 只量化评估集抽样不确定性，不含重训方差。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA, SEED  # noqa: E402
from features import MAIN_FEATURES, CAT_COLS  # noqa: E402
from modeling import LGB_PARAMS, make_folds, prep_lgb_frame, load_features  # noqa: E402
import lightgbm as lgb  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
oof = pd.read_parquet(DATA / "oof_scores.parquet")
y = oof["label"].to_numpy()
s = oof["lgb_score"].to_numpy()
lr = oof["lr_score"].to_numpy()
rule = oof["rule_combo"].to_numpy()
n = len(y)
base = float(y.mean())
m10 = max(1, int(round(0.10 * n)))


def ks(yy, ss):
    fpr, tpr, _ = roc_curve(yy, ss)
    return float(np.max(tpr - fpr))


def top10_prec(yy, ss):
    idx = np.argpartition(-ss, m10 - 1)[:m10]
    return float(yy[idx].mean())


def ci_block(point, arr, digits=4):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    return {
        "point": round(float(point), digits),
        "boot_mean": round(float(arr.mean()), digits),
        "boot_sd": round(float(arr.std(ddof=1)), digits),
        "ci95": [round(float(np.quantile(arr, 0.025)), digits),
                 round(float(np.quantile(arr, 0.975)), digits)],
    }


# ---------- 1. 主指标 bootstrap 95% CI ----------
print("bootstrap main ...")
N_BOOT = 1000
rng = np.random.default_rng(SEED)
boot = {k: [] for k in ["auc", "ks", "pr_auc", "brier", "top10_precision",
                        "top10_lift", "top10_capture", "thr020_precision",
                        "thr020_recall", "thr020_flagged_share"]}
for _ in range(N_BOOT):
    idx = rng.integers(0, n, n)
    yb, sb = y[idx], s[idx]
    bb = float(yb.mean())
    boot["auc"].append(float(roc_auc_score(yb, sb)))
    boot["ks"].append(ks(yb, sb))
    boot["pr_auc"].append(float(average_precision_score(yb, sb)))
    boot["brier"].append(float(brier_score_loss(yb, sb)))
    p10 = top10_prec(yb, sb)
    boot["top10_precision"].append(p10)
    boot["top10_lift"].append(p10 / bb if bb else np.nan)
    boot["top10_capture"].append(float(yb[np.argpartition(-sb, m10 - 1)[:m10]].sum() / yb.sum()) if yb.sum() else np.nan)
    sel = sb >= 0.20
    if sel.any() and yb.sum():
        boot["thr020_precision"].append(float(yb[sel].mean()))
        boot["thr020_recall"].append(float(yb[sel].sum() / yb.sum()))
    else:
        boot["thr020_precision"].append(np.nan)
        boot["thr020_recall"].append(np.nan)
    boot["thr020_flagged_share"].append(float(sel.mean()))

sel0 = s >= 0.20
point = {
    "auc": float(roc_auc_score(y, s)),
    "ks": ks(y, s),
    "pr_auc": float(average_precision_score(y, s)),
    "brier": float(brier_score_loss(y, s)),
    "top10_precision": top10_prec(y, s),
    "top10_lift": top10_prec(y, s) / base,
    "top10_capture": float(y[np.argpartition(-s, m10 - 1)[:m10]].sum() / y.sum()),
    "thr020_precision": float(y[sel0].mean()),
    "thr020_recall": float(y[sel0].sum() / y.sum()),
    "thr020_flagged_share": float(sel0.mean()),
}
rep = {
    "protocol": {
        "rows": n, "seed": SEED, "bootstrap_n": N_BOOT, "paired_bootstrap_n": 500,
        "note": ("行级有放回 bootstrap（每次 n=199,717；一行=一位客户，无重复客户），百分位 95% CI；"
                 "OOF 分数来自 5 个折模型，CI 只反映评估集抽样不确定性，不含模型重训方差；"
                 "无时间轴，无法给时间漂移区间"),
    },
    "main_bootstrap": {
        "auc": ci_block(point["auc"], boot["auc"]),
        "ks": ci_block(point["ks"], boot["ks"]),
        "pr_auc": ci_block(point["pr_auc"], boot["pr_auc"]),
        "brier": ci_block(point["brier"], boot["brier"]),
        "top10_precision": ci_block(point["top10_precision"], boot["top10_precision"]),
        "top10_lift": ci_block(point["top10_lift"], boot["top10_lift"], digits=2),
        "top10_capture": ci_block(point["top10_capture"], boot["top10_capture"]),
        "threshold_0.20": {
            "precision": ci_block(point["thr020_precision"], boot["thr020_precision"]),
            "recall": ci_block(point["thr020_recall"], boot["thr020_recall"]),
            "flagged_share": ci_block(point["thr020_flagged_share"], boot["thr020_flagged_share"]),
        },
    },
}

# ---------- 2. 配对 bootstrap：主模型 vs Logistic / 组合规则 ----------
print("paired bootstrap ...")
N_PAIRED = 500
rng_p = np.random.default_rng(SEED + 1)
pv = {"d_auc_lr": [], "d_prec_lr": [], "d_auc_rule": [], "d_prec_rule": []}
for _ in range(N_PAIRED):
    idx = rng_p.integers(0, n, n)
    yb = y[idx]
    sm, sl, sr = s[idx], lr[idx], rule[idx]
    pv["d_auc_lr"].append(float(roc_auc_score(yb, sm) - roc_auc_score(yb, sl)))
    pv["d_auc_rule"].append(float(roc_auc_score(yb, sm) - roc_auc_score(yb, sr)))
    pv["d_prec_lr"].append(top10_prec(yb, sm) - top10_prec(yb, sl))
    pv["d_prec_rule"].append(top10_prec(yb, sm) - top10_prec(yb, sr))


def paired_block(pt, arr):
    a = np.asarray(arr, dtype=float)
    ci = [round(float(np.quantile(a, 0.025)), 4), round(float(np.quantile(a, 0.975)), 4)]
    return {
        "point": round(float(pt), 4),
        "boot_mean": round(float(a.mean()), 4),
        "ci95": ci,
        "ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
    }


rep["paired_bootstrap"] = {
    "vs_logistic": {
        "auc_main": round(point["auc"], 4),
        "auc_baseline": round(float(roc_auc_score(y, lr)), 4),
        "delta_auc": paired_block(point["auc"] - float(roc_auc_score(y, lr)), pv["d_auc_lr"]),
        "top10_precision_main": round(point["top10_precision"], 4),
        "top10_precision_baseline": round(top10_prec(y, lr), 4),
        "delta_top10_precision": paired_block(point["top10_precision"] - top10_prec(y, lr), pv["d_prec_lr"]),
    },
    "vs_rule_combo": {
        "auc_main": round(point["auc"], 4),
        "auc_baseline": round(float(roc_auc_score(y, rule)), 4),
        "delta_auc": paired_block(point["auc"] - float(roc_auc_score(y, rule)), pv["d_auc_rule"]),
        "top10_precision_main": round(point["top10_precision"], 4),
        "top10_precision_baseline": round(top10_prec(y, rule), 4),
        "delta_top10_precision": paired_block(point["top10_precision"] - top10_prec(y, rule), pv["d_prec_rule"]),
    },
    "note": "配对 bootstrap 共用同一重抽样索引；LGB 主模型 5 折 OOF vs Logistic 5 折 OOF（同折同索引）/ 确定性组合规则",
}

# ---------- 3. 分组稳健性（branch / supplier / area） ----------
print("group robustness ...")
grp_rep = {}
for col, min_rows, min_pos in [("branch_id", 500, 30), ("supplier_id", 1000, 30), ("area_id", 500, 20)]:
    rows = []
    for key, sub in oof.groupby(col):
        yy = sub["label"].to_numpy()
        ss = sub["lgb_score"].to_numpy()
        if len(sub) < min_rows or yy.sum() < min_pos or yy.sum() == len(yy):
            continue
        rows.append({
            "group": str(key), "rows": int(len(sub)),
            "default_rate": round(float(yy.mean()), 4),
            "auc": round(float(roc_auc_score(yy, ss)), 4),
        })
    rows.sort(key=lambda r: r["auc"])
    aucs = np.array([r["auc"] for r in rows])
    ns = np.array([r["rows"] for r in rows])
    grp_rep[col] = {
        "criteria": f"rows>={min_rows} 且 positives>={min_pos}",
        "n_groups_used": int(len(rows)),
        "row_share_covered": round(float(ns.sum() / n), 4) if len(rows) else 0.0,
        "auc_macro": round(float(aucs.mean()), 4) if len(rows) else None,
        "auc_weighted": round(float(np.average(aucs, weights=ns)), 4) if len(rows) else None,
        "auc_min": round(float(aucs.min()), 4) if len(rows) else None,
        "auc_p25": round(float(np.quantile(aucs, 0.25)), 4) if len(rows) else None,
        "auc_median": round(float(np.median(aucs)), 4) if len(rows) else None,
        "auc_p75": round(float(np.quantile(aucs, 0.75)), 4) if len(rows) else None,
        "auc_max": round(float(aucs.max()), 4) if len(rows) else None,
        "lowest5": rows[:5],
        "highest5": rows[-5:],
    }
rep["group_robustness"] = {
    "note": "非官方分组指标，仅检验不同机构/区域子样本排序是否同向；子群 AUC 低于整体常见于组内违约率差异被组间均值解释（辛普森），不能据此说模型对某机构无效",
    **grp_rep,
}

# ---------- 4. 置换重要性（第 1 折模型 + 第 1 折验证集） ----------
print("permutation importance ...")
f = load_features()
X = prep_lgb_frame(f[MAIN_FEATURES])
folds = make_folds(y)
tr, va = folds[0]
cat_cols = [c for c in CAT_COLS if c in X.columns]
m = lgb.LGBMClassifier(**LGB_PARAMS)
m.fit(X.iloc[tr], y[tr], categorical_feature=cat_cols)
pi = permutation_importance(m, X.iloc[va], y[va], scoring="roc_auc",
                            n_repeats=5, random_state=SEED, n_jobs=4)
import json
main_eval = json.load(open(OUT / "07_主模型评估.json", encoding="utf-8"))
gain_map = {r["feature"]: r for r in main_eval["main"]["importance_gain"]}
perm = []
for i, feat in enumerate(MAIN_FEATURES):
    g = gain_map.get(feat, {})
    perm.append({
        "feature": feat,
        "auc_drop_mean": round(float(pi.importances_mean[i]), 4),
        "auc_drop_sd": round(float(pi.importances_std[i]), 4),
        "gain_share": g.get("gain_share"),
        "gain_rank": g.get("rank"),
    })
perm.sort(key=lambda r: -r["auc_drop_mean"])
for i, r in enumerate(perm, 1):
    r["perm_rank"] = i
rep["permutation_importance"] = {
    "protocol": "第 1 折训练模型（159,773 行）在第 1 折验证集（39,943 行）上逐列打乱 5 次，记录 ROC AUC 下降均值；仅单折",
    "top10": perm[:10],
    "all": perm[:20],
    "note": "ΔAUC 衡量对全局 AUC 的边际贡献（已计入特征相关性）；±SD 仅反映 5 次打乱随机性，不是抽样标准误或置信区间；gain 份额与置换重要性口径不同",
}

# ---------- 5. 共线性（Spearman） ----------
print("collinearity ...")
corr = f[MAIN_FEATURES].corr(method="spearman").abs()
cols = list(MAIN_FEATURES)
pairs = []
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        v = corr.iloc[i, j]
        if pd.notna(v):
            pairs.append({"a": cols[i], "b": cols[j], "abs_spearman": round(float(v), 4)})
pairs.sort(key=lambda x: -x["abs_spearman"])
max_corr = {c: round(float(corr.loc[c].drop(c).max()), 4) for c in cols}
rep["collinearity"] = {
    "method": "全样本 199,717 行，39 个主特征两两 Spearman 秩相关绝对值（含类别编码列）",
    "pairs_abs_ge_0_8": int(sum(1 for p in pairs if p["abs_spearman"] >= 0.8)),
    "pairs_abs_ge_0_7": int(sum(1 for p in pairs if p["abs_spearman"] >= 0.7)),
    "top_pairs": pairs[:15],
    "max_abs_corr_by_feature": max_corr,
    "note": "树模型对共线不敏感但 gain 会在高相关特征间分摊；已主动剔除完全共线的 total_* 汇总列与重复比率，残余相关（如 ltv/outstanding_to_asset）需结合置换重要性解读",
}
rep["runtime_seconds"] = round(time.time() - t0, 1)
save_json(rep, OUT / "08_稳健性与诊断.json")
print("saved 08_稳健性与诊断.json in %.1fs" % (time.time() - t0))
print("ci auc", rep["main_bootstrap"]["auc"])
print("paired vs lr", rep["paired_bootstrap"]["vs_logistic"]["delta_auc"])
print("group branch", grp_rep["branch_id"])
print("perm top5", [(r["feature"], r["auc_drop_mean"]) for r in perm[:5]])
print("collinearity >=0.8", rep["collinearity"]["pairs_abs_ge_0_8"], "top3", pairs[:3])
