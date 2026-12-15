# -*- coding: utf-8 -*-
"""HomeCredit 统计建模：单变量检验 / WOE·IV 分箱 / 逻辑回归评分卡基线 /
概率校准 / 决策曲线 / 跨期稳定性 / 五折稳定性。

全程与 03_复现_HomeCredit 同口径：
  评估集 = 全量剔除 `_p3_const.N_RECENT` 划出的时间外推 holdout；实际规模运行时打印
  OOF 预测直接读 output/oof_base.npy 与 oof_final_v2.npy（同序，已用 AUC 回验）
"""
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from _p3_const import HC_OUT, N_RECENT, SEED, SRC_09

R, OUT = HC_OUT, SRC_09
OUT.mkdir(parents=True, exist_ok=True)

# 业务上能解释、可得性好的原始字段
NUM_FEATS = ["CNT_CHILDREN", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
             "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION",
             "REGION_POPULATION_RELATIVE", "CNT_FAM_MEMBERS",
             "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
             "AMT_REQ_CREDIT_BUREAU_YEAR", "HOUR_APPR_PROCESS_START",
             "DEF_30_CNT_SOCIAL_CIRCLE", "DAYS_LAST_PHONE_CHANGE"]
CAT_FEATS = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
             "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
             "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "REGION_RATING_CLIENT",
             "ORGANIZATION_TYPE"]
FEATS = NUM_FEATS + CAT_FEATS
USE = ["TARGET", "DAYS_ID_PUBLISH"] + FEATS

df = pd.read_csv(R / "wide_table_v4.csv", usecols=USE, low_memory=False)
print(f"读取 {df.shape[0]:,} 行 × {df.shape[1]} 列")

# ---- 评估集划分（与 05_eval_feature_batches.py 完全一致）
recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
ev = df.loc[df.index.difference(recent)].sort_index().reset_index(drop=True)
y = ev.TARGET.to_numpy().astype(int)
print(f"评估集 {len(ev):,} 行，违约率 {y.mean()*100:.4f}%")

BASE = float(y.mean())


# ---------------------------------------------------------------- 指标函数
def auc(yy, s):
    yy, s = np.asarray(yy), np.asarray(s)
    order = np.argsort(s, kind="mergesort")
    ss, ys = s[order], yy[order]
    uniq, inv, cnt = np.unique(ss, return_inverse=True, return_counts=True)
    ranks = np.arange(1, len(s) + 1, dtype=float)
    sumr = np.zeros(len(uniq))
    np.add.at(sumr, inv, ranks)
    sr = (sumr / cnt)[inv]
    n1 = ys.sum()
    n0 = len(ys) - n1
    return float((sr[ys == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ks(yy, s):
    order = np.argsort(-np.asarray(s))
    ys = np.asarray(yy)[order]
    n1, n0 = ys.sum(), len(ys) - ys.sum()
    tpr = np.cumsum(ys) / n1
    fpr = np.cumsum(1 - ys) / n0
    return float(np.max(tpr - fpr))


def pr_auc(yy, s):
    order = np.argsort(-np.asarray(s))
    ys = np.asarray(yy)[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    prec = tp / (tp + fp)
    rec = tp / ys.sum()
    return float(np.trapezoid(prec, rec)) if hasattr(np, "trapezoid") else float(np.trapz(prec, rec))


# ---------------------------------------------------------------- 1. 单变量
def bin_numeric(x_tr, k=10):
    """训练集上的等频边界；返回 (edges, apply 函数)。"""
    v = x_tr.dropna()
    qs = np.linspace(0, 1, k + 1)
    edges = np.unique(np.nanquantile(v, qs))
    if len(edges) < 3:
        edges = np.array([v.min(), v.max()])

    def apply(s):
        b = pd.cut(s, bins=edges, labels=False, include_lowest=True)
        return b.fillna(-1).astype(int).astype(str)
    return edges, apply


def bin_cat(x_tr, k=10):
    vc = x_tr.astype("string").fillna("__NA__").value_counts()
    keep = set(vc.head(k).index)

    def apply(s):
        t = s.astype("string").fillna("__NA__")
        return t.where(t.isin(keep), "__OTHER__").astype(str)
    return keep, apply


def woe_iv(labels, target):
    """labels: 字符串分箱；返回 {bin: woe} 与 IV。"""
    d = pd.DataFrame({"b": labels, "y": target})
    g = d.groupby("b", observed=True).y.agg(["count", "sum"])
    g.columns = ["n", "bad"]
    g["good"] = g.n - g.bad
    tot_bad, tot_good = g.bad.sum(), g.good.sum()
    g["db"] = g.bad / tot_bad
    g["dg"] = g.good / tot_good
    g["woe"] = np.log(((g.good + 0.5) / tot_good) / ((g.bad + 0.5) / tot_bad))
    g["iv"] = (g.dg - g.db) * g.woe
    return g.woe.to_dict(), float(g.iv.sum()), g


rows, woe_tables = [], {}
for c in FEATS:
    x = ev[c]
    miss = float(x.isna().mean() * 100)
    is_num = c in NUM_FEATS
    if is_num:
        _, apply = bin_numeric(x, 10)
        p = float(stats.mannwhitneyu(x[y == 1].dropna(), x[y == 0].dropna(),
                                     alternative="two-sided").pvalue)
        test = "Mann-Whitney U"
    else:
        _, apply = bin_cat(x, 10)
        ct = pd.crosstab(x.astype("string").fillna("__NA__"), y)
        p = float(stats.chi2_contingency(ct)[1]) if ct.shape[1] == 2 else np.nan
        test = "卡方"
    labels = apply(x)
    wmap, iv, tbl = woe_iv(labels, y)
    woe_tables[c] = (apply, wmap, is_num)
    rows.append({"feature": c, "kind": "数值" if is_num else "类别", "test": test,
                 "iv": round(iv, 4), "p_value": p, "missing_pct": round(miss, 2),
                 "n_bins": int(tbl.shape[0])})

uni = pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
uni["iv_level"] = pd.cut(uni.iv, [-1, 0.02, 0.1, 0.3, 99],
                         labels=["几乎无区分力", "弱", "中等", "强"])
uni.to_csv(OUT / "stat_univariate.csv", index=False, encoding="utf-8")
print("\n=== 单变量 IV 排序 ===")
print(uni[["feature", "kind", "iv", "iv_level", "p_value", "missing_pct"]].to_string(index=False))

# ---------------------------------------------------------------- 2. LR 评分卡（折内 WOE）
SEL = uni[uni.iv >= 0.02].feature.tolist()
print(f"\n入模特征 {len(SEL)} 个：{SEL}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_lr = np.zeros(len(ev))
fold_auc_lr, fold_auc_base, fold_auc_final = [], [], []
oof_base = np.load(R / "oof_base.npy")
oof_final = np.load(R / "oof_final_v2.npy")

for tr_idx, va_idx in skf.split(ev, y):
    Xtr = pd.DataFrame(index=range(len(tr_idx)))
    Xva = pd.DataFrame(index=range(len(va_idx)))
    ytr, yva = y[tr_idx], y[va_idx]
    for c in SEL:
        src_tr = ev[c].iloc[tr_idx].reset_index(drop=True)
        src_va = ev[c].iloc[va_idx].reset_index(drop=True)
        if c in NUM_FEATS:
            _, apply = bin_numeric(src_tr, 10)
        else:
            _, apply = bin_cat(src_tr, 10)
        lab_tr, lab_va = apply(src_tr), apply(src_va)
        wmap, _, _ = woe_iv(lab_tr, ytr)
        glob = float(np.log((1 - ytr.mean()) / ytr.mean()))
        Xtr[c] = lab_tr.map(wmap).fillna(glob).to_numpy()
        Xva[c] = lab_va.map(wmap).fillna(glob).to_numpy()

    m = LogisticRegression(C=0.3, max_iter=2000, solver="lbfgs")
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xva)[:, 1]
    oof_lr[va_idx] = p
    fold_auc_lr.append(auc(yva, p))
    fold_auc_base.append(auc(yva, oof_base[va_idx]))
    fold_auc_final.append(auc(yva, oof_final[va_idx]))

print("\n=== 三模型 OOF 指标 ===")
models = [("逻辑回归评分卡", oof_lr), ("LightGBM 基线", oof_base), ("LightGBM 最终", oof_final)]
mrows = []
for name, s in models:
    a, k, pr = auc(y, s), ks(y, s), pr_auc(y, s)
    mrows.append({"model": name, "auc": round(a, 5), "ks": round(k, 4),
                  "pr_auc": round(pr, 5),
                  "brier": round(float(np.mean((s - y) ** 2)), 5)})
    print(f"  {name:14s} AUC {a:.5f}  KS {k:.4f}  PR-AUC {pr:.5f}")
pd.DataFrame(mrows).to_csv(OUT / "stat_models.csv", index=False, encoding="utf-8")

# 全量重训一次，拿系数（用于解读方向）
Xfull = pd.DataFrame(index=range(len(ev)))
for c in SEL:
    src = ev[c]
    _, apply = bin_numeric(src, 10) if c in NUM_FEATS else bin_cat(src, 10)
    lab = apply(src)
    wmap, _, _ = woe_iv(lab, y)
    Xfull[c] = lab.map(wmap).fillna(0).to_numpy()
lr_full = LogisticRegression(C=0.3, max_iter=2000, solver="lbfgs").fit(Xfull, y)
coef = pd.DataFrame({"feature": SEL, "coef": lr_full.coef_[0].round(4)})
coef["odds_ratio"] = np.exp(coef.coef).round(3)
coef = coef.sort_values("coef", ascending=False).reset_index(drop=True)
coef.to_csv(OUT / "stat_lr_coef.csv", index=False, encoding="utf-8")
print("\n=== LR 系数（WOE 编码，正=抬升风险）===")
print(coef.to_string(index=False))

# ---------------------------------------------------------------- 3. 校准
cal_rows, cal_metrics = [], {}
for name, s in models:
    q = pd.qcut(pd.Series(s).rank(method="first"), 10, labels=False)
    t = pd.DataFrame({"b": q, "p": s, "y": y}).groupby("b").agg(
        pred=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    for b, r in t.iterrows():
        cal_rows.append({"model": name, "bin": int(b) + 1,
                         "pred_pct": round(r.pred * 100, 3),
                         "actual_pct": round(r.actual * 100, 3),
                         "n": int(r.n)})
    ece = float((t.n / t.n.sum() * (t.actual - t.pred).abs()).sum())
    cal_metrics[name] = {"ece": round(ece, 5),
                         "brier": round(float(np.mean((s - y) ** 2)), 5),
                         "mean_pred": round(float(s.mean()), 5)}
pd.DataFrame(cal_rows).to_csv(OUT / "stat_calibration.csv", index=False, encoding="utf-8")
print("\n=== 校准 ===")
for k, v in cal_metrics.items():
    print(f"  {k:14s} ECE {v['ece']:.4f}  Brier {v['brier']:.5f}  预测均值 {v['mean_pred']:.5f}（实际 {BASE:.5f}）")

# ---------------------------------------------------------------- 4. 决策曲线
thr = np.round(np.arange(0.05, 0.51, 0.01), 2)
dca = []
for pt in thr:
    w = pt / (1 - pt)
    row = {"threshold_pct": round(pt * 100, 1),
           "treat_all": round((BASE - (1 - BASE) * w) * 100, 3)}
    for name, s in models[1:]:
        flag = s >= pt
        tpr = (flag & (y == 1)).sum() / (y == 1).sum()
        fpr = (flag & (y == 0)).sum() / (y == 0).sum()
        row["nb_" + ("base" if "基线" in name else "final")] = round((tpr - fpr * w) * 100, 3)
    dca.append(row)
pd.DataFrame(dca).to_csv(OUT / "stat_dca.csv", index=False, encoding="utf-8")
print(f"\n=== 决策曲线 === 阈值 {thr[0]:.2f}~{thr[-1]:.2f}")
d = pd.DataFrame(dca)
best = d.loc[d.nb_final.idxmax()]
print(f"  最终模型净收益峰值 {best.nb_final:.2f}（相对全部样本）@ 阈值 {best.threshold_pct}%")

# ---------------------------------------------------------------- 5. 跨期稳定性
mid = ev.DAYS_ID_PUBLISH.median()
early = ev.DAYS_ID_PUBLISH >= mid      # 更早申请（DAYS_ID_PUBLISH 越大越早）
late = ~early
split_rows = []
for tag, msk in [("早期申请（前 50%）", early), ("近期申请（后 50%）", late)]:
    yy = y[msk.to_numpy()]
    for name, s in models:
        ss = s[msk.to_numpy()]
        split_rows.append({"segment": tag, "model": name, "n": int(msk.sum()),
                           "default_pct": round(float(yy.mean() * 100), 3),
                           "auc": round(auc(yy, ss), 5), "ks": round(ks(yy, ss), 4)})
split = pd.DataFrame(split_rows)
split.to_csv(OUT / "stat_segments.csv", index=False, encoding="utf-8")
print("\n=== 跨期分段 ===")
print(split.to_string(index=False))

# 分数分布 PSI（10 箱，用最终模型）
edges = np.nanquantile(oof_final, np.linspace(0, 1, 11))
edges[0], edges[-1] = -np.inf, np.inf


def dist(s, mask):
    b = pd.cut(s[mask.to_numpy()], bins=edges, labels=False)
    c = pd.Series(b).value_counts(normalize=True).sort_index()
    idx = pd.RangeIndex(10)
    return c.reindex(idx, fill_value=0.0).to_numpy()


pe, pl = dist(oof_final, early), dist(oof_final, late)
psi_bins = np.where((pe == 0) | (pl == 0), 0, (pl - pe) * np.log(pl / np.maximum(pe, 1e-12)))
PSI = float(psi_bins.sum())
psi_df = pd.DataFrame({"bin": [f"D{i+1}" for i in range(10)],
                       "early_pct": (pe * 100).round(2),
                       "late_pct": (pl * 100).round(2),
                       "psi": psi_bins.round(4)})
psi_df.to_csv(OUT / "stat_psi.csv", index=False, encoding="utf-8")
print(f"\n=== 分数分布 PSI（早 vs 近）=== {PSI:.4f} → "
      f"{'稳定' if PSI < 0.1 else ('需关注' if PSI < 0.25 else '显著漂移')}")
print(psi_df.to_string(index=False))

# ---------------------------------------------------------------- 6. 五折稳定性
folds = pd.DataFrame({"fold": [f"F{i+1}" for i in range(5)],
                      "lr": np.round(fold_auc_lr, 5),
                      "base": np.round(fold_auc_base, 5),
                      "final": np.round(fold_auc_final, 5)})
folds.to_csv(OUT / "stat_folds.csv", index=False, encoding="utf-8")
print("\n=== 五折 AUC ===")
print(folds.to_string(index=False))
print("  均值±sd：",
      " | ".join(f"{k} {folds[k].mean():.5f}±{folds[k].std(ddof=1):.5f}" for k in ["lr", "base", "final"]))

# ---------------------------------------------------------------- 摘要
summary = {
    "n_eval": int(len(ev)), "base_rate_pct": round(BASE * 100, 4),
    "n_features_screened": len(FEATS), "n_features_selected": len(SEL),
    "iv_top": uni.head(5)[["feature", "iv"]].to_dict("records"),
    "models": mrows,
    "calibration": cal_metrics,
    "dca_peak": {"threshold_pct": float(best.threshold_pct), "nb_final": float(best.nb_final),
                 "nb_base": float(best.nb_base)},
    "psi": round(PSI, 4),
    "folds": {k: {"mean": round(float(folds[k].mean()), 5),
                  "sd": round(float(folds[k].std(ddof=1)), 5)} for k in ["lr", "base", "final"]},
}
(OUT / "stat_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
print("\n=== summary ===")
print(json.dumps(summary, ensure_ascii=False, indent=2)[:1600])
