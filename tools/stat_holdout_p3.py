# -*- coding: utf-8 -*-
"""HomeCredit —— 在时间外推 holdout 上复验统计建模结论

背景：09_统计建模 的报告与图表基于开发集五折 OOF，从未触碰由 `_p3_const.N_RECENT`
      划出的时间外推 holdout。本脚本补这一步。

重要：该 holdout 在本脚本编写（2026-11-15）前已被消耗 2 次（optuna 参数确认、
      p1bd 剔除重跑），原作者在 14_rerun_without_p1bd.py 注明「此后视为半消耗」。
      本轮为第 3 次使用，只能作为参考性外推检查，不能称干净留出。

口径：测试集预测来自「254 维池（剔除 P1b/P1d）+ 固定调参、五折早停」的五个 GBDT 平均，
      不做折内 RFE，与 14_rerun_without_p1bd.py 的单模型 holdout（K*=108）是两套协议，
      仅用于检查排序能力在外推样本上是否量级一致；OOF 列仍取最终配置 oof_final_v2.npy。

产出：
  _src/holdout_models.csv     三模型在测试集上的 AUC/KS/PR-AUC/Brier/校准
  _src/holdout_calibration.csv 测试集分档校准
  _src/holdout_decile.csv      测试集十分位违约率
  _src/holdout_dca.csv         测试集决策曲线
  _src/holdout_auc_se.json     AUC 的 bootstrap 标准误与 OOF-测试集差值检验
"""
import importlib.util
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from _p3_const import HC_DIR, N_RECENT, SEED, SRC_09

TARGET, KEY = "TARGET", "SK_ID_CURR"
ES_FRAC = 0.10
N_ROUNDS, ES_ROUNDS = 2000, 100

TUNED = {
    "objective": "binary", "metric": "auc", "verbose": -1, "seed": SEED,
    "num_leaves": 46, "max_depth": 10, "learning_rate": 0.02002227137965441,
    "feature_fraction": 0.5583411960334569, "bagging_fraction": 0.8269352699438411,
    "bagging_freq": 1, "min_data_in_leaf": 213,
    "lambda_l1": 0.00010684634011167691, "lambda_l2": 1.2894651261041656e-08,
    "min_gain_to_split": 0.7636020763945113,
}

ROOT, OUT = HC_DIR, SRC_09
OUT.mkdir(parents=True, exist_ok=True)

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
LR_FEATS = NUM_FEATS + CAT_FEATS


# ---------------------------------------------------------------- 指标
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
    if n1 == 0 or n0 == 0:
        return np.nan
    return (sr[ys == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ks(yy, s):
    order = np.argsort(-np.asarray(s))
    ys = np.asarray(yy)[order]
    n1, n0 = ys.sum(), len(ys) - ys.sum()
    tpr = np.cumsum(ys) / n1
    fpr = np.cumsum(1 - ys) / n0
    return float(np.max(np.abs(tpr - fpr)))


def pr_auc(yy, s):
    yy, s = np.asarray(yy), np.asarray(s)
    order = np.argsort(-s, kind="mergesort")
    ys = yy[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(np.sum(prec * ys) / ys.sum())


def ece(yy, s, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    tot, n = 0.0, len(yy)
    for i in range(bins):
        m = (s >= edges[i]) & (s < edges[i + 1] if i < bins - 1 else s <= 1)
        if m.sum() == 0:
            continue
        tot += m.sum() * abs(s[m].mean() - yy[m].mean())
    return float(tot / n)


def net_benefit(yy, s, pt):
    treat = s >= pt
    tp = int((treat & (yy == 1)).sum())
    fp = int((treat & (yy == 0)).sum())
    n = len(yy)
    return tp / n - fp / n * pt / (1 - pt)


def boot_auc_se(yy, s, B=500, seed=SEED):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(yy == 1)
    neg = np.flatnonzero(yy == 0)
    out = np.empty(B)
    for i in range(B):
        idx = np.concatenate((rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)))
        out[i] = auc(yy[idx], s[idx])
    return float(out.std(ddof=1))


# ---------------------------------------------------------------- WOE 工具
# 与 09_统计建模/stat_model_p3.py 完全一致（good/bad 方向、缺失单独成类、不外溢）
def bin_numeric(x_tr, k=10):
    v = x_tr.dropna()
    edges = np.unique(np.nanquantile(v, np.linspace(0, 1, k + 1)))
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
    d = pd.DataFrame({"b": labels, "y": target})
    g = d.groupby("b", observed=True).y.agg(["count", "sum"])
    g.columns = ["n", "bad"]
    g["good"] = g.n - g.bad
    tb, tg = g.bad.sum(), g.good.sum()
    g["woe"] = np.log(((g.good + 0.5) / tg) / ((g.bad + 0.5) / tb))
    g["iv"] = ((g.good / tg) - (g.bad / tb)) * g.woe
    return g.woe.to_dict(), float(g.iv.sum()), g


# ---------------------------------------------------------------- 载入
t0 = time.time()
spec = importlib.util.spec_from_file_location(
    "hc_eval", str(ROOT / "05_特征工程优化" / "05_eval_feature_batches.py"))
hc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hc)

print("[1/5] 读宽表 …")
df = pd.read_csv(ROOT / "output" / "wide_table_v4.csv", low_memory=False)
print(f"  {df.shape[0]:,} 行 × {df.shape[1]} 列")

recent_idx = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
hold = df.loc[recent_idx].sort_values("DAYS_ID_PUBLISH", ascending=False).reset_index(drop=True)
ev = df.loc[df.index.difference(recent_idx)].sort_index().reset_index(drop=True)
yh = hold[TARGET].to_numpy().astype(int)
y = ev[TARGET].to_numpy().astype(int)
print(f"  训练+验证池 {len(ev):,} 行（{y.mean()*100:.4f}%）")
print(f"  时间外推测试集 {len(hold):,} 行（{yh.mean()*100:.4f}%，违约 {yh.sum():,} 例）")

FEAT_COLS = [c for c in df.columns if c not in (TARGET, KEY)]
excluded = set()
for b in ("p1b_prev_slices", "p1d_inst_slices"):
    cols = pd.read_csv(ROOT / "output" / "p1_blocks" / f"{b}.csv", nrows=0).columns.tolist()
    excluded.update(c for c in cols if c != KEY)
FEAT_COLS = [c for c in FEAT_COLS if c not in excluded]
assert len(FEAT_COLS) == 254, len(FEAT_COLS)
print(f"  特征 {len(FEAT_COLS)} 维（已剔除 P1b/P1d {len(excluded)} 维）")

Xe = hc.preprocess(ev[FEAT_COLS])
Xh = hc.preprocess(hold[FEAT_COLS])
# 类别列必须共享同一套 categories，否则 fold 内缺失的取值在两表里编码不一致
for c in Xe.select_dtypes(include="category").columns:
    cats = pd.Index(sorted(set(Xe[c].cat.categories) | set(Xh[c].cat.categories)))
    Xe[c] = Xe[c].cat.set_categories(cats)
    Xh[c] = Xh[c].cat.set_categories(cats)
ye, yhv = pd.Series(y), pd.Series(yh)

# ---------------------------------------------------------------- GBDT 五折 → 测试集
print("[2/5] GBDT 五折训练并预测测试集 …")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_gb = np.zeros(len(ev))
ph_gb = np.zeros(len(hold))
for k, (tr, va) in enumerate(skf.split(Xe, ye), 1):
    itr, ies = train_test_split(tr, test_size=ES_FRAC, stratify=ye.iloc[tr], random_state=SEED)
    ds_tr = lgb.Dataset(Xe.iloc[itr], ye.iloc[itr])
    ds_es = lgb.Dataset(Xe.iloc[ies], ye.iloc[ies], reference=ds_tr)
    m = lgb.train(TUNED, ds_tr, num_boost_round=N_ROUNDS, valid_sets=[ds_es],
                  callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
    oof_gb[va] = m.predict(Xe.iloc[va], num_iteration=m.best_iteration)
    ph_gb += m.predict(Xh, num_iteration=m.best_iteration) / 5
    print(f"  fold{k}: best_iter={m.best_iteration:4d}  "
          f"va_auc={auc(ye.iloc[va], oof_gb[va]):.5f}  "
          f"hold_auc(fold)={auc(yhv, m.predict(Xh, num_iteration=m.best_iteration)):.5f}")
print(f"  OOF AUC {auc(y, oof_gb):.5f}（254 维池五折集成，固定调参、无折内 RFE）")
print(f"  测试集 AUC（5 折平均）{auc(yh, ph_gb):.5f}（对照 14 号单模型 holdout 0.78604）")

# ---------------------------------------------------------------- 已有 OOF 分数
oof_base = np.load(ROOT / "output" / "oof_base.npy")
oof_final = np.load(ROOT / "output" / "oof_final_v2.npy")

# ---------------------------------------------------------------- LR 五折 → 测试集
print("[3/5] 逻辑回归评分卡五折训练并预测测试集 …")
uni = pd.read_csv(OUT / "stat_univariate.csv")
SEL = uni[uni.iv >= 0.02].feature.tolist()
oof_lr = np.zeros(len(ev))
ph_lr = np.zeros(len(hold))
for tr, va in skf.split(ev, y):
    Xtr = pd.DataFrame(index=range(len(tr)))
    Xva = pd.DataFrame(index=range(len(va)))
    Xho = pd.DataFrame(index=range(len(hold)))
    ytr = y[tr]
    glob = float(np.log((1 - ytr.mean()) / ytr.mean()))
    for c in SEL:
        src_tr = ev[c].iloc[tr].reset_index(drop=True)
        src_va = ev[c].iloc[va].reset_index(drop=True)
        src_ho = hold[c].reset_index(drop=True)
        _, apply = bin_numeric(src_tr, 10) if c in NUM_FEATS else bin_cat(src_tr, 10)
        lab_tr, lab_va, lab_ho = apply(src_tr), apply(src_va), apply(src_ho)
        wmap, _, _ = woe_iv(lab_tr, ytr)
        Xtr[c] = lab_tr.map(wmap).fillna(glob).to_numpy()
        Xva[c] = lab_va.map(wmap).fillna(glob).to_numpy()
        Xho[c] = lab_ho.map(wmap).fillna(glob).to_numpy()
    m = LogisticRegression(C=0.3, max_iter=2000, solver="lbfgs")
    m.fit(Xtr, ytr)
    oof_lr[va] = m.predict_proba(Xva)[:, 1]
    ph_lr += m.predict_proba(Xho)[:, 1] / 5
print(f"  OOF AUC {auc(y, oof_lr):.5f}（对照 0.73675）")
print(f"  测试集 AUC {auc(yh, ph_lr):.5f}")

# ---------------------------------------------------------------- 指标汇总
print("[4/5] 汇总指标 …")
rows = []
pairs = [("逻辑回归评分卡", oof_lr, ph_lr),
         ("LightGBM 基线", oof_base, None),
         ("LightGBM 最终", oof_final, ph_gb)]
for name, so, sh in pairs:
    r = {"model": name,
         "oof_auc": round(auc(y, so), 5), "oof_ks": round(ks(y, so), 4),
         "oof_pr": round(pr_auc(y, so), 5),
         "oof_pred_mean": round(float(so.mean()) * 100, 3),
         "oof_brier": round(float(np.mean((so - y) ** 2)), 5),
         "oof_ece": round(ece(y, so) * 100, 3)}
    if sh is not None:
        r.update({"hold_n": len(yh),
                  "hold_auc": round(auc(yh, sh), 5),
                  "hold_ks": round(ks(yh, sh), 4),
                  "hold_pr": round(pr_auc(yh, sh), 5),
                  "hold_pred_mean": round(float(sh.mean()) * 100, 3),
                  "hold_actual": round(float(yh.mean()) * 100, 3),
                  "hold_brier": round(float(np.mean((sh - yh) ** 2)), 5),
                  "hold_ece": round(ece(yh, sh) * 100, 3),
                  "auc_gap": round(auc(yh, sh) - auc(y, so), 5),
                  "ks_gap": round(ks(yh, sh) - ks(y, so), 4)})
    rows.append(r)
    print("  ", r)
md = pd.DataFrame(rows)
md.to_csv(OUT / "holdout_models.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------- 校准分档（最终模型）
cal = []
sh = ph_gb
edges = np.quantile(sh, np.linspace(0, 1, 6))
for i in range(5):
    m = (sh >= edges[i]) & (sh <= edges[i + 1] if i == 4 else sh < edges[i + 1])
    if m.sum() == 0:
        continue
    cal.append({"bin": f"Q{i+1}", "n": int(m.sum()),
                "pred_pct": round(float(sh[m].mean()) * 100, 2),
                "actual_pct": round(float(yh[m].mean()) * 100, 2),
                "n_bad": int(yh[m].sum())})
cal = pd.DataFrame(cal)
cal["gap_pp"] = (cal.actual_pct - cal.pred_pct).round(2)
cal.to_csv(OUT / "holdout_calibration.csv", index=False, encoding="utf-8")
print("\n  测试集校准（五等分）：")
print(cal.to_string(index=False))

# ---------------------------------------------------------------- 十分位
order = np.argsort(-sh)
dec = []
for i in range(10):
    idx = order[i * len(sh) // 10:(i + 1) * len(sh) // 10]
    dec.append({"d": i + 1, "n": len(idx),
                "bad_n": int(yh[idx].sum()),
                "rate_pct": round(float(yh[idx].mean()) * 100, 2)})
dec = pd.DataFrame(dec)
dec["lift"] = (dec.rate_pct / (yh.mean() * 100)).round(2)
dec.to_csv(OUT / "holdout_decile.csv", index=False, encoding="utf-8")
print("\n  测试集十分位：")
print(dec.to_string(index=False))

# ---------------------------------------------------------------- DCA
dca = []
for pt in np.floor(np.linspace(5, 60, 23)).astype(int):
    p = pt / 100
    dca.append({"threshold_pct": int(pt),
                "model_final": round(net_benefit(yh, sh, p) * 100, 2),
                "treat_all": round(net_benefit(yh, np.ones_like(sh), p) * 100, 2)})
dca = pd.DataFrame(dca)
dca.to_csv(OUT / "holdout_dca.csv", index=False, encoding="utf-8")
print("\n  测试集 DCA（阈值 5%~60%）：")
print(dca.to_string(index=False))

# ---------------------------------------------------------------- SE 与差值检验
print("[5/5] AUC 标准误与 OOF-测试集差值 …")
se_h = boot_auc_se(yh, sh, B=500)
se_o = boot_auc_se(y, oof_final, B=200)
gap = auc(yh, sh) - auc(y, oof_final)
res = {
    "hold_n": len(yh), "hold_bad": int(yh.sum()),
    "hold_auc": round(auc(yh, sh), 5), "hold_auc_se": round(se_h, 5),
    "oof_n": len(y), "oof_auc": round(auc(y, oof_final), 5),
    "oof_auc_se": round(se_o, 5),
    "auc_gap": round(gap, 5),
    "gap_se": round(float(np.hypot(se_h, se_o)), 5),
    "gap_z": round(gap / float(np.hypot(se_h, se_o)), 2),
    "hold_95ci": [round(auc(yh, sh) - 1.96 * se_h, 5),
                  round(auc(yh, sh) + 1.96 * se_h, 5)],
    "note": ("holdout 已被消耗 2 次（optuna 参数确认、p1bd 剔除重跑），"
             "本轮为第 3 次使用，仅作参考性外推检查；测试集预测为 254 维池五折集成"
             "（固定调参、无折内 RFE），非 14 号单模型 holdout"),
    "elapsed_s": round(time.time() - t0, 1),
}
(OUT / "holdout_auc_se.json").write_text(
    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))
np.save(OUT / "_hold_p_gbdt.npy", ph_gb)
np.save(OUT / "_hold_p_lr.npy", ph_lr)
print(f"\n总耗时 {time.time()-t0:.0f}s")
