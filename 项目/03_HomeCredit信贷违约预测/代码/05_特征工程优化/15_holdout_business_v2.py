# -*- coding: utf-8 -*-
"""
Home Credit —— 254 维池 holdout 修正 + 业务指标 v2

修正 14 号脚本疏漏：holdout 段 RFE 误用全量 301 池（K*=301 即证据），
此处按 254 维池（剔除 P1b/P1d）重跑训练段内 RFE → 调优参数 → holdout AUC；
并用 oof_final_v2.npy 重算业务口径（KS / 捕获率 / 金额捕获 / 利润曲线），
产出 v2 文件供简历证据链引用（v1 文件对应被取代的 301 池配置，留档）。

运行：python 15_holdout_business_v2.py
产出：../output/holdout_v2.txt / business_translation_v2.txt / profit_curve_v2.csv
"""
import argparse
import importlib.util
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

KEY = "SK_ID_CURR"
TARGET = "TARGET"
N_RECENT = 5000
FINAL_ROUNDS, FINAL_ES = 2000, 100
RFE_ROUNDS, RFE_ES, STEP, K_MIN, TOL = 300, 50, 0.25, 20, 0.0005
R_BASE, LGD_BASE = 0.08, 0.65
R_GRID = (0.05, 0.08, 0.12)
LGD_GRID = (0.50, 0.65, 0.80)
ALPHAS = np.round(np.arange(0.50, 1.0001, 0.01), 2)

TUNED = {
    "num_leaves": 46, "max_depth": 10, "learning_rate": 0.02002227137965441,
    "feature_fraction": 0.5583411960334569, "bagging_fraction": 0.8269352699438411,
    "min_data_in_leaf": 213, "lambda_l1": 0.00010684634011167691,
    "lambda_l2": 1.2894651261041656e-08, "min_gain_to_split": 0.7636020763945113,
}

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)

_spec = importlib.util.spec_from_file_location(
    "hc_eval", os.path.join(_here, "05_eval_feature_batches.py"))
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)
_spec2 = importlib.util.spec_from_file_location(
    "hc_rfe", os.path.join(_here, "07_rfe_feature_selection.py"))
rfe = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(rfe)


def fit_p(X, y, Xes, yes, params, rounds, es, idx=None):
    Xtr = X if idx is None else X.iloc[:, idx]
    Xev = Xes if idx is None else Xes.iloc[:, idx]
    ds = lgb.Dataset(Xtr, y)
    dv = lgb.Dataset(Xev, yes, reference=ds)
    return lgb.train(params, ds, num_boost_round=rounds, valid_sets=[dv],
                     callbacks=[lgb.early_stopping(es, verbose=False)])


def rfe_pick(Xtr, ytr, Xes, yes):
    feats, hist = list(range(Xtr.shape[1])), []
    while True:
        a_es, gain, _, _ = rfe.fit(Xtr, ytr, Xes, yes, RFE_ROUNDS, RFE_ES, feats)
        hist.append((len(feats), float(a_es), list(feats)))
        if len(feats) <= K_MIN:
            break
        order = np.argsort(gain)[::-1]
        feats = [feats[i] for i in order[: len(feats) - max(int(len(feats) * STEP), 1)]]
    best_in = max(a for _, a, _ in hist)
    n_star, auc_star, feats_star = min(
        (h for h in hist if h[1] >= best_in - TOL), key=lambda h: h[0])
    return n_star, auc_star, feats_star


def ks_score(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def business_pack(y, p, amt, tag):
    order = np.argsort(-p)
    ys, as_amt = y[order], amt[order]
    n, total_pos = len(y), int(y.sum())
    total_amt_def = float(amt[y == 1].sum())
    rows = [f"## {tag}", "",
            f"AUC {roc_auc_score(y, p):.5f}  |  PR-AUC {average_precision_score(y, p):.5f}"
            f"  |  KS {ks_score(y, p):.4f}", "",
            "| 拒绝最差申请比例 | 桶内违约数 | 违约捕获率 | 桶内违约浓度 | 拦截违约授信金额占比 |",
            "|---|---|---|---|---|"]
    for k in (0.10, 0.20, 0.30):
        m = int(n * k)
        rows.append(f"| {k:.0%} | {int(ys[:m].sum())} | "
                    f"{float(ys[:m].sum())/total_pos:.1%} | {float(ys[:m].mean()):.1%} | "
                    f"{float(as_amt[:m][ys[:m]==1].sum())/total_amt_def:.1%} |")
    d = max(1, n // 10)
    top = float(ys[:d].mean())
    rows += ["", f"最高风险十分位违约率 {top:.2%}（整体 {y.mean():.2%}，lift {top/y.mean():.2f}x）"]
    return "\n".join(rows)


def profit_curve(y, p, amt, r, lgd):
    ev = (1 - p) * amt * r - p * amt * lgd
    order = np.argsort(p)
    cum = np.cumsum(ev[order])
    idx = np.maximum((ALPHAS * len(y)).astype(int) - 1, 0)
    return cum[idx] / amt.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(_root, "output"))
    args = ap.parse_args()
    t0 = time.time()

    df = hc.preprocess(pd.read_csv(os.path.join(_root, "output", "wide_table_v4.csv")))
    recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
    eval_idx = df.index.difference(recent)
    dfe, dfh = df.loc[eval_idx], df.loc[recent]
    X, yv = dfe.drop(columns=[TARGET, KEY]), dfe[TARGET].to_numpy()
    Xh, yh = dfh.drop(columns=[TARGET, KEY]), dfh[TARGET].to_numpy()
    names = list(X.columns)
    amt = dfe["AMT_CREDIT"].fillna(0).to_numpy(dtype=float)
    tuned = dict(hc.PARAMS)
    tuned.update(TUNED)

    excluded = set()
    for b in ("p1b_prev_slices", "p1d_inst_slices"):
        cols = pd.read_csv(os.path.join(_root, "output", "p1_blocks", f"{b}.csv"),
                           nrows=0).columns.tolist()
        excluded.update(c for c in cols if c != KEY)
    pool = [c for c in names if c not in excluded]
    print(f"[修正] 254 维池 holdout 重跑（池 {len(pool)} 维）", flush=True)

    itr, ies = train_test_split(np.arange(len(X)), test_size=0.10,
                                stratify=yv, random_state=42)
    Xp = X[pool]                     # 修正：holdout RFE 必须在 254 维池上进行
    n_star_h, auc_star_h, feats_h = rfe_pick(Xp.iloc[itr], yv[itr], Xp.iloc[ies], yv[ies])
    idx_h = np.array(feats_h)
    m_h = fit_p(Xp.iloc[itr], yv[itr], Xp.iloc[ies], yv[ies],
                tuned, FINAL_ROUNDS, FINAL_ES, idx_h)
    hold_auc = roc_auc_score(yh, m_h.predict(Xh[pool].iloc[:, idx_h],
                                             num_iteration=m_h.best_iteration))
    print(f"holdout（254池）：K*={n_star_h}（内部 {auc_star_h:.5f}），AUC {hold_auc:.5f}",
          flush=True)

    oof_f = np.load(os.path.join(args.out, "oof_final_v2.npy"))
    oof_b = np.load(os.path.join(args.out, "oof_base.npy"))
    pack_f = business_pack(yv, oof_f, amt, "最终模型（254 维池 RFE × 调优参数）")
    pack_b = business_pack(yv, oof_b, amt, "基线模型（138 维 × 默认参数）")

    prof_f = profit_curve(yv, oof_f, amt, R_BASE, LGD_BASE)
    prof_b = profit_curve(yv, oof_b, amt, R_BASE, LGD_BASE)
    pd.DataFrame({"approval_rate": ALPHAS, "profit_pct_base": prof_b,
                  "profit_pct_final": prof_f}).to_csv(
        os.path.join(args.out, "profit_curve_v2.csv"), index=False,
        encoding="utf-8-sig")
    peak_f, peak_b = float(prof_f.max()), float(prof_b.max())
    a_f = float(ALPHAS[int(np.argmax(prof_f))])
    ev_f = ((1 - oof_f) * amt * R_BASE - oof_f * amt * LGD_BASE)
    ok = ev_f > 0
    ev_stats = (float(ok.mean()), float(yv[ok].mean()), float(ev_f[ok].sum()/amt.sum()))

    L = ["# 254 维池 holdout 修正 + 业务口径 v2",
         f"评估集 {len(yv)} 行（违约率 {yv.mean():.4%}）；holdout {len(Xh)} 行"
         f"（违约率 {yh.mean():.4%}；截至本脚本运行为第二次使用，累计口径见 README 评估纪律）",
         "=" * 76, "",
         f"holdout（训练段内 RFE K*={n_star_h}，254 维池）：AUC {hold_auc:.5f}",
         f"（对照 301 池旧值 0.78580；默认参数 0.78486）", "",
         pack_b, "", pack_f, "",
         f"利润曲线（r={R_BASE:.0%}/LGD={LGD_BASE:.0%}）：基线峰值 {peak_b:.3%}，"
         f"最终峰值 {peak_f:.3%} @ 通过率 {a_f:.0%}；不筛选 "
         f"{(1-yv.mean())*R_BASE - yv.mean()*LGD_BASE:.3%}",
         f"EV 阈值规则（p<{R_BASE/(R_BASE+LGD_BASE):.1%}）：通过率 {ev_stats[0]:.1%}，"
         f"通过者违约浓度 {ev_stats[1]:.2%}，利润率 {ev_stats[2]:.3%}", "",
         f"总耗时 {time.time()-t0:.0f}s"]
    rep = "\n".join(L)
    print("\n" + rep)
    with open(os.path.join(args.out, "holdout_v2.txt"), "w", encoding="utf-8") as f:
        f.write(rep)
    with open(os.path.join(args.out, "business_translation_v2.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n\n".join([pack_b, pack_f]) + "\n")


if __name__ == "__main__":
    main()
