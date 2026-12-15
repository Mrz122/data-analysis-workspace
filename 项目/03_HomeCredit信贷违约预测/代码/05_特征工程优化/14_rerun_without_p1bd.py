# -*- coding: utf-8 -*-
"""
Home Credit —— 逻辑张力修正实验：物理剔除 P1b/P1d 后重跑最终配置

背景（07 号审计发现 #3）：块级 A/B 判定 P1b（prev 切片 10 维）/ P1d（inst 切片多窗 37 维）
无正增益，但最终 RFE 子集仍含部分这两块的特征——"回退"与"留用"表述冲突。
本实验做绝对严格的修正：把两块 47 维从特征池**物理剔除**，在剩余 254 维池上重跑
折内 RFE（每折 K*）+ 调优参数，得到新最终配置的 OOF 与 holdout 数字。

协议与 07/10 完全一致（同评估集、同五折、折内 10% 早停、RFE 参数同、调优参数同）。
holdout（最近 5,000 申请）为本轮最终配置的**第二次也是最后一次**使用——此后视为半消耗。

运行：python 14_rerun_without_p1bd.py
产出：../output/p1bd_removed_result.txt / rfe_features_nop1bd.csv / oof_final_v2.npy
"""
import argparse
import importlib.util
import os
import time
from collections import Counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

KEY = "SK_ID_CURR"
TARGET = "TARGET"
N_RECENT = 5000
FINAL_ROUNDS, FINAL_ES = 2000, 100
RFE_ROUNDS, RFE_ES, STEP, K_MIN, TOL = 300, 50, 0.25, 20, 0.0005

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
    """折内 RFE：返回 (K*, feats, hist)。只用训练段，早停集只记录内部曲线。"""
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
    tuned = dict(hc.PARAMS)
    tuned.update(TUNED)

    # ---- 剔除集：两个 block CSV 的列即 P1b/P1d 的精确清单 ----
    excluded = set()
    for b in ("p1b_prev_slices", "p1d_inst_slices"):
        cols = pd.read_csv(os.path.join(_root, "output", "p1_blocks", f"{b}.csv"),
                           nrows=0).columns.tolist()
        excluded.update(c for c in cols if c != KEY)
    pool = [c for c in names if c not in excluded]
    print(f"[剔除重跑] 剔除 {len(excluded)} 维（P1b+P1d），特征池 301 → {len(pool)} 维",
          flush=True)
    assert not (excluded & set(pool))
    # 路径1 修复：pool 必须真正物化，否则 OOF 仍是 301 池（ISSUE-01）
    X = X[pool]
    Xh = Xh[pool]
    names = list(X.columns)
    assert X.shape[1] == len(pool), "剔除后特征池维度不符"

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(X))
    picks, kstars, t_fit = [], [], []
    for fold, (tr, va) in enumerate(skf.split(X, yv), 1):
        itr, ies = train_test_split(tr, test_size=0.10, stratify=yv[tr],
                                    random_state=42)
        Xtr, ytr, Xes, yes = X.iloc[itr], yv[itr], X.iloc[ies], yv[ies]
        tt = time.time()
        n_star, auc_star, feats_star = rfe_pick(Xtr, ytr, Xes, yes)
        picks.append([names[i] for i in feats_star])
        kstars.append(n_star)
        idx = np.array(feats_star)
        m = fit_p(Xtr, ytr, Xes, yes, tuned, FINAL_ROUNDS, FINAL_ES, idx)
        oof[va] = m.predict(X.iloc[:, idx].iloc[va],
                            num_iteration=m.best_iteration)
        t_fit.append(round(time.time() - tt, 1))
        print(f"  fold{fold}: K*={n_star}（内部 {auc_star:.5f}）{t_fit[-1]}s", flush=True)

    auc = roc_auc_score(yv, oof)
    ap = average_precision_score(yv, oof)
    rec = float((oof >= 0.5).astype(int)[yv == 1].mean())
    pm = float(oof.mean())
    np.save(os.path.join(args.out, "oof_final_v2.npy"), oof)

    cnt = Counter([c for p in picks for c in p])
    sel = pd.DataFrame({"feature": list(cnt.keys()),
                        "n_folds_selected": [cnt[k] for k in cnt.keys()]})
    for i, p in enumerate(picks, 1):
        sel[f"fold{i}"] = sel["feature"].isin(p)
    sel.sort_values(["n_folds_selected", "feature"],
                    ascending=[False, True]).to_csv(
        os.path.join(args.out, "rfe_features_nop1bd.csv"),
        index=False, encoding="utf-8-sig")

    # ---- holdout：训练段内 RFE（254 维池）→ K* → 调优参数，第二次且最后一次使用 ----
    itr, ies = train_test_split(np.arange(len(X)), test_size=0.10,
                                stratify=yv, random_state=42)
    n_star_h, _, feats_h = rfe_pick(X.iloc[itr], yv[itr], X.iloc[ies], yv[ies])
    idx_h = np.array(feats_h)
    m_h = fit_p(X.iloc[itr], yv[itr], X.iloc[ies], yv[ies],
                tuned, FINAL_ROUNDS, FINAL_ES, idx_h)
    hold_auc = roc_auc_score(yh, m_h.predict(Xh.iloc[:, idx_h],
                                             num_iteration=m_h.best_iteration))
    print(f"holdout：训练段内 RFE K*={n_star_h}，AUC {hold_auc:.5f}", flush=True)

    L = ["# 逻辑张力修正实验：物理剔除 P1b/P1d（47 维）后重跑最终配置",
         f"特征池 301 → {len(pool)} 维；协议与 07/10 完全一致（同评估集/同五折/折内早停/同调优参数）",
         f"每折 K*：{kstars}；holdout 口径训练段内 RFE K*={n_star_h}",
         "=" * 76, "",
         "## 新最终配置（254 维池）", "",
         "| 指标 | 数值 |",
         "|---|---|",
         f"| OOF AUC | **{auc:.5f}** |",
         f"| PR-AUC | {ap:.5f} |",
         f"| 违约召回@0.5 | {rec:.3f} |",
         f"| 预测均值（实际 0.0803） | {pm:.4f} |",
         f"| holdout AUC（第二次使用） | {hold_auc:.5f} |",
         f"| 单折耗时（RFE全过程） | {min(t_fit)}~{max(t_fit)}s |", "",
         f"对照旧最终配置（301 维池，含 P1b/P1d）：OOF 0.78920 / holdout 0.78580",
         f"OOF 差值：{auc-0.78920:+.5f}；holdout 差值：{hold_auc-0.78580:+.5f}", "",
         f"总耗时 {time.time()-t0:.0f}s"]
    rep = "\n".join(L)
    print("\n" + rep)
    with open(os.path.join(args.out, "p1bd_removed_result.txt"), "w",
              encoding="utf-8") as f:
        f.write(rep)


if __name__ == "__main__":
    main()
