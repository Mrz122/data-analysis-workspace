# -*- coding: utf-8 -*-
"""
Home Credit —— 最终配置评估：RFE 缩维版 A（每折 K* 子集）× Optuna 调优参数

用户决策（2026-10-16）：特征配置采纳 RFE 缩维版 A。
本脚本回答：调优参数（09 号实验产出）叠加到 A 配置上，最终数字是多少。

数字来源与纪律：
  * 每折特征子集：直接复用 rfe_features.csv 中 fold1..fold5 的入选标记
    （即 07 号实验的折内选择结果，选择过程未接触任何验证折）；
  * 调优参数：output/optuna_lgbm.txt（40 次 TPE 试验，3 折快协议选出）；
  * A 配置 + 默认参数 = 0.78673（07 号实验已出，直接引用，不重跑）；
  * holdout 确认：在全部 302,511 行上镜像 CV 流程——训练段内做一次 RFE 选 K*，
    再分别用默认/调优参数训练，预测从未参与任何选择的 holdout（最近 5000 申请）。

运行（在 05_特征工程优化 目录下）：
    python 10_final_config.py
产出：../output/final_config.txt
"""
import argparse
import importlib.util
import os
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

KEY = "SK_ID_CURR"
TARGET = "TARGET"
N_RECENT = 5000
FINAL_ROUNDS, FINAL_ES = 2000, 100
RFE_ROUNDS, RFE_ES, STEP, K_MIN, TOL = 300, 50, 0.25, 20, 0.0005

# 来自 output/optuna_lgbm.txt（2026-10-16，40 次 TPE 试验；base = 05 的默认 PARAMS）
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
_spec2.loader.exec_module(rfe)     # 复用 RFE sweep（注意其 fit() 硬编码默认参数）


def fit_p(X, y, Xes, yes, params, rounds, es, idx=None):
    """带 params 的训练（07 的 fit() 只用默认参数，无法注入调优参数）。
    返回模型；预测由调用方用对应列子集完成。"""
    Xtr = X if idx is None else X.iloc[:, idx]
    Xev = Xes if idx is None else Xes.iloc[:, idx]
    ds = lgb.Dataset(Xtr, y)
    dv = lgb.Dataset(Xev, yes, reference=ds)
    return lgb.train(params, ds, num_boost_round=rounds, valid_sets=[dv],
                     callbacks=[lgb.early_stopping(es, verbose=False)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wide", default=os.path.join(_root, "output", "wide_table_v4.csv"))
    ap.add_argument("--out", default=os.path.join(_root, "output"))
    args = ap.parse_args()

    t0 = time.time()
    df = hc.preprocess(pd.read_csv(args.wide))
    recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
    eval_idx = df.index.difference(recent)
    dfe, dfh = df.loc[eval_idx], df.loc[recent]
    X, yv = dfe.drop(columns=[TARGET, KEY]), dfe[TARGET].to_numpy()
    Xh, yh = dfh.drop(columns=[TARGET, KEY]), dfh[TARGET].to_numpy()
    names = list(X.columns)

    # ---- 每折 K* 子集（复用 07 号实验的折内选择结果） ----
    sel = pd.read_csv(os.path.join(_root, "output", "rfe_features.csv"))
    fold_feats = {}
    for i in range(1, 6):
        feats = sel.loc[sel[f"fold{i}"] == True, "feature"].tolist()  # noqa: E712
        fold_feats[i] = [names.index(f) for f in feats]
        print(f"fold{i}: {len(feats)} 维", flush=True)

    tuned = dict(hc.PARAMS)
    tuned.update(TUNED)

    # ---- 5 折 OOF：A 配置 × 调优参数 ----
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(X))
    t_fit = []
    for fold, (tr, va) in enumerate(skf.split(X, yv), 1):
        idx = np.array(fold_feats[fold])
        itr, ies = train_test_split(tr, test_size=0.10, stratify=yv[tr],
                                    random_state=42)
        t1 = time.time()
        m = fit_p(X.iloc[itr], yv[itr], X.iloc[ies], yv[ies],
                  tuned, FINAL_ROUNDS, FINAL_ES, idx)
        oof[va] = m.predict(X.iloc[:, idx].iloc[va],
                            num_iteration=m.best_iteration)
        t_fit.append(round(time.time() - t1, 1))
        print(f"fold{fold} 完成 ({t_fit[-1]}s)", flush=True)

    auc = roc_auc_score(yv, oof)
    ap = average_precision_score(yv, oof)
    rec = float((oof >= 0.5).astype(int)[yv == 1].mean())
    pm = float(oof.mean())

    # ---- holdout 确认：训练段内做一次 RFE 选 K*，默认/调优各训一次 ----
    itr, ies = train_test_split(np.arange(len(X)), test_size=0.10,
                                stratify=yv, random_state=42)
    feats, hist = list(range(X.shape[1])), []
    while True:
        a_es, gain, _, _ = rfe.fit(X.iloc[itr], yv[itr], X.iloc[ies], yv[ies],
                                   RFE_ROUNDS, RFE_ES, feats)
        hist.append((len(feats), float(a_es), list(feats)))
        print(f"holdout-RFE {len(feats)} 维 -> 早停AUC {a_es:.5f}", flush=True)
        if len(feats) <= K_MIN:
            break
        order = np.argsort(gain)[::-1]
        feats = [feats[i] for i in order[: len(feats) - max(int(len(feats) * STEP), 1)]]
    best_in = max(a for _, a, _ in hist)
    n_star, _, feats_star = min((h for h in hist if h[1] >= best_in - TOL),
                                key=lambda h: h[0])
    idx_h = np.array(feats_star)
    print(f"holdout 配置 RFE K* = {n_star} 维", flush=True)

    res_h = {}
    for tag, params in [("default", hc.PARAMS), ("tuned", tuned)]:
        m = fit_p(X.iloc[itr], yv[itr], X.iloc[ies], yv[ies],
                  params, FINAL_ROUNDS, FINAL_ES, idx_h)
        res_h[tag] = roc_auc_score(
            yh, m.predict(Xh.iloc[:, idx_h], num_iteration=m.best_iteration))

    L = ["# 最终配置报告：RFE 缩维版 A × Optuna 调优参数",
         f"特征: v4 全量 301 维 → 每折 K* 子集 [Â={len(fold_feats[1])}, "
         f"{len(fold_feats[2])}, {len(fold_feats[3])}, {len(fold_feats[4])}, "
         f"{len(fold_feats[5])}]（复用 07 号折内选择，未接触验证折）",
         f"参数: Optuna 40 次 TPE 试验最优（output/optuna_lgbm.txt）",
         f"评估集 {len(X)} 行 / holdout {len(Xh)} 行（违约率 "
         f"{yv.mean():.4%} / {yh.mean():.4%}）",
         "=" * 80, "",
         "## 一、五折 OOF（同口径）", "",
         "| 配置 | OOF AUC | PR-AUC | 违约召回@0.5 | 预测均值 | 单折训练(s) |",
         "|---|---|---|---|---|---|",
         "| A + 默认参数（07 号实验） | 0.78673 | 0.27730 | 0.049 | 0.0793 | 15~24 |",
         f"| **A + 调优参数** | **{auc:.5f}** | {ap:.5f} | {rec:.3f} | {pm:.4f} | "
         f"{min(t_fit)}~{max(t_fit)} |",
         "| 全量 301 + 默认（05 号基线） | 0.78707 | 0.27741 | 0.048 | 0.0794 | ~40-60 |",
         "| 全量 301 + 调优（09 号实验） | 0.78983 | 0.28240 | 0.049 | 0.0787 | — |",
         f"| A 配置调参增量 | **{auc-0.78673:+.5f}** | | | | |",
         "",
         "## 二、holdout 一次性确认（A 口径：训练段内 RFE 选 K*=" f"{n_star} 维）",
         "",
         "| 配置 | holdout AUC |", "|---|---|",
         f"| 默认参数 | {res_h['default']:.5f} |",
         f"| 调优参数 | {res_h['tuned']:.5f} |",
         f"| 增量 | **{res_h['tuned']-res_h['default']:+.5f}** |",
         "",
         f"总耗时 {time.time()-t0:.0f}s"]
    rep = "\n".join(L)
    print("\n" + rep)
    with open(os.path.join(args.out, "final_config.txt"), "w", encoding="utf-8") as f:
        f.write(rep)


if __name__ == "__main__":
    main()
