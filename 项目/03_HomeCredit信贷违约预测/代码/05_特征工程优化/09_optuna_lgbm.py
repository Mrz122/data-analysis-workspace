# -*- coding: utf-8 -*-
"""
Home Credit —— Optuna(TPE) 贝叶斯优化 LightGBM

需求（用户 2026-10-16）：在目前基础上（v4 全量 301 维，基线 OOF AUC 0.78707）
用贝叶斯优化 LightGBM 超参数。

归因纪律（本项目评估协议的延续，防 winner's curse）：
  1. **调参目标**用 3 折快协议（每折内部再切 10% 做早停，boosting 上限 800）——省时；
  2. 选出的最优参数用 **完整五折协议**（与 05 完全同口径：2000 轮 / ES100 / 折内早停）重评；
  3. 最后在**从未参与任何选择的 holdout**（最近 5000 个申请，违约率 10.5%）上做
     一次性确认：默认参数 vs 调优参数各训一次。holdout 数字才是对外可引用的确认值。

搜索空间（log 均匀覆盖数量级；learning_rate 一并搜索，ES 自动配轮数）：
  num_leaves / max_depth / learning_rate / feature_fraction / bagging_fraction /
  min_data_in_leaf / lambda_l1 / lambda_l2 / min_gain_to_split

运行（在 05_特征工程优化 目录下）：
    python 09_optuna_lgbm.py --wide ../output/wide_table_v4.csv --trials 40
产出：
    ../output/optuna_lgbm.txt     报告（最优参数 / 五折重评 / holdout 确认）
    ../output/optuna_trials.csv   全部试验记录
"""
import argparse
import importlib.util
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

KEY = "SK_ID_CURR"
TARGET = "TARGET"
N_RECENT = 5000
TUNE_ROUNDS, TUNE_ES, TUNE_FOLDS = 800, 50, 3
FINAL_ROUNDS, FINAL_ES = 2000, 100

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)

_spec = importlib.util.spec_from_file_location(
    "hc_eval", os.path.join(_here, "05_eval_feature_batches.py"))
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)      # 复用 preprocess / PARAMS（默认参数）

import optuna                      # noqa: E402
optuna.logging.set_verbosity(optuna.logging.WARNING)


def fit_predict(Xtr, ytr, Xes, yes, Xva, params, rounds, es):
    ds = lgb.Dataset(Xtr, ytr)
    dv = lgb.Dataset(Xes, yes, reference=ds)
    m = lgb.train(params, ds, num_boost_round=rounds, valid_sets=[dv],
                  callbacks=[lgb.early_stopping(es, verbose=False)])
    return m.predict(Xva, num_iteration=m.best_iteration), m


def cv_oof(X, yv, params, n_splits, rounds, es, seed=42):
    """n 折 OOF：折内 90/10 早停（早停集与验证折不加权、不参与选择）。"""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    for tr, va in skf.split(X, yv):
        itr, ies = train_test_split(tr, test_size=0.10, stratify=yv[tr],
                                    random_state=seed)
        p, _ = fit_predict(X.iloc[itr], yv[itr], X.iloc[ies], yv[ies],
                           X.iloc[va], params, rounds, es)
        oof[va] = p
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wide", default=os.path.join(_root, "output", "wide_table_v4.csv"))
    ap.add_argument("--out", default=os.path.join(_root, "output"))
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--timeout", type=int, default=7200)
    args = ap.parse_args()

    t0 = time.time()
    df = hc.preprocess(pd.read_csv(args.wide))
    recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
    eval_idx = df.index.difference(recent)
    dfe, dfh = df.loc[eval_idx], df.loc[recent]
    X, yv = dfe.drop(columns=[TARGET, KEY]), dfe[TARGET].to_numpy()
    Xh, yh = dfh.drop(columns=[TARGET, KEY]), dfh[TARGET].to_numpy()
    print(f"[Optuna] 评估集 {len(X)} 行（违约率 {yv.mean():.4%}）；"
          f"holdout {len(Xh)} 行（违约率 {yh.mean():.4%}，从未参与任何选择）", flush=True)

    # ------------------------------------------------ 1) TPE 调参（3 折快协议）
    skf = StratifiedKFold(n_splits=TUNE_FOLDS, shuffle=True, random_state=42)
    fold_ix = list(skf.split(X, yv))

    def objective(trial):
        p = dict(hc.PARAMS)
        p.update({
            "num_leaves": trial.suggest_int("num_leaves", 16, 128),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 0.95),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 0.95),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 500, log=True),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
            "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 1.0),
        })
        aucs = []
        for tr, va in fold_ix:
            itr, ies = train_test_split(tr, test_size=0.10, stratify=yv[tr],
                                        random_state=42)
            pred, _ = fit_predict(X.iloc[itr], yv[itr], X.iloc[ies], yv[ies],
                                  X.iloc[va], p, TUNE_ROUNDS, TUNE_ES)
            aucs.append(roc_auc_score(yv[va], pred))
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=args.trials, timeout=args.timeout,
                   show_progress_bar=False)
    best = dict(hc.PARAMS)
    best.update(study.best_params)
    trials_df = study.trials_dataframe()
    trials_df.to_csv(os.path.join(args.out, "optuna_trials.csv"),
                     index=False, encoding="utf-8-sig")
    print(f"[Optuna] {len(study.trials)} 次试验完成, 最优 3 折 AUC "
          f"{study.best_value:.5f}, 耗时 {time.time()-t0:.0f}s", flush=True)
    for k, v in study.best_params.items():
        print(f"    {k} = {v}")

    # ------------------------------------------------ 2) 完整五折重评（同 05 口径）
    oof_def = cv_oof(X, yv, hc.PARAMS, 5, FINAL_ROUNDS, FINAL_ES)
    oof_best = cv_oof(X, yv, best, 5, FINAL_ROUNDS, FINAL_ES)

    def met(oof):
        return (roc_auc_score(yv, oof), average_precision_score(yv, oof),
                float((oof >= 0.5).astype(int)[yv == 1].mean()), float(oof.mean()))

    m_def, m_best = met(oof_def), met(oof_best)

    # ------------------------------------------------ 3) holdout 一次性确认
    res_h = {}
    for tag, params in [("default", hc.PARAMS), ("tuned", best)]:
        itr, ies = train_test_split(np.arange(len(X)), test_size=0.10,
                                    stratify=yv, random_state=42)
        pred, _ = fit_predict(X.iloc[itr], yv[itr], X.iloc[ies], yv[ies],
                              Xh, params, FINAL_ROUNDS, FINAL_ES)
        res_h[tag] = roc_auc_score(yh, pred)

    L = ["# LightGBM 贝叶斯优化报告（Optuna TPE）",
         f"特征集: {os.path.basename(args.wide)} 全量 {X.shape[1]} 维；"
         f"评估集 {len(X)} 行（违约率 {yv.mean():.4%}）；"
         f"holdout {len(Xh)} 行（违约率 {yh.mean():.4%}）",
         f"试验数 {len(study.trials)}，调参协议 3 折 / {TUNE_ROUNDS} 轮 / ES{TUNE_ES}；"
         f"终评协议 5 折 / {FINAL_ROUNDS} 轮 / ES{FINAL_ES}（与 05 完全同口径）",
         "=" * 80, "",
         "## 一、最优参数", ""]
    L += [f"{k} = {v}" for k, v in study.best_params.items()]
    L += ["", "## 二、完整五折 OOF（同口径对比）", "",
          "| 配置 | OOF AUC | PR-AUC | 违约召回@0.5 | 预测均值 |",
          "|---|---|---|---|---|",
          f"| 默认参数 | {m_def[0]:.5f} | {m_def[1]:.5f} | {m_def[2]:.3f} | {m_def[3]:.4f} |",
          f"| **调优参数** | **{m_best[0]:.5f}** | {m_best[1]:.5f} | {m_best[2]:.3f} | "
          f"{m_best[3]:.4f} |",
          f"| 增量 | **{m_best[0]-m_def[0]:+.5f}** | {m_best[1]-m_def[1]:+.5f} | | |",
          "",
          "> 注意：调优参数在同一套五折 OOF 上选出，此处 OOF 增量含选择性乐观"
          "（winner's curse）；对外引用以第三行 holdout 确认为准。",
          "",
          "## 三、holdout 一次性确认（最近 5000 申请，从未参与任何选择）", "",
          "| 配置 | holdout AUC |", "|---|---|",
          f"| 默认参数 | {res_h['default']:.5f} |",
          f"| 调优参数 | {res_h['tuned']:.5f} |",
          f"| 增量 | **{res_h['tuned']-res_h['default']:+.5f}** |",
          "",
          f"总耗时 {time.time()-t0:.0f}s"]
    rep = "\n".join(L)
    print("\n" + rep)
    with open(os.path.join(args.out, "optuna_lgbm.txt"), "w", encoding="utf-8") as f:
        f.write(rep)


if __name__ == "__main__":
    main()
