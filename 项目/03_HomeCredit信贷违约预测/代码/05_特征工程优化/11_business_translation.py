# -*- coding: utf-8 -*-
"""
Home Credit —— 业务口径翻译：排序能力 → 审批模拟指标

回答「结果提升了多少、下放到业务是什么」：
  * 基线模型（v1 宽表 138 维 + 默认参数）与最终模型（RFE K* 子集 + 调优参数）
    在**同一评估集、同一五折划分**下各出一份 OOF 预测；
  * 对两份 OOF 计算审批模拟指标（不编造，全部由预测+真实标签+真实授信金额算出）：
      - KS 值（好坏样本最大分离度，评分卡行业标准）
      - 拒绝率 10% / 20% / 30% 下的：违约捕获率、桶内违约浓度（precision）
      - 授信金额口径：被拦截违约申请的金额占全部违约申请金额的比例
      - 十分位 lift（最高风险档的违约率是底数的几倍）
  * 全部为「按模型排序做拒绝决策」的历史模拟，不代表真实投放结果——报告内注明。

运行（在 05_特征工程优化 目录下）：
    python 11_business_translation.py
产出：
    ../output/business_translation.txt
    ../output/oof_final.npy / oof_base.npy（OOF 预测留档）
"""
import argparse
import gc
import importlib.util
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split

KEY = "SK_ID_CURR"
TARGET = "TARGET"
N_RECENT = 5000
FINAL_ROUNDS, FINAL_ES = 2000, 100

# 与 10_final_config.py 相同（来源 output/optuna_lgbm.txt）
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


def cv_oof(X, yv, params, folds, subset_fn=None):
    oof = np.zeros(len(X))
    for fold, (tr, va) in enumerate(folds, 1):
        itr, ies = train_test_split(tr, test_size=0.10, stratify=yv[tr],
                                    random_state=42)
        idx = None if subset_fn is None else subset_fn(fold)
        Xtr = X.iloc[itr] if idx is None else X.iloc[itr, idx]
        Xes = X.iloc[ies] if idx is None else X.iloc[ies, idx]
        Xva = X.iloc[va] if idx is None else X.iloc[va, idx]
        ds = lgb.Dataset(Xtr, yv[itr])
        dv = lgb.Dataset(Xes, yv[ies], reference=ds)
        m = lgb.train(params, ds, num_boost_round=FINAL_ROUNDS,
                      valid_sets=[dv],
                      callbacks=[lgb.early_stopping(FINAL_ES, verbose=False)])
        oof[va] = m.predict(Xva, num_iteration=m.best_iteration)
        print(f"    fold{fold} 完成", flush=True)
    return oof


def ks_score(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def business_pack(y, p, amt, tag):
    order = np.argsort(-p)                     # 风险从高到低
    ys, ps, as_amt = y[order], p[order], amt[order]
    n = len(y)
    total_pos = int(y.sum())
    total_amt_def = float(amt[y == 1].sum())
    rows = [f"## {tag}", "",
            f"AUC {roc_auc_score(y, p):.5f}  |  PR-AUC {average_precision_score(y, p):.5f}"
            f"  |  KS {ks_score(y, p):.4f}", "",
            "| 拒绝最差申请比例 | 桶内违约数 | 违约捕获率 | 桶内违约浓度 | 拦截违约授信金额占比 |",
            "|---|---|---|---|---|"]
    for k in (0.10, 0.20, 0.30):
        m = int(n * k)
        cap = float(ys[:m].sum()) / total_pos
        prec = float(ys[:m].mean())
        amt_cap = float(as_amt[:m][ys[:m] == 1].sum()) / total_amt_def
        rows.append(f"| {k:.0%} | {int(ys[:m].sum())} | {cap:.1%} | {prec:.1%} | {amt_cap:.1%} |")
    d = max(1, n // 10)
    top_rate = float(ys[:d].mean())
    rows += ["", f"最高风险十分位违约率 {top_rate:.2%}（整体 {y.mean():.2%}，lift {top_rate/y.mean():.2f}x）"]
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(_root, "output"))
    args = ap.parse_args()
    t0 = time.time()

    # ---------- 最终模型 OOF（v4，复用 RFE 每折子集 + 调优参数） ----------
    df = hc.preprocess(pd.read_csv(os.path.join(_root, "output", "wide_table_v4.csv")))
    recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
    eval_idx = df.index.difference(recent)
    dfe = df.loc[eval_idx]
    yv = dfe[TARGET].to_numpy()
    keys = dfe[KEY].to_numpy()
    amt = dfe["AMT_CREDIT"].fillna(0).to_numpy(dtype=float)
    X = dfe.drop(columns=[TARGET, KEY])
    names = list(X.columns)
    tuned = dict(hc.PARAMS)
    tuned.update(TUNED)

    sel = pd.read_csv(os.path.join(_root, "output", "rfe_features.csv"))
    fold_feats = {i: np.array([names.index(f) for f in
                               sel.loc[sel[f"fold{i}"] == True, "feature"]])  # noqa: E712
                  for i in range(1, 6)}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(X, yv))

    print("[业务翻译] 训练最终模型 OOF（v4 RFE 子集 × 调优参数）……", flush=True)
    oof_final = cv_oof(X, yv, tuned, folds, subset_fn=lambda i: fold_feats[i])
    np.save(os.path.join(args.out, "oof_final.npy"), oof_final)
    del df, dfe, X
    gc.collect()

    # ---------- 基线 OOF（v1 138 维 + 默认参数，同一批折、同一次序） ----------
    print("[业务翻译] 训练基线模型 OOF（v1 138 维 × 默认参数）……", flush=True)
    dfb = hc.preprocess(pd.read_csv(os.path.join(_root, "output", "wide_table.csv")))
    assert len(dfb) == 307511
    assert np.array_equal(dfb.loc[eval_idx, KEY].to_numpy(), keys), \
        "v1 行序与 v4 不一致，禁止行号对齐"
    Xb = dfb.loc[eval_idx].drop(columns=[TARGET, KEY])
    oof_base = cv_oof(Xb, yv, hc.PARAMS, folds)
    np.save(os.path.join(args.out, "oof_base.npy"), oof_base)

    # ---------- 业务指标 ----------
    pack_f = business_pack(yv, oof_final, amt, "最终模型（RFE 缩维 × 调优参数）")
    pack_b = business_pack(yv, oof_base, amt, "基线模型（138 维 × 默认参数）")
    rep = ["# 业务口径翻译报告（审批排序模拟）",
           f"评估集 {len(yv)} 行，违约率 {yv.mean():.4%}；"
           f"两模型同一评估集、同一五折划分、同折内早停协议",
           "性质说明：以下为「按模型风险排序做拒绝决策」的历史数据模拟，"
           "不含通过率约束优化与损失/错杀成本结构，不等于真实投放结果。",
           "=" * 76, "", pack_b, "", pack_f, "",
           f"总耗时 {time.time()-t0:.0f}s"]
    report = "\n".join(rep)
    print("\n" + report)
    with open(os.path.join(args.out, "business_translation.txt"), "w",
              encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()
