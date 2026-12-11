# -*- coding: utf-8 -*-
"""
Home Credit —— PCA 降维实验（折内拟合，验证折只 transform）

需求（用户 2026-10-16）：尝试 PCA 降维，看能否进一步提升 AUC。

协议（与 05/06/07 完全同口径，可直接对比）：
  * 同一评估集（302,511 行）+ 同一五折划分（seed=42）+ 折内 90/10 早停；
  * **全部预处理只在训练折内拟合**（imputer / scaler / PCA），验证折与早停集只 transform
    ——PCA 在全量上 fit 属于传导性泄漏，本实验从协议上杜绝；
  * 数值列：中位数填充 → 标准化 → PCA(K)；**类别列原样透传**（LightGBM 原生处理，
    给 PCA 最大的获胜机会——不把 ORGANIZATION_TYPE 这类强特征扔掉）；
  * 变体：
      K=None  只填充+标准化、不降维 —— **隔离对照组**：区分「中位数填充的代价」与「PCA 的效果」
      K∈{30, 50, 100, 150}  PCA 降维档位
  * PCA 不能吃 NaN：填充不可避免，故 K=None 对照必须跑，否则归因不清。

运行（在 05_特征工程优化 目录下）：
    python 08_pca_experiment.py --wide ../output/wide_table_v4.csv
产出：../output/pca_experiment.txt
"""
import argparse
import importlib.util
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

KEY = "SK_ID_CURR"
TARGET = "TARGET"
N_RECENT = 5000
FINAL_ROUNDS = 2000
FINAL_ES = 100
KS = [30, 50, 100, 150]          # None 控制组自动加在最前

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)

_spec = importlib.util.spec_from_file_location(
    "hc_eval", os.path.join(_here, "05_eval_feature_batches.py"))
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)      # 复用 preprocess / PARAMS（同一超参）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wide", default=os.path.join(_root, "output", "wide_table_v4.csv"))
    ap.add_argument("--out", default=os.path.join(_root, "output"))
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    t0 = time.time()
    df = hc.preprocess(pd.read_csv(args.wide))
    recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
    eval_idx = df.index.difference(recent)
    dfe = df.loc[eval_idx]
    yv = dfe[TARGET].to_numpy()
    num_cols = [c for c in dfe.columns
                if c not in (TARGET, KEY) and dfe[c].dtype.kind in "fi"]
    cat_cols = [c for c in dfe.columns
                if c not in (TARGET, KEY) and str(dfe[c].dtype) == "category"]
    Xnum = dfe[num_cols].astype(np.float64)
    Xcat = dfe[cat_cols]
    print(f"[PCA] 数值 {len(num_cols)} 维 + 类别 {len(cat_cols)} 维透传, "
          f"{len(dfe)} 行, 违约率 {yv.mean():.4%}", flush=True)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    variants = [None] + KS
    oof = {k: np.zeros(len(dfe)) for k in variants}
    evr = {k: [] for k in KS}          # explained variance ratio
    cost = {k: [] for k in variants}

    for fold, (tr, va) in enumerate(skf.split(Xnum, yv), 1):
        itr, ies = train_test_split(tr, test_size=0.10, stratify=yv[tr],
                                    random_state=42)
        # ---- 预处理只在训练段(itr)拟合 ----
        imp = SimpleImputer(strategy="median").fit(Xnum.iloc[itr])
        sca = StandardScaler().fit(imp.transform(Xnum.iloc[itr]))
        Zitr = sca.transform(imp.transform(Xnum.iloc[itr]))
        Zies = sca.transform(imp.transform(Xnum.iloc[ies]))
        Zva = sca.transform(imp.transform(Xnum.iloc[va]))
        Ztr = sca.transform(imp.transform(Xnum.iloc[tr]))

        for k in variants:
            t1 = time.time()
            if k is None:
                Aitr, Aies, Ava, Atr = Zitr, Zies, Zva, Ztr
                cols = [f"n{i}" for i in range(Ztr.shape[1])]
            else:
                pca = PCA(n_components=k, random_state=42).fit(Ztr)
                Aitr, Aies, Ava, Atr = (pca.transform(Z) for Z in
                                        (Zitr, Zies, Zva, Ztr))
                evr[k].append(float(pca.explained_variance_ratio_.sum()))
                cols = [f"pc{i}" for i in range(k)]

            def frame(A, idx):
                Xp = pd.DataFrame(A, columns=cols, index=idx)
                for c in cat_cols:                      # 类别列透传
                    Xp[c] = Xcat.iloc[idx][c].to_numpy()
                return Xp

            ds = lgb.Dataset(frame(Aitr, itr), yv[itr])
            dv = lgb.Dataset(frame(Aies, ies), yv[ies], reference=ds)
            m = lgb.train(hc.PARAMS, ds, num_boost_round=FINAL_ROUNDS,
                          valid_sets=[dv],
                          callbacks=[lgb.early_stopping(FINAL_ES, verbose=False)])
            oof[k][va] = m.predict(frame(Ava, va),
                                   num_iteration=m.best_iteration)
            cost[k].append(round(time.time() - t1, 1))
        print(f"fold{fold} 完成: " + "  ".join(
            f"K={k}:{cost[k][-1]}s" for k in variants), flush=True)

    L = ["# PCA 降维实验报告（折内拟合，验证折只 transform）",
         f"输入: {os.path.basename(args.wide)}；评估集 {len(dfe)} 行，"
         f"违约率 {yv.mean():.4%}",
         "协议: 数值列 中位数填充→标准化→PCA(K)（全部只在训练折拟合）；"
         "类别列原样透传；早停集取训练折内 10%",
         f"对照基线: 全特征 301 维 AUC 0.78707（feature_batch_auc.txt）；"
         f"RFE 折内 K* AUC 0.78673（rfe_selection.txt）",
         "=" * 80, "",
         "## 一、OOF 指标", "",
         "| 变体 | 特征数 | 五折填充后方差解释率 | OOF AUC | ΔAUC vs 全特征 | PR-AUC | 预测均值 | 每折均耗时(s) |",
         "|---|---|---|---|---|---|---|---|"]
    base_auc = None
    for k in variants:
        auc = roc_auc_score(yv, oof[k])
        ap = average_precision_score(yv, oof[k])
        pm = float(oof[k].mean())
        if k is None:
            tag, nfeat, ev = "填充+标准化(不降维)", Ztr.shape[1], "—"
            base_auc = auc
            delta = "(隔离对照)"
        else:
            tag, nfeat, ev = f"PCA K={k}", k, f"{np.mean(evr[k]):.1%}"
            delta = f"{auc - 0.78707:+.5f} (vs 全特征) / {auc - base_auc:+.5f} (vs 对照)"
        L.append(f"| {tag} | {nfeat} | {ev} | **{auc:.5f}** | {delta} | "
                 f"{ap:.5f} | {pm:.4f} | {np.mean(cost[k]):.1f} |")
    L += ["", "## 二、判读指引", "",
          "- 若 `PCA K` ≤ `不降维对照`：填充后降维本身无益（PCA 保方差不保目标相关性）；",
          "- 若 `不降维对照` < 全特征基线：中位数填充在伤模型（NaN 信息被抹掉）；",
          "- 类别列已透传，PCA 档位已给到最大机会——结果为负时该结论是干净的。"]
    rep = "\n".join(L)
    print("\n" + rep)
    with open(os.path.join(args.out, "pca_experiment.txt"), "w", encoding="utf-8") as f:
        f.write(rep)
    print(f"\n总耗时 {time.time()-t0:.0f}s -> pca_experiment.txt")


if __name__ == "__main__":
    main()
