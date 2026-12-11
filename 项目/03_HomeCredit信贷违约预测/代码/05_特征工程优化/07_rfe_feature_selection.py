# -*- coding: utf-8 -*-
"""
Home Credit —— 折内 RFE 特征优化（选择只用训练集，评估只在验证集）

需求（用户 2026-10-16）：
  * 用 RFE 做特征优化：**既提 AUC，又减特征、降训练成本**；
  * **选择只在训练集做，验证集只用于评估**（防选择性乐观：绝不用验证折的标签挑特征）。

协议（与 05/06 完全同口径，数字可直接对比）：
  * 同一评估集（302,511 行，剔除最近 5000 个申请）+ 同一五折划分（StratifiedKFold seed=42）；
  * **每折内部再切 90/10**：RFE 的全部拟合只用那 90% 训练段，10% 只做早停；
    验证折（va）**全程不参与特征选择与迭代数选择**；
  * RFE 用**与最终模型同源**的 LightGBM（gain）递归淘汰，每轮淘汰 STEP 比例；
    为控成本，RFE 轮次的 boosting 上限压到 300 轮（排序够用），
    **定 K* 后的最终评估用与 05 相同的完整协议（2000 轮 / 早停 100）**；
  * K* 定法：在「特征数 vs 早停集 AUC」这条**训练折内部**曲线上，取「AUC 不损超 TOL」的
    最小特征数（one-standard-error 式规则，不接触验证折）；
  * 另跑「一次性 gain top-K*」对照：检验 RFE 的递归是否值它多出来的成本。

运行（在 05_特征工程优化 目录下）：
    python 07_rfe_feature_selection.py --wide ../output/wide_table_v4.csv
产出：
    ../output/rfe_selection.txt      报告（曲线 / K* / OOF 指标 / 成本 / 稳定核心特征）
    ../output/rfe_features.csv       每个特征在几折被选中 + 各折标记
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

RFE_ROUNDS = 300          # RFE 轮次的 boosting 上限（不必收敛，够排序即可）
RFE_ES = 50
FINAL_ROUNDS = 2000       # 最终评估（与 05/06 一致）
FINAL_ES = 100
STEP = 0.25               # 每轮淘汰比例
K_MIN = 20                # 淘汰下限
TOL = 0.0005              # 「不损」容忍带

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)

_spec = importlib.util.spec_from_file_location(
    "hc_eval", os.path.join(_here, "05_eval_feature_batches.py"))
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)          # 复用 preprocess / PARAMS


def fit(X, y, Xes, yes, rounds, es_rounds, idx=None):
    """训练一个模型；idx 非空时只在这些列上训练（全程 pandas 切片，保留 category dtype，
    LightGBM 原生处理类别列——numpy 会把 'Cash loans' 这类别列转崩）。
    返回 (早停集AUC, gain, best_iteration, model)。"""
    Xtr = X if idx is None else X.iloc[:, idx]
    Xev = Xes if idx is None else Xes.iloc[:, idx]
    ds = lgb.Dataset(Xtr, y)
    dv = lgb.Dataset(Xev, yes, reference=ds)
    m = lgb.train(hc.PARAMS, ds, num_boost_round=rounds, valid_sets=[dv],
                  callbacks=[lgb.early_stopping(es_rounds, verbose=False)])
    p = m.predict(Xev, num_iteration=m.best_iteration)
    return roc_auc_score(yes, p), m.feature_importance("gain"), m.best_iteration, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wide", default=os.path.join(_root, "output", "wide_table_v4.csv"))
    ap.add_argument("--out", default=os.path.join(_root, "output"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--baseline-auc", type=float, default=None,
                    help="全特征基线 OOF AUC（用于报告对比，来自 feature_batch_auc.txt）")
    args = ap.parse_args()

    t0 = time.time()
    df = hc.preprocess(pd.read_csv(args.wide))
    recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
    eval_idx = df.index.difference(recent)
    y = df.loc[eval_idx, TARGET]
    base = df.loc[eval_idx].drop(columns=[TARGET, KEY])
    names = list(base.columns)
    X = base                                    # 保持 DataFrame：category 列由 LGBM 原生处理
    yv = y.to_numpy()
    print(f"[RFE] 输入 {os.path.basename(args.wide)}: {X.shape[0]} 行 × {X.shape[1]} 维, "
          f"违约率 {yv.mean():.4%}", flush=True)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof_rfe = np.zeros(len(X))
    oof_one = np.zeros(len(X))
    sweep, picks, cost = [], [], []

    for fold, (tr, va) in enumerate(skf.split(X, yv), 1):
        itr, ies = train_test_split(tr, test_size=0.10, stratify=yv[tr],
                                    random_state=42)
        Xtr, ytr, Xes, yes = X.iloc[itr], yv[itr], X.iloc[ies], yv[ies]
        tt = time.time()

        # ---------- RFE：只用训练段(itr)，早停集(ies)只用于记录内部曲线 ----------
        feats, hist = list(range(X.shape[1])), []
        while True:
            auc_es, gain, bi, _ = fit(Xtr, ytr, Xes, yes, RFE_ROUNDS, RFE_ES, feats)
            hist.append((len(feats), float(auc_es), list(feats)))
            print(f"    fold{fold} RFE {len(feats):3d} 维 -> 早停AUC {auc_es:.5f}", flush=True)
            if len(feats) <= K_MIN:
                break
            order = np.argsort(gain)[::-1]
            n_drop = max(int(len(feats) * STEP), 1)
            feats = [feats[i] for i in order[: len(feats) - n_drop]]
        sweep.append(hist)

        best_in = max(a for _, a, _ in hist)
        n_star, auc_star, feats_star = min(
            (h for h in hist if h[1] >= best_in - TOL), key=lambda h: h[0])
        picks.append([names[i] for i in feats_star])
        print(f"    fold{fold} K* = {n_star} 维（内部 {auc_star:.5f} vs 全特征内部 "
              f"{hist[0][1]:.5f}）", flush=True)

        # ---------- 最终评估：完整协议，训练段重训，预测验证折 ----------
        idx_star = np.array(feats_star)
        Xs_star = X.iloc[:, idx_star]           # 先列后行（.iloc 不接受二维花式索引）
        t1 = time.time()
        _, _, _, m = fit(Xtr, ytr, Xes, yes, FINAL_ROUNDS, FINAL_ES, idx_star)
        oof_rfe[va] = m.predict(Xs_star.iloc[va])
        t_rfe = time.time() - t1

        # ---------- 对照：一次性 gain top-K*（同一 K，不递归） ----------
        _, gain_all, _, _ = fit(Xtr, ytr, Xes, yes, RFE_ROUNDS, RFE_ES, None)
        idx_one = np.argsort(gain_all)[::-1][:n_star]
        Xs_one = X.iloc[:, idx_one]
        t1 = time.time()
        _, _, _, m1 = fit(Xtr, ytr, Xes, yes, FINAL_ROUNDS, FINAL_ES, idx_one)
        oof_one[va] = m1.predict(Xs_one.iloc[va])
        t_one = time.time() - t1

        cost.append((fold, n_star, round(t_rfe, 1), round(t_one, 1),
                     round(time.time() - tt, 1)))
        print(f"    fold{fold} 完成：K*={n_star} 训练 {t_rfe:.1f}s | 一次性 {t_one:.1f}s",
              flush=True)

    def rep(p):
        return (roc_auc_score(yv, p), average_precision_score(yv, p),
                float((p >= 0.5).astype(int)[yv == 1].mean()), float(p.mean()))

    a_r, ap_r, rec_r, pm_r = rep(oof_rfe)
    a_o, ap_o, rec_o, pm_o = rep(oof_one)

    L = ["# 折内 RFE 特征优化报告",
         f"输入宽表: {os.path.basename(args.wide)}（{X.shape[1]} 维）",
         f"评估集: {len(X)} 行，违约率 {yv.mean():.4%}；五折划分与 05/06 相同",
         "协议: RFE 拟合只用训练折内 90%（另 10% 做早停），验证折不参与任何选择",
         "=" * 76, "", "## 一、每折「特征数 → 早停集 AUC」曲线（训练折内部）"]
    for f, hist in enumerate(sweep, 1):
        L.append(f"fold{f}: " + "  ".join(f"{n}维 {a:.5f}" for n, a, _ in hist))
    L += ["", "## 二、K* 与 OOF 指标", "",
          "| 变体 | 每折特征数 | OOF AUC | PR-AUC | 违约召回@0.5 | 预测均值 |",
          "|---|---|---|---|---|---|",
          f"| **RFE 折内选 K*** | {[c[1] for c in cost]} | **{a_r:.5f}** | {ap_r:.5f} | "
          f"{rec_r:.3f} | {pm_r:.4f} |",
          f"| 一次性 gain top-K* | 同上 K | {a_o:.5f} | {ap_o:.5f} | {rec_o:.3f} | "
          f"{pm_o:.4f} |"]
    if args.baseline_auc is not None:
        L.append(f"| 全特征基线（feature_batch_auc.txt） | {X.shape[1]} | "
                 f"{args.baseline_auc:.5f} | — | — | — |")
    L += ["", "## 三、训练成本（每折耗时，秒）", "",
          "| 折 | K* | 最终重训(缩特征后) | 一次性 top-K* | RFE 全过程 |",
          "|---|---|---|---|---|"]
    for f, n, tr_, to_, tt_ in cost:
        L.append(f"| {f} | {n} | {tr_} | {to_} | {tt_} |")
    cnt = Counter([c for p in picks for c in p])
    core = [c for c, v in cnt.most_common() if v >= 4]
    L += ["", "## 四、稳定核心特征（≥4/5 折被选中）", "",
          f"共 **{len(core)}** 个；各折入选数 {[len(p) for p in picks]}；"
          f"五折合计出现过 {len(cnt)} 个特征", "", ", ".join(core), ""]
    rep_txt = "\n".join(L)
    print("\n" + rep_txt)
    with open(os.path.join(args.out, "rfe_selection.txt"), "w", encoding="utf-8") as f:
        f.write(rep_txt)

    sel = pd.DataFrame({"feature": list(cnt.keys()),
                        "n_folds_selected": [cnt[k] for k in cnt.keys()]})
    for i, p in enumerate(picks, 1):
        sel[f"fold{i}"] = sel["feature"].isin(p)
    sel.sort_values(["n_folds_selected", "feature"], ascending=[False, True]).to_csv(
        os.path.join(args.out, "rfe_features.csv"), index=False, encoding="utf-8-sig")
    print(f"\n总耗时 {time.time()-t0:.0f}s -> rfe_selection.txt / rfe_features.csv")


if __name__ == "__main__":
    main()
