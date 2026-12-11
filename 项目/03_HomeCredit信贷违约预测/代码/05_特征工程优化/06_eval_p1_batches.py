# -*- coding: utf-8 -*-
"""
Home Credit —— P1 批次同口径评估（v2 协议：折内早停 + 归因拆开 + 类别权重）

沿用 05_eval_feature_batches.py 的**完全相同**协议（同一评估集、同一五折划分、同一
LightGBM 参数、同一折内早停），做三组对照：

  1. 单块 A/B（independent）：v3 与「v3 + 单个 P1 块」——**这是可归因归因的正确姿势**；
     累积链（+P1a、+P1a+P1b…）会让前一块的负效应掩盖后一块的真实增益，故仅作参考。
  2. 全量（all）：v3 + 全部 P1 块。
  3. 类别权重（balance）：在「v3 + 全部 P1」上比较 none / full(=负正比) / sqrt，
     权重仅在训练折内统计，早停集与验证折不加权；同时看 AUC / PR-AUC / 违约召回 /
     预测均值 vs 实际违约率（只看 AUC 会误判加权无效）。

运行（在 05_特征工程优化 目录下）：
    python 06_eval_p1_batches.py
产出：../output/p1_batch_auc.txt
"""
import argparse
import importlib.util
import os
import time

import numpy as np
import pandas as pd

KEY = "SK_ID_CURR"
TARGET = "TARGET"
N_RECENT = 5000

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)

_spec = importlib.util.spec_from_file_location(
    "hc_eval", os.path.join(_here, "05_eval_feature_batches.py"))
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)          # 复用 preprocess / cv_metrics / PARAMS

GROUPS = ["p1a_two_level", "p1b_prev_slices", "p1c_prev_lags",
          "p1d_inst_slices", "p1e_pos_card"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", default=os.path.join(_root, "output", "wide_table_v3.csv"))
    ap.add_argument("--blocks", default=os.path.join(_root, "output", "p1_blocks"))
    ap.add_argument("--out", default=os.path.join(_root, "output"))
    ap.add_argument("--modes", default="independent,all,balance")
    ap.add_argument("--balance-modes", default="full,sqrt")
    args = ap.parse_args()

    df = hc.preprocess(pd.read_csv(args.v3))
    recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
    eval_idx = df.index.difference(recent)
    y = df.loc[eval_idx, TARGET]
    keys = df.loc[eval_idx, KEY].to_numpy()        # 按 SK_ID_CURR **值**对齐（不能用行号）
    print(f"评估集: {len(eval_idx)} 行（总 {len(df)}，剔除最近 {N_RECENT} 个申请），"
          f"违约率 {y.mean():.4%}")

    base = df.loc[eval_idx].drop(columns=[TARGET, KEY])
    blocks = {}
    for g in GROUPS:
        path = os.path.join(args.blocks, f"{g}.csv")
        if not os.path.exists(path):
            raise SystemExit(f"缺少特征块: {path}（先跑 06_features_v4.py）")
        b = pd.read_csv(path).set_index(KEY)
        blk = b.reindex(keys)
        blk.index = eval_idx                        # 复位为行位置索引，便于 concat
        n_miss = int(blk.iloc[:, 0].isna().sum())
        print(f"  {g}: {blk.shape[1]} 维, 覆盖 {len(blk)-n_miss}/{len(blk)} 行")
        blocks[g] = blk

    rows = []

    def run(tag, cols, balance="none"):
        X = base if not cols else pd.concat([base] + [blocks[g] for g in cols], axis=1)
        t0 = time.time()
        r = hc.cv_metrics(X, y, f"{tag} [{X.shape[1]}维]", balance=balance)
        rows.append(dict(mode=tag, n_feat=X.shape[1], balance=balance,
                         auc=r["auc"], ap=r["ap"], rec_pos=r["rec_pos"],
                         rec_neg=r["rec_neg"], pred_mean=r["pred_mean"],
                         base_rate=r["base_rate"], sec=round(time.time() - t0, 1)))
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "p1_eval_rows.csv"),
                                  index=False, encoding="utf-8-sig")
        return r

    modes = set(args.modes.split(","))
    r_base = run("v3baseline", [])
    if "independent" in modes:
        for g in GROUPS:
            run(f"v3+{g}", [g])
    r_all = None
    if "all" in modes or "balance" in modes:
        r_all = run("v3+ALL", GROUPS)
    if "balance" in modes:
        for bm in args.balance_modes.split(","):
            run(f"v3+ALL(w={bm})", GROUPS, balance=bm)

    out = pd.DataFrame(rows)
    lines = [f"评估集: {len(eval_idx)} 行（剔除最近 {N_RECENT} 个申请），"
             f"违约率 {y.mean():.4%}",
             "协议: 五折 CV；早停集取自训练折内 10%（验证折不参与任何选择）",
             "-" * 78]
    fmt = lambda r: (f"{r['mode']:18s} [{r['n_feat']:3.0f}维] AUC {r['auc']:.5f} "
                     f"PR-AUC {r['ap']:.5f} 违约召回 {r['rec_pos']:.3f} "
                     f"正常召回 {r['rec_neg']:.3f} 预测均值 {r['pred_mean']:.4f}")
    for r in rows:
        lines.append(fmt(r))
    ind = out[out["mode"].str.startswith("v3+p1") & (out["mode"] != "v3+ALL")]
    if len(ind):
        b_auc, b_ap, b_rec = out.iloc[0]["auc"], out.iloc[0]["ap"], out.iloc[0]["rec_pos"]
        b_n = out.iloc[0]["n_feat"]
        lines.append("-" * 78)
        lines.append("单块增量（相对 v3 基线，可归因）：")
        for _, r in ind.iterrows():
            lines.append(f"  {r['mode'][3:]:18s} 特征 +{r['n_feat']-b_n:2.0f}  "
                         f"AUC {r['auc']-b_auc:+.5f}  "
                         f"PR-AUC {r['ap']-b_ap:+.5f}  "
                         f"违约召回 {r['rec_pos']-b_rec:+.3f}")
    if r_all is not None:
        lines.append("-" * 78)
        lines.append(f"全量 P1 净增益: AUC {r_all['auc']-r_base['auc']:+.5f}, "
                     f"PR-AUC {r_all['ap']-r_base['ap']:+.5f}, "
                     f"违约召回 {r_all['rec_pos']-r_base['rec_pos']:+.3f}")
    lines.append("注：同评估集、同五折划分、同参数同早停协议，增量可直接相减归因。")
    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(args.out, "p1_batch_auc.txt"), "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()
