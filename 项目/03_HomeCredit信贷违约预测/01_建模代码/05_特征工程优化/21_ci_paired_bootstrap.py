# -*- coding: utf-8 -*-
# =============================================================================
# 21 配对 bootstrap：给 OOF AUC 差异配 95% 置信区间（不重训任何模型）
#
# 【为什么要做】
#   对外只能说「AUC 0.77156 → 0.78935」，不能说「显著」——因为没给不确定性。
#   但**不需要重复 CV**：base 与 final 共享同一套 folds（11 号脚本里同一 folds 对象
#   同时喂给两个模型，并按 SK_ID_CURR 做了行序 assert），折划分方差在构造上已被消除。
#   剩下的是有限样本抽样误差 → 对已落盘的 OOF 做 bootstrap 即可，0 次训练。
#
# 【抽样设计（三处必须做对，否则 CI 是假的）】
#   1) 分层：按 TARGET 分别重采样，固定 n1 / n0。不固定类别比例的话，CI 会把
#      「违约率的抽样波动」算进去，区间变宽且答非所问（我们问的是模型差异，不是违约率）。
#   2) 配对：同一组重采样索引同时喂给两个模型。两模型预测高度相关，配对后 Δ 的方差
#      显著收缩；不配对等于假装它们独立，CI 会被人为放大。
#   3) 百分位法 CI（2.5% / 97.5% 分位），不对 Δ 的正态性做假设；
#      同时给正态近似区间做交叉校验。
#   附加：重采样后 OOF 分数必然出现重复值（原 OOF 全 302,511 个唯一值），
#        roc_auc_score 按平均秩处理并列，故直接用 sklearn 而非手写秩公式。
#
# 【本 CI 不覆盖什么（必须在对外表述里划清）】
#   - 选择偏差：RFE 与 Optuna 在全训练集上做过，0.78935 是「挑出来的最优」，bootstrap 无能为力；
#   - 分布漂移：换一批申请人/换一年不保证；
#   - holdout 已累计使用 3 次（optuna 确认 / p1bd 剔除重跑 / 09 五折集成外推复验），对外以 OOF 为主；
#   → 正确表述：「在同折配对口径下，OOF AUC 差异 0.01780，配对 bootstrap 95% CI [0.01648, 0.01919]」。
#
# 【终止点】Step 0 三个 AUC 必须同时复现（0.77156 / 0.78920 / 0.78935）。
#   任一未命中即说明 y 重建或行序错位 → 直接退出，不做 bootstrap。
#
# 【运行】<py> 21_ci_paired_bootstrap.py [--B 2000] [--seed 42] [--indep 1000]
# 【产出】output/ci_paired_bootstrap.txt / output/ci_bootstrap_deltas.csv
# =============================================================================
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
OUT = os.path.join(_root, "output")

KEY, TARGET, N_RECENT = "SK_ID_CURR", "TARGET", 5000

# Step 0 期望值（来源：output/holdout_v2.txt 与 p1bd_removed_result.txt）
EXPECT = {
    "oof_base.npy": 0.77156,       # v1 138 维 + 默认参数
    "oof_final.npy": 0.78920,      # v4 301 维 + 调优参数 + 折内 RFE
    "oof_final_v2.npy": 0.78935,   # 2026-11-29 pool 修复后真 254 池 OOF（原 0.78910 是 301 池误标）
}
TOL = 1e-5

# 本次对外要配 CI 的那一对：base vs final_v2（0.78920 是 301 池 final，0.78935 是真 254 池 v2）
PAIR = ("oof_base.npy", "oof_final_v2.npy")


def log(msg=""):
    print(msg, flush=True)


def rebuild_eval_target():
    """复现 11/14 号脚本的评估集与标签顺序。

    只读三列（461 MB 宽表全读无必要）：index 即 read_csv 后的位置序号，
    preprocess 不重置索引，故最近 5,000 行的判定与全表读取完全等价。
    """
    t0 = time.time()
    df = pd.read_csv(os.path.join(OUT, "wide_table_v4.csv"),
                     usecols=[KEY, TARGET, "DAYS_ID_PUBLISH"])
    log(f"  宽表三列读取完成：{len(df):,} 行  ({time.time() - t0:.1f}s)")
    assert len(df) == 307511, f"宽表行数异常: {len(df)}"

    recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
    eval_idx = df.index.difference(recent)
    yv = df.loc[eval_idx, TARGET].to_numpy()
    keys = df.loc[eval_idx, KEY].to_numpy()
    log(f"  评估集 {len(eval_idx):,} 行（剔除最近 {N_RECENT:,}）｜违约 {int(yv.sum()):,}"
        f"（{yv.mean():.4%}）")
    return yv, keys


def step0_gate(yv):
    """三个 AUC 必须同时复现，否则退出。"""
    log("\n" + "=" * 72)
    log("Step 0 ｜ 重建标签的三点验收（不通过则终止）")
    log("=" * 72)
    oofs, ok = {}, True
    for name, exp in EXPECT.items():
        p = os.path.join(OUT, name)
        if not os.path.exists(p):
            log(f"  ✗ {name} 不存在")
            ok = False
            continue
        a = np.load(p)
        if len(a) != len(yv):
            log(f"  ✗ {name} 长度 {len(a):,} != 标签 {len(yv):,}")
            ok = False
            continue
        auc = roc_auc_score(yv, a)
        hit = abs(auc - exp) <= TOL
        ok &= hit
        oofs[name] = a
        log(f"  {'✓' if hit else '✗'} {name:18s} AUC={auc:.5f}  期望 {exp:.5f}"
            f"   {'命中' if hit else '未命中 Δ=%.5f' % (auc - exp)}")
    if not ok:
        log("\n[终止] 三个 AUC 未同时复现 → y 或行序错位，bootstrap 结果无意义。")
        log("       排查方向：宽表版本是否被改过 / DAYS_ID_PUBLISH 边界并列值 / 评估集口径变动。")
        sys.exit(2)
    log("\n[通过] 标签与行序均正确，可以进入配对 bootstrap。")
    return oofs


def stratified_paired_bootstrap(y, s_a, s_b, B, seed):
    """分层配对 bootstrap。

    返回 (deltas, auc_a, auc_b)；deltas 为配对差值 Δ = AUC_b - AUC_a。
    """
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n1, n0 = len(pos), len(neg)

    d = np.empty(B)
    aa = np.empty(B)
    bb = np.empty(B)
    t0 = time.time()
    for i in range(B):
        idx = np.concatenate((rng.choice(pos, n1, replace=True),
                              rng.choice(neg, n0, replace=True)))
        ya, sa, sb = y[idx], s_a[idx], s_b[idx]
        a = roc_auc_score(ya, sa)
        b = roc_auc_score(ya, sb)
        aa[i], bb[i], d[i] = a, b, b - a
        if (i + 1) % 250 == 0:
            el = time.time() - t0
            log(f"    {i + 1}/{B}  ({el:.0f}s, 预计剩 {el / (i + 1) * (B - i - 1):.0f}s)")
    return d, aa, bb


def independent_bootstrap(y, s_a, s_b, B, seed):
    """非配对对照：两个模型各自独立重采样，量化「配对」到底收窄了多少。"""
    rng = np.random.default_rng(seed + 1)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n1, n0 = len(pos), len(neg)
    d = np.empty(B)
    for i in range(B):
        ia = np.concatenate((rng.choice(pos, n1, replace=True),
                             rng.choice(neg, n0, replace=True)))
        ib = np.concatenate((rng.choice(pos, n1, replace=True),
                             rng.choice(neg, n0, replace=True)))
        d[i] = roc_auc_score(y[ib], s_b[ib]) - roc_auc_score(y[ia], s_a[ia])
    return d


def ci(arr, lo=2.5, hi=97.5):
    return float(np.percentile(arr, lo)), float(np.percentile(arr, hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--indep", type=int, default=1000)
    args = ap.parse_args()

    L = []
    def both(m=""):
        log(m)
        L.append(m)

    both("=" * 72)
    both("OOF AUC 差异 · 分层配对 bootstrap 95% CI")
    both(f"B={args.B}  seed={args.seed}  非配对对照 B={args.indep}")
    both("=" * 72)

    yv, _keys = rebuild_eval_target()
    oofs = step0_gate(yv)

    name_a, name_b = PAIR
    s_a, s_b = oofs[name_a], oofs[name_b]
    auc_a, auc_b = roc_auc_score(yv, s_a), roc_auc_score(yv, s_b)

    both("\n" + "=" * 72)
    both("Step 1 ｜ 分层配对 bootstrap")
    both("=" * 72)
    both(f"  A = {name_a:16s} AUC = {auc_a:.5f}")
    both(f"  B = {name_b:16s} AUC = {auc_b:.5f}")
    both(f"  Δ = B − A = {auc_b - auc_a:+.5f}")
    log("  重采样中……")
    d, aa, bb = stratified_paired_bootstrap(yv, s_a, s_b, args.B, args.seed)

    lo, hi = ci(d)
    se = float(np.std(d, ddof=1))
    z = float((auc_b - auc_a) / se)
    p_le0 = float((d <= 0).mean())

    both("\n  ── 配对 bootstrap 结果 ──")
    both(f"  Δ 均值 {d.mean():+.5f}   SE {se:.6f}   正态近似 95% CI "
         f"[{d.mean() - 1.96 * se:+.5f}, {d.mean() + 1.96 * se:+.5f}]")
    both(f"  百分位 95% CI      [{lo:+.5f}, {hi:+.5f}]   半宽 {(hi - lo) / 2:.5f}")
    both(f"  Δ̂ / SE = {z:.1f}   重采样中 Δ≤0 的比例 {p_le0:.4f}"
         f"（{int(p_le0 * args.B)}/{args.B}）")
    la, ha = ci(aa)
    lb, hb = ci(bb)
    both(f"  A 的 95% CI        [{la:.5f}, {ha:.5f}]")
    both(f"  B 的 95% CI        [{lb:.5f}, {hb:.5f}]")
    both(f"  两个区间是否重叠   {'是（Δ 的显著性不能靠单模型区间重叠判断）' if not (lb > ha) else '否'}")

    if args.indep > 0:
        log("\n  非配对对照重采样中……")
        di = independent_bootstrap(yv, s_a, s_b, args.indep, args.seed)
        li, hi_i = ci(di)
        both("\n  ── 非配对对照（仅用于说明配对的作用）──")
        both(f"  SE {np.std(di, ddof=1):.6f}  vs 配对 SE {se:.6f}"
             f"  →  配对把 Δ 的方差压缩到 {se / np.std(di, ddof=1):.2f} 倍")
        both(f"  百分位 95% CI      [{li:+.5f}, {hi_i:+.5f}]  半宽 {(hi_i - li) / 2:.5f}")

    both("\n" + "=" * 72)
    both("对外表述（照抄，不要加码）")
    both("=" * 72)
    both(f"  「在同一套五折划分、同评估集（{len(yv):,} 笔申请、违约 {yv.mean():.2%}）上，")
    both(f"   基线 AUC {auc_a:.5f} → 最终 {auc_b:.5f}，Δ={auc_b - auc_a:+.5f}；")
    both(f"   分层配对 bootstrap（B={args.B}）95% CI [{lo:+.5f}, {hi:+.5f}]。」")
    both("  禁止表述：p<0.01 / 显著提升 / 总体 AUC 提升（bootstrap 只覆盖抽样误差）。")

    pd.DataFrame({"delta": d, "auc_a": aa, "auc_b": bb}).to_csv(
        os.path.join(OUT, "ci_bootstrap_deltas.csv"), index=False)
    with open(os.path.join(OUT, "ci_paired_bootstrap.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log(f"\n已写出：output/ci_paired_bootstrap.txt / output/ci_bootstrap_deltas.csv")


if __name__ == "__main__":
    main()
