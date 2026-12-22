# -*- coding: utf-8 -*-
"""
Home Credit —— 预期利润曲线：把排序能力走完「决策 → 钱」的最后一公里

输入：oof_final.npy / oof_base.npy（11 号实验留档的两份 OOF 预测）
     + wide_table_v4.csv 的 AMT_CREDIT（真实授信金额）与 TARGET（真实违约标签）

【版本口径说明】本脚本为 v1 利润曲线版本，读取的 oof_final.npy 属 v1 留档预测；
仓库归档的 `03_交互可视化/_src/profit_curve.csv`（最终峰值 4.113% @通过率 79%）
对应 v2 口径，由 15 号脚本（15_holdout_business_v2.py）产出的 profit_curve_v2.csv
生成。请勿直接重跑本脚本覆盖归档 v2 曲线；如需复现 v2 数字，请以 15 号脚本与 v2 产物为准。

经济模型（显式假设，全部参数化）：
  批准申请人 i 的期望利润 E[i] = (1−p_i)·C_i·r − p_i·C_i·LGD
    C_i = AMT_CREDIT_i（真实授信本金）
    r   = 全周期净息差（占本金比例；无利率/期限字段，为假设参数，基准 8%）
    LGD = 违约损失率（无回收数据，为假设参数，基准 65%）
  审批规则：按 p_i 升序批准前 α 比例；另报告 EV 阈值规则（批准当且仅当 E[i]>0，
  即 p_i < r/(r+LGD)）——与足球项目 EV 过滤同一纪律。

产出（全部为历史排序模拟，非真实投放结果）：
  * 利润曲线：通过率 α ∈ [0.5, 1.0] 的期望利润（占全部授信额度的 %），基线 vs 最终
  * 峰值利润与最优通过率 α*；固定通过率（90%/80%）下的两模型差
  * EV 阈值规则的通过率 / 违约浓度 / 利润
  * 3×3 敏感性（r × LGD）：α* 与峰值利润的稳健性
运行：python 12_profit_curve.py
产出：../output/business_profit.txt / profit_curve.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

KEY = "SK_ID_CURR"
TARGET = "TARGET"
N_RECENT = 5000

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)

R_BASE, LGD_BASE = 0.08, 0.65
R_GRID = (0.05, 0.08, 0.12)
LGD_GRID = (0.50, 0.65, 0.80)
ALPHAS = np.round(np.arange(0.50, 1.0001, 0.01), 2)


def profit_curve(y, p, amt, r, lgd):
    """返回 (alphas, profit 占全部授信额度比例, ev_threshold)。"""
    ev = (1 - p) * amt * r - p * amt * lgd          # 批准每人的期望利润
    order = np.argsort(p)                            # 风险低→高，优先批准
    ev_sorted, amt_sorted = ev[order], amt[order]
    n = len(y)
    total_amt = amt.sum()
    cum = np.cumsum(ev_sorted)
    idx = np.maximum((ALPHAS * n).astype(int) - 1, 0)
    prof = cum[idx] / total_amt                      # 占全部授信额度比例
    thr = r / (r + lgd)
    return prof, thr


def ev_rule_stats(y, p, amt, r, lgd):
    ev = (1 - p) * amt * r - p * amt * lgd
    ok = ev > 0
    if ok.sum() < 100:
        return dict(approve=float(ok.mean()), prec=float("nan"),
                    profit=0.0)
    profit = ev[ok].sum() / amt.sum()
    prec = float(y[ok].mean())
    return dict(approve=float(ok.mean()), prec=prec, profit=float(profit))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(_root, "output"))
    args = ap.parse_args()
    t0 = time.time()

    df = pd.read_csv(os.path.join(_root, "output", "wide_table_v4.csv"),
                     usecols=[KEY, TARGET, "AMT_CREDIT", "DAYS_ID_PUBLISH"])
    recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
    eval_idx = df.index.difference(recent)
    dfe = df.loc[eval_idx]
    y = dfe[TARGET].to_numpy(dtype=int)
    amt = dfe["AMT_CREDIT"].fillna(0).to_numpy(dtype=float)
    # 版本口径：oof_final.npy / oof_base.npy 为 v1 留档 OOF；归档 profit_curve.csv
    # （峰值 4.113% @79%）对应 v2，见文件头【版本口径说明】。勿重跑覆盖 v2 产物。
    oof_f = np.load(os.path.join(args.out, "oof_final.npy"))
    oof_b = np.load(os.path.join(args.out, "oof_base.npy"))
    assert len(oof_f) == len(oof_b) == len(y)
    total_amt = amt.sum()
    base_flat = (1 - y.mean()) * amt.sum() * R_BASE - y.mean() * amt.sum() * LGD_BASE
    print(f"[利润曲线] 评估集 {len(y)} 行, 违约率 {y.mean():.4%}, "
          f"总授信 {total_amt/1e9:.1f}B；放任全批利润率 "
          f"{base_flat/total_amt:.2%}（r={R_BASE}, LGD={LGD_BASE}）", flush=True)

    prof_f, thr_f = profit_curve(y, oof_f, amt, R_BASE, LGD_BASE)
    prof_b, thr_b = profit_curve(y, oof_b, amt, R_BASE, LGD_BASE)
    pd.DataFrame({"approval_rate": ALPHAS, "profit_pct_base": prof_b,
                  "profit_pct_final": prof_f}).to_csv(
        os.path.join(args.out, "profit_curve.csv"), index=False,
        encoding="utf-8-sig")

    peak_f = float(prof_f.max()); peak_b = float(prof_b.max())
    a_f = float(ALPHAS[int(np.argmax(prof_f))])
    a_b = float(ALPHAS[int(np.argmax(prof_b))])
    stats_f = ev_rule_stats(y, oof_f, amt, R_BASE, LGD_BASE)
    stats_b = ev_rule_stats(y, oof_b, amt, R_BASE, LGD_BASE)

    # 固定通过率对比
    fixed = []
    for a in (0.90, 0.80):
        i = int(np.argmin(np.abs(ALPHAS - a)))
        fixed.append((a, prof_b[i], prof_f[i], prof_f[i] - prof_b[i]))

    # 敏感性：r × LGD
    sens = []
    for r in R_GRID:
        for lgd in LGD_GRID:
            pf, _ = profit_curve(y, oof_f, amt, r, lgd)
            pb, _ = profit_curve(y, oof_b, amt, r, lgd)
            flat = (1 - y.mean()) * r - y.mean() * lgd
            sens.append((r, lgd, float(ALPHAS[int(np.argmax(pf))]),
                         float(pf.max()), float(pb.max()),
                         float(pf.max() - flat), float(pb.max() - flat)))

    L = ["# 预期利润曲线（审批排序模拟，参数化情景）",
         f"评估集 {len(y)} 行，违约率 {y.mean():.4%}，总授信额度 {total_amt/1e9:.2f}B",
         f"经济参数（假设）：全周期净息差 r={R_BASE:.0%}，违约损失率 LGD={LGD_BASE:.0%}"
         "（无利率/期限/回收字段，参数化处理；结论看形状与两模型差值）",
         "利润口径：期望利润 ÷ 全部申请人授信总额度；放任全批（不筛）为基准线",
         "=" * 78, "",
         "## 一、利润曲线（α = 通过率）", "",
         "| 通过率 α | 基线模型利润率 | 最终模型利润率 | 差值 |",
         "|---|---|---|---|"]
    for i, a in enumerate(ALPHAS):
        if abs(a * 100 - round(a * 100)) < 1e-9 and round(a * 100) % 5 == 0:
            L.append(f"| {a:.0%} | {prof_b[i]:.3%} | {prof_f[i]:.3%} | "
                     f"{prof_f[i]-prof_b[i]:+.3%} |")
    L += ["", f"基线：峰值利润率 {peak_b:.3%} @ α*={a_b:.0%}；"
              f"最终：峰值利润率 {peak_f:.3%} @ α*={a_f:.0%}",
          f"峰值差：{peak_f-peak_b:+.3%}（占全批基准 {base_flat/total_amt:.3%}，"
          f"相对提升 {peak_f/max(peak_b,1e-12)-1:+.1%}）", "",
         "## 二、固定通过率下的差值", "",
         "| 通过率 | 基线 | 最终 | 差 |", "|---|---|---|---|"]
    for a, pb, pf, d in fixed:
        L.append(f"| {a:.0%} | {pb:.3%} | {pf:.3%} | {d:+.3%} |")

    L += ["", "## 三、EV 阈值规则（批准当且仅当期望利润>0，即 "
              f"p < r/(r+LGD) = {thr_f:.1%}）", "",
          "| 模型 | 通过率 | 通过者违约浓度 | 利润率 |", "|---|---|---|---|",
          f"| 基线 | {stats_b['approve']:.1%} | {stats_b['prec']:.2%} | "
          f"{stats_b['profit']:.3%} |",
          f"| 最终 | {stats_f['approve']:.1%} | {stats_f['prec']:.2%} | "
          f"{stats_f['profit']:.3%} |", "",
         "## 四、敏感性（r × LGD）：α* 与峰值利润率（相对放任全批的提升）", "",
         "| r | LGD | 最终 α* | 最终峰值 | 基线峰值 | 最终提升 | 基线提升 |",
         "|---|---|---|---|---|---|---|"]
    for r, lgd, a, pf, pb, df_, db_ in sens:
        L.append(f"| {r:.0%} | {lgd:.0%} | {a:.0%} | {pf:.3%} | {pb:.3%} | "
                 f"{df_:+.3%} | {db_:+.3%} |")
    L += ["", "注：历史排序模拟；绝对利润依赖假设参数，两模型差值由排序能力驱动、"
              "对参数选择稳健（见敏感性表）。"]
    report = "\n".join(L)
    print("\n" + report)
    with open(os.path.join(args.out, "business_profit.txt"), "w",
              encoding="utf-8") as f:
        f.write(report)
    print(f"\n总耗时 {time.time()-t0:.0f}s -> business_profit.txt / profit_curve.csv")


if __name__ == "__main__":
    main()
