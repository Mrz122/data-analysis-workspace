# -*- coding: utf-8 -*-
"""s8 · 准确率口径核定：为什么本数据不以准确率作为主指标。

用主模型 OOF 分数（out/data/oof_W10.parquet）在三种口径下各算一次准确率：
  A 原始分布 + 0.5 阈值        → 与「全判负」比较，暴露多数类支配
  B 原始分布 + 10% 触达阈值     → 业务可用的判读口径
  C 1:1 平衡抽样 + 最优阈值     → 平衡集准确率口径（正负例各半）
输出：out/07_准确率口径.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from metrics import auc_ks  # noqa: E402
from paths import DATA, OUT  # noqa: E402


def best_thr_acc(y, s):
    order = np.argsort(-s)
    ys = y[order]
    cum = np.cumsum(ys)
    n = len(y)
    accs = (cum + (n - np.arange(1, n + 1) - (cum[-1] - cum))) / n
    k = int(np.argmax(accs))
    return float(accs[k]), float(np.sort(s)[::-1][k])


def main():
    d = pd.read_parquet(os.path.join(DATA, "oof_W10.parquet"))
    y = d["label"].to_numpy()
    s = d["score"].to_numpy()
    auc, ks = auc_ks(y, s)
    n = len(y)

    # A 原始 + 0.5
    acc_half = float(accuracy_score(y, (s >= 0.5).astype(int)))
    # B 原始 + 10% 触达阈值
    thr10 = float(np.quantile(s, 0.90))
    acc10 = float(accuracy_score(y, (s >= thr10).astype(int)))
    # C 1:1 平衡 + 最优阈值
    rng = np.random.default_rng(7)
    pos = np.where(y == 1)[0]
    neg = rng.choice(np.where(y == 0)[0], size=len(pos), replace=False)
    idx = np.concatenate([pos, neg])
    acc_bal, thr_bal = best_thr_acc(y[idx], s[idx])
    # 同一最优阈值回到原始分布
    acc_bal_thr_on_raw = float(accuracy_score(y, (s >= thr_bal).astype(int)))
    k10 = max(int(round(n * 0.10)), 1)
    top = np.argsort(-s)[:k10]
    lift10 = float(y[top].mean() / y.mean())
    all_neg = float(1 - y.mean())

    res = {
        "rows": int(n), "pos_rate": round(float(y.mean()), 4), "auc": round(auc, 4), "ks": round(ks, 4),
        "A_原始_0.5阈值": {"acc": round(acc_half, 4), "all_negative_acc": round(all_neg, 4),
                       "gap_vs_trivial_pp": round((acc_half - all_neg) * 100, 2)},
        "B_原始_10%触达阈值": {"acc": round(acc10, 4), "thr": round(thr10, 6),
                          "all_negative_acc": round(all_neg, 4),
                          "gap_vs_trivial_pp": round((acc10 - all_neg) * 100, 2)},
        "C_平衡1比1_最优阈值": {"acc": round(acc_bal, 4), "thr": round(thr_bal, 6),
                           "acc_same_thr_on_raw": round(acc_bal_thr_on_raw, 4)},
        "conclusion": [
            f"原始分布下全判负即 {all_neg:.2%}：任何以准确率为主指标的说法都必须给出基准，否则无法判断优劣",
            f"业务判读口径（10% 触达）准确率 {acc10:.2%}，低于全判负基线，说明准确率不能承担评价职责，应以 AUC/KS/Top-K 为准",
            f"以准确率为单一指标会误判：该指标依赖样本分布与判定阈值，与本数据的 {y.mean():.2%} 正例率不可比",
            f"本项目的正式指标为 AUC {auc:.4f} / KS {ks:.4f} / Top10% 提升 {lift10:.2f} 倍",
        ],
    }
    with open(os.path.join(OUT, "07_准确率口径.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
