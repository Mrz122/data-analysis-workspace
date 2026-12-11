# -*- coding: utf-8 -*-
"""B1 探索：滚动共形区间。校准窗 back=1（严格早于 back=0 评估窗），不跨窗。

判据：80% 共形区间覆盖 ≥78% 且 Winkler 不升才采纳；否则记为负结论。
零未来真值：校准残差只用 back=1 窗自身真值，该窗整体早于评估窗。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, CLOSED_DAYS
import features as F
import metrics as M
import numpy as np
import pandas as pd

ALPHA = 0.20
TARGET_COV = 0.78
SEED = 42


def winkler(y, lo, hi, q=0.10):
    return M.pinball(y, lo, q) + M.pinball(y, hi, 1 - q)


def point_model(d, seed=SEED):
    Xf, yf, Xv, yv, _ = d.fit_split()
    m = F.fit_lgb(Xf, yf, Xv, yv, F.BASE_FEAT, seed=seed)
    return m


# 校准窗：back=1（评估窗向前平移 16 天，整体早于 back=0）
dc = F.Dataset(back=1, verbose=False)
mc = point_model(dc)
Xc, yc, mc_meta = dc.eval_set(full=True)
pred_cal = np.clip(mc.predict(Xc), 0, None)
resid = yc - pred_cal
q_lo, q_hi = np.quantile(resid, ALPHA / 2), np.quantile(resid, 1 - ALPHA / 2)
print(f"校准窗 {dc.ev_dates[0].date()}~{dc.ev_dates[-1].date()} n={len(yc):,} "
      f"残差 10%/90% 分位=[{q_lo:.3f}, {q_hi:.3f}]")

# 评估窗：以 07a 落盘为准（其 y 与 pred_point 同序，已由 00 审计逐行校验）
de = F.Dataset(back=0, verbose=False)
assert dc.ev_dates[-1] < de.ev_dates[0], "校准窗必须严格早于评估窗"
qd = pd.read_csv(OUT / "07a_分位数预测.csv")
ye = qd.y.values
pred = qd.pred_point.values
lo, hi = np.maximum(pred + q_lo, 0), pred + q_hi
qd_al = qd[["q10", "q90"]].values
sold = ye > 0

def report(tag, a, b):
    cov = float(np.mean((ye >= a) & (ye <= b)))
    cov_s = float(np.mean((ye[sold] >= a[sold]) & (ye[sold] <= b[sold])))
    wk = float(winkler(ye, a, b))
    width = float(np.mean(b - a))
    print(f"  {tag}: 覆盖(全)={cov:.4f} 覆盖(有销量)={cov_s:.4f} Winkler={wk:.3f} 宽度={width:.3f}")
    return cov, cov_s, wk, width

print("\n80% 区间对比：")
c_all, c_sold, wk_c, w_c = report("共形", lo, hi)
q_all, q_sold, wk_q, w_q = report("原分位数+rearrange", qd_al[:, 0], qd_al[:, 1])

ok = c_sold >= TARGET_COV and wk_c <= wk_q * 1.01
print(f"\n判据: 共形覆盖(有销量) {c_sold:.4f} vs 门槛 {TARGET_COV}；"
      f"Winkler {wk_c:.3f} vs 原 {wk_q:.3f}")
print("结论:", "采纳共形区间" if ok else "负结论：未过门槛，维持原分位数区间")
