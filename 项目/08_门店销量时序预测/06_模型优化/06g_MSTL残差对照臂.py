# -*- coding: utf-8 -*-
"""B3 探索：MSTL 分解 + 残差 lag 特征对照臂。

⚠️ 弃用探索脚本（未纳入主线、未产出报告，不得引用 out/06g_*.csv 作为结论）：
   resid_feature() 对训练行与评估行都使用起点 T 处的残差，训练侧时点不严；
   且 STL period=H(16) 不是周周期。留档仅为说明该方向未采纳。
红线：第二层残差 lag 只能用起点 T 及之前的真值分解得到，
绝不能用评估窗真值做 STL 或残差回填。
判据：≥8/9 窗胜且改善 > 配对差值 SD 才采纳；否则记负结论。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, CLOSED_DAYS, HORIZON as H
import features as F
import metrics as M
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

BACKS = (0, 1, 2, 3, 4, 6, 8, 12, 16)   # 与 06c/06e 九窗一致
RESID_LAG_DAYS = 7
SEED = 42


def resid_feature(ds, end_pos=None):
    """每条序列在 end_pos 之前做 STL，取最近 RESID_LAG_DAYS 天残差均值。

    返回长度 n_seq 的向量；串行序列只用到 end_pos 当日（含）及之前真值。
    """
    pos = ds.pos_T if end_pos is None else end_pos
    mat = ds.mat.values[:, :pos + 1]
    if mat.shape[1] > 400:
        mat = mat[:, -400:]   # 仅需最近窗口残差；缩短 STL 输入以控制算力
    out = np.zeros(mat.shape[0])
    for i in range(mat.shape[0]):
        s = pd.Series(mat[i])
        if len(s) < 4 * H:
            continue
        try:
            stl = STL(s, period=H, robust=True).fit()
            out[i] = float(stl.resid.iloc[-RESID_LAG_DAYS:].mean())
        except Exception:
            out[i] = 0.0
    return out


def run_window(back):
    ds = F.Dataset(back=back, verbose=False)
    Xf, yf, Xv, yv, _ = ds.fit_split()
    Xe, ye, _ = ds.eval_set()

    # 起点 T 前残差特征（只含起点可得信息）
    r_v = resid_feature(ds)                     # 训练/内验起点前的残差水平
    r_e = resid_feature(ds)                     # 评估窗起点同样在 T 之前，共用
    # build 遍历顺序 = pairs × 序列（每对 n_seq 行，按 mat 行序），故残差按序列 repeat H 次
    def expand(r, n_rows):
        assert n_rows % len(r) == 0, (n_rows, len(r))
        # build: for pair in pairs → for seq in 序列，故序列索引每 n_seq 行循环一次
        return np.tile(r, n_rows // len(r))
    Xf2 = np.column_stack([Xf, expand(r_v, len(yf))])
    Xv2 = np.column_stack([Xv, expand(r_v, len(yv))])
    Xe2 = np.column_stack([Xe, expand(r_e, len(ye))])
    feat2 = F.BASE_FEAT + ["mstl_resid_lag7"]

    m_base = F.fit_lgb(Xf, yf, Xv, yv, F.BASE_FEAT, seed=SEED)
    m_plus = F.fit_lgb(Xf2, yf, Xv2, yv, feat2, seed=SEED)
    w_base = float(M.wape(ye, np.clip(m_base.predict(Xe), 0, None)))
    w_plus = float(M.wape(ye, np.clip(m_plus.predict(Xe2), 0, None)))
    return {"back": back, "WAPE_base": w_base, "WAPE_mstl": w_plus,
            "delta_pp": (w_base - w_plus) * 100}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", type=int, default=None, help="只跑单个 back 做可行性验证")
    a = ap.parse_args()
    wins_backs = (a.one,) if a.one is not None else BACKS
    rows = []
    for b in wins_backs:
        r = run_window(b)
        rows.append(r)
        print(f"back={b}: base={r['WAPE_base']:.4%} mstl={r['WAPE_mstl']:.4%} "
              f"Δ={r['delta_pp']:+.3f}pp", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "06g_MSTL残差对照.csv", index=False, encoding="utf-8-sig")
    if a.one is not None:
        print("\n[--one] 单窗可行性验证完成，不做九窗裁决")
    else:
        wins = int((df.delta_pp > 0).sum())
        sd = float(df.delta_pp.std(ddof=1))
        print(f"\n九窗胜数 {wins}/{len(df)}；配对差值 SD={sd:.3f}pp")
        ok = wins >= 8 and df.delta_pp.mean() > sd
        print("结论:", "采纳（过 ≥8/9 且改善>SD）" if ok else "负结论：未过门槛，维持主模型")
