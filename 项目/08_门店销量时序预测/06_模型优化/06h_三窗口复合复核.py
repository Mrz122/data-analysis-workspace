# -*- coding: utf-8 -*-
"""阶段 6h · 三窗口复合复核

把连续 144 天评估期切成 9 个 16 天段，每段独立训练，再按 3 段一组
合并为 3 个 48 天块：块内先把绝对误差与真实销量分别求和，再算 WAPE / BIAS。
相对九窗口逐窗比较，块内分母扩大三倍，用于判断逐窗结论是否只是抽样波动。

产出 out/06h_分段结果.csv、out/06h_三窗口汇总.csv。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, CLOSED_DAYS
import features as F
import numpy as np
import pandas as pd

ARMS = {
    "E0": F.BASE_FEAT,
    "E1": F.BASE_FEAT + F.CAL_FEAT,
    "EW": F.BASE_FEAT + F.WEEK_FEAT,
}

SEG_BACKS = list(range(9))
BLOCKS = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]

seg_rows, acc = [], {k: {"abs": [], "y": [], "err": [], "yraw": []} for k in ARMS}

for b in SEG_BACKS:
    ds = F.Dataset(verbose=False, back=b)
    if any(d in CLOSED_DAYS for d in ds.ev_dates):
        raise SystemExit(f"back={b} 评估窗含停业日，窗口设计需调整")

    _, yev, _ = ds.eval_set(full=False)
    yev = np.asarray(yev, dtype=np.float64)
    row = {"back": b, "评估窗": f"{ds.ev_dates[0].date()} ~ {ds.ev_dates[-1].date()}",
           "行数": int(len(yev))}

    for tag, feats in ARMS.items():
        Xf, yf, Xv, yv, _ = ds.fit_split(feats)
        m = F.fit_lgb(Xf, yf, Xv, yv, feats, objective="tweedie")
        Xe, _, _ = ds.eval_set(feats)
        pred = np.clip(m.predict(Xe), 0, None).astype(np.float64)
        err = pred - yev
        acc[tag]["abs"].append(np.abs(err).sum())
        acc[tag]["y"].append(np.abs(yev).sum())
        acc[tag]["err"].append(err.sum())
        acc[tag]["yraw"].append(yev.sum())
        row[f"{tag} WAPE"] = float(np.abs(err).sum() / np.abs(yev).sum())
        row[f"{tag} BIAS"] = float(err.sum() / yev.sum())
        del Xf, yf, Xv, yv, Xe, pred, err, m

    seg_rows.append(row)
    print(f"back={b} {row['评估窗']} "
          + " ".join(f"{t}={row[f'{t} WAPE']:.2%}" for t in ARMS), flush=True)
    del ds, yev

seg = pd.DataFrame(seg_rows)
for t in ARMS:
    seg[f"{t} WAPE"] = seg[f"{t} WAPE"].round(6)
    seg[f"{t} BIAS"] = seg[f"{t} BIAS"].round(6)
seg.to_csv(OUT / "06h_分段结果.csv", index=False, encoding="utf-8-sig")

blk_rows = []
groups = [(f"块{i+1}", idx) for i, idx in enumerate(BLOCKS)] + [("合计", list(range(9)))]
for name, idx in groups:
    r = {"窗口块": name, "段数": len(idx), "天数": 16 * len(idx),
         "评估窗": f"{seg.loc[idx[0], '评估窗'].split(' ~ ')[0]} ~ {seg.loc[idx[-1], '评估窗'].split(' ~ ')[1]}",
         "行数": int(seg.loc[idx, "行数"].sum())}
    for t in ARMS:
        a = sum(acc[t]["abs"][i] for i in idx)
        y = sum(acc[t]["y"][i] for i in idx)
        e = sum(acc[t]["err"][i] for i in idx)
        yr = sum(acc[t]["yraw"][i] for i in idx)
        r[f"{t} WAPE"] = a / y
        r[f"{t} BIAS"] = e / yr
    r["E1−E0"] = r["E1 WAPE"] - r["E0 WAPE"]
    r["EW−E0"] = r["EW WAPE"] - r["E0 WAPE"]
    blk_rows.append(r)

blk = pd.DataFrame(blk_rows)
for c in [f"{t} WAPE" for t in ARMS] + ["E1−E0", "EW−E0"]:
    blk[c] = blk[c].round(6)
for c in [f"{t} BIAS" for t in ARMS]:
    blk[c] = blk[c].round(6)
blk.to_csv(OUT / "06h_三窗口汇总.csv", index=False, encoding="utf-8-sig")

print()
print(blk[["窗口块", "天数", "E0 WAPE", "E1 WAPE", "EW WAPE", "E1−E0", "EW−E0"]]
      .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\n[OK] {OUT / '06h_三窗口汇总.csv'}")
