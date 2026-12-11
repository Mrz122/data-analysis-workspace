# -*- coding: utf-8 -*-
"""阶段 6h · 三窗口复合汇总（只读 06h 分段结果，不重训）

分段 WAPE / BIAS 的分母分别是「分段 Σ|y|」与「分段 Σy」。本脚本从面板
直接取这两列，再按 3 段一组做加权合并，得到 3 个 48 天块的合并口径。

产出 out/06h_三窗口汇总.csv（块级 + 合计 + 逐段方向统计）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT
import numpy as np
import pandas as pd

ARMS = ["E0", "E1", "EW"]
seg = pd.read_csv(OUT / "06h_分段结果.csv", encoding="utf-8-sig")

panel = pd.read_parquet(OUT / "02_panel.parquet")
mat = panel.pivot_table(index=["store_nbr", "family"], columns="date",
                        values="sales", aggfunc="sum")
dates = mat.columns
vals = mat.values.astype(np.float64)

sy_mean, y_sum = [], []
for _, r in seg.iterrows():
    d0, d1 = [pd.Timestamp(x.strip()) for x in r["评估窗"].split("~")]
    sl = vals[:, dates.get_loc(d0): dates.get_loc(d1) + 1]
    sy_mean.append(np.abs(sl).sum())
    y_sum.append(sl.sum())
seg["Σ|y|"] = sy_mean
seg["Σy"] = y_sum
assert (seg["Σ|y|"] > 0).all() and (seg["Σy"] > 0).all()

BLOCKS = [("块1", [0, 1, 2]), ("块2", [3, 4, 5]), ("块3", [6, 7, 8])]

rows = []
for name, idx in BLOCKS + [("合计", list(range(9)))]:
    s = seg[seg["back"].isin(idx)]
    starts = [x.split("~")[0].strip() for x in s["评估窗"]]
    ends = [x.split("~")[1].strip() for x in s["评估窗"]]
    rec = {"窗口块": name, "段数": len(idx), "天数": 16 * len(idx),
           "评估窗": f"{min(starts)} ~ {max(ends)}",
           "行数": int(s["行数"].sum())}
    for t in ARMS:
        abs_sum = float((s[f"{t} WAPE"] * s["Σ|y|"]).sum())
        err_sum = float((s[f"{t} BIAS"] * s["Σy"]).sum())
        rec[f"{t} WAPE"] = abs_sum / float(s["Σ|y|"].sum())
        rec[f"{t} BIAS"] = err_sum / float(s["Σy"].sum())
    rec["E1−E0"] = rec["E1 WAPE"] - rec["E0 WAPE"]
    rec["EW−E0"] = rec["EW WAPE"] - rec["E0 WAPE"]
    rows.append(rec)

blk = pd.DataFrame(rows)
for c in blk.columns:
    if blk[c].dtype.kind == "f":
        blk[c] = blk[c].round(6)
blk.to_csv(OUT / "06h_三窗口汇总.csv", index=False, encoding="utf-8-sig")

print(blk[["窗口块", "天数", "评估窗", "E0 WAPE", "E1 WAPE", "EW WAPE", "E1−E0", "EW−E0"]]
      .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print()
for t in ("E1", "EW"):
    d = seg[f"{t} WAPE"] - seg["E0 WAPE"]
    print(f"{t} 逐段：优于基准 {(d < 0).sum()}/9，均值 {d.mean() * 100:+.2f}pp，"
          f"中位 {d.median() * 100:+.2f}pp，极差 [{d.min() * 100:+.2f}, {d.max() * 100:+.2f}]pp")
print(f"\n[OK] {OUT / '06h_三窗口汇总.csv'}")
