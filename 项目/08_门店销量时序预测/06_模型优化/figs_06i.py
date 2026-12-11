# -*- coding: utf-8 -*-
"""阶段 6i 配图：按月合并口径与月内两轮的差异。

左：6 / 7 / 8 月 + 合计的 ΔWAPE（相对基准）；
右：5 个 16 天前向窗的 ΔWAPE 逐轮分布，底纹按月区分。
产出 09_可视化/figs/h1_monthly.png。
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, FIG
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

INK, ACCENT, WARN, SOFT = "#1F2933", "#2F6F8F", "#B8543A", "#C9D6DE"

seg = pd.read_csv(OUT / "06i_月度分段结果.csv", encoding="utf-8-sig")
mon = pd.read_csv(OUT / "06i_月度汇总.csv", encoding="utf-8-sig")

seg["E1−E0"] = seg["E1 WAPE"] - seg["E0 WAPE"]
seg["EW−E0"] = seg["EW WAPE"] - seg["E0 WAPE"]
seg = seg[seg["月份"].isin(mon["月份"])].reset_index(drop=True)
seg["标签"] = seg["评估窗"].str.replace("2017-", "", regex=False).str.replace(" ~ ", "–", regex=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1, 1.35]})

x = np.arange(len(mon))
w = 0.36
for i, (col, color, label) in enumerate([("E1−E0", WARN, "周期日历（E1）"), ("EW−E0", ACCENT, "周内异质（EW）")]):
    vals = mon[col].values * 100
    bars = ax1.bar(x + (i - 0.5) * w, vals, w, color=color, label=label, zorder=3)
    for b, v in zip(bars, vals):
        ax1.annotate(f"{v:+.2f}", (b.get_x() + b.get_width() / 2, v),
                     ha="center", va="bottom" if v >= 0 else "top",
                     xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                     fontsize=9, color=color, fontweight="bold")

ax1.axhline(0, color=INK, lw=1.0, zorder=2)
lo, hi = mon[["E1−E0", "EW−E0"]].values.min() * 100, mon[["E1−E0", "EW−E0"]].values.max() * 100
ax1.set_ylim(lo - 0.30, hi + 0.30)
ax1.set_xticks(x)
labels = [("合计" if r["月份"] == "合计" else r["月份"].replace("2017-", "") + " 月") + f"\n{r['天数']} 天"
          for _, r in mon.iterrows()]
ax1.set_xticklabels(labels, fontsize=9)
ax1.set_ylabel("ΔWAPE（相对基准，pp）", fontsize=10, color=INK)
ax1.set_title("按月合并：负值才是改善", fontsize=11.5, color=INK, loc="left", pad=8)
ax1.grid(axis="y", color=SOFT, lw=0.7, zorder=0)
ax1.set_axisbelow(True)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)
ax1.legend(frameon=False, fontsize=9, loc="upper right")

x2 = np.arange(len(seg))
bands, cur = [], [0]
for i in range(1, len(seg)):
    if seg.loc[i, "月份"] == seg.loc[i - 1, "月份"]:
        cur.append(i)
    else:
        bands.append(cur)
        cur = [i]
bands.append(cur)
for band in bands:
    ax2.axvspan(band[0] - 0.45, band[-1] + 0.45, color=SOFT, alpha=0.30, lw=0)
ax2.axhline(0, color=INK, lw=1.0)
ax2.plot(x2, seg["E1−E0"] * 100, "-o", color=WARN, lw=1.8, ms=5, label="周期日历（E1）")
ax2.plot(x2, seg["EW−E0"] * 100, "-s", color=ACCENT, lw=1.8, ms=4.5, label="周内异质（EW）")
ax2.set_xticks(x2)
ax2.set_xticklabels(seg["标签"], fontsize=8.5)
v1 = seg["E1−E0"] * 100
v2 = seg["EW−E0"] * 100
ax2.set_ylabel("ΔWAPE（pp）", fontsize=10, color=INK)
ax2.set_title(f"月内两轮：单轮幅度 {min(v1.min(), v2.min()):+.1f} ~ {max(v1.max(), v2.max()):+.1f}pp，"
              f"月内方向会变", fontsize=11.5, color=INK, loc="left", pad=8)
ax2.grid(axis="y", color=SOFT, lw=0.7)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.set_ylim(min(v1.min(), v2.min()) - 0.38, max(v1.max(), v2.max()) + 0.22)
ax2.legend(frameon=False, fontsize=9, loc="upper right")
y0 = ax2.get_ylim()[0] + 0.09
for band in bands:
    m = seg.loc[band[0], "月份"].replace("2017-", "")
    ax2.annotate(f"{m} 月", ((band[0] + band[-1]) / 2, y0), ha="center", fontsize=8.5, color="#64748B")

fig.text(0.01, 0.015,
         "口径：基准 E0 = 基础特征；E1 = E0 + 周期日历 8 项；EW = E0 + 周内异质 24 项。"
         "每月两个月首/月中起点各预测 16 天、超出月末部分裁掉，月内先合并 Σ|误差| 与 Σ|销量| 再算 WAPE。",
         fontsize=8.2, color="#64748B")

fig.tight_layout(rect=(0, 0.045, 1, 1))
FIG.mkdir(parents=True, exist_ok=True)
out = FIG / "h1_monthly.png"
fig.savefig(out, dpi=200, facecolor="white")
print(f"[OK] {out}")
