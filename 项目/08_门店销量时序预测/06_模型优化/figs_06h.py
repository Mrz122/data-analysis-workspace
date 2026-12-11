# -*- coding: utf-8 -*-
"""阶段 6h 配图：三窗口合并口径与逐段离散度。

左：3 个 48 天块 + 合计的 ΔWAPE（相对基准）；
右：9 个 16 天段的 ΔWAPE 逐段分布，用于显示单段口径的波动幅度。
产出 09_可视化/figs/h1_three_block.png。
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

seg = pd.read_csv(OUT / "06h_分段结果.csv", encoding="utf-8-sig")
blk = pd.read_csv(OUT / "06h_三窗口汇总.csv", encoding="utf-8-sig")

seg["E1−E0"] = seg["E1 WAPE"] - seg["E0 WAPE"]
seg["EW−E0"] = seg["EW WAPE"] - seg["E0 WAPE"]
seg["起"] = seg["评估窗"].str.split("~").str[0].str.strip()
seg["月日"] = pd.to_datetime(seg["起"]).dt.strftime("%m-%d")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1, 1.45]})

x = np.arange(len(blk))
w = 0.36
for i, (col, color, label) in enumerate([("E1−E0", WARN, "周期日历（E1）"), ("EW−E0", ACCENT, "周内异质（EW）")]):
    vals = blk[col].values * 100
    bars = ax1.bar(x + (i - 0.5) * w, vals, w, color=color, label=label, zorder=3)
    for b, v in zip(bars, vals):
        ax1.annotate(f"{v:+.2f}", (b.get_x() + b.get_width() / 2, v),
                     ha="center", va="bottom" if v >= 0 else "top",
                     xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                     fontsize=9, color=color, fontweight="bold")

ax1.axhline(0, color=INK, lw=1.0, zorder=2)
ax1.set_xticks(x)
ax1.set_xticklabels([f"{r['窗口块']}\n{r['天数']} 天" for _, r in blk.iterrows()], fontsize=9)
ax1.set_ylabel("ΔWAPE（相对基准，pp）", fontsize=10, color=INK)
ax1.set_title("三块合并口径：负值才是改善", fontsize=11.5, color=INK, loc="left", pad=8)
ax1.grid(axis="y", color=SOFT, lw=0.7, zorder=0)
ax1.set_axisbelow(True)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)
ax1.legend(frameon=False, fontsize=9, loc="upper left")

x2 = np.arange(len(seg))
ax2.axvspan(-0.5, 2.5, color=SOFT, alpha=0.28, lw=0)
ax2.axvspan(5.5, 8.5, color=SOFT, alpha=0.28, lw=0)
ax2.axhline(0, color=INK, lw=1.0)
ax2.plot(x2, seg["E1−E0"] * 100, "-o", color=WARN, lw=1.8, ms=5, label="周期日历（E1）")
ax2.plot(x2, seg["EW−E0"] * 100, "-s", color=ACCENT, lw=1.8, ms=4.5, label="周内异质（EW）")
ax2.set_xticks(x2)
ax2.set_xticklabels(seg["月日"], fontsize=8.5)
ax2.set_ylabel("ΔWAPE（pp）", fontsize=10, color=INK)
ax2.set_title("九段逐窗：单段幅度从 −1.8pp 到 +6.1pp，块内合并才有稳定读数", fontsize=11.5,
              color=INK, loc="left", pad=8)
ax2.grid(axis="y", color=SOFT, lw=0.7)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.legend(frameon=False, fontsize=9, loc="upper left")
ax2.annotate("块1", (1, -3.3), ha="center", fontsize=8.5, color="#64748B")
ax2.annotate("块2", (4, -3.3), ha="center", fontsize=8.5, color="#64748B")
ax2.annotate("块3", (7, -3.3), ha="center", fontsize=8.5, color="#64748B")

fig.text(0.01, 0.015,
         "口径：基准 E0 = 基础特征；E1 = E0 + 周期日历 8 项；EW = E0 + 周内异质 24 项。"
         "每段独立训练、预测 16 天，块内先合并 Σ|误差| 与 Σ|销量| 再算 WAPE。",
         fontsize=8.2, color="#64748B")

fig.tight_layout(rect=(0, 0.045, 1, 1))
FIG.mkdir(parents=True, exist_ok=True)
out = FIG / "h1_three_block.png"
fig.savefig(out, dpi=200, facecolor="white")
print(f"[OK] {out}")
