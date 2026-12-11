# -*- coding: utf-8 -*-
"""促销分档相关三张证据图。

输入  out/08x_分档k.csv、out/08x_分档成本分解.csv、out/08x_促销脉冲.csv
输出  out/figs/g1_k_curve.png、g2_cost_split.png、g3_family_lift.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
FIG = OUT / "figs"
FIG.mkdir(exist_ok=True)

INK, MUTED, GRID = "#1F2933", "#7B8794", "#E3E8ED"
ACCENT, WARN, SOFT = "#2F6F8F", "#B8543A", "#C9D6DE"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "font.size": 10,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def frame(ax, xgrid=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x" if xgrid else "y")


def head(fig, title, sub):
    fig.text(0.012, 0.975, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.012, 0.918, sub, fontsize=9.5, color=MUTED, va="top")


k = pd.read_csv(OUT / "08x_分档k.csv")
dec = pd.read_csv(OUT / "08x_分档成本分解.csv").set_index("指标")["值"]
fam = pd.read_csv(OUT / "08x_促销脉冲.csv")

# ---------------------------------------------------------------- g1
dk = k[k["子集"] == "促销日"].copy()
dk["k"] = dk["安全系数k"].astype(float)
fig, ax = plt.subplots(figsize=(10.2, 5.4))
fig.subplots_adjust(top=0.80)
ax.bar(dk["k"], dk["加权成本"] / 1e6, width=0.028, color=SOFT, zorder=3, label="加权成本（百万元）")
ax.set_ylabel("加权成本（百万元）")
ax.set_xlabel("促销日安全系数 k", labelpad=8)
frame(ax)
ax.set_xlim(0.76, 1.42)
ax.set_ylim(0, 7.2)

ax2 = ax.twinx()
ax2.plot(dk["k"], dk["满足率%"], color=ACCENT, lw=2.2, marker="o", ms=4.2, zorder=4,
         label="满足率")
ax2.set_ylabel("满足率（%）", color=ACCENT)
ax2.tick_params(axis="y", colors=ACCENT)
ax2.set_ylim(80, 102)
for s in ("top", "left"):
    ax2.spines[s].set_visible(False)
ax2.grid(False)

ax.axvline(1.00, color=WARN, lw=1.3, ls=(0, (5, 4)), zorder=2)
ax.text(1.008, 6.95, "k* = 1.00", color=WARN, fontsize=10.5, fontweight="bold", va="top")
k20 = dk[dk["k"] == 1.20].iloc[0]
ax2.plot([1.20], [k20["满足率%"]], "o", ms=11, mfc="none", mec=WARN, mew=1.6, zorder=5)
fig.text(0.012, 0.005,
         f"k=1.20 时满足率 {k20['满足率%']:.2f}%（+3.12pp），促销日加权成本 "
         f"{k20['加权成本'] / 1e6:.2f}M（+57.6%）", fontsize=9, color=MUTED)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=9)
head(fig, "促销日：安全系数从 0.80 到 1.40 的成本与满足率",
     "备货 = k × 点预测；成本口径 缺货:积压 = 2:1。满足率在 k=1.00 之后增速递减")
fig.savefig(FIG / "g1_k_curve.png")
plt.close(fig)

# ---------------------------------------------------------------- g2
short1, short2 = dec["缺货件_k100"] * 2, dec["缺货件_k120"] * 2
over1, over2 = dec["积压件_k100"], dec["积压件_k120"]
tot = [short1 + over1, short2 + over2]

fig, ax = plt.subplots(figsize=(7.6, 5.6))
fig.subplots_adjust(top=0.78)
x = [0, 1]
ax.bar(x, [s / 1e6 for s in [short1, short2]], width=0.46, color=WARN, alpha=0.9, zorder=3,
       label="缺货损失（×2）")
ax.bar(x, [o / 1e6 for o in [over1, over2]], width=0.46, bottom=[s / 1e6 for s in [short1, short2]],
       color=ACCENT, alpha=0.88, zorder=3, label="积压成本（×1）")
for xi, s, o, t in zip(x, [short1, short2], [over1, over2], tot):
    ax.text(xi, s / 2e6, f"{s / 1e6:.2f}M", ha="center", va="center", fontsize=9, color="white")
    ax.text(xi, (s + o / 2) / 1e6, f"{o / 1e6:.2f}M", ha="center", va="center", fontsize=9,
            color="white")
    ax.text(xi, t / 1e6 + 0.12, f"{t:,.0f}", ha="center", va="bottom", fontsize=11,
            fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(["k = 1.00", "k = 1.20"], fontsize=11)
ax.set_xlim(-0.55, 1.55)
ax.set_ylim(0, max(tot) / 1e6 * 1.22)
ax.set_ylabel("加权成本（百万元）")
frame(ax)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", frameon=False, fontsize=9)
head(fig, "多备的货去了哪里：k=1.00 与 k=1.20 的成本构成",
     f"缺货件 {dec['缺货件_k100']:,.0f} → {dec['缺货件_k120']:,.0f}（−61.9%）；"
     f"积压件 {dec['积压件_k100']:,.0f} → {dec['积压件_k120']:,.0f}（+175.6%）\n"
     f"投入产出比 {dec['投入产出比']:.2f}:1；新增备货中 {dec['新增备货销量转化率%']:.1f}% 转化为销量")
fig.savefig(FIG / "g2_cost_split.png")
plt.close(fig)

# ---------------------------------------------------------------- g3
fam = fam.sort_values("促销日相对常态倍数")
fig, ax = plt.subplots(figsize=(9.6, 7.2))
fig.subplots_adjust(top=0.85, left=0.32)
y = np.arange(len(fam))
colors = [WARN if v >= 2 else ACCENT if v >= 1.58 else SOFT for v in fam["促销日相对常态倍数"]]
ax.barh(y, fam["促销日相对常态倍数"], height=0.66, color=colors, alpha=0.9, zorder=3)
for yi, v in zip(y, fam["促销日相对常态倍数"]):
    ax.text(v * 1.03, yi, f"{v:.2f}×", va="center", fontsize=8.2, color=INK)
ax.set_yticks(y)
ax.set_yticklabels(fam["品类"], fontsize=8)
ax.set_xscale("log")
ax.set_xlim(1.0, 30)
ax.set_xticks([1, 1.58, 2, 3, 5, 10, 20])
ax.set_xticklabels(["1.0", "1.58", "2.0", "3", "5", "10", "20"])
ax.set_xlabel("促销日均销量 ÷ 该序列非促销日均（对数轴）", labelpad=8)
frame(ax, xgrid=True)
ax.grid(axis="y", visible=False)
ax.axvline(1.58, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
ax.axvline(2.0, color=WARN, lw=1.1, ls=(0, (4, 3)), zorder=2)
ax.text(1.565, -0.9, "中位 1.58", fontsize=8.5, color=MUTED, va="top", ha="right")
ax.text(2.03, -0.9, "复核阈值 2.0", fontsize=8.5, color=WARN, va="top", ha="left")
ax.set_ylim(-1.8, len(fam) - 0.4)
head(fig, "促销脉冲的品类分布：1.12× 到 19.60×",
     "可用序列 1,376 条（非促销日均 ≥1 件且促销 ≥5 天）；品类中位倍数，跨度 17.6 倍")
fig.savefig(FIG / "g3_family_lift.png")
plt.close(fig)

print("saved:", *[p.name for p in sorted(FIG.glob("g*.png"))])
