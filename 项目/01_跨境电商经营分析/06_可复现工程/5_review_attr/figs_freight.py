# -*- coding: utf-8 -*-
"""运费占比与差评关系的四张证据图。

输入  output/freight_l1.csv、freight_l2.csv、freight_l2_matrix.csv、
      freight_l1b_price_quantiles.csv、freight_l4.csv
输出  output/figs/f1_two_dims.png、f2_matrix.png、f3_price_quantiles.png、f4_counterfactual.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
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


l1 = pd.read_csv(OUT / "freight_l1.csv")
l2 = pd.read_csv(OUT / "freight_l2.csv")
mat = pd.read_csv(OUT / "freight_l2_matrix.csv")
pq = pd.read_csv(OUT / "freight_l1b_price_quantiles.csv")
l4 = pd.read_csv(OUT / "freight_l4.csv").set_index("指标")["值"]

# ---------------------------------------------------------------- f1
fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.4), sharey=True)
fig.subplots_adjust(top=0.80, wspace=0.10)

for ax, df, col, color, label in [
    (axes[0], l1, "运费占比档", INK, "运费占到手价"),
    (axes[1], l2, "距离档", ACCENT, "配送距离"),
]:
    x = np.arange(len(df))
    ax.bar(x, df["差评率%"], width=0.62, color=color, alpha=0.88, zorder=3)
    for xi, v in zip(x, df["差评率%"]):
        ax.text(xi, v + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(df[col], fontsize=9)
    ax.set_xlabel(label, labelpad=8)
    frame(ax)
    lo, hi = df["差评率%"].iloc[0], df["差评率%"].iloc[-1]
    y_b = df["差评率%"].max() * 1.09
    tick = 0.55
    ax.plot([0, 0, len(df) - 1, len(df) - 1], [y_b - tick, y_b, y_b, y_b - tick],
            color=WARN, lw=1.1, clip_on=False, zorder=5)
    ax.text((len(df) - 1) / 2, y_b + 0.25, f"Δ {hi - lo:.2f}pp", color=WARN,
            fontsize=11, fontweight="bold", ha="center", va="bottom")

axes[0].set_ylabel("差评率（≤2 星，%）")
axes[0].set_ylim(0, max(l1["差评率%"].max(), l2["差评率%"].max()) * 1.16)
head(fig, "两个维度、同一个差评率：运费占比与配送距离",
     "面板均为未控制分组均值；样本 94,500 单。右图跨度 6.37pp，为左图 3.10pp 的 2.1 倍")
fig.savefig(FIG / "f1_two_dims.png")
plt.close(fig)

# ---------------------------------------------------------------- f2
piv = mat.pivot(index="距离档", columns="运费占比档", values="差评率%")
cnt = mat.pivot(index="距离档", columns="运费占比档", values="订单数")
order_k = ["<100km", "100-500", "500-1000", "1000-2000", "≥2000km"]
order_s = ["<10%", "10-20%", "20-30%", "30-50%", "≥50%"]
piv, cnt = piv.reindex(order_k)[order_s], cnt.reindex(order_k)[order_s]

fig, ax = plt.subplots(figsize=(8.8, 6.0))
fig.subplots_adjust(top=0.82)
cmap = LinearSegmentedColormap.from_list("ink", ["#F4F7F9", "#BBD0DC", ACCENT, "#173F52"])
im = ax.imshow(piv.values, cmap=cmap, aspect="auto", vmin=np.nanmin(piv.values) - 0.5,
               vmax=np.nanmax(piv.values) + 1.2)
ax.set_xticks(range(len(order_s)))
ax.set_xticklabels(order_s, fontsize=10)
ax.set_yticks(range(len(order_k)))
ax.set_yticklabels(order_k, fontsize=10)
ax.set_xlabel("运费占到手价", labelpad=8)
ax.set_ylabel("配送距离", labelpad=8)
ax.grid(False)
for i in range(len(order_k)):
    for j in range(len(order_s)):
        v = piv.values[i, j]
        n = cnt.values[i, j]
        if np.isnan(v):
            continue
        ax.text(j, i - 0.10, f"{v:.1f}%", ha="center", va="center", fontsize=11,
                color="white" if v > 14.2 else INK, fontweight="bold")
        ax.text(j, i + 0.22, f"n={int(n):,}", ha="center", va="center", fontsize=8,
                color="white" if v > 14.2 else MUTED)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.03)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=8, colors=MUTED)
head(fig, "距离档 × 运费档：25 格的差评率与样本量",
     "同一距离档内、运费档的最大极差 0.91~5.69pp（中位 2.31pp）；最远档方向反转")
fig.savefig(FIG / "f2_matrix.png")
plt.close(fig)

# ---------------------------------------------------------------- f3
fig, ax = plt.subplots(figsize=(9.6, 5.0))
fig.subplots_adjust(top=0.80, left=0.14)
y = np.arange(len(pq))[::-1]
for yi, (_, r) in zip(y, pq.iterrows()):
    ax.plot([r.P05, r.P95], [yi, yi], color=SOFT, lw=6, solid_capstyle="round", zorder=2)
    ax.plot([r.P25, r.P75], [yi, yi], color=ACCENT, lw=9, solid_capstyle="round", zorder=3)
    ax.plot([r.P50], [yi], "o", ms=8, color="white", mec=INK, mew=1.6, zorder=4)
    ax.text(r.P50, yi + 0.30, f"{r.P50:,.0f}", ha="center", fontsize=9, color=INK)
ax.set_yticks(y)
ax.set_yticklabels([f"{r['运费占比档']}\nn={r['订单数']:,}" for _, r in pq.iterrows()], fontsize=9)
ax.set_xscale("log")
ax.set_xlim(6, 1400)
ax.set_xlabel("客单价（BRL，对数轴）", labelpad=8)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
frame(ax, xgrid=True)
ax.grid(axis="y", visible=False)
for xv, lab in [(50, "<50"), (200, "≥200")]:
    ax.axvline(xv, color=WARN, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.text(xv, len(pq) - 0.45, lab, color=WARN, fontsize=8.5, ha="center")
head(fig, "运费占比的五档，对应五段几乎不重叠的客单价",
     "点=中位，粗段=P25~P75，细段=P05~P95。最低档中位 220.0 BRL、<50 BRL 占 0.0%；最高档中位 14.9 BRL、<50 BRL 占 94.9%")
fig.savefig(FIG / "f3_price_quantiles.png")
plt.close(fig)

# ---------------------------------------------------------------- f4
labels = ["运费路径\n朴素口径", "运费路径\n三层标准化", "延迟路径\n同算法"]
vals = [l4["朴素减少差评"], l4["标准化减少差评"], l4["延迟路径可减少差评"]]
total = l4["全站差评数"]
colors = [SOFT, ACCENT, WARN]
fig, ax = plt.subplots(figsize=(9.2, 4.4))
fig.subplots_adjust(top=0.76, left=0.20)
y = [2, 1, 0]
ax.barh(y, vals, height=0.52, color=colors, alpha=0.92, zorder=3)
for yi, v in zip(y, vals):
    ax.text(v + total * 0.008, yi, f"{v:,.0f} 单　{v / total:.1%}", va="center",
            fontsize=10.5, color=INK, fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=9.5)
ax.set_xlim(0, max(vals) * 1.30)
ax.set_xlabel("可减少的差评数（单）", labelpad=8)
frame(ax, xgrid=True)
ax.grid(axis="y", visible=False)
ax.text(max(vals) * 0.02, 0.68, f"×{max(vals) / max(vals[:2]):.1f} ~ ×{max(vals) / min(vals[:2]):.1f}",
        fontsize=10.5, color=WARN, fontweight="bold", va="center")
head(fig, "同一算法下的两条反事实：量级相差一个数量级",
     f"分母为全站差评 {total:,.0f} 单；运费路径口径为运费占比 ≥30% 的订单提至最低档差评率")
fig.savefig(FIG / "f4_counterfactual.png")
plt.close(fig)

print("saved:", *[p.name for p in sorted(FIG.glob("f*.png"))])
