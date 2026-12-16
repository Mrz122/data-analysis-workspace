# -*- coding: utf-8 -*-
"""S7b 补充可视化：四象限、漏斗与 RF 活跃分层（图 11–13）。

读取 out/08_四象限.json、out/09_漏斗与RF分层.json、out/data/quadrant_*.csv。
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA, FIG  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
BLUE, ORANGE, GREEN, RED, GREY = "#2E6DB4", "#E8833A", "#4C9A6A", "#C84B4B", "#8A8F98"
QUAD_COLORS = {
    "规模大·高效率": GREEN,
    "规模大·低效率": RED,
    "规模小·高效率": ORANGE,
    "规模小·低效率": GREY,
}


def load(name):
    return json.load(open(OUT / name, encoding="utf-8"))


def save(fig, name, rect=None):
    if rect is not None:
        fig.tight_layout(rect=rect)
    else:
        fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


quad = load("08_四象限.json")
funnel = load("09_漏斗与RF分层.json")
base_rate = quad["thresholds"]["rate_threshold"]


# ---------- 11. 四象限（商户 / 券模板） ----------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
panels = [
    ("merchant", "quadrant_merchant.csv", "商户：发券规模 × 核销率", "家"),
    ("coupon_template", "quadrant_coupon_template.csv", "券模板：发券量 × 核销率", "个"),
]
for ax, (key, csv_name, title, unit) in zip(axes, panels):
    df = pd.read_csv(DATA / csv_name)
    for qname, sub in df.groupby("quadrant"):
        ax.scatter(sub["rows"], sub["rate"] * 100, s=np.clip(np.log1p(sub["rows"]) * 7, 10, 90),
                   alpha=0.35, color=QUAD_COLORS[qname], label=qname, linewidths=0)
    ax.axvline(quad["thresholds"]["scale_rows"], color="#333", ls="--", lw=1)
    ax.axhline(base_rate * 100, color="#333", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("全周期发券行数（log 轴）")
    ax.set_ylabel("核销率 (%)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(alpha=0.2)
    qmap = {q["象限"]: q for q in quad[key]["quadrants"]}
    pos = [("规模小·高效率", 0.03, 0.96, "left", "top"),
           ("规模大·高效率", 0.97, 0.96, "right", "top"),
           ("规模小·低效率", 0.03, 0.05, "left", "bottom"),
           ("规模大·低效率", 0.97, 0.05, "right", "bottom")]
    for qname, x, y, ha, va in pos:
        q = qmap[qname]
        ax.text(x, y, f"{qname}\n{q['实体数']}{unit}｜发券份额 {q['发券行占比']*100:.1f}%\n行加权核销率 {q['行加权核销率']*100:.2f}%",
                transform=ax.transAxes, ha=ha, va=va, fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=QUAD_COLORS[qname], alpha=0.85))
    ax.set_ylim(-2, 102)
axes[0].legend(fontsize=7, loc="center right", framealpha=0.85)
fig.suptitle("规模-效率四象限（阈值：发券行数 ≥100，核销率 ≥ 全样本 6.11%）", fontsize=12.5, fontweight="bold")
save(fig, "11_商户与券模板四象限.png", rect=[0, 0, 1, 0.95])

# ---------- 12. 漏斗与线上行为构成 ----------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
steps = funnel["funnel_offline"]["steps"]
labels = [s["步骤"] for s in steps][::-1]
vals = [s["rows"] for s in steps][::-1]
axes[0].barh(np.arange(len(steps)), vals, color=[GREY, BLUE, GREEN][::-1], height=0.55)
for i, s in enumerate(steps[::-1]):
    axes[0].text(vals[i] * 1.12, i,
                 f"{vals[i]:,} 行（{s['占领券比例']*100:.2f}%）" +
                 (f"\n下一步转化 {s['相对上一步转化率']*100:.1f}%" if s["相对上一步转化率"] and i > 0 else ""),
                 va="center", fontsize=8)
axes[0].set_yticks(np.arange(len(steps)))
axes[0].set_yticklabels(labels)
axes[0].set_xscale("log")
axes[0].set_xlim(3e4, 5e6)
axes[0].set_xlabel("行数（log 轴）")
axes[0].set_title("offline 领券 → 15 日内核销漏斗", fontsize=11, fontweight="bold")
axes[0].grid(axis="x", alpha=0.2)

ev = funnel["online_action_composition"]["events"]
axes[1].barh(np.arange(len(ev)), [e["events"] for e in ev], color=[GREY, ORANGE, BLUE], height=0.55)
for i, e in enumerate(ev):
    axes[1].text(e["events"] * 1.12, i, f"{e['events']:,}（{e['share']*100:.2f}%）",
                 va="center", fontsize=8.5)
axes[1].set_yticks(np.arange(len(ev)))
axes[1].set_yticklabels([e["行为"] for e in ev])
axes[1].set_xscale("log")
axes[1].set_xlim(3e5, 4e7)
axes[1].set_xlabel("事件数（log 轴）")
axes[1].set_title("online Action 事件构成（仅背景，非用户级漏斗）", fontsize=11, fontweight="bold")
axes[1].grid(axis="x", alpha=0.2)
fig.suptitle("漏斗口径：offline 为严格领券→核销；online 仅事件构成", fontsize=12.5, fontweight="bold")
save(fig, "12_漏斗与线上行为构成.png", rect=[0, 0, 1, 0.94])

# ---------- 13. RF 活跃分层（不含 M） ----------
rf = funnel["rf_segmentation"]
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
seg = rf["segments"]
short = ["高频近期", "近期低频", "中期沉默", "长期沉默", "无消费记录"]
x = np.arange(len(seg))
rates = [s["rate"] * 100 for s in seg]
axes[0].bar(x, rates, color=[GREEN, BLUE, GREY, "#B26A6A", RED], width=0.62)
for i, s in enumerate(seg):
    axes[0].text(i, rates[i] + 0.6, f"{rates[i]:.2f}%\n{s['lift_vs_valid']:.2f}×", ha="center", fontsize=7.5)
axes[0].set_xticks(x)
axes[0].set_xticklabels(short, fontsize=8)
axes[0].set_ylim(0, 27)
axes[0].set_ylabel("核销率 (%)")
axes[0].set_title("RF 活跃分层（验证窗，基线 8.90%）", fontsize=10.5, fontweight="bold")
axes[0].grid(axis="y", alpha=0.25)

r_tab = rf["r_buckets"]
x = np.arange(len(r_tab))
axes[1].bar(x, [r["rate"] * 100 for r in r_tab], color=[RED, GREEN, BLUE, GREY, "#B26A6A"], width=0.62)
for i, r in enumerate(r_tab):
    axes[1].text(i, r["rate"] * 100 + 0.5, f"{r['rate']*100:.2f}%\n{r['row_share']*100:.1f}%", ha="center", fontsize=7.5)
axes[1].set_xticks(x)
axes[1].set_xticklabels([r["R"] for r in r_tab], fontsize=8)
axes[1].set_ylim(0, 27)
axes[1].set_title("R：距最近消费天数", fontsize=10.5, fontweight="bold")
axes[1].grid(axis="y", alpha=0.25)

f_tab = rf["f_buckets"]
x = np.arange(len(f_tab))
axes[2].bar(x, [r["rate"] * 100 for r in f_tab], color=[GREY, BLUE, ORANGE, GREEN, RED], width=0.62)
for i, r in enumerate(f_tab):
    axes[2].text(i, r["rate"] * 100 + 0.5, f"{r['rate']*100:.2f}%\n{r['row_share']*100:.1f}%", ha="center", fontsize=7.5)
axes[2].set_xticks(x)
axes[2].set_xticklabels([r["F"] for r in f_tab], fontsize=8)
axes[2].set_ylim(0, 27)
axes[2].set_title("F：观察期消费天数", fontsize=10.5, fontweight="bold")
axes[2].grid(axis="y", alpha=0.25)
fig.suptitle("RF 活跃分层（无 M：仅 R/F 描述性分层；R/F 仅用 2016-05-20 前历史，验证窗 205,246 行）",
             fontsize=12, fontweight="bold")
save(fig, "13_RF活跃分层.png", rect=[0, 0, 1, 0.93])

print("saved 3 charts to", FIG)
