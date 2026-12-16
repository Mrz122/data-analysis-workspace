# -*- coding: utf-8 -*-
"""S5 可视化：读取 out/*.json 生成 09_可视化/figs 下 9 张图。"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, FIG  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
BLUE, ORANGE, GREEN, RED, GREY, PURPLE, TEAL = "#2E6DB4", "#E8833A", "#4C9A6A", "#C84B4B", "#8A8F98", "#7A5AA6", "#2A9D8F"


def load(name):
    return json.load(open(OUT / name, encoding="utf-8"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


qa = load("01_数据勘探.json")
ret = load("02_退货与取消.json")
coh = load("03_同期群与回购.json")
mkt = load("04_市场与价格结构.json")

# ---- fig01 数据质量与退货口径 ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
nonm = ret["overall"]["nonmerch"]
cats = ["商品退货", "M(手工调整)", "AMAZONFEE", "BANK CHARGES", "POST(邮费)", "D(折扣)", "其他非商品"]
vals = [ret["overall"]["merch"]["negative_amount_abs"]]
code_map = {c["StockCode"]: c["amount_abs"] for c in nonm["top_codes"]}
for code in ["M", "AMAZONFEE", "BANK CHARGES", "POST", "D"]:
    vals.append(code_map.get(code, 0))
top5_nonmerch = sum(code_map.get(c, 0) for c in ["M", "AMAZONFEE", "BANK CHARGES", "POST", "D"])
vals.append(max(nonm["negative_amount_abs"] - top5_nonmerch, 0))
cols = [BLUE] + [ORANGE] * 6
axes[0].barh(cats[::-1], [v / 1000 for v in vals[::-1]], color=cols[::-1])
axes[0].set_xlabel("负金额（£ 千）")
axes[0].set_title("负金额构成：非商品调整占 52.4%")
for i, v in enumerate([v / 1000 for v in vals[::-1]]):
    axes[0].text(v + 5, i, f"{v:.1f}", va="center", fontsize=8)

rate_labels = ["全量口径\n(含调整行)", "商品口径\n(数字StockCode)", "商品口径\n剔除两笔超大取消"]
rate_vals = [ret["overall"]["all_line_return_amount_rate"] * 100,
             ret["overall"]["merch"]["return_amount_rate"] * 100,
             ret["outlier_sensitivity"]["merch_return_amount_rate_ex_top2_rows"] * 100]
axes[1].bar(rate_labels, rate_vals, color=[GREY, BLUE, GREEN])
axes[1].set_ylabel("退货金额率（%）")
axes[1].set_title("退货金额率口径对比")
for i, v in enumerate(rate_vals):
    axes[1].text(i, v + 0.15, f"{v:.2f}%", ha="center", fontsize=9)

share_labels = ["C 发票行\n占比", "负数量行\n占正向行", "C 发票张数\n占全部发票"]
share_vals = [
    qa["cancellations_and_returns"]["cancel_row_share"] * 100,
    qa["cancellations_and_returns"]["negative_row_rate_vs_positive_rows"] * 100,
    qa["cancellations_and_returns"]["cancel_invoice_share_of_all_invoices"] * 100,
]
axes[2].bar(share_labels, share_vals, color=[BLUE, GREEN, ORANGE])
axes[2].set_ylabel("占比（%）")
axes[2].set_title("取消/退货的行口径与发票口径")
for i, v in enumerate(share_vals):
    axes[2].text(i, v + 0.3, f"{v:.2f}%", ha="center", fontsize=9)
save(fig, "fig01_退货口径与质量.png")

# ---- fig02 月度退货趋势 ----
months = [m["month"] for m in ret["monthly"]]
all_rate = [m["return_amount_rate"] * 100 for m in ret["monthly"]]
merch_rate = [m["merch_return_rate"] * 100 for m in ret["monthly"]]
x = np.arange(len(months))
fig, ax = plt.subplots(figsize=(12, 4.4))
ax.plot(x, all_rate, marker="o", ms=3, lw=1.6, color=GREY, label="全量口径退货金额率")
ax.plot(x, merch_rate, marker="o", ms=3, lw=2, color=BLUE, label="商品口径退货金额率")
ax.axvspan(len(months) - 1.45, len(months) - 0.55, color=RED, alpha=0.08)
ax.text(len(months) - 1.35, 15.0, "2011-12\n仅到12-09", color=RED, fontsize=8)
ax.annotate("2011-01 商品退货13.6%\n（23166 大额取消 £77k）", xy=(13, merch_rate[13]), xytext=(9.2, 19.5),
            arrowprops=dict(arrowstyle="->", color=RED, lw=0.9), fontsize=8, color=RED)
ax.annotate("2011-12 全量32.1%\n（23843 大额取消 £168k）", xy=(24, all_rate[24]), xytext=(17.0, 27.5),
            arrowprops=dict(arrowstyle="->", color=RED, lw=0.9), fontsize=8, color=RED)
ax.set_xticks(x[::2])
ax.set_xticklabels(months[::2], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("退货/取消金额率（%）")
ax.set_title("月度退货/取消金额率：全量 vs 商品口径")
ax.legend(frameon=False, fontsize=9)
save(fig, "fig02_月度退货趋势.png")

# ---- fig03 商品退货 Top ----
tp = ret["top_return_products"][:10]
labels = [f"{p['StockCode']} {p['description'][:22]}" for p in tp][::-1]
vals = [p["neg_amount_abs"] / 1000 for p in tp][::-1]
fig, ax = plt.subplots(figsize=(10, 4.6))
bars = ax.barh(labels, vals, color=[RED if p["StockCode"] in ("23843", "23166") else BLUE for p in tp][::-1])
ax.set_xlabel("取消/退货金额（£ 千）")
ax.set_title("商品口径退货金额 Top10（红=两笔超大额取消）")
for i, v in enumerate(vals):
    ax.text(v + 1.5, i, f"{v:.1f}", va="center", fontsize=8)
save(fig, "fig03_商品退货Top.png")

# ---- fig04 月度同期群热力图 ----
mat = coh["monthly_cohorts"]["matrix"]
cols = coh["monthly_cohorts"]["matrix_columns"]
data = np.full((len(mat), len(cols)), np.nan)
for i, row in enumerate(mat):
    for j, v in enumerate(row["values"]):
        if v is not None:
            data[i, j] = v * 100
fig, ax = plt.subplots(figsize=(11, 8))
cmap = plt.cm.Blues.copy()
cmap.set_bad("#F2F2F2")
im = ax.imshow(np.ma.masked_invalid(data), aspect="auto", cmap=cmap, vmin=0, vmax=70)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(cols, fontsize=8)
ax.set_yticks(range(len(mat)))
ax.set_yticklabels([f"{r['cohort']} (n={r['size']})" for r in mat], fontsize=7)
ax.set_xlabel("首购后月数（M+k）")
ax.set_title("月度同期群留存热力图（%；灰=右删失/未到观察窗）")
for i in range(len(mat)):
    for j in range(len(cols)):
        if not np.isnan(data[i, j]):
            ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                    color="white" if data[i, j] > 38 else "#222222")
fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="留存率（%）")
save(fig, "fig04_月度同期群热力图.png")

# ---- fig05 留存曲线 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
me = coh["monthly_cohorts"]["exact_retention"]
mc = coh["monthly_cohorts"]["cumulative_within"]
axes[0].plot([r["k"] for r in me], [r["weighted_rate"] * 100 for r in me], marker="o", color=BLUE, lw=1.8, label="精确月留存（第 M+k 月）")
axes[0].plot([r["within_months"] for r in mc], [r["weighted_rate"] * 100 for r in mc], marker="s", color=GREEN, lw=1.8, label="累计回购（M+1..M+k 内）")
for r in mc:
    axes[0].text(r["within_months"], r["weighted_rate"] * 100 + 2.5, f"{r['weighted_rate']*100:.1f}%", ha="center", fontsize=8)
axes[0].set_xticks([1, 2, 3, 6, 12])
axes[0].set_ylim(0, 85)
axes[0].set_xlabel("首购后月数")
axes[0].set_ylabel("客户占比（%）")
axes[0].set_title("月度同期群：精确留存 vs 累计回购")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
qe = coh["quarterly_cohorts"]["exact_retention"]
axes[1].plot([r["q_plus"] for r in qe], [r["weighted_rate"] * 100 for r in qe], marker="o", color=PURPLE, lw=1.8)
for r in qe:
    axes[1].text(r["q_plus"], r["weighted_rate"] * 100 + 2, f"{r['weighted_rate']*100:.1f}%", ha="center", fontsize=8)
axes[1].set_xticks([r["q_plus"] for r in qe])
axes[1].set_ylim(0, 60)
axes[1].set_xlabel("首购后季度数（Q+k）")
axes[1].set_ylabel("留存率（%）")
axes[1].set_title("季度同期群精确留存（批发客户下单周期更长）")
save(fig, "fig05_留存曲线.png")

# ---- fig06 季度同期群热力图 ----
qm = coh["quarterly_cohorts"]["matrix"]
qcols = coh["quarterly_cohorts"]["matrix_columns"]
qdata = np.full((len(qm), len(qcols)), np.nan)
for i, row in enumerate(qm):
    for j, v in enumerate(row["values"]):
        qdata[i, j] = v * 100
fig, ax = plt.subplots(figsize=(9, 4.8))
im = ax.imshow(np.ma.masked_invalid(qdata), aspect="auto", cmap=cmap, vmin=0, vmax=75)
ax.set_xticks(range(len(qcols)))
ax.set_xticklabels(qcols, fontsize=8)
ax.set_yticks(range(len(qm)))
ax.set_yticklabels([f"{r['cohort']} (n={r['size']})" for r in qm], fontsize=8)
ax.set_title("季度同期群留存热力图（%；灰=未到观察窗）")
for i in range(len(qm)):
    for j in range(len(qcols)):
        if not np.isnan(qdata[i, j]):
            ax.text(j, i, f"{qdata[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if qdata[i, j] > 40 else "#222222")
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="留存率（%）")
save(fig, "fig06_季度同期群热力图.png")

# ---- fig07 复购频率与收入集中度 ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
fb = coh["repeat_purchase"]["frequency_buckets"]
axes[0].bar([b["orders_bucket"] for b in fb], [b["customers"] for b in fb], color=[GREY, BLUE, GREEN, PURPLE])
for i, b in enumerate(fb):
    axes[0].text(i, b["customers"] + 30, f"{b['customers']:,}\n({b['share']*100:.1f}%)", ha="center", fontsize=8)
axes[0].set_xlabel("客户去重发票数")
axes[0].set_ylabel("客户数")
axes[0].set_ylim(0, max(b["customers"] for b in fb) * 1.3)
axes[0].set_title(f"复购频率：≥2 张发票客户占 {coh['repeat_purchase']['repeat_rate_ge2']*100:.1f}%")
conc = coh["revenue_concentration"]
top1 = conc["top1pct_share"] * 100
rest_top10 = (conc["top10pct_share"] - conc["top1pct_share"]) * 100
rest = 100 - conc["top10pct_share"] * 100
axes[1].bar(["Top 1% 客户", "2%–10% 客户", "其余 90% 客户"], [top1, rest_top10, rest], color=[RED, ORANGE, GREY])
for i, v in enumerate([top1, rest_top10, rest]):
    axes[1].text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
axes[1].set_ylabel("商品销售额占比（%）")
axes[1].set_ylim(0, 45)
axes[1].set_title("收入高度集中：Top10% 客户贡献 63.9%")
save(fig, "fig07_复购与收入集中.png")

# ---- fig08 国家市场矩阵 ----
tm = mkt["top_markets"]
fig, ax = plt.subplots(figsize=(9, 5.2))
sizes = [max(40, (c["gross_amount"] / max(x["gross_amount"] for x in tm)) * 900) for c in tm]
for c, s in zip(tm, sizes):
    ax.scatter(c["growth_jan_nov"] * 100, c["return_amount_rate"] * 100, s=s, alpha=0.55,
               color=RED if c["country"] == "United Kingdom" else BLUE, edgecolors="white")
    offset = (-36, 8) if c["country"] == "Belgium" else ((0, 14) if c["country"] == "EIRE" else (5, 5))
    ax.annotate(c["country"], (c["growth_jan_nov"] * 100, c["return_amount_rate"] * 100),
                xytext=offset, textcoords="offset points", fontsize=8)
ov = ret["overall"]["merch"]["return_amount_rate"] * 100
ax.axhline(ov, color=GREY, ls="--", lw=1)
ax.text(52, ov + 0.25, f"整体商品退货率 {ov:.2f}%", color=GREY, fontsize=8)
ax.axvline(0, color=GREY, ls=":", lw=1)
ax.set_xlim(ax.get_xlim()[0] - 6, ax.get_xlim()[1] + 10)
ax.set_xlabel("2010→2011 年 1–11 月销售额同比（%）")
ax.set_ylabel("商品退货金额率（%）")
ax.set_title("国家市场矩阵（订单≥100 的国家；气泡=商品销售额）")
save(fig, "fig08_国家市场矩阵.png")

# ---- fig09 价格带结构 ----
pb = mkt["price_bands"]
fig, ax1 = plt.subplots(figsize=(10, 4.3))
xs = np.arange(len(pb))
bars = ax1.bar(xs, [p["revenue_share"] * 100 for p in pb], color=BLUE, alpha=0.75, label="销售额占比")
ax1.set_xticks(xs)
ax1.set_xticklabels([p["price_band"] for p in pb])
ax1.set_xlabel("单价带（£）")
ax1.set_ylabel("销售额占比（%）", color=BLUE)
ax1.tick_params(axis="y", labelcolor=BLUE)
for i, p in enumerate(pb):
    ax1.text(i, p["revenue_share"] * 100 + 0.7, f"{p['revenue_share']*100:.1f}%", ha="center", fontsize=8, color=BLUE)
ax2 = ax1.twinx()
ax2.spines["top"].set_visible(False)
ax2.plot(xs, [p["return_amount_rate"] * 100 for p in pb], marker="o", color=RED, lw=1.8, label="退货金额率")
ax2.set_ylabel("退货金额率（%）", color=RED)
ax2.tick_params(axis="y", labelcolor=RED)
for i, p in enumerate(pb):
    if i == 2:
        ax2.annotate(f"{p['return_amount_rate']*100:.2f}%", (i, p["return_amount_rate"] * 100), xytext=(14, 0),
                     textcoords="offset points", ha="left", va="center", fontsize=7, color=RED)
    elif i == 3:
        ax2.annotate(f"{p['return_amount_rate']*100:.2f}%", (i, p["return_amount_rate"] * 100), xytext=(0, -14),
                     textcoords="offset points", ha="center", va="top", fontsize=7, color=RED)
    else:
        ax2.text(i, p["return_amount_rate"] * 100 + 0.1, f"{p['return_amount_rate']*100:.2f}%", ha="center", fontsize=7, color=RED)
ax1.set_title(f"价格带结构：2–5 英镑贡献 {pb[2]['revenue_share']*100:.1f}% 销售额，退货率 {pb[2]['return_amount_rate']*100:.2f}%")
save(fig, "fig09_价格带结构.png")

print("done: 9 figures in", FIG)
