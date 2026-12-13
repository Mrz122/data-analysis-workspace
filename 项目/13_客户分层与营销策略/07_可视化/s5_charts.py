# -*- coding: utf-8 -*-
"""S5 图表：从 out/*.json 与 parquet 出图，全部数值不在此处新造"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
RAW = os.path.join(os.path.dirname(PROJ), "01_跨境电商经营分析",
                   "06_可复现工程", "data", "raw")
OUT = os.path.join(PROJ, "out")
FIG = os.path.join(PROJ, "07_可视化", "figs")
DATA = os.path.join(PROJ, "data")
os.makedirs(FIG, exist_ok=True)

C = {"main": "#2E5AAC", "alt": "#3C9D9B", "acc": "#E8833A", "warn": "#B44B4B",
     "grey": "#9AA7B8", "ink": "#16243A", "bg": "#FBFAF7", "light": "#DCE4EF"}
plt.rcParams["figure.facecolor"] = C["bg"]
plt.rcParams["axes.facecolor"] = "white"

def load(n): return json.load(open(os.path.join(OUT, n), encoding="utf-8"))
def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=170, bbox_inches="tight", facecolor=C["bg"])
    plt.close(fig)
    print("saved", name)
def despine(ax, which="y"):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis=which, color="#EDF1F6", lw=0.9)
    ax.set_axisbelow(True)

J2 = load("02_清洗日志.json"); J3 = load("03_RFM.json"); J4 = load("04_CLV.json")
cf = pd.read_parquet(os.path.join(DATA, "customers_clv.parquet"))

# 01 月度 GMV 与订单
mo = pd.DataFrame(J3["monthly"])
fig, ax = plt.subplots(figsize=(9.6, 3.8))
ax.bar(mo["month"], mo["gmv"] / 1e4, color=C["main"], width=0.62, label="GMV（万雷亚尔）")
ax2 = ax.twinx()
ax2.plot(mo["month"], mo["orders"], color=C["acc"], lw=2.0, marker="o", ms=3.5, label="订单数")
ax.set_xticklabels(mo["month"], rotation=60, fontsize=8)
ax.set_ylabel("GMV（万）"); ax2.set_ylabel("订单数")
ax.set_title("月度成交：2017-11 与 2018-01 两个峰值，整体客单稳定")
despine(ax)
fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.92), frameon=False, fontsize=9)
save(fig, "01_月度成交.png")

# 02 R/F/M 三档分布（全样本，取 s3 输出）
cr = pd.read_parquet(os.path.join(DATA, "customers_rfm.parquet"))[["R_s", "F_s", "M_s"]]
fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
for ax, key, title in zip(axes, ["R_s", "F_s", "M_s"], ["R 最近购买（3 最优）", "F 购买频次（3 最优）", "M 累计金额（3 最优）"]):
    vc = cr[key].value_counts().sort_index()
    ax.bar([str(i) for i in vc.index], vc.values, color=[C["light"], C["alt"], C["main"]][:len(vc)], width=0.6)
    for x, y in zip([str(i) for i in vc.index], vc.values):
        ax.text(x, y, f"{y:,}", ha="center", va="bottom", fontsize=8.5, color=C["ink"])
    ax.set_title(title, fontsize=11)
    despine(ax)
    ax.set_ylim(0, vc.max() * 1.18)
fig.suptitle("三分档分布（全样本 93,009 人）：F 高度集中，R 整体偏旧，M 按分位均衡", fontsize=12.5, y=1.04)
save(fig, "02_RFM分布.png")

# 03 八分群：客户占比 vs GMV 占比
sg = pd.DataFrame(J3["segments"]).sort_values("gmv_share", ascending=True)
fig, ax = plt.subplots(figsize=(9.2, 4.2))
y = np.arange(len(sg))
ax.barh(y - 0.19, sg["share"] * 100, height=0.36, color=C["grey"], label="客户占比")
ax.barh(y + 0.19, sg["gmv_share"] * 100, height=0.36, color=C["main"], label="GMV 占比")
for i, (a, b) in enumerate(zip(sg["share"] * 100, sg["gmv_share"] * 100)):
    ax.text(a + 0.6, i - 0.19, f"{a:.1f}%", va="center", fontsize=8.5, color="#5C6A7E")
    ax.text(b + 0.6, i + 0.19, f"{b:.1f}%", va="center", fontsize=8.5, color=C["main"])
ax.set_yticks(y); ax.set_yticklabels(sg["segment"], fontsize=9.5)
ax.set_xlabel("占比（%）"); ax.set_xlim(0, max(sg["gmv_share"].max(), sg["share"].max()) * 118)
four = sg[sg["segment"].isin(["重要价值","重要保持","一般价值","一般保持"])]
ax.set_title(f"八分群：4 个「价值/保持」群占 {four['share'].sum()*100:.1f}% 客户，贡献 {four['gmv_share'].sum()*100:.1f}% GMV")
ax.legend(frameon=False, fontsize=9, loc="lower right")
despine(ax, "x")
save(fig, "03_八分群结构.png")

# 04 分群复购率与人均 CLV
sc = pd.DataFrame(J4["segment_calibration"]).sort_values("repeat_6m")
fig, ax = plt.subplots(figsize=(9.2, 4.0))
ax.scatter(sc["share"] * 100, sc["repeat_6m"] * 100, s=sc["aov_train"] * 3.2,
           color=C["acc"], alpha=0.75, edgecolor="white", lw=1.2)
for _, r in sc.iterrows():
    ax.annotate(r["segment"], (r["share"] * 100, r["repeat_6m"] * 100),
                xytext=(4, 5), textcoords="offset points", fontsize=8.5, color=C["ink"])
ax.set_xlabel("客户占比（%）"); ax.set_ylabel("观察期 6 个月复购率（%）")
vp = float(sc.loc[sc["segment"] == "重要价值", "repeat_6m"].iloc[0]) * 100
ax.set_title(f"分群校准：占比越大复购率越低，重要价值群复购率 {vp:.1f}%")
despine(ax, "both")
save(fig, "04_分群校准.png")

# 05 州 Top10
st = pd.DataFrame(J3["state_top10"]).sort_values("gmv_share")
fig, ax = plt.subplots(figsize=(8.4, 4.2))
ax.barh(st["state"], st["gmv_share"] * 100, color=C["main"], height=0.62)
for i, (v, a) in enumerate(zip(st["gmv_share"] * 100, st["aov_median"])):
    ax.text(v + 0.4, i, f"{v:.1f}% ｜ 客单 {a:.0f}", va="center", fontsize=8.5, color="#43536B")
ax.set_xlabel("GMV 占比（%）"); ax.set_xlim(0, st["gmv_share"].max() * 118)
ax.set_title(f"区域集中：SP 一州占 {st['gmv_share'].max()*100:.1f}% GMV，前五州合计 {st['gmv_share'].tail(5).sum()*100:.1f}%")
despine(ax, "x")
save(fig, "05_区域集中.png")

# 06 品类 Top10
ct = pd.DataFrame(J3["category_top10"]).sort_values("gmv_share")
fig, ax = plt.subplots(figsize=(8.8, 4.4))
ax.barh(ct["category"], ct["gmv_share"] * 100, color=C["alt"], height=0.62)
for i, v in enumerate(ct["gmv_share"] * 100):
    ax.text(v + 0.15, i, f"{v:.2f}%", va="center", fontsize=8.5, color="#43536B")
ax.set_xlabel("GMV 占比（%）")
ax.set_title(f"品类集中度低：第一大品类仅 {ct['gmv_share'].max()*100:.1f}%，长尾特征明显")
despine(ax, "x")
save(fig, "06_品类结构.png")

# 07 客单价档
ab = pd.DataFrame(J3["aov_bands"])
fig, ax = plt.subplots(figsize=(7.6, 3.4))
ax.bar(ab["band"], ab["customers"], color=C["main"], width=0.58)
for i, (n, s) in enumerate(zip(ab["customers"], ab["gmv_share"])):
    ax.text(i, n, f"{n:,}\n{s*100:.1f}%", ha="center", va="bottom", fontsize=8.6, color=C["ink"])
ax.set_ylabel("客户数"); ax.set_ylim(0, ab["customers"].max() * 1.22)
top_band = ab.loc[ab["customers"].idxmax()]
big = ab[ab["band"]=="500+"]
ax.set_title(f"客单价分布：{top_band['band']} 区间人数最多（{int(top_band['customers']):,}），500+ 仅 {int(big['customers'].iat[0]):,} 人却贡献 {big['gmv_share'].iat[0]*100:.1f}% GMV")
despine(ax)
save(fig, "07_客单价档.png")

# 08 评价分布
rd = J3["review_dist"]
fig, ax = plt.subplots(figsize=(7.0, 3.2))
bars = ax.bar(list(rd.keys()), list(rd.values()), color=[C["warn"]] + [C["grey"]] * 2 + [C["alt"], C["main"]], width=0.58)
for b, v in zip(bars, rd.values()):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=8.6)
ax.set_xlabel("评分"); ax.set_ylabel("订单数")
share45 = (rd.get("4",0)+rd.get("5",0))/sum(rd.values())
ax.set_title(f"口碑结构：4~5 分占 {share45*100:.1f}%，均分 {J3['review_mean_order']:.2f}")
despine(ax)
save(fig, "08_评价分布.png")

# 09 十分位校准
dec = pd.DataFrame(J4["decile_calibration"])
fig, ax = plt.subplots(figsize=(8.2, 3.6))
ax.plot(dec["decile"], dec["actual"] * 100, marker="o", color=C["main"], lw=2.0)
ax.axhline(J4["split"]["repeat_6m_rate"] * 100, color=C["warn"], ls="--", lw=1.2,
           label=f"整体 {J4['split']['repeat_6m_rate']*100:.2f}%")
ax.set_xticks(dec["decile"])
ax.set_xlabel("RFM 合成分数十分位（10 = 最高）"); ax.set_ylabel("实际 6 个月复购率（%）")
ax.set_title(f"排序力有限：AUC {J4['auc_rfm_vs_repeat6m']:.3f}，仅最高档明显高于基线")
ax.legend(frameon=False, fontsize=9)
despine(ax, "both")
save(fig, "09_十分位校准.png")

# 10 CLV 洛伦兹
srt = np.sort(cf["clv_total"].to_numpy())[::-1]
cum = np.cumsum(srt) / srt.sum()
xs = np.arange(1, len(srt) + 1) / len(srt) * 100
fig, ax = plt.subplots(figsize=(7.4, 3.8))
ax.plot(xs, cum * 100, color=C["main"], lw=2.2, label="CLV 累计占比")
ax.plot([0, 100], [0, 100], color=C["grey"], ls="--", lw=1.1, label="完全均等")
ax.axvline(10, color=C["acc"], ls=":", lw=1.3)
ax.text(11, 20, f"Top10% 贡献 {J4['clv']['top10_share']*100:.1f}%", fontsize=9, color=C["acc"])
ax.set_xlabel("客户累计占比（%，按 CLV 降序）"); ax.set_ylabel("CLV 累计占比（%）")
ax.set_title("CLV 集中度：前 10% 客户贡献 36.9%，长尾极长")
ax.legend(frameon=False, fontsize=9, loc="lower right")
despine(ax, "both")
save(fig, "10_CLV集中度.png")

# 11 频率×客单热力
gr = pd.DataFrame(J4["grid"])
piv = gr.pivot(index="freq", columns="aov", values="repeat_6m") * 100
piv2 = gr.pivot(index="freq", columns="aov", values="clv_mean")
fig, ax = plt.subplots(figsize=(6.6, 3.2))
im = ax.imshow(piv.values, cmap="Blues", aspect="auto")
ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns)
ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.values[i,j]:.1f}%\nCLV {piv2.values[i,j]:.0f}",
                ha="center", va="center", fontsize=9,
                color="white" if piv.values[i, j] > piv.values.max() * 0.6 else C["ink"])
ax.set_title("频率 × 客单：多单客户复购率 3.6%~4.7%，单次客户仅 1.1%")
fig.colorbar(im, ax=ax, label="6 个月复购率（%）")
save(fig, "11_频率客单四格.png")

# 12 季度复购率
qq = pd.DataFrame(J3["quarter_repeat"])
fig, ax = plt.subplots(figsize=(8.6, 3.4))
ax.plot(qq["quarter"], qq["repeat_rate"] * 100, marker="o", color=C["alt"], lw=2.0, label="季度内复购率")
ax.bar(qq["quarter"], qq["gmv"] / 1e4, color=C["light"], width=0.55, label="GMV（万）")
ax.set_ylabel("复购率（%）")
ax.set_title("季度复购率在 1.0%~2.2% 间波动，未见逐季抬升")
ax.legend(frameon=False, fontsize=9, loc="upper left")
despine(ax, "both")
save(fig, "12_季度复购.png")

print("ALL DONE")
