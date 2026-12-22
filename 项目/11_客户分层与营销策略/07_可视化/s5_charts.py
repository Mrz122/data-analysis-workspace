# -*- coding: utf-8 -*-
"""S5 图表：从 out/*.json 与 parquet 出图，全部数值不在此处新造"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------- 视觉规范 ----------
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"

INK = "#1A2638"; MUTED = "#6B7A90"; FAINT = "#94A1B2"; GRID = "#ECEFF4"
MAIN = "#234E7D"; MAIN_L = "#5A8FC0"; TEAL = "#2A9086"; AMBER = "#DE9A2F"
RED = "#A94442"; GREY = "#A7B2C0"; LIGHT = "#DCE6F2"; BAND = "#F4F7FB"

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
_ROOT = os.path.dirname(os.path.dirname(PROJ))
RAW = os.environ.get("OLIST_DATA_DIR") or os.path.join(
    _ROOT, "项目", "01_跨境电商经营分析", "06_可复现工程", "data", "raw")
OUT = os.path.join(PROJ, "out")
FIG = os.path.join(PROJ, "07_可视化", "figs")
DATA = os.path.join(PROJ, "data")
os.makedirs(FIG, exist_ok=True)


def load(n):
    return json.load(open(os.path.join(OUT, n), encoding="utf-8"))


def ramp(n, c1=LIGHT, c2=MAIN):
    cm = LinearSegmentedColormap.from_list("r", [c1, c2])
    return [cm(i / (n - 1)) if n > 1 else cm(1.0) for i in range(n)]


def style(ax, grid="y", left=True, bottom=True):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s, keep in (("left", left), ("bottom", bottom)):
        ax.spines[s].set_visible(keep)
        ax.spines[s].set_color("#CBD4E0")
        ax.spines[s].set_linewidth(0.9)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.9)
        ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    return ax


def head(ax, main, sub=None, pad=40):
    ax.set_title(main, fontsize=13.5, color=INK, loc="left", pad=pad, fontweight="bold")
    if sub:
        ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=9.2, color=MUTED,
                va="bottom", ha="left")


def note(fig, txt):
    fig.text(0.005, -0.035, txt, fontsize=7.8, color=FAINT, ha="left", va="top")


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches="tight",
                facecolor="white", pad_inches=0.3)
    plt.close(fig)
    print("saved", name)


J2 = load("02_清洗日志.json"); J3 = load("03_RFM.json")
J4 = load("04_CLV.json"); J7 = load("07_CLV敏感性.json")
cf = pd.read_parquet(os.path.join(DATA, "customers_clv6m.parquet"))
BASE = (f"数据：Olist 巴西电商 2017-01~2018-08，仅 delivered 订单｜"
        f"{J2['orders_final']:,} 单 / {J2['customers']:,} 人")

# ---------- 01 月度成交 ----------
mo = pd.DataFrame(J3["monthly"]).reset_index(drop=True)
x = np.arange(len(mo))
fig, ax = plt.subplots(figsize=(10.4, 4.3))
ax.bar(x, mo["gmv"] / 1e4, color=MAIN_L, width=0.66, zorder=2)
ax2 = ax.twinx()
ax2.plot(x, mo["orders"], color=AMBER, lw=1.9, marker="o", ms=3.4,
         mfc="white", mew=1.4, zorder=4)
ax.set_xticks(x)
ax.set_xticklabels([m if i % 3 == 0 else "" for i, m in enumerate(mo["month"])],
                   rotation=45, ha="right")
ax.set_ylabel("GMV（万雷亚尔）", color=MUTED, fontsize=9.5)
ax2.set_ylabel("订单数", color=AMBER, fontsize=9.5)
ax2.tick_params(colors=AMBER, labelsize=9, length=0)
for s in ["top", "left", "bottom"]:
    ax2.spines[s].set_visible(False)
ax2.spines["right"].set_color("#CBD4E0")
ax2.xaxis.set_visible(False)

ig, io_ = int(mo["gmv"].idxmax()), int(mo["orders"].idxmax())
if ig == io_:
    ax.annotate(f"{mo.loc[ig,'month']} 双高：GMV {mo.loc[ig,'gmv']/1e4:.0f} 万、{mo.loc[ig,'orders']:,} 单",
                xy=(ig, mo.loc[ig, "gmv"] / 1e4), xytext=(ig - 8.6, mo["gmv"].max() / 1e4 * 1.13),
                fontsize=9, color=MAIN,
                arrowprops=dict(arrowstyle="-", color=MAIN_L, lw=0.9,
                                connectionstyle="arc3,rad=-0.18"))
else:
    ax.annotate(f"GMV 峰值 {mo.loc[ig,'gmv']/1e4:.0f} 万", xy=(ig, mo.loc[ig, "gmv"] / 1e4),
                xytext=(ig - 7.0, mo["gmv"].max() / 1e4 * 1.12), fontsize=9, color=MAIN,
                arrowprops=dict(arrowstyle="-", color=MAIN_L, lw=0.9,
                                connectionstyle="arc3,rad=-0.2"))
    ax2.annotate(f"订单峰值 {mo.loc[io_,'orders']:,}", xy=(io_, mo.loc[io_, "orders"]),
                 xytext=(io_ - 0.6, mo["orders"].max() * 1.13), fontsize=9, color="#B07A1E",
                 arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.9,
                                 connectionstyle="arc3,rad=0.18"))
ax.set_ylim(0, mo["gmv"].max() / 1e4 * 1.2)
top2 = mo.sort_values("gmv", ascending=False).head(2)
head(ax, f"月度成交：{top2.iloc[0]['month']} 达 {top2.iloc[0]['gmv']/1e4:.0f} 万，"
         f"{top2.iloc[1]['month']} 次高 {top2.iloc[1]['gmv']/1e4:.0f} 万",
     "柱：月度 GMV（万雷亚尔）　线：月度订单数")
style(ax)
note(fig, BASE + "｜两端数据稀疏月份（2016-09~12、2018-09~10）已剔除")
save(fig, "01_月度成交.png")

# ---------- 02 R/F/M 三档分布 ----------
cr = pd.read_parquet(os.path.join(DATA, "customers_rfm.parquet"))[["R_s", "F_s", "M_s"]]
specs = [("R_s", "R · 最近一次购买", "1 分 >90 天｜2 分 31~90 天｜3 分 ≤30 天"),
         ("F_s", "F · 购买频次", "1 分 1 单｜2 分 2 单｜3 分 ≥3 单"),
         ("M_s", "M · 累计金额", "按 1/3、2/3 分位切三档")]
fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9))
for ax, (key, ttl, sub) in zip(axes, specs):
    vc = cr[key].value_counts().sort_index()
    cols = ramp(len(vc))
    bars = ax.bar([str(i) for i in vc.index], vc.values, color=cols, width=0.58, zorder=2)
    tot = vc.sum()
    for i, (b, yv) in enumerate(zip(bars, vc.values)):
        xc = b.get_x() + b.get_width() / 2
        pct = yv / tot * 100
        if yv < vc.max() * 0.12:
            ax.text(xc, yv, f"{yv:,}\n{pct:.1f}%", ha="center", va="bottom",
                    fontsize=8.2, color=INK, linespacing=1.4)
        else:
            ax.text(xc, yv * 0.5, f"{yv:,}", ha="center", va="center", fontsize=9,
                    color=INK if i == 0 else "white")
            ax.text(xc, yv * 1.02, f"{pct:.1f}%", ha="center", va="bottom",
                    fontsize=8.3, color=MUTED)
    ax.set_ylim(0, vc.max() * 1.28)
    ax.set_xlabel("档位（3 最优）", color=MUTED, fontsize=9)
    head(ax, ttl, sub, pad=26)
    style(ax)
fig.suptitle(f"RFM 三分档分布（全样本 {len(cr):,} 人）：F 高度集中，R 整体偏旧",
             fontsize=10, color=FAINT, y=-0.06, x=0.005, ha="left")
save(fig, "02_RFM分布.png")

# ---------- 03 八分群：客户占比 vs GMV 占比 ----------
sg = pd.DataFrame(J3["segments"]).sort_values("gmv_share").reset_index(drop=True)
y = np.arange(len(sg)); h = 0.34
fig, ax = plt.subplots(figsize=(10.2, 5.0))
ax.barh(y + h / 2 + 0.02, sg["share"] * 100, height=h, color=GREY, label="客户占比", zorder=2)
ax.barh(y - h / 2 - 0.02, sg["gmv_share"] * 100, height=h, color=MAIN, label="GMV 占比", zorder=3)
for i, r in sg.iterrows():
    a, b = r["share"] * 100, r["gmv_share"] * 100
    ax.text(a + 0.7, i + h / 2 + 0.02, f"{a:.1f}%", va="center", fontsize=8.4, color=MUTED)
    ax.text(b + 0.7, i - h / 2 - 0.02, f"{b:.1f}%", va="center", fontsize=8.5, color=MAIN)
    lev = b / a if a > 0 else 0
    ax.text(70, i, f"×{lev:.1f}", va="center", ha="center", fontsize=8.6,
            color=TEAL if lev >= 1.5 else FAINT)
ax.axvline(65, color="#E2E8F1", lw=1)
ax.text(70, len(sg) - 0.55, "GMV / 客户", ha="center", fontsize=8, color=MUTED)
ax.set_yticks(y)
ax.set_yticklabels(sg["segment"], fontsize=9.6, color=INK)
ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
ax.set_xlim(0, 78)
ax.set_xlabel("占比（%）", color=MUTED, fontsize=9.5)
four = sg[sg["segment"].isin(["重要价值", "重要保持", "一般价值", "一般保持"])]
imp2 = sg[sg["segment"].isin(["重要挽留", "重要发展"])]
head(ax, "八分群结构：客户占比与 GMV 占比的剪刀差",
     f"「重要挽留 + 重要发展」{imp2['share'].sum()*100:.1f}% 客户贡献 {imp2['gmv_share'].sum()*100:.1f}% GMV；"
     f"4 个价值/保持群仅 {four['share'].sum()*100:.1f}% 客户、{four['gmv_share'].sum()*100:.1f}% GMV")
fig.legend(loc="upper right", bbox_to_anchor=(0.995, 1.005), ncol=2, frameon=False,
           fontsize=9, handletextpad=0.5, columnspacing=1.4)
style(ax, grid="x", left=False)
save(fig, "03_八分群结构.png")

# ---------- 04 分群校准：占比 vs 复购率（气泡） ----------
sc = pd.DataFrame(J4["segment_calibration"]).sort_values("repeat_6m")
fig, ax = plt.subplots(figsize=(9.6, 4.6))
cols = ramp(len(sc), "#BFD6EA", MAIN)
for (i, r), c in zip(sc.iterrows(), cols):
    ax.scatter(r["share"] * 100, r["repeat_6m"] * 100, s=(r["aov_train"] / 2.2) ** 1.15,
               color=c, alpha=0.85, edgecolor="white", lw=1.6, zorder=3)
base = J4["split"]["repeat_6m_rate"] * 100
ax.axhline(base, color=RED, ls=(0, (5, 3)), lw=1.2, zorder=2)
ax.text(2.2, base - 0.42, f"整体 {base:.2f}%", ha="left", fontsize=8.6, color=RED)
off = {"重要价值": (6, 8), "重要保持": (7, 2), "一般保持": (7, -12),
       "重要发展": (6, -16), "一般价值": (-8, 8), "一般发展": (7, 6),
       "重要挽留": (-6, 12), "一般挽留": (-10, 10)}
for _, r in sc.iterrows():
    ax.annotate(r["segment"], (r["share"] * 100, r["repeat_6m"] * 100),
                xytext=off.get(r["segment"], (6, 6)), textcoords="offset points",
                fontsize=8.8, color=INK)
ax.set_xlabel("训练期该群客户占比（%）", color=MUTED, fontsize=9.5)
ax.set_ylabel("观察期 6 个月复购率（%）", color=MUTED, fontsize=9.5)
ax.set_ylim(0, sc["repeat_6m"].max() * 100 * 1.12)
vp = float(sc.loc[sc["segment"] == "重要价值", "repeat_6m"].iloc[0]) * 100
head(ax, f"分群校准：高占比群复购率偏低，重要价值群 {vp:.1f}%",
     "气泡面积 = 该群训练期客单价；虚线为整体复购率基线")
style(ax, grid="both", bottom=True)
note(fig, "观察窗 2018-03~2018-08，训练窗 2017-01~2018-02；复购率 = 观察期内有成交的客户占比")
save(fig, "04_分群校准.png")

# ---------- 05 州 Top10 ----------
st = pd.DataFrame(J3["state_top10"]).sort_values("gmv_share")
n = len(st)
cols = ["#CBD8E8"] * n
cols[-1] = MAIN
cols[-2] = "#3E6FA5"
cols[-3] = MAIN_L
fig, ax = plt.subplots(figsize=(9.4, 4.6))
bars = ax.barh(st["state"], st["gmv_share"] * 100, color=cols, height=0.62, zorder=2)
for b, (v, a, cu) in zip(bars, zip(st["gmv_share"] * 100, st["aov_median"], st["customers"])):
    ax.text(v + 0.35, b.get_y() + b.get_height() / 2, f"{v:.1f}%　客单 {a:.0f}　{cu:,} 人",
            va="center", fontsize=8.4, color="#43536B")
ax.set_xlim(0, st["gmv_share"].max() * 128)
ax.set_xlabel("GMV 占比（%）", color=MUTED, fontsize=9.5)
top5 = st["gmv_share"].tail(5).sum() * 100
head(ax, f"区域集中：SP 一州占 {st['gmv_share'].max()*100:.1f}% GMV，前五州合计 {top5:.1f}%",
     f"全国 {J3['state_n']} 个州，此处仅列 GMV 前 10")
style(ax, grid="x", left=False)
save(fig, "05_区域集中.png")

# ---------- 06 品类 Top10 ----------
ct = pd.DataFrame(J3["category_top10"]).sort_values("gmv_share")
n = len(ct)
cols = ramp(n, "#D3E3DA", TEAL)
fig, ax = plt.subplots(figsize=(9.8, 4.8))
bars = ax.barh(ct["category"], ct["gmv_share"] * 100, color=cols, height=0.62, zorder=2)
for b, v in zip(bars, ct["gmv_share"] * 100):
    ax.text(v + 0.12, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center",
            fontsize=8.4, color="#3F6157")
ax.set_xlim(0, ct["gmv_share"].max() * 118)
ax.set_xlabel("GMV 占比（%）", color=MUTED, fontsize=9.5)
head(ax, f"品类结构：第一大品类仅 {ct['gmv_share'].max()*100:.1f}%，前 10 合计 {ct['gmv_share'].sum()*100:.1f}%",
     "品类高度长尾，头部集中度不足以支撑单一品类的定向投放")
style(ax, grid="x", left=False)
save(fig, "06_品类结构.png")

# ---------- 07 客单价档 ----------
ab = pd.DataFrame(J3["aov_bands"])
x = np.arange(len(ab))
fig, ax = plt.subplots(figsize=(8.8, 4.0))
ax.bar(x, ab["customers"], color=ramp(len(ab)), width=0.6, zorder=2)
ax2 = ax.twinx()
ax2.plot(x, ab["gmv_share"] * 100, color=AMBER, lw=1.8, marker="o", ms=4,
         mfc="white", mew=1.4, zorder=4)
for s in ["top", "left", "bottom"]:
    ax2.spines[s].set_visible(False)
ax2.spines["right"].set_color("#CBD4E0")
ax2.xaxis.set_visible(False)
ax2.tick_params(colors=AMBER, labelsize=9, length=0)
for i, (c, s) in enumerate(zip(ab["customers"], ab["gmv_share"])):
    ax.text(i, c * 0.3, f"{c:,} 人", ha="center", va="center", fontsize=9,
            color=INK if i == 0 else "white")
    if i == 0:
        ax2.annotate(f"{s*100:.1f}%", xy=(i, s * 100), xytext=(0, -16), textcoords="offset points",
                     fontsize=8.5, color="#B07A1E", va="top", ha="left")
    else:
        ax2.annotate(f"{s*100:.1f}%", xy=(i, s * 100), xytext=(0, 9), textcoords="offset points",
                     fontsize=8.5, color="#B07A1E", va="bottom", ha="center")
ax.set_xticks(x); ax.set_xticklabels(ab["band"])
ax.set_xlabel("客单价区间（雷亚尔）", color=MUTED, fontsize=9.5)
ax.set_ylabel("客户数", color=MUTED, fontsize=9.5)
ax2.set_ylabel("GMV 占比（%）", color=AMBER, fontsize=9.5)
ax.set_ylim(0, ab["customers"].max() * 1.08)
ax2.set_ylim(0, ab["gmv_share"].max() * 100 * 1.35)
big = ab[ab["band"] == "500+"].iloc[0]
head(ax, f"客单价分布：{ab.loc[ab['customers'].idxmax(),'band']} 区间人数最多，500+ 贡献 {big['gmv_share']*100:.1f}% GMV",
     f"500+ 仅 {int(big['customers']):,} 人（{big['customers']/ab['customers'].sum()*100:.1f}%），越往右单人产出越高")
style(ax)
save(fig, "07_客单价档.png")

# ---------- 08 评价分布（帕累托） ----------
rd = J3["review_dist"]
ks = ["1", "2", "3", "4", "5"]
vals = [rd[k] for k in ks]
cum = np.cumsum(vals) / sum(vals) * 100
cols = [RED, "#C97F72", GREY, "#7FA8CE", MAIN]
fig, ax = plt.subplots(figsize=(8.2, 4.0))
bars = ax.bar(np.arange(5), vals, color=cols, width=0.58, zorder=2)
for i, (b, v) in enumerate(zip(bars, vals)):
    ax.text(b.get_x() + b.get_width() / 2, v * 0.72, f"{v:,}", ha="center", va="center",
            fontsize=8.8, color=INK if i == 1 else "white")
ax2 = ax.twinx()
ax2.plot(np.arange(5), cum, color=AMBER, lw=1.7, marker="o", ms=3.6, mfc="white", mew=1.3)
for s in ["top", "left", "bottom"]:
    ax2.spines[s].set_visible(False)
ax2.spines["right"].set_color("#CBD4E0")
ax2.xaxis.set_visible(False)
ax2.tick_params(colors=AMBER, labelsize=9, length=0)
ax2.set_ylim(0, 128); ax2.set_ylabel("累计占比（%）", color=AMBER, fontsize=9.5)
share45 = (rd["4"] + rd["5"]) / sum(vals)
head(ax, f"口碑结构：4~5 分占 {share45*100:.1f}%，平均 {J3['review_mean_order']:.2f} 分",
     "柱：评分订单数　线：累计占比")
ax.set_xticks(np.arange(5)); ax.set_xticklabels([f"{k} 分" for k in ks])
ax.set_ylabel("订单数", color=MUTED, fontsize=9.5)
ax.set_ylim(0, max(vals) * 1.16)
style(ax)
save(fig, "08_评价分布.png")

# ---------- 09 十分位校准 ----------
dec = pd.DataFrame(J4["decile_calibration"])
cols = [MAIN if d == 10 else MAIN_L if d >= 8 else "#C9D5E4" for d in dec["decile"]]
fig, ax = plt.subplots(figsize=(9.2, 4.1))
ax.bar(dec["decile"], dec["actual"] * 100, color=cols, width=0.62, zorder=2)
base = J4["split"]["repeat_6m_rate"] * 100
ax.axhline(base, color=RED, ls=(0, (5, 3)), lw=1.2, zorder=3)
ax.text(0.6, base + 0.07, f"整体 {base:.2f}%", fontsize=8.6, color=RED)
for d, v in zip(dec["decile"], dec["actual"] * 100):
    ax.text(d, v + 0.06, f"{v:.2f}", ha="center", fontsize=7.9,
            color=MAIN if d == 10 else FAINT,
            fontweight="bold" if d == 10 else "normal")
ax.set_xticks(dec["decile"])
ax.set_xlabel("RFM 合成分数十分位（10 = 最高）", color=MUTED, fontsize=9.5)
ax.set_ylabel("实际 6 个月复购率（%）", color=MUTED, fontsize=9.5)
ax.set_ylim(0, dec["actual"].max() * 100 * 1.22)
d10 = float(dec.loc[dec["decile"] == 10, "actual"].iloc[0]) * 100
head(ax, f"排序力有限：AUC {J4['auc_rfm_vs_repeat6m']:.3f}，仅第 10 档明显高于基线",
     f"十分位按 RFM 合成分数升序；第 10 档复购率约为基线的 {d10 / base:.1f} 倍")
style(ax)
save(fig, "09_十分位校准.png")

# ---------- 10 CLV 洛伦兹（双口径） ----------
sT = np.sort(cf["clv_total"].to_numpy())[::-1]
cumT = np.cumsum(sT) / sT.sum() * 100
s6 = np.sort(cf["clv_6m"].to_numpy())[::-1]
cum6 = np.cumsum(s6) / s6.sum() * 100
xs = np.arange(1, len(sT) + 1) / len(sT) * 100
fig, ax = plt.subplots(figsize=(8.4, 4.4))
ax.plot([0, 100], [0, 100], color="#C9D2DE", ls=(0, (5, 3)), lw=1.1, label="完全均等")
ax.plot(xs, cumT, color=GREY, lw=1.7, ls=(0, (4, 2)), label="混合口径（历史 GMV + 增量毛利）")
ax.plot(xs, cum6, color=MAIN, lw=2.3, label="未来增量 CLV", zorder=3)
ax.fill_between(xs, cum6, xs, color=MAIN, alpha=0.07, zorder=1)
t10 = J7["baseline"]["top10_share"] * 100
t10T = J4["clv"]["top10_share"] * 100
ax.axvline(10, color=AMBER, ls=":", lw=1.4, zorder=2)
ax.scatter([10], [t10], s=46, color=AMBER, zorder=5)
ax.annotate(f"增量口径 Top10% 贡献 {t10:.1f}%", xy=(10, t10), xytext=(20, t10 - 11),
            fontsize=9, color="#B07A1E",
            arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.9,
                            connectionstyle="arc3,rad=0.25"))
ax.annotate(f"混合口径 {t10T:.1f}%", xy=(10, t10T), xytext=(26, t10T + 7),
            fontsize=8.8, color=MUTED,
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.9,
                            connectionstyle="arc3,rad=-0.2"))
ax.set_xlim(0, 100); ax.set_ylim(0, 102)
ax.set_xlabel("客户累计占比（%，按 CLV 降序）", color=MUTED, fontsize=9.5)
ax.set_ylabel("CLV 累计占比（%）", color=MUTED, fontsize=9.5)
head(ax, f"未来增量 CLV 的集中度更高：Top10% 贡献 {t10:.1f}%",
     "混合口径的大部分由历史金额决定，不宜单独解读为生命周期价值")
ax.legend(frameon=False, fontsize=8.6, loc="lower right")
style(ax, grid="both")
note(fig, "混合口径 = 历史 GMV（未乘毛利）+ 未来 6 个月期望增量毛利；增量口径 = 仅后者")
save(fig, "10_CLV集中度.png")

# ---------- 11 频率 × 客单四格 ----------
gr = pd.DataFrame(J7["grid"])
rows, cols_ = ["单次", "多单"], ["低客单", "高客单"]
piv = gr.pivot(index="freq", columns="aov", values="repeat_6m").reindex(rows)[cols_] * 100
p2 = gr.pivot(index="freq", columns="aov", values="clv_mean").reindex(rows)[cols_]
p3 = gr.pivot(index="freq", columns="aov", values="clv_share").reindex(rows)[cols_] * 100
p5 = gr.pivot(index="freq", columns="aov", values="clv6m_share").reindex(rows)[cols_] * 100
p4 = gr.pivot(index="freq", columns="aov", values="customers").reindex(rows)[cols_]
fig, ax = plt.subplots(figsize=(8.6, 4.2))
cm = LinearSegmentedColormap.from_list("b", ["#F2F6FB", "#B8CFE6", MAIN])
im = ax.imshow(piv.values, cmap=cm, aspect="auto", vmin=0, vmax=piv.values.max() * 1.15)
ax.set_xticks(range(2)); ax.set_xticklabels(cols_, fontsize=10.5, color=INK)
ax.set_yticks(range(2)); ax.set_yticklabels(rows, fontsize=10.5, color=INK)
for i in range(2):
    for j in range(2):
        v = piv.values[i, j]
        c = "white" if v > piv.values.max() * 0.55 else INK
        ax.text(j, i - 0.20, f"复购率 {v:.1f}%", ha="center", va="center",
                fontsize=11, color=c, fontweight="bold")
        ax.text(j, i + 0.02, f"CLV 均值 {p2.values[i,j]:.0f}｜{int(p4.values[i,j]):,} 人",
                ha="center", va="center", fontsize=8.4, color=c)
        ax.text(j, i + 0.22, f"占比  混合 {p3.values[i,j]:.1f}%｜增量 {p5.values[i,j]:.1f}%",
                ha="center", va="center", fontsize=8.2, color=c)
ax.set_ylabel("购买频次", color=MUTED, fontsize=9.5)
head(ax, "频率 × 客单：两个口径下，价值都由客单价主导",
     f"单次·高客单占混合口径 {p3.values[0,1]:.1f}%、增量口径 {p5.values[0,1]:.1f}%；"
     f"多单客户合计 {p3.values[1,:].sum():.1f}% / {p5.values[1,:].sum():.1f}%")
cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.055, pad=0.16, aspect=38)
cb.set_label("6 个月复购率（%）", color=MUTED, fontsize=8.6)
cb.ax.tick_params(labelsize=8, colors=MUTED, length=0)
cb.outline.set_visible(False)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
note(fig, "横向为客单价二分，纵向为购买频次；客单价按训练期客单中位划分")
save(fig, "11_频率客单四格.png")

# ---------- 13 复购弹性 ----------
ela = pd.DataFrame(J7["elasticity_6m"]).sort_values("inc_clv_per_1pp_6m")
fig, ax = plt.subplots(figsize=(9.2, 4.4))
cols_e = [MAIN if s.startswith("重要") else MAIN_L for s in ela["segment"]]
ax.barh(ela["segment"], ela["inc_clv_per_1pp_6m"], color=cols_e, height=0.6, zorder=2)
for y, v in enumerate(ela["inc_clv_per_1pp_6m"]):
    ax.text(v + max(ela["inc_clv_per_1pp_6m"]) * 0.012, y, f"{v:,.0f}",
            va="center", fontsize=8.8, color=INK)
ax.set_xlim(0, max(ela["inc_clv_per_1pp_6m"]) * 1.18)
ax.set_xlabel("6 个月复购率每提升 1 个百分点带来的 6 个月增量毛利（元）", color=MUTED, fontsize=9.5)
top_ela = ela.iloc[-1]
head(ax, f"边际回报最高的是「{top_ela['segment']}」：{top_ela['customers']/1e4:.1f} 万人 × 客单 {top_ela['aov']:.0f}",
     "增量毛利 = 群内人数 × 1pp × 复购者订单数 × 客单中位 × 30% 毛利（6 个月口径）")
style(ax, grid="x")
note(fig, "弹性为现状结构下的边际值，未扣触达与券成本；实际投放需按渠道成本折算")
save(fig, "13_复购弹性.png")

# ---------- 12 季度复购 ----------
qq = pd.DataFrame(J3["quarter_repeat"])
x = np.arange(len(qq))
fig, ax = plt.subplots(figsize=(9.4, 4.1))
ax.bar(x, qq["gmv"] / 1e4, color="#DCE6F2", width=0.58, zorder=2)
ax2 = ax.twinx()
ax2.plot(x, qq["repeat_rate"] * 100, color=TEAL, lw=2.0, marker="o", ms=4.2,
         mfc="white", mew=1.5, zorder=4)
for s in ["top", "left", "bottom"]:
    ax2.spines[s].set_visible(False)
ax2.spines["right"].set_color("#CBD4E0")
ax2.xaxis.set_visible(False)
ax2.tick_params(colors=TEAL, labelsize=9, length=0)
for i, v in enumerate(qq["repeat_rate"] * 100):
    ax2.text(i, v + 0.09, f"{v:.2f}%", ha="center", fontsize=8.2, color=TEAL)
ax.set_xticks(x); ax.set_xticklabels(qq["quarter"], rotation=0, fontsize=8.8)
ax.set_ylabel("GMV（万雷亚尔）", color=MUTED, fontsize=9.5)
ax2.set_ylabel("季度内复购率（%）", color=TEAL, fontsize=9.5)
ax.set_ylim(0, (qq["gmv"] / 1e4).max() * 1.18)
ax2.set_ylim(0, (qq["repeat_rate"] * 100).max() * 1.45)
lx = len(qq) - 1
rr = qq["repeat_rate"] * 100
head(ax, f"季度复购率在 {rr.min():.1f}%~{rr.max():.1f}% 间波动，未见逐季抬升",
     "柱：季度 GMV　线：季度内复购率（同一客户该季 ≥2 单）")
note(fig, "2018Q3 仅含 7—8 月，GMV 与复购率同时偏低，与完整季度不可直接比较")
style(ax)
save(fig, "12_季度复购.png")

print("ALL DONE")
