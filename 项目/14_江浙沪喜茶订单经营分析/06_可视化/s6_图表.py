# -*- coding: utf-8 -*-
"""S6 静态可视化：读取 out/*.json 与 lists/*.csv 生成 06_可视化/figs 下 14 张图。"""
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
from paths import FIG, OUT  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
BLUE, ORANGE, GREEN, RED, GREY, PURPLE, TEAL = "#2E6DB4", "#E8833A", "#4C9A6A", "#C84B4B", "#8A8F98", "#7A5AA6", "#2A9D8F"
LISTS = OUT / "lists"


def load(name):
    return json.load(open(OUT / name, encoding="utf-8"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


agg = load("03_总览与一二级聚合.json")
adv = load("04_专题分析与检验.json")
mdl = load("05_探索建模.json")
qual = load("01_数据质量与数据契约.json")

# ---------- fig01 月度趋势 ----------
m = pd.DataFrame(agg["time"]["monthly"])
fig, ax = plt.subplots(figsize=(10, 4.2))
xs = np.arange(len(m))
bars = ax.bar(xs, m["amount"] / 10000, color=[RED if a == m["amount"].max() else BLUE for a in m["amount"]], width=0.62)
ax.set_xticks(xs)
ax.set_xticklabels([x[5:] + "月" for x in m["month"]])
ax.set_ylabel("销售金额（万元）")
ax.set_title("月度销售金额：7–8 月为全年高峰，3–6 月及 9–12 月相对平稳")
for i, (a, idx) in enumerate(zip(m["amount"], m["seasonal_index"])):
    ax.text(i, a / 10000 + 0.35, f"{a/10000:.1f}", ha="center", fontsize=8)
ax2 = ax.twinx()
ax2.plot(xs, m["seasonal_index"], color=ORANGE, marker="o", lw=1.6, ms=4, label="季节指数（月均=1）")
ax2.axhline(1.0, color=GREY, ls="--", lw=1)
ax2.set_ylabel("季节指数")
ax2.set_ylim(0, 2.0)
ax2.spines["top"].set_visible(False)
ax2.legend(loc="upper left", fontsize=8, frameon=False)
save(fig, "fig01_月度趋势.png")

# ---------- fig02 周内与时段 ----------
wd = pd.DataFrame(agg["time"]["weekday"])
pr = pd.DataFrame(agg["time"]["period"])
fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
cols = [ORANGE if w else BLUE for w in wd["is_weekend"]]
axes[0].bar(wd["weekday_name"], wd["avg_daily_amount"], color=cols)
axes[0].set_title("周内日均销售金额（周一至周五含法定节假日）")
axes[0].set_ylabel("元/日")
for i, v in enumerate(wd["avg_daily_amount"]):
    axes[0].text(i, v + 90, f"{v:,.0f}", ha="center", fontsize=7.5)
axes[1].bar(pr["period"], pr["amount_share"] * 100, color=[GREY, GREY, BLUE, BLUE, ORANGE, GREY])
axes[1].set_title("时段销售金额占比（%）")
for i, v in enumerate(pr["amount_share"] * 100):
    axes[1].text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8)
save(fig, "fig02_周内与时段.png")

# ---------- fig03 周内×小时热力 ----------
lm = pd.read_csv(LISTS / "二维_周内x小时.csv", encoding="utf-8-sig")
piv = lm.pivot_table(index="weekday_name", columns="hour", values="amount").reindex(["周一", "周二", "周三", "周四", "周五", "周六", "周日"])
fig, ax = plt.subplots(figsize=(12, 3.6))
im = ax.imshow(piv.values / 10000, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(24))
ax.set_xticklabels(range(24), fontsize=7)
ax.set_yticks(range(7))
ax.set_yticklabels(piv.index)
ax.set_xlabel("小时")
ax.set_title("周内 × 小时销售金额热力（万元）")
fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="万元")
save(fig, "fig03_周内小时热力.png")

# ---------- fig04 产品帕累托 ABC ----------
p = pd.DataFrame(agg["product"]["list"])
fig, ax = plt.subplots(figsize=(12, 4.3))
colors = {"A": BLUE, "B": TEAL, "C": GREY}
ax.bar(range(len(p)), p["amount"] / 10000, color=[colors[c] for c in p["abc_main"]])
ax.set_xticks(range(len(p)))
ax.set_xticklabels(p["product_name"], rotation=55, ha="right", fontsize=7.5)
ax.set_ylabel("销售金额（万元）")
ax.set_title("产品帕累托与 ABC 分类：A 类 9 个产品贡献 77.1% 金额，C 类 8 个产品仅占 5.3%")
ax2 = ax.twinx()
ax2.plot(range(len(p)), p["cum_amount_share"] * 100, color=ORANGE, marker="o", ms=3, lw=1.6)
ax2.axhline(80, color=RED, ls="--", lw=1)
ax2.axhline(95, color=PURPLE, ls="--", lw=1)
ax2.text(len(p) - 0.5, 81.5, "80%", color=RED, fontsize=8, ha="right")
ax2.text(len(p) - 0.5, 96.5, "95%", color=PURPLE, fontsize=8, ha="right")
ax2.set_ylim(0, 105)
ax2.set_ylabel("累计金额份额（%）")
ax2.spines["top"].set_visible(False)
save(fig, "fig04_产品帕累托ABC.png")

# ---------- fig05 产品四象限 ----------
q = agg["product"]["quadrant"]
fig, ax = plt.subplots(figsize=(9.5, 6.0))
ax.axvline(q["cut_x"] * 100, color=GREY, ls="--", lw=1)
ax.axhline(q["cut_y"], color=GREY, ls="--", lw=1)
p_main = p[p["quadrant"] != "低样本·不参与"].copy()
sc = ax.scatter(p_main["amount_share"] * 100, p_main["unit_price"], s=p_main["stores_valid"] * 5.5, alpha=0.65,
                c=[colors[c] for c in p_main["abc_main"]], edgecolors="white", linewidths=0.8)
label_offsets = {
    "多肉葡萄": (-64, 6), "烤黑糖波波鲜奶": (6, 5), "多肉芒芒甘露": (6, -14), "芝芝桃桃": (6, 5),
    "芝芝莓莓": (6, -13), "芒芒甘露": (6, 6), "爆芋泥波波冰": (6, 5), "芋泥波波鲜奶": (-74, -4),
    "生打椰椰芒": (-72, 2), "满杯红柚": (-66, 6), "布蕾脆脆芋泥": (4, -15),
    "芝芝芒芒": (-58, 8),
}
for _, row in p_main.iterrows():
    nm = row["product_name"]
    if nm in label_offsets:
        ax.annotate(nm, (row["amount_share"] * 100, row["unit_price"]), textcoords="offset points",
                    xytext=label_offsets[nm], fontsize=7.5, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5) if abs(label_offsets[nm][0]) > 30 else None)
ax.set_xscale("log")
ax.set_xlabel("销售金额占比（%，对数轴）")
ax.set_ylabel("成交均价代理（元/杯）")
ax.set_title(f"产品四象限（22 个非低样本产品；切点 {q['cut_x']*100:.2f}% / {q['cut_y']:.2f} 元，中位数；低样本 2 个未纳入）")
ax.text(0.985, 0.965, "高贡献·高均价", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=BLUE)
ax.text(0.985, 0.03, "高贡献·低均价", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=BLUE)
ax.text(0.015, 0.965, "低贡献·高均价", transform=ax.transAxes, ha="left", va="top", fontsize=9, color=GREY)
ax.text(0.015, 0.03, "低贡献·低均价", transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color=GREY)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=colors[k], markersize=8, label=f"ABC={k}") for k in "ABC"],
          loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8, frameon=False)
save(fig, "fig05_产品四象限.png")

# ---------- fig06 门店四象限 ----------
st = pd.read_csv(LISTS / "一维_门店效率.csv", encoding="utf-8-sig")
sq = agg["store"]
fig, ax = plt.subplots(figsize=(10, 6.0))
ax.axvline(sq["cut_avg_daily_amount"], color=GREY, ls="--", lw=1)
ax.axhline(sq["cut_product_width"], color=GREY, ls="--", lw=1)
ax.scatter(st["avg_daily_amount"], st["product_width"], s=st["active_days"] * 0.22, alpha=0.6, c=BLUE, edgecolors="white", linewidths=0.6)
for _, row in st.sort_values("avg_daily_amount", ascending=False).head(6).iterrows():
    ax.annotate(row["store_name"], (row["avg_daily_amount"], row["product_width"]), textcoords="offset points", xytext=(6, 4), fontsize=7.5)
ax.set_xscale("log")
ax.set_xlabel("活跃日日均销售金额（元/活跃日，对数轴）")
ax.set_ylabel("产品宽度（产品数）")
ax.set_title(f"门店四象限（有效门店 79 家）：切点 日均 {sq['cut_avg_daily_amount']} 元 / 宽度 {sq['cut_product_width']:.0f} 个；气泡=活跃天数")
for label, x, y, ha, va in [("高效率·高宽度", 0.985, 0.965, "right", "top"), ("高效率·低宽度", 0.985, 0.03, "right", "bottom"),
                             ("低效率·高宽度", 0.015, 0.965, "left", "top"), ("低效率·低宽度", 0.015, 0.03, "left", "bottom")]:
    ax.text(x, y, label, transform=ax.transAxes, ha=ha, va=va, fontsize=9, color=GREY)
save(fig, "fig06_门店四象限.png")

# ---------- fig07 渠道结构 ----------
ch = pd.DataFrame(agg["channel"]["list"])
sp_s = pd.DataFrame(adv["sensitivity"]["single_cup_price"]["channel_compare"]).set_index("channel").reindex(ch["channel"])
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
axes[0].bar(ch["channel"], ch["amount_share"] * 100, color=[ORANGE, BLUE, TEAL, PURPLE, GREEN])
axes[0].set_title("销售金额占比（%）")
for i, v in enumerate(ch["amount_share"] * 100):
    axes[0].text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8)
x = np.arange(len(ch))
axes[1].bar(x - 0.2, ch["avg_record_amount"], width=0.4, color=BLUE, label="行均金额")
axes[1].bar(x + 0.2, ch["unit_price"], width=0.4, color=ORANGE, label="成交均价代理")
axes[1].set_xticks(x); axes[1].set_xticklabels(ch["channel"])
axes[1].set_title("行均金额 vs 成交均价代理（元）")
axes[1].legend(fontsize=8, frameon=False)
for i, v in enumerate(ch["unit_price"]):
    axes[1].text(i + 0.2, v + 0.25, f"{v:.1f}", ha="center", fontsize=7.5)
axes[2].bar(ch["channel"], ch["valid_store_count"], color=TEAL)
axes[2].set_title("有效门店覆盖数（/79 家）")
for i, v in enumerate(ch["valid_store_count"]):
    axes[2].text(i, v + 1, f"{int(v)}", ha="center", fontsize=8)
save(fig, "fig07_渠道结构.png")

# ---------- fig08 渠道评分卡 ----------
sc = pd.DataFrame(adv["channel_scorecard"]["scorecard_rows"]).set_index("channel").reindex(ch["channel"])
Nmat = pd.DataFrame(adv["channel_scorecard"]["normalized_values"]).set_index("channel").reindex(ch["channel"])
fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), gridspec_kw={"width_ratios": [1.35, 1]})
im = axes[0].imshow(Nmat.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
axes[0].set_xticks(range(Nmat.shape[1])); axes[0].set_xticklabels(Nmat.columns, fontsize=9)
axes[0].set_yticks(range(len(Nmat))); axes[0].set_yticklabels(Nmat.index)
for i in range(Nmat.shape[0]):
    for j in range(Nmat.shape[1]):
        axes[0].text(j, i, f"{Nmat.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                     color="white" if Nmat.values[i, j] > 0.6 else "#333")
axes[0].set_title("渠道评分标准化指标（极差标准化，逆向指标已正向化）")
srt = sc.sort_values("score_entropy")
axes[1].barh(srt.index, srt["score_entropy"], color=[BLUE if r == 1 else TEAL if r == 2 else GREY for r in srt["rank_entropy"]])
for i, (c, row) in enumerate(srt.iterrows()):
    axes[1].text(row["score_entropy"] + 0.01, i, f"#{int(row['rank_entropy'])}  {row['score_entropy']:.3f}", va="center", fontsize=8.5)
axes[1].set_xlim(0, 0.78)
axes[1].set_title("综合经营表现评分（熵权法，仅参考；n=5 名次不稳定）")
save(fig, "fig08_渠道评分卡.png")

# ---------- fig09 渠道月度份额 ----------
mc = pd.read_csv(LISTS / "二维_月份x渠道_占比.csv", encoding="utf-8-sig").set_index("month")
fig, ax = plt.subplots(figsize=(10, 4.2))
order = list(ch["channel"])
ax.stackplot(mc.index, [mc[c].values * 100 for c in order], labels=order,
             colors=[ORANGE, BLUE, TEAL, PURPLE, GREEN], alpha=0.88)
ax.set_ylim(0, 100)
ax.set_ylabel("金额份额（%）")
ax.set_title("各渠道月度金额份额（堆叠，%）")
ax.legend(loc="upper center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.12))
plt.setp(ax.get_xticklabels(), rotation=0, fontsize=8)
save(fig, "fig09_渠道月度份额.png")

# ---------- fig10 门店聚类 ----------
km = adv["store_kmeans"]
ks = sorted(km["k_selection"]["candidates"].keys(), key=int)
sil = [km["k_selection"]["candidates"][k]["silhouette"] for k in ks]
sc_tbl = pd.read_csv(LISTS / "门店画像聚类.csv", encoding="utf-8-sig")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
axes[0].plot([int(k) for k in ks], sil, marker="o", color=BLUE)
bk = str(km["k_selection"]["best_k"])
axes[0].scatter([int(bk)], [km["k_selection"]["candidates"][bk]["silhouette"]], s=90, color=RED, zorder=3)
axes[0].annotate(f"K={bk}\n轮廓系数 {km['k_selection']['candidates'][bk]['silhouette']:.3f}", (int(bk), km["k_selection"]["candidates"][bk]["silhouette"]),
                 textcoords="offset points", xytext=(12, 10), fontsize=8)
axes[0].set_xlabel("K"); axes[0].set_ylabel("轮廓系数")
axes[0].set_title("K-Means K=2–6 轮廓系数（探索附页，结构弱）")
cn = list(sc_tbl["cluster_name"].unique())
palette = {cn[0]: BLUE, cn[1]: ORANGE} if len(cn) >= 2 else {cn[0]: BLUE}
for name, g in sc_tbl.groupby("cluster_name"):
    axes[1].scatter(g["avg_daily_amount"], g["product_width"], s=g["active_days"] * 0.2, alpha=0.62,
                    color=palette.get(name, TEAL), label=f"{name}（n={len(g)}）", edgecolors="white", linewidths=0.5)
axes[1].set_xscale("log")
axes[1].set_xlabel("活跃日日均销售金额（元，对数轴）")
axes[1].set_ylabel("产品宽度")
axes[1].set_title(f"门店 K-Means 画像（探索附页，K={bk}，ARI 均值 {km['bootstrap_ari']['mean']:.2f}）")
axes[1].legend(fontsize=8, frameon=False, loc="lower right")
save(fig, "fig10_门店聚类.png")

# ---------- fig11 区域结构 ----------
pv = pd.DataFrame(agg["region"]["provinces"])
ct = pd.DataFrame(agg["region"]["cities"]).head(10)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
axes[0].barh(pv["province"][::-1], pv["amount_share"][::-1] * 100, color=[GREEN, BLUE, ORANGE])
for i, (v, r) in enumerate(zip(pv["amount_share"][::-1] * 100, pv["records"][::-1])):
    axes[0].text(v + 0.8, i, f"{v:.1f}%（{r:,} 行）", va="center", fontsize=8)
axes[0].set_xlim(0, 78)
axes[0].set_title("省级金额份额")
axes[1].barh(ct["city"][::-1], ct["amount"][::-1] / 10000, color=BLUE)
for i, v in enumerate(ct["amount"][::-1] / 10000):
    axes[1].text(v + 0.4, i, f"{v:.1f}", va="center", fontsize=7.5)
axes[1].set_title("Top 10 城市销售金额（万元）")
save(fig, "fig11_区域结构.png")

# ---------- fig12 节假日窗口 ----------
hb = agg["time"]["holiday"]["blocks"]
fig, ax = plt.subplots(figsize=(11, 4.2))
x = np.arange(len(hb))
for i, (key, color, label) in enumerate([("pre", GREY, "节前 3 日"), ("mid", ORANGE, "节中"), ("post", TEAL, "节后 3 日")]):
    vals = [b[key]["index_weekday_matched"] if b[key]["index_weekday_matched"] is not None else np.nan for b in hb]
    ax.bar(x + (i - 1) * 0.26, vals, width=0.26, color=color, label=label)
    for xi, v in zip(x + (i - 1) * 0.26, vals):
        if not np.isnan(v):
            ax.text(xi, v + 0.04, f"{v:.2f}", ha="center", fontsize=7)
ax.axhline(1.0, color=RED, ls="--", lw=1, label="同星期普通日 = 1")
ax.set_xticks(x); ax.set_xticklabels([b["name"] for b in hb])
ax.set_ylabel("日均金额指数（同星期普通日 = 1）")
ax.set_title("节假日窗口日均金额指数（同星期匹配普通日 = 1；元旦节前 3 日不在 2025 年内）")
ax.legend(fontsize=8, frameon=False, ncol=4)
save(fig, "fig12_节假日窗口.png")

# ---------- fig13 数量与价带结构 ----------
qb = pd.DataFrame(agg["quantity_price_structure"]["qty_band"])
pb = pd.DataFrame(agg["quantity_price_structure"]["price_band"])
fig, axes = plt.subplots(1, 2, figsize=(13, 4.1))
xs = np.arange(len(qb))
axes[0].bar(xs - 0.2, qb["record_share"] * 100, width=0.4, color=BLUE, label="记录占比")
axes[0].bar(xs + 0.2, qb["amount_share"] * 100, width=0.4, color=ORANGE, label="金额占比")
axes[0].set_xticks(xs); axes[0].set_xticklabels(qb["qty_value"].astype(str) + " 杯")
axes[0].set_title("数量档结构：多杯记录占 9.2%，贡献 17.9% 金额")
axes[0].legend(fontsize=8, frameon=False)
ax2 = axes[0].twinx()
ax2.plot(xs, qb["unit_price"], color=GREEN, marker="o", lw=1.6, label="成交均价代理")
for i, v in enumerate(qb["unit_price"]):
    ax2.text(i, v + 0.25, f"{v:.2f}", ha="center", fontsize=8, color=GREEN)
ax2.set_ylim(10, 17.5); ax2.set_ylabel("成交均价代理（元）"); ax2.spines["top"].set_visible(False)
axes[1].bar(pb["price_band"], pb["record_share"] * 100, color=[GREY, BLUE, TEAL, ORANGE])
for i, v in enumerate(pb["record_share"] * 100):
    axes[1].text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8)
axes[1].set_title("成交价带记录占比（%）")
save(fig, "fig13_数量与价带结构.png")

# ---------- fig14 模型评价（P2 探索） ----------
cls_m = pd.DataFrame(mdl["classification"]["models"]).set_index("model")
fc_m = pd.DataFrame(mdl["forecasting"]["models"])
fig, axes = plt.subplots(1, 2, figsize=(14, 4.3))
names = [n.replace("（class_weight=balanced）", "\n(class_weight)").replace("逻辑回归 + SMOTE", "逻辑回归\n+SMOTE") for n in cls_m.index]
xv = np.arange(len(names))
axes[0].bar(xv - 0.2, cls_m["test"].apply(lambda d: d["pr_auc"]), width=0.4, color=BLUE, label="PR-AUC（测试）")
axes[0].bar(xv + 0.2, cls_m["test"].apply(lambda d: d["roc_auc"]), width=0.4, color=ORANGE, label="ROC-AUC（测试）")
axes[0].set_xticks(xv); axes[0].set_xticklabels(names, fontsize=7.5)
axes[0].set_title("多杯识别（P2 探索）：多数类基线 PR-AUC 0.092，最优验证模型 XGBoost 测试 PR-AUC 0.237")
axes[0].legend(fontsize=8, frameon=False, loc="upper left")
for i, v in enumerate(cls_m["test"].apply(lambda d: d["pr_auc"])):
    axes[0].text(i - 0.2, v + 0.008, f"{v:.3f}", ha="center", fontsize=7)
axes[1].barh(fc_m["model"][::-1], fc_m["test"].apply(lambda d: d["wape"])[::-1] * 100,
             color=[BLUE if "LightGBM" in n else (TEAL if "XGBoost" in n else GREY) for n in fc_m["model"][::-1]])
for i, v in enumerate(fc_m["test"].apply(lambda d: d["wape"])[::-1] * 100):
    axes[1].text(v + 0.7, i, f"{v:.1f}%", va="center", fontsize=8)
axes[1].set_xlim(0, 80)
axes[1].set_title("门店日销预测（P2 探索）：测试集 WAPE（%）")
save(fig, "fig14_模型评价.png")

print("done figs:", len(list(FIG.glob('*.png'))))