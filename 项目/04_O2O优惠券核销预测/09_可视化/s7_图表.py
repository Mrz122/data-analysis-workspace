# -*- coding: utf-8 -*-
"""S7 可视化：读取 out/*.json 与验证集分数，生成 09_可视化/figs/ 下 10 张图。"""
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


def load(name):
    return json.load(open(OUT / name, encoding="utf-8"))


biz = load("02_业务分析.json")
base4 = load("04_基线.json")
ev = load("05_模型评估.json")
strat = load("06_投放策略.json")
valid = pd.read_parquet(DATA / "valid_scores.parquet")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. 券面结构
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
d = biz["full_amount_bucket"]
x = np.arange(len(d))
axes[0].bar(x, [r["rate"] * 100 for r in d], color=BLUE, width=0.62)
for i, r in enumerate(d):
    axes[0].text(i, r["rate"] * 100 + 0.25, f"{r['rate']*100:.2f}%\n({r['rows']/1000:.0f}k)", ha="center", fontsize=8.5)
axes[0].set_xticks(x); axes[0].set_xticklabels([r["门槛档"] for r in d])
axes[0].set_title("满减门槛 vs 核销率（行数标注）", fontsize=11, fontweight="bold")
axes[0].set_ylabel("核销率 (%)"); axes[0].set_ylim(0, 11.5); axes[0].grid(axis="y", alpha=0.25)
d2 = biz["discount_ratio_bucket"]
x = np.arange(len(d2))
axes[1].bar(x, [r["rate"] * 100 for r in d2], color=ORANGE, width=0.62)
for i, r in enumerate(d2):
    cnt = f"{r['rows']/1000:.0f}k" if r["rows"] >= 1000 else str(r["rows"])
    axes[1].text(i, r["rate"] * 100 + 0.25, f"{r['rate']*100:.2f}%\n({cnt})", ha="center", fontsize=8.5)
axes[1].set_xticks(x); axes[1].set_xticklabels([r["自付比例档"] for r in d2], fontsize=8.5)
axes[1].set_title("自付比例档 vs 核销率（折扣力度维度）", fontsize=11, fontweight="bold")
axes[1].set_ylabel("核销率 (%)"); axes[1].set_ylim(0, 17); axes[1].grid(axis="y", alpha=0.25)
save(fig, "01_券面结构_门槛与折扣.png")

# 2. 距离衰减
d = biz["distance"]
labels = [str(r["distance"]) for r in d]
vals = [r["rate"] * 100 for r in d]
colors = [GREY if l == "缺失" else BLUE for l in labels]
fig, ax = plt.subplots(figsize=(10, 4.2))
bars = ax.bar(np.arange(len(d)), vals, color=colors, width=0.68)
for i, r in enumerate(d):
    ax.text(i, vals[i] + 0.18, f"{vals[i]:.2f}", ha="center", fontsize=8)
ax.set_xticks(np.arange(len(d))); ax.set_xticklabels(labels)
ax.set_xlabel("用户-商户距离编码（0≈<500m，10≈>5km，缺失=未登记坐标）")
ax.set_ylabel("核销率 (%)")
ax.set_title("距离 500 米是核销生死线：0→1 下降 56.7%，0 档核销率是 10 档的 9.6 倍",
             fontsize=11, fontweight="bold")
ax.grid(axis="y", alpha=0.25)
save(fig, "02_距离核销率衰减.png")

# 3. 用户历史活跃度
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
d = biz["user_prior_consume_days"]
x = np.arange(len(d))
axes[0].bar(x, [r["rate"] * 100 for r in d], color=BLUE, width=0.62)
for i, r in enumerate(d):
    axes[0].text(i, r["rate"] * 100 + 0.6, f"{r['rate']*100:.2f}%\n份额{r['share']*100:.1f}%", ha="center", fontsize=8)
axes[0].set_xticks(x); axes[0].set_xticklabels([r["领券前消费天数"] for r in d])
axes[0].set_title("领券前消费天数（严格前置）→ 核销率", fontsize=11, fontweight="bold")
axes[0].set_ylabel("核销率 (%)"); axes[0].set_ylim(0, 48); axes[0].grid(axis="y", alpha=0.25)
d = biz["user_prior_received"]
x = np.arange(len(d))
axes[1].bar(x, [r["rate"] * 100 for r in d], color=GREEN, width=0.62)
for i, r in enumerate(d):
    axes[1].text(i, r["rate"] * 100 + 0.4, f"{r['rate']*100:.2f}%\n份额{r['share']*100:.1f}%", ha="center", fontsize=8)
axes[1].set_xticks(x); axes[1].set_xticklabels([r["领券前领券次数"] for r in d])
axes[1].set_title("领券前领券次数 → 核销率", fontsize=11, fontweight="bold")
axes[1].set_ylabel("核销率 (%)"); axes[1].set_ylim(0, 25); axes[1].grid(axis="y", alpha=0.25)
save(fig, "03_用户历史活跃度.png")

# 4. 商户规模与效率
d = biz["merchant_tier"]
x = np.arange(len(d))
fig, ax1 = plt.subplots(figsize=(10, 4.2))
ax1.bar(x, [r["发券占比"] * 100 for r in d], color=BLUE, alpha=0.85, width=0.6, label="发券行占比")
ax1.set_ylabel("发券行占比 (%)", color=BLUE)
ax1.set_xticks(x); ax1.set_xticklabels([r["商户档"] for r in d])
ax1.set_xlabel("商户发券量档（全周期发券行数）")
ax1.set_ylim(0, 100)
for i, r in enumerate(d):
    ax1.text(i, r["发券占比"] * 100 + 1.5, f"{r['发券占比']*100:.1f}%", ha="center", fontsize=8, color=BLUE)
ax2 = ax1.twinx()
ax2.plot(x, [r["核销率_行加权"] * 100 for r in d], color=ORANGE, marker="o", lw=2, label="核销率(按行加权)")
ax2.set_ylabel("核销率(行加权, %)", color=ORANGE)
ax2.set_ylim(0, 22)
ax2.spines["top"].set_visible(False)
ax1.set_title("商户投放规模与效率倒挂：83.2% 发券集中在 100 家头部商户，核销率最低档", fontsize=11, fontweight="bold")
save(fig, "04_商户规模与效率倒挂.png")

# 5. 消融
ab = ev["ablation"]
names = [r["配置"] for r in ab]
xg = [r["auc_global"] for r in ab]
xo = [r["official_group_auc_macro"] for r in ab]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
y = np.arange(len(names))
axes[0].barh(y, xg, color=[GREY, GREY, BLUE, BLUE, GREEN])
for i, v in enumerate(xg):
    axes[0].text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=9)
axes[0].set_yticks(y); axes[0].set_yticklabels(names); axes[0].invert_yaxis()
axes[0].set_xlim(0.5, 0.88); axes[0].set_xlabel("全局 AUC")
axes[0].set_title("全局 AUC（跨券排序）", fontsize=11, fontweight="bold"); axes[0].grid(axis="x", alpha=0.25)
axes[1].barh(y, xo, color=[GREY, GREY, BLUE, BLUE, GREEN])
for i, v in enumerate(xo):
    axes[1].text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=9)
axes[1].set_yticks(y); axes[1].set_yticklabels(names); axes[1].invert_yaxis()
axes[1].set_xlim(0.5, 0.65); axes[1].set_xlabel("官方口径：券内 AUC 均值")
axes[1].set_title("按 Coupon_id 分组平均 AUC（券内排序）", fontsize=11, fontweight="bold"); axes[1].grid(axis="x", alpha=0.25)
save(fig, "05_消融对比_全局与分组AUC.png")

# 6. Top-K 投放效率
tk = ev["main"]["topk"]
x = np.arange(len(tk))
fig, ax1 = plt.subplots(figsize=(10, 4.3))
ax1.bar(x - 0.17, [r["precision"] * 100 for r in tk], color=BLUE, width=0.34, label="模型精确率")
ax1.bar(x + 0.17, [r["rule_distance_precision"] * 100 for r in tk], color=GREY, width=0.34, label="距离规则精确率")
ax1.axhline(ev["split"]["valid_rate"] * 100, color=RED, ls="--", lw=1.2, label=f"随机基线 {ev['split']['valid_rate']*100:.2f}%")
for i, r in enumerate(tk):
    ax1.text(i - 0.17, r["precision"] * 100 + 0.8, f"{r['precision']*100:.1f}%", ha="center", fontsize=8, color=BLUE)
    ax1.text(i + 0.17, r["rule_distance_precision"] * 100 + 0.8, f"{r['rule_distance_precision']*100:.1f}%", ha="center", fontsize=7.5, color="#555")
ax1.set_xticks(x); ax1.set_xticklabels([f"Top {int(r['top_pct']*100)}%" for r in tk])
ax1.set_ylabel("精确率 (%)"); ax1.set_ylim(0, 60); ax1.legend(loc="upper right", fontsize=8.5)
ax1.set_title("预算压缩下的投放精确率：模型 vs 距离规则", fontsize=11, fontweight="bold")
ax2 = ax1.twinx()
ax2.plot(x, [r["capture"] * 100 for r in tk], color=ORANGE, marker="o", lw=2, label="模型捕获率")
for i, r in enumerate(tk):
    ax2.text(i, r["capture"] * 100 + 2.5, f"{r['capture']*100:.1f}%", ha="center", fontsize=8, color=ORANGE)
ax2.set_ylabel("核销捕获率 (%)", color=ORANGE); ax2.set_ylim(0, 105)
ax2.spines["top"].set_visible(False)
save(fig, "06_TopK投放精确率与捕获率.png")

# 7. 十分位
dec = ev["main"]["deciles"]
x = np.arange(len(dec))
fig, ax1 = plt.subplots(figsize=(10, 4.3))
ax1.bar(x, [r["actual_rate"] * 100 for r in dec], color=BLUE, width=0.64)
for i, r in enumerate(dec[:3]):
    ax1.text(i, r["actual_rate"] * 100 + 0.8, f"{r['actual_rate']*100:.1f}%\n×{r['lift']:.2f}", ha="center", fontsize=8)
ax1.set_xticks(x); ax1.set_xticklabels([f"D{r['decile']}" for r in dec])
ax1.set_xlabel("模型分数十分位（D1=最高分 10%）")
ax1.set_ylabel("实际核销率 (%)"); ax1.set_ylim(0, 46); ax1.grid(axis="y", alpha=0.25)
ax2 = ax1.twinx()
ax2.plot(x, [r["cum_capture"] * 100 for r in dec], color=ORANGE, marker="o", lw=2)
ax2.set_ylabel("累计捕获率 (%)", color=ORANGE); ax2.set_ylim(0, 105)
ax2.spines["top"].set_visible(False)
ax1.set_title("分数十分位核销率与累计捕获（主模型，验证窗）", fontsize=11, fontweight="bold")
save(fig, "07_十分位核销率与累计捕获.png")

# 8. 特征重要性
imp = ev["main"]["importance"][:15][::-1]
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.barh(np.arange(len(imp)), [r["share"] * 100 for r in imp], color=BLUE)
for i, r in enumerate(imp):
    ax.text(r["share"] * 100 + 0.3, i, f"{r['share']*100:.1f}%", va="center", fontsize=8.5)
ax.set_yticks(np.arange(len(imp))); ax.set_yticklabels([r["feature"] for r in imp], fontsize=9)
ax.set_xlabel("LightGBM 分裂增益占比 (%)")
ax.set_title("主模型特征重要性 Top15（显式历史聚合取代 ID 数值化）", fontsize=11, fontweight="bold")
ax.grid(axis="x", alpha=0.25)
save(fig, "08_特征重要性.png")

# 9. 阈值—预算曲线
y = valid["label"].to_numpy()
s = valid["score"].to_numpy()
order = np.argsort(-s)
ys = y[order]
cum = np.cumsum(ys)
n = np.arange(1, len(y) + 1)
prec = cum / n
reach = n / len(y)
grid = np.arange(1, len(y) + 1, 250)
reach_s = reach[grid - 1] * 100
prec_s = prec[grid - 1] * 100
base = y.mean() * 100
fig, ax = plt.subplots(figsize=(9.5, 4.6))
ax.plot(reach_s, prec_s, color=BLUE, lw=2)
ax.axhline(base, color=RED, ls="--", lw=1.2, label=f"随机基线 {base:.2f}%")
ax.axhline(base * 2, color=GREEN, ls="--", lw=1.2, label=f"2× 基线 {base*2:.2f}%")
for t in [0.05, ev["main"]["threshold_precision_2x"]["threshold"], 0.10, 0.20, 0.50]:
    sel = s >= t
    r = sel.mean() * 100
    p = y[sel].mean() * 100
    ax.scatter([r], [p], color=ORANGE, zorder=5, s=28)
    ax.annotate(f"t={t:.3f}\n触达{r:.1f}%", (r, p), textcoords="offset points", xytext=(8, -4), fontsize=7.5)
ax.set_xlabel("触达占比 (%)"); ax.set_ylabel("精确率 (%)")
ax.set_title("阈值—预算曲线：按预算配置阈值，默认 0.5 只触达 2.1%", fontsize=11, fontweight="bold")
ax.legend(fontsize=8.5); ax.grid(alpha=0.25)
save(fig, "09_阈值预算曲线.png")

# 10. 分时段与分群
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
ts = ev["time_slices"]
axes[0].bar([r["window"] for r in ts], [r["auc"] for r in ts], color=[BLUE, ORANGE], width=0.5)
for i, r in enumerate(ts):
    axes[0].text(i, r["auc"] + 0.006, f"AUC {r['auc']:.4f}\nTop10 lift {r['top10_lift']:.2f}×\n核销率 {r['rate']*100:.1f}%",
                 ha="center", fontsize=8)
axes[0].set_ylim(0.7, 0.9); axes[0].set_ylabel("AUC")
axes[0].set_title("验证窗分时段：稳定性检查", fontsize=11, fontweight="bold"); axes[0].grid(axis="y", alpha=0.25)
seg = [x for x in ev["segments"] if x.get("auc")]
seg = seg[::-1]
axes[1].barh(np.arange(len(seg)), [x["auc"] for x in seg], color=GREEN)
for i, x in enumerate(seg):
    axes[1].text(x["auc"] + 0.004, i, f"{x['auc']:.3f} (n={x['rows']/1000:.0f}k)", va="center", fontsize=7.5)
axes[1].set_yticks(np.arange(len(seg))); axes[1].set_yticklabels([x["segment"] for x in seg], fontsize=8)
axes[1].set_xlim(0.7, 0.9)
axes[1].set_title("分群 AUC：有/无历史与冷启动", fontsize=11, fontweight="bold"); axes[1].grid(axis="x", alpha=0.25)
save(fig, "10_分时段与分群AUC.png")

print("saved 10 charts to", FIG)
