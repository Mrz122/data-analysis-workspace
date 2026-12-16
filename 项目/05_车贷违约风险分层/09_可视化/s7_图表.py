# -*- coding: utf-8 -*-
"""S7 可视化：读取 out/*.json 与 OOF 分数，生成 09_可视化/figs/ 下 13 张图。"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA, FIG  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#2E6DB4", "#E8833A", "#4C9A6A", "#C84B4B", "#8A8F98", "#7A5AA6"


def load(name):
    return json.load(open(OUT / name, encoding="utf-8"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


qa = load("01_数据勘探.json")
risk = load("02_风险结构.json")
util = load("03_额度使用与逾期.json")
base_m = load("06_基线模型.json")
main = load("07_主模型评估.json")
diag = load("08_稳健性与诊断.json")
strateg = load("10_风险分层与准入策略.json")
oof = pd.read_parquet(DATA / "oof_scores.parquet")
y = oof["label"].to_numpy()

# ---- fig01 目标分布与占位/缺失结构 ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
t = qa["target"]
axes[0].bar(["未违约(0)", "违约(1)"], [t["negatives"], t["positives"]], color=[BLUE, RED], width=0.55)
axes[0].set_title(f"目标分布：违约率 {t['positive_rate']*100:.2f}%（n={qa['dataset']['rows']:,}）")
axes[0].set_ylabel("行数")
for i, v in enumerate([t["negatives"], t["positives"]]):
    axes[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
labels = ["credit_score=0", "credit_history=0", "average_age=0", "Credit_level=-1", "无历史放款\n(使用率缺失)"]
n = qa["dataset"]["rows"]
vals = [qa["quality_audit"]["zero_placeholder"]["credit_score==0"] / n,
        qa["quality_audit"]["zero_placeholder"]["credit_history==0"] / n,
        qa["quality_audit"]["zero_placeholder"]["average_age==0"] / n,
        qa["quality_audit"]["Credit_level==-1"]["share"],
        util["utilization"]["zero_disbursed_rows"] / n]
axes[1].barh(labels[::-1], [v * 100 for v in vals[::-1]], color=ORANGE)
axes[1].set_xlabel("占比（%）")
axes[1].set_title("占位值与缺失结构（0/-1 不是真实取值）")
for i, v in enumerate([v * 100 for v in vals[::-1]]):
    axes[1].text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
axes[1].set_xlim(0, max(vals) * 100 + 10)
save(fig, "fig01_target_quality.png")

# ---- fig02 信用评分与信用历史分层 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, rows, key, title in [
    (axes[0], risk["credit_score_bins"], "credit_score_bin", "信用评分分箱 × 违约率"),
    (axes[1], risk["credit_history_bins"], "credit_history_bin", "信用历史长度 × 违约率"),
]:
    xs = [str(r[key]) for r in rows]
    ys = [r["default_rate"] * 100 for r in rows]
    cols = [GREY if "无记录" in x else BLUE for x in xs]
    bars = ax.bar(range(len(xs)), ys, color=cols)
    ax.axhline(risk["base"]["default_rate"] * 100, color=RED, ls="--", lw=1)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("违约率（%）")
    ax.set_title(title)
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{r['default_rate']*100:.1f}%", ha="center", fontsize=7)
save(fig, "fig02_credit_score_history.png")

# ---- fig03 信用等级 / 年龄 / 就业 ----
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
cl = [r for r in risk["credit_level"] if r["Credit_level"] != "-1"]
axes[0].plot([int(r["Credit_level"]) for r in cl], [r["default_rate"] * 100 for r in cl], marker="o", color=BLUE)
axes[0].axhline(risk["base"]["default_rate"] * 100, color=RED, ls="--", lw=1)
axes[0].set_title("信用等级 1-13 × 违约率（-1 未评级另计）")
axes[0].set_xlabel("Credit_level")
axes[0].set_ylabel("违约率（%）")
age = risk["age_bins"]
axes[1].bar([str(r["age_bin"]) for r in age], [r["default_rate"] * 100 for r in age], color=GREEN)
axes[1].axhline(risk["base"]["default_rate"] * 100, color=RED, ls="--", lw=1)
axes[1].set_title("年龄分箱 × 违约率")
axes[1].set_xticks(range(len(age)))
axes[1].set_xticklabels([str(r["age_bin"]) for r in age], rotation=25, ha="right", fontsize=8)
emp = risk["employment_type"]
axes[2].bar([str(r["employment_type"]) for r in emp], [r["default_rate"] * 100 for r in emp], color=PURPLE)
axes[2].axhline(risk["base"]["default_rate"] * 100, color=RED, ls="--", lw=1)
axes[2].set_title("就业类型 × 违约率")
axes[2].set_xlabel("employment_type")
save(fig, "fig03_credit_level_age.png")

# ---- fig04 LTV 与放款额 ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ltv_b = util["ltv"]["binned"]
axes[0].bar(range(len(ltv_b)), [r["default_rate"] * 100 for r in ltv_b], color=BLUE)
axes[0].set_xticks(range(len(ltv_b)))
axes[0].set_xticklabels([r["bin"] for r in ltv_b], rotation=25, ha="right", fontsize=8)
axes[0].axhline(util["base"]["default_rate"] * 100, color=RED, ls="--", lw=1)
axes[0].set_title("LTV（放款/车价）分档 × 违约率")
axes[0].set_ylabel("违约率（%）")
for i, r in enumerate(ltv_b):
    axes[0].text(i, r["default_rate"] * 100 + 0.3, f"{r['default_rate']*100:.1f}%", ha="center", fontsize=7)
# 放款额五分位（由 OOF 表计算）
q = pd.qcut(oof["disbursed_amount"], 5, duplicates="drop")
g = oof.groupby(q, observed=True)["label"].agg(["count", "mean"]).reset_index()
axes[1].bar(range(len(g)), g["mean"] * 100, color=ORANGE)
axes[1].set_xticks(range(len(g)))
axes[1].set_xticklabels([str(x) for x in g["disbursed_amount"]], rotation=25, ha="right", fontsize=8)
axes[1].axhline(util["base"]["default_rate"] * 100, color=RED, ls="--", lw=1)
axes[1].set_title("本笔放款额五分位 × 违约率")
for i, v in enumerate(g["mean"] * 100):
    axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=7)
save(fig, "fig04_ltv_disbursed.png")

# ---- fig05 额度使用率与 LTV×使用率热力 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ub = util["utilization"]["binned"]
axes[0].bar(range(len(ub)), [r["default_rate"] * 100 for r in ub], color=GREEN)
axes[0].set_xticks(range(len(ub)))
axes[0].set_xticklabels([r["bin"] for r in ub], rotation=25, ha="right", fontsize=8)
axes[0].axhline(util["base"]["default_rate"] * 100, color=RED, ls="--", lw=1)
axes[0].set_title(f"额度使用率分档 × 违约率（覆盖 {util['utilization']['coverage_rows']:,} 行）")
axes[0].set_ylabel("违约率（%）")
cells = util["ltv_x_utilization"]["cells"]
ltv_labels = sorted({c["ltv_bin"] for c in cells})
util_labels = sorted({c["util_bin"] for c in cells})
mat = np.full((len(ltv_labels), len(util_labels)), np.nan)
for c in cells:
    mat[ltv_labels.index(c["ltv_bin"]), util_labels.index(c["util_bin"])] = c["default_rate"] * 100
im = axes[1].imshow(mat, cmap="RdYlGn_r", aspect="auto")
axes[1].set_xticks(range(len(util_labels)))
axes[1].set_xticklabels(util_labels, rotation=30, ha="right", fontsize=7)
axes[1].set_yticks(range(len(ltv_labels)))
axes[1].set_yticklabels(ltv_labels, fontsize=7)
axes[1].set_title("LTV × 使用率 违约率热力图（%）")
for i in range(len(ltv_labels)):
    for j in range(len(util_labels)):
        if np.isfinite(mat[i, j]):
            axes[1].text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=axes[1], fraction=0.04)
save(fig, "fig05_utilization_heatmap.png")

# ---- fig06 逾期与查询行为 ----
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
focus = ["total_overdue_no", "last_six_month_defaulted_no", "enquirie_no"]
titles = ["累计逾期笔数（截断 5+）", "近 6 月违约笔数（截断 5+）", "查询次数（截断 5+）"]
for ax, feat, title in zip(axes, focus, titles):
    item = next(x for x in util["overdue_and_bureau_counts"] if x["feature"] == feat)
    bins = item["bins"]
    xs = [b["value"] for b in bins]
    ys = [b["default_rate"] * 100 for b in bins]
    ax.bar(range(len(xs)), ys, color=ORANGE)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, fontsize=8)
    ax.axhline(util["base"]["default_rate"] * 100, color=RED, ls="--", lw=1)
    ax.set_title(title, fontsize=10)
    for i, b in enumerate(bins):
        ax.text(i, b["default_rate"] * 100 + 0.3, f"{b['rows']:,}", ha="center", fontsize=6, color=GREY)
axes[0].set_ylabel("违约率（%）")
save(fig, "fig06_overdue_behaviour.png")

# ---- fig07 账户结构 ----
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
acc = util["account_structure"]
for ax, key, title in zip(
        axes, ["by_sub_account_present", "by_total_loan_count", "active_share_quintiles"],
        ["是否有子账户", "总账户笔数分档", "活跃笔数占比五分位"]):
    rows = acc[key]
    ax.bar(range(len(rows)), [r["default_rate"] * 100 for r in rows], color=BLUE)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["bin"] for r in rows], rotation=25, ha="right", fontsize=8)
    ax.axhline(util["base"]["default_rate"] * 100, color=RED, ls="--", lw=1)
    ax.set_title(title, fontsize=10)
    for i, r in enumerate(rows):
        ax.text(i, r["default_rate"] * 100 + 0.3, f"{r['rows']:,}", ha="center", fontsize=6, color=GREY)
axes[0].set_ylabel("违约率（%）")
save(fig, "fig07_account_structure.png")

# ---- fig08 ROC 对比 ----
fig, ax = plt.subplots(figsize=(6.2, 5.2))
for name, col, color in [("LightGBM（主模型）", "lgb_score", BLUE),
                         ("Logistic 回归", "lr_score", GREEN),
                         ("规则 LTV+逾期+查询", "rule_combo", ORANGE),
                         ("规则 LTV", "rule_ltv", GREY)]:
    fpr, tpr, _ = roc_curve(y, oof[col].to_numpy())
    auc = roc_auc_score(y, oof[col].to_numpy())
    ax.plot(fpr, tpr, color=color, label=f"{name}  AUC={auc:.4f}", lw=1.8)
ax.plot([0, 1], [0, 1], ls="--", color="#BBBBBB", lw=1)
ax.set_xlabel("假正率 FPR")
ax.set_ylabel("真正率 TPR")
ax.set_title("ROC 对比（5 折 OOF，n=199,717）")
ax.legend(loc="lower right", fontsize=8)
save(fig, "fig08_roc.png")

# ---- fig09 KS 与十分位 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for col, color, label in [("lgb_score", BLUE, "LightGBM"), ("lr_score", GREEN, "Logistic")]:
    fpr, tpr, thr = roc_curve(y, oof[col].to_numpy())
    ks = np.max(tpr - fpr)
    axes[0].plot(thr[1:], tpr[1:], color=color, label=f"{label} TPR")
    axes[0].plot(thr[1:], fpr[1:], color=color, ls=":", label=f"{label} FPR (KS={ks:.4f})")
axes[0].set_xlim(1, 0)
axes[0].set_xlabel("阈值（从右到左升高）")
axes[0].set_ylabel("比率")
axes[0].set_title("KS 曲线（OOF）")
axes[0].legend(fontsize=7)
dec = main["main"]["risk_deciles"]
axes[1].bar([d["decile"] for d in dec], [d["default_rate"] * 100 for d in dec], color=BLUE)
axes[1].axhline(main["protocol"]["base_rate"] * 100, color=RED, ls="--", lw=1, label="基线 17.74%")
axes[1].set_title("风险十分位（D1 最高风险）× 实际违约率")
axes[1].set_xlabel("按主模型分数降序分组")
axes[1].set_ylabel("违约率（%）")
for i, d in enumerate(dec):
    axes[1].text(i, d["default_rate"] * 100 + 0.4, f"{d['default_rate']*100:.1f}%", ha="center", fontsize=7)
axes[1].legend(fontsize=8)
save(fig, "fig09_ks_deciles.png")

# ---- fig10 校准与累计捕获 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
cal = main["main"]["calibration"]
axes[0].plot([c["mean_pred"] for c in cal], [c["observed_rate"] for c in cal], marker="o", color=BLUE)
lim = max(max(c["mean_pred"] for c in cal), max(c["observed_rate"] for c in cal)) * 1.05
axes[0].plot([0, lim], [0, lim], ls="--", color=GREY, lw=1)
axes[0].set_xlabel("平均预测违约概率")
axes[0].set_ylabel("实际违约率")
axes[0].set_title(f"校准曲线（10 等频分箱，Brier={main['main']['metrics']['brier']:.4f}）")
axes[1].plot([d["decile"] for d in dec], [d["cum_capture"] * 100 for d in dec], marker="o", color=ORANGE, label="累计捕获率")
ax2 = axes[1].twinx()
ax2.plot([d["decile"] for d in dec], [d["lift"] for d in dec], marker="s", color=BLUE, label="分组 lift")
ax2.set_ylabel("分组 lift", color=BLUE)
axes[1].set_ylabel("累计违约捕获率（%）", color=ORANGE)
axes[1].set_xlabel("D1 → D10")
axes[1].set_title("风险分层累计捕获与 lift")
save(fig, "fig10_calibration_capture.png")

# ---- fig11 准入：拒绝最差 K% ----
fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
rw = strateg["reject_worst"]
xs = [r["reject_share"] * 100 for r in rw]
ax1.plot(xs, [r["bad_capture"] * 100 for r in rw], marker="o", color=RED, label="违约拦截率（bad capture）")
ax1.set_xlabel("拒绝最差比例（%）")
ax1.set_ylabel("拦截违约占比（%）", color=RED)
ax2 = ax1.twinx()
ax2.plot(xs, [r["approved_default_rate"] * 100 for r in rw], marker="s", color=BLUE, label="通过人群违约率")
ax2.axhline(strateg["base"]["default_rate"] * 100, color=GREY, ls="--", lw=1)
ax2.set_ylabel("通过人群违约率（%）", color=BLUE)
ax1.set_title("准入拒绝最差 K%：拦截率与通过人群违约率")
save(fig, "fig11_admission_curve.png")

# ---- fig12 特征重要性（gain vs permutation） ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
gain_top = main["main"]["importance_gain"][:12][::-1]
axes[0].barh([x["feature"] for x in gain_top], [x["gain_share"] * 100 for x in gain_top], color=BLUE)
axes[0].set_title("LightGBM gain 占比 Top12（5 折平均）")
axes[0].set_xlabel("gain 份额（%）")
perm_top = diag["permutation_importance"]["top10"][::-1]
axes[1].barh([x["feature"] for x in perm_top], [x["auc_drop_mean"] for x in perm_top], color=ORANGE)
axes[1].set_title("置换重要性 Top10（ΔAUC，第 1 折验证）")
axes[1].set_xlabel("打乱后 AUC 下降")
save(fig, "fig12_importance.png")

# ---- fig13 分群 AUC ----
fig, ax = plt.subplots(figsize=(9, 4.2))
labels, vals = [], []
for key, rows in main["main"]["segments"].items():
    for r in rows:
        if r["auc"] is not None:
            labels.append(f"{key}:{r['segment']}")
            vals.append(r["auc"])
order = np.argsort(vals)
labels = [labels[i] for i in order]
vals = [vals[i] for i in order]
colors = [GREEN if v >= main["main"]["metrics"]["auc"] else ORANGE for v in vals]
ax.barh(labels, vals, color=colors)
ax.axvline(main["main"]["metrics"]["auc"], color=RED, ls="--", lw=1, label=f"整体 AUC {main['main']['metrics']['auc']:.4f}")
ax.set_xlabel("子群内 AUC")
ax.set_title("分群排序能力（子群内 AUC）")
ax.legend(fontsize=8)
ax.tick_params(axis="y", labelsize=7)
save(fig, "fig13_segment_auc.png")
