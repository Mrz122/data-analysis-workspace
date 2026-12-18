# -*- coding: utf-8 -*-
# =============================================================================
# 16 关键节点可视化：每个节点都是「基线 vs 最终」对比，一图看清改进在哪
#
# 图1 AUC 里程碑（各批次累计增益）        —— 模型迭代主线
# 图2 ROC 曲线（基线 vs 最终）            —— 排序能力区分
# 图3 KS 累计分布（基线 vs 最终，两面板）  —— 好坏客户分离度
# 图4 违约概率分布（基线 vs 最终，两面板） —— 打分区分的直观形态
# 图5 捕获率对比（违约数/金额，两面板）    —— 业务口径
# 图6 预期利润曲线（基线 vs 最终）         —— 业务闭环
#
# 数据源（全部为已落盘产出，本脚本不训练模型）：
#   oof_base.npy / oof_final_v2.npy —— 11/14 号脚本产出的 OOF 预测（评估集 302,511 行）
#   profit_curve_v2.csv             —— 15 号脚本产出
#   wide_table_v4.csv               —— 重建评估集 y / AMT_CREDIT（与 15 号同一切分）
# 产出：../output/figures/fig01~fig06.png + metrics_used.txt
# =============================================================================
import importlib.util
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

# ---------- 0. 路径 / 字体 / 统一配色（灰=基线，绿=最终，蓝=辅助） ----------
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
OUT = os.path.join(_root, "output")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

C_BASE, C_FINAL, C_AUX = "#94a3b8", "#16a34a", "#2563eb"

_spec = importlib.util.spec_from_file_location(
    "hc_eval", os.path.join(_here, "05_eval_feature_batches.py"))
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)

KEY, TARGET, N_RECENT = "SK_ID_CURR", "TARGET", 5000
R_RATE, LGD = 0.08, 0.65          # 与 15 号一致的显式假设参数

# ---------- 1. 重建评估集 y / 金额，读入两模型 OOF 预测 ----------
df = hc.preprocess(pd.read_csv(os.path.join(OUT, "wide_table_v4.csv")))
recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
dfe = df.loc[df.index.difference(recent)]
y = dfe[TARGET].to_numpy()
amt = dfe["AMT_CREDIT"].fillna(0).to_numpy(dtype=float)

oof_f = np.load(os.path.join(OUT, "oof_final_v2.npy"))   # 最终：254池×RFE×调参
oof_b = np.load(os.path.join(OUT, "oof_base.npy"))       # 基线：138维×默认参数
assert len(y) == len(oof_f) == len(oof_b) == 302511, "OOF 与评估集长度不一致"

auc_b = roc_auc_score(y, oof_b)
auc_f = roc_auc_score(y, oof_f)
print(f"评估集 {len(y):,} 行，违约率 {y.mean():.4%}")
print(f"AUC：基线 {auc_b:.5f} / 最终 {auc_f:.5f}（差 {auc_f - auc_b:+.5f}）")


def ks_curves(y, p):
    """按预测升序排列后的好坏客户累计占比曲线与 KS 值。"""
    order = np.argsort(p)
    ys = y[order]
    n = len(y)
    x = np.arange(1, n + 1) / n
    cum_bad = np.cumsum(ys == 1) / max((ys == 1).sum(), 1)
    cum_good = np.cumsum(ys == 0) / max((ys == 0).sum(), 1)
    ks = float(np.max(np.abs(cum_bad - cum_good)))
    ks_x = x[np.argmax(np.abs(cum_bad - cum_good))]
    return x, cum_bad, cum_good, ks, ks_x


def capture(y, p, amt, k):
    """拒绝风险最高的 k 比例申请时的违约捕获率 / 拦截违约金额占比（同 15 号口径）。"""
    order = np.argsort(-p)
    ys, as_amt = y[order], amt[order]
    m = int(len(y) * k)
    cap = float(ys[:m].sum()) / int(y.sum())
    amt_cap = float(as_amt[:m][ys[:m] == 1].sum()) / float(amt[y == 1].sum())
    return cap, amt_cap


# ---------- 2. 图1：AUC 里程碑 ----------
# 数字来源：feature_batch_auc.txt / timing_baseline.txt / p1bd_removed_result.txt
stages = [
    ("基线宽表（138 维）", 0.77156, None),
    ("+ 时间窗聚合（160 维）", 0.78024, 0.00868),
    ("+ 比率/分箱/逾期结构（178 维）", 0.78578, 0.00555),
    ("+ 两级聚合/切片/滞后（301 维）", 0.78707, 0.00128),
    ("剔除无效块 47 维（254 维池，实测 0 代价）", None, None),
    ("最终：剔除无效块 × 折内 RFE × 调参", 0.78935, 0.00228),
]
fig, ax = plt.subplots(figsize=(9, 4.6))
ys_pos, labels, widths, deltas = [], [], [], []
for i, (lab, v, d) in enumerate(stages):
    ys_pos.append(len(stages) - 1 - i)
    labels.append(lab)
    widths.append(v if v is not None else 0)
    deltas.append(d)
for pos, lab, w in zip(ys_pos, labels, widths):
    if w > 0:
        is_final = "最终" in lab
        ax.barh(pos, w - 0.76, left=0.76, height=0.62,
                color=C_FINAL if is_final else C_BASE,
                edgecolor="white")
        ax.text(w + 0.0004, pos, f"{w:.5f}", va="center", fontsize=10,
                fontweight="bold" if is_final else "normal")
# 增量标注（标在对应柱形内侧）
for pos, lab, d in zip(ys_pos, labels, deltas):
    if d is not None and "剔除" not in lab:
        ax.annotate(f"+{d:.5f}", xy=(0.7608, pos), va="center", fontsize=9,
                    color="white" if lab.startswith("最终") else "#374151")
ax.text(0.7695, ys_pos[4], "该步并入最终配置实测 OOF 较 301 池 +0.00015（噪声），不单列柱形",
        fontsize=9, color="#374151", va="center")
ax.set_yticks(ys_pos)
ax.set_yticklabels(labels, fontsize=10)
ax.set_xlim(0.76, 0.7935)
ax.set_xlabel("五折 OOF AUC（横轴从 0.76 起，放大阶段间差异）")
ax.set_title("模型迭代里程碑：每个批次同口径单独归因，无增益的批次被剔除")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig01_auc_milestones.png"), dpi=150)
plt.close(fig)

# ---------- 3. 图2：ROC 曲线 ----------
fig, ax = plt.subplots(figsize=(5.6, 5.2))
for p, c, lab in [(oof_b, C_BASE, f"基线 138 维（AUC {auc_b:.5f}）"),
                  (oof_f, C_FINAL, f"最终 254池×RFE×调参（AUC {auc_f:.5f}）")]:
    fpr, tpr, _ = roc_curve(y, p)
    ax.plot(fpr, tpr, color=c, lw=1.8, label=lab)
ax.plot([0, 1], [0, 1], color=C_AUX, lw=1, ls="--", label="随机排序")
ax.set_xlabel("假正率 FPR（把好人误拒的比例）")
ax.set_ylabel("真正率 TPR（违约者被拦住的比例）")
ax.set_title("ROC：最终模型整体左上偏移")
ax.legend(loc="lower right", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig02_roc_curves.png"), dpi=150)
plt.close(fig)

# ---------- 4. 图3：KS 累计分布（两面板） ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, p, c, lab in [(axes[0], oof_b, C_BASE, "基线 138 维"),
                      (axes[1], oof_f, C_FINAL, "最终（254池×RFE×调参）")]:
    x, cum_bad, cum_good, ks, ks_x = ks_curves(y, p)
    ax.plot(x, cum_bad, color=c, lw=1.8, label="违约客户累计占比")
    ax.plot(x, cum_good, color=c, lw=1.8, ls="--", label="正常客户累计占比")
    ax.annotate(f"KS={ks:.3f}", xy=(ks_x, (cum_bad[np.argmax(np.abs(cum_bad - cum_good))]
                                         + cum_good[np.argmax(np.abs(cum_bad - cum_good))]) / 2),
                xytext=(ks_x + 0.12, 0.5), fontsize=11, fontweight="bold", color=c,
                arrowprops=dict(arrowstyle="->", color=c, lw=1.2))
    ax.set_title(lab, fontsize=11)
    ax.set_xlabel("申请人占比（按风险评分从低到高）")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("累计占比")
axes[0].legend(fontsize=9, loc="upper left")
fig.suptitle("KS：好坏客户累计分布的最大间距（0.407 → 0.437）", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig03_ks_curves.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------- 5. 图4：违约概率分布（两面板） ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
bins = np.linspace(0, 0.6, 61)
for ax, p, c, lab in [(axes[0], oof_b, C_BASE, "基线 138 维"),
                      (axes[1], oof_f, C_FINAL, "最终（254池×RFE×调参）")]:
    ax.hist(p[y == 0], bins=bins, density=True, alpha=0.55, color=c,
            label="正常（TARGET=0）")
    ax.hist(p[y == 1], bins=bins, density=True, alpha=0.55, color="#d97706",
            label="违约（TARGET=1）")
    ax.set_title(lab, fontsize=11)
    ax.set_xlabel("预测违约概率")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("密度")
axes[0].legend(fontsize=9)
fig.suptitle("打分分布：橙色（违约）整体越靠右、与蓝色拉得越开，排序越有效", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig04_score_dist.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------- 6. 图5：捕获率对比（两面板） ----------
tiers = [0.10, 0.20, 0.30]
cap_b = [capture(y, oof_b, amt, k)[0] for k in tiers]
cap_f = [capture(y, oof_f, amt, k)[0] for k in tiers]
acap_b = [capture(y, oof_b, amt, k)[1] for k in tiers]
acap_f = [capture(y, oof_f, amt, k)[1] for k in tiers]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
xx = np.arange(3)
w = 0.36
for ax, vb, vf, title in [(axes[0], cap_b, cap_f, "违约捕获率（数）"),
                          (axes[1], acap_b, acap_f, "拦截违约授信金额占比")]:
    ax.bar(xx - w / 2, vb, w, color=C_BASE, label="基线 138 维")
    ax.bar(xx + w / 2, vf, w, color=C_FINAL, label="最终")
    for i in range(3):
        ax.text(xx[i] - w / 2, vb[i] + 0.008, f"{vb[i]:.1%}", ha="center", fontsize=9)
        ax.text(xx[i] + w / 2, vf[i] + 0.008, f"{vf[i]:.1%}", ha="center", fontsize=9)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"拒绝最差 {k:.0%}" for k in tiers])
    ax.set_ylim(0, max(max(vf), max(vb)) * 1.18)
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("占比")
axes[0].legend(fontsize=9)
fig.suptitle(f"业务口径：同样拒绝最差 20% 申请人，最终模型多拦 {(cap_f[1]-cap_b[1])*100:.1f}pp 违约 / {(acap_f[1]-acap_b[1])*100:.1f}pp 违约金额", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig05_capture_rate.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------- 7. 图6：预期利润曲线 ----------
pc = pd.read_csv(os.path.join(OUT, "profit_curve_v2.csv"))
no_screen = (1 - y.mean()) * R_RATE - y.mean() * LGD      # 不筛选（全批通过）利润率
fig, ax = plt.subplots(figsize=(8.4, 4.8))
ax.plot(pc["approval_rate"] * 100, pc["profit_pct_base"] * 100,
        color=C_BASE, lw=1.8, label="基线 138 维")
ax.plot(pc["approval_rate"] * 100, pc["profit_pct_final"] * 100,
        color=C_FINAL, lw=2, label="最终（254池×RFE×调参）")
ax.axhline(no_screen * 100, color=C_AUX, lw=1, ls="--",
           label=f"不筛选（全批通过）{no_screen:.2%}")
ax.set_ylim(2.05, 4.85)                     # 显式上界，给峰值标注留轴内空间
i_f = int(pc["profit_pct_final"].idxmax())
ax.scatter([pc.approval_rate[i_f] * 100], [pc.profit_pct_final[i_f] * 100],
           color=C_FINAL, zorder=5)
ax.annotate(f"峰值 {pc.profit_pct_final[i_f]:.2%}\n@通过率 {pc.approval_rate[i_f]:.0%}",
            xy=(pc.approval_rate[i_f] * 100, pc.profit_pct_final[i_f] * 100),
            xytext=(pc.approval_rate[i_f] * 100 - 16, pc.profit_pct_final[i_f] * 100 + 0.30),
            fontsize=10, color=C_FINAL, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_FINAL, lw=1.2))
ax.set_xlabel("通过率（按模型评分从低风险往高风险放行的比例 %）")
ax.set_ylabel("组合预期利润率（r=8% / LGD=65% 假设参数）")
ax.set_title("预期利润曲线：排序改进直接抬升全通过率区间的利润")
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig06_profit_curve.png"), dpi=150)
plt.close(fig)

# ---------- 8. 留痕：图中所用数字清单 ----------
with open(os.path.join(FIG, "metrics_used.txt"), "w", encoding="utf-8") as f:
    f.write("# 16 号可视化所用数字（全部实测可复现）\n")
    f.write(f"评估集 {len(y):,} 行，违约率 {y.mean():.4%}\n")
    f.write(f"AUC 基线 {auc_b:.5f} / 最终 {auc_f:.5f}\n")
    x_b, cb_b, cg_b, ks_b, _ = ks_curves(y, oof_b)
    x_f, cb_f, cg_f, ks_f, _ = ks_curves(y, oof_f)
    f.write(f"KS 基线 {ks_b:.4f} / 最终 {ks_f:.4f}\n")
    for k, cb, cf, ab, af in zip(tiers, cap_b, cap_f, acap_b, acap_f):
        f.write(f"拒绝 {k:.0%}：违约捕获 {cb:.1%}→{cf:.1%}；金额拦截 {ab:.1%}→{af:.1%}\n")
    f.write(f"不筛选利润率 {no_screen:.4%}；利润峰值 最终 {pc['profit_pct_final'].max():.4%}"
            f" @通过率 {pc.approval_rate[i_f]:.0%} / 基线 {pc['profit_pct_base'].max():.4%}\n")

print(f"\n6 张图已输出 -> {FIG}")
