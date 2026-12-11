# -*- coding: utf-8 -*-
# =============================================================================
# 17 SHAP 可解释性分析：最终配置到底"看什么"在打分，并从解释中挖业务信息
#
# 模型口径 = 15 号 holdout 协议的最终模型（完全同种子复刻）：
#   254 维池（剔除 P1b/P1d）→ 训练段内折 RFE（K*）→ Optuna 调优参数 → 训练
#   训练段 = 评估集 302,511 行的 90%（随机分层，seed=42），与 15 号完全一致
#
# SHAP 实现：LightGBM 原生 pred_contrib=True（TreeSHAP 算法，与 shap.TreeExplainer
#   数值一致；Python 3.14 下 shap 包缺 numba 支持装不上，原生接口零依赖）。
#   脚本内含"贡献值 + 偏置 = 原始打分"的逐行断言验证。
#
# 解释样本（全部未参与训练，杜绝解释被记忆污染）：
#   早停内集 ies（约 3.0 万，只用于早停）抽 12,000 + holdout 5,000 ≈ 17,000 行
#
# 产出：../output/figures/fig07_shap_bar_top20.png / fig08_shap_beeswarm_top20.png
#       / fig09_shap_dependence_top4.png + shap_summary.txt + shap_top_features.csv
# 运行：python 17_shap_analysis.py   （约 8~12 分钟，含一次 RFE）
# =============================================================================
import importlib.util
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

# ---------- 0. 路径 / 字体 / 常量 ----------
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
OUT = os.path.join(_root, "output")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
C_FINAL, C_BAR = "#16a34a", "#0ea5e9"

KEY, TARGET, N_RECENT = "SK_ID_CURR", "TARGET", 5000
FINAL_ROUNDS, FINAL_ES = 2000, 100
RFE_ROUNDS, RFE_ES, STEP, K_MIN, TOL = 300, 50, 0.25, 20, 0.0005
N_IES_SAMPLE = 12000          # 早停内集抽样行数

TUNED = {
    "num_leaves": 46, "max_depth": 10, "learning_rate": 0.02002227137965441,
    "feature_fraction": 0.5583411960334569, "bagging_fraction": 0.8269352699438411,
    "min_data_in_leaf": 213, "lambda_l1": 0.00010684634011167691,
    "lambda_l2": 1.2894651261041656e-08, "min_gain_to_split": 0.7636020763945113,
}

_spec = importlib.util.spec_from_file_location(
    "hc_eval", os.path.join(_here, "05_eval_feature_batches.py"))
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)
_spec2 = importlib.util.spec_from_file_location(
    "hc_rfe", os.path.join(_here, "07_rfe_feature_selection.py"))
rfe = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(rfe)

t0 = time.time()

# ---------- 1. 数据切分（与 15 号逐行一致） ----------
df = hc.preprocess(pd.read_csv(os.path.join(OUT, "wide_table_v4.csv")))
recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
eval_idx = df.index.difference(recent)
dfe, dfh = df.loc[eval_idx], df.loc[recent]
X, yv = dfe.drop(columns=[TARGET, KEY]), dfe[TARGET].to_numpy()
yh = dfh[TARGET].to_numpy()
names = list(X.columns)
tuned = dict(hc.PARAMS)
tuned.update(TUNED)

# 254 维池：物理剔除 P1b/P1d（与 14/15 号同一份清单）
excluded = set()
for b in ("p1b_prev_slices", "p1d_inst_slices"):
    cols = pd.read_csv(os.path.join(OUT, "p1_blocks", f"{b}.csv"),
                       nrows=0).columns.tolist()
    excluded.update(c for c in cols if c != KEY)
pool = [c for c in names if c not in excluded]
Xp, Xh_pool = X[pool], dfh.drop(columns=[TARGET, KEY])[pool]
print(f"[载入] 254 维池就绪（{len(pool)} 维），耗时 {time.time()-t0:.0f}s", flush=True)

itr, ies = train_test_split(np.arange(len(X)), test_size=0.10,
                            stratify=yv, random_state=42)

# ---------- 2. 训练段内 RFE（与 15 号同一循环，内联展开） ----------
feats, hist = list(range(len(pool))), []
while True:
    a_es, gain, _, _ = rfe.fit(Xp.iloc[itr], yv[itr], Xp.iloc[ies], yv[ies],
                               RFE_ROUNDS, RFE_ES, feats)
    hist.append((len(feats), float(a_es), list(feats)))
    if len(feats) <= K_MIN:
        break
    order = np.argsort(gain)[::-1]
    feats = [feats[i] for i in order[: len(feats) - max(int(len(feats) * STEP), 1)]]
best_in = max(a for _, a, _ in hist)
n_star, _, feats_star = min((h for h in hist if h[1] >= best_in - TOL),
                            key=lambda h: h[0])
print(f"[RFE] 训练段内 K*={n_star}（内部 AUC {best_in:.5f}），耗时 {time.time()-t0:.0f}s",
      flush=True)

# ---------- 3. 训练最终模型（调优参数，折内早停） ----------
ds = lgb.Dataset(Xp.iloc[itr].iloc[:, feats_star], yv[itr])
dv = lgb.Dataset(Xp.iloc[ies].iloc[:, feats_star], yv[ies], reference=ds)
m_h = lgb.train(tuned, ds, num_boost_round=FINAL_ROUNDS, valid_sets=[dv],
                callbacks=[lgb.early_stopping(FINAL_ES, verbose=False)])
hold_auc = roc_auc_score(yh, m_h.predict(Xh_pool.iloc[:, feats_star],
                                         num_iteration=m_h.best_iteration))
print(f"[训练] holdout AUC {hold_auc:.5f}（15 号同口径实测 0.78604，应一致）"
      f"，耗时 {time.time()-t0:.0f}s", flush=True)

# ---------- 4. 组装解释样本（全部未参与训练） ----------
rng = np.random.RandomState(42)
ies_arr = np.asarray(ies)
sub = ies_arr[rng.choice(len(ies_arr), N_IES_SAMPLE, replace=False)]
X_ex = pd.concat([Xp.iloc[sub].iloc[:, feats_star],
                  Xh_pool.iloc[:, feats_star]], axis=0)
y_ex = np.concatenate([yv[sub], yh])
feat_names = [pool[i] for i in feats_star]
print(f"[解释集] {len(X_ex):,} 行（早停内集抽 {N_IES_SAMPLE:,} + holdout {N_RECENT:,}）",
      flush=True)

# ---------- 5. TreeSHAP：贡献值 + 偏置 = 原始打分（断言验证后使用） ----------
contrib = m_h.predict(X_ex, num_iteration=m_h.best_iteration, pred_contrib=True)
shap_vals = contrib[:, :-1]                    # 每行每特征的贡献（log-odds 空间）
bias = float(contrib[0, -1])                   # 基准偏置（全体样本共享）
raw_check = m_h.predict(X_ex.iloc[:200], num_iteration=m_h.best_iteration,
                        raw_score=True)
assert np.abs(shap_vals[:200].sum(1) + bias - raw_check).max() < 1e-6, \
    "TreeSHAP 分解与原始打分不一致，终止"
print(f"[SHAP] 分解验证通过（偏置 {bias:.4f}），耗时 {time.time()-t0:.0f}s", flush=True)

# 落盘 SHAP 值与解释集（之后如需调整画图，直接读盘重画，不必重跑 RFE）
np.save(os.path.join(OUT, "shap_values.npy"), shap_vals)
X_ex.to_pickle(os.path.join(OUT, "shap_X.pkl"))

# 画图用数值视图：类别列转编码（NaN→-1），否则 to_numpy(float) 会崩在 'F'/'M' 上。
# 仅影响着色/横轴显示；SHAP 值本身与类别编码无关。
Xnv_df = X_ex.copy()
for c in Xnv_df.columns:
    if str(Xnv_df[c].dtype) == "category":
        Xnv_df[c] = Xnv_df[c].cat.codes
Xnv = Xnv_df.to_numpy(dtype=float)

# ---------- 6. 汇总：Top20 特征的强度 / 方向 / 占比 ----------
mean_abs = np.abs(shap_vals).mean(axis=0)
top_idx = np.argsort(mean_abs)[::-1][:20]
top_names = [feat_names[i] for i in top_idx]
share = mean_abs[top_idx] / mean_abs[top_idx].sum()

# 方向：特征值排序与 SHAP 排序的相关符号（+ = 值越大风险越高；类别列按编码序）
ranks = Xnv_df[top_names].rank()
direction = []
for nm in top_names:
    r = ranks[nm].to_numpy()
    s = shap_vals[:, feat_names.index(nm)]
    direction.append("↑值=↑风险" if np.corrcoef(r, s)[0, 1] > 0 else "↑值=↓风险")

pd.DataFrame({"feature": top_names, "mean_abs_shap": mean_abs[top_idx],
              "share_of_top20": share, "direction": direction}).to_csv(
    os.path.join(OUT, "shap_top_features.csv"), index=False, encoding="utf-8-sig")

# ---------- 7. 图7：Top20 平均|SHAP| 条形图 ----------
fig, ax = plt.subplots(figsize=(8.6, 6.2))
ypos = np.arange(len(top_names))[::-1]
ax.barh(ypos, mean_abs[top_idx], color=C_BAR, height=0.66)
for yp, v, sgn in zip(ypos, mean_abs[top_idx], share):
    ax.text(v + mean_abs[top_idx].max() * 0.012, yp, f"{v:.4f}（占 {sgn:.0%}）",
            va="center", fontsize=8.5)
ax.set_yticks(ypos)
ax.set_yticklabels(top_names, fontsize=9, family="monospace")
ax.set_xlabel("平均 |SHAP|（对单笔申请打分的平均影响力，log-odds 空间）")
ax.set_title(f"最终模型 Top20 驱动特征（解释样本 {len(X_ex):,} 行，均未参与训练）")
ax.set_xlim(0, mean_abs[top_idx].max() * 1.22)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig07_shap_bar_top20.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------- 8. 图8：Top20 蜂群图（SHAP 值 × 特征值着色） ----------
fig, ax = plt.subplots(figsize=(9, 7.2))
vmax = np.abs(shap_vals[:, top_idx]).max()
for row, i in enumerate(top_idx):
    sv = np.clip(shap_vals[:, i], -vmax, vmax)
    xv = Xnv[:, i]
    lo, hi = np.nanpercentile(xv, 1), np.nanpercentile(xv, 99)
    xv_norm = np.clip((xv - lo) / max(hi - lo, 1e-9), 0, 1)
    yjit = (len(top_idx) - 1 - row) + rng.uniform(-0.30, 0.30, len(sv))
    ax.scatter(sv, yjit, c=xv_norm, cmap="coolwarm", s=4, alpha=0.45, linewidths=0)
ax.set_yticks(np.arange(len(top_names)))
ax.set_yticklabels(top_names[::-1], fontsize=9, family="monospace")
ax.axvline(0, color="#9ca3af", lw=0.8, ls="--")
ax.set_xlabel("SHAP 值（>0 推高违约打分，<0 拉低；类别特征颜色按编码序）")
ax.set_title("蜂群图：红 = 特征值大，蓝 = 特征值小（颜色即特征取值高低）")
sm = plt.cm.ScalarMappable(cmap="coolwarm",
                           norm=plt.Normalize(vmin=0, vmax=1))
sm.set_array([])
fig.colorbar(sm, ax=ax, label="特征值分位（1% ~ 99% 截尾后归一化）", shrink=0.75)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig08_shap_beeswarm_top20.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

# ---------- 9. 图9：Top4 依赖图（找交互与拐点） ----------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
top10_idx = top_idx[:10]
for ax, i in zip(axes.ravel(), top_idx[:4]):
    sv = shap_vals[:, i]
    xv = Xnv[:, i]
    lo, hi = np.nanpercentile(xv, 0.5), np.nanpercentile(xv, 99.5)
    # 交互伙伴：Top10 中与该特征 SHAP 值相关性最强的另一特征
    partner, best_c = None, 0.0
    for j in top10_idx:
        if j == i:
            continue
        c = abs(np.corrcoef(Xnv_df.iloc[:, j].rank(), sv)[0, 1])
        if c > best_c:
            partner, best_c = j, c
    if partner is not None:
        pv = Xnv[:, partner]
        plo, phi = np.nanpercentile(pv, 1), np.nanpercentile(pv, 99)
        pc = np.clip((pv - plo) / max(phi - plo, 1e-9), 0, 1)
    else:
        pc = np.zeros_like(sv)
    ax.scatter(np.clip(xv, lo, hi), sv, c=pc, cmap="viridis", s=5, alpha=0.4,
               linewidths=0)
    ax.axhline(0, color="#9ca3af", lw=0.8, ls="--")
    ax.set_title(f"{feat_names[i]}  ×  {feat_names[partner] if partner is not None else '-'}"
                 f"（着色=交互伙伴取值, |ρ|={best_c:.2f}）", fontsize=10)
    ax.set_xlabel(feat_names[i], fontsize=9, family="monospace")
    ax.set_ylabel("SHAP 值", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("依赖图：Top4 特征的非线性形态与交互（横轴已按 0.5%~99.5% 分位截尾）", y=1.0)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig09_shap_dependence_top4.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

# ---------- 10. 文本摘要落盘 ----------
lines = ["# SHAP 分析（最终模型 = 254池×RFE×调参，holdout 协议）",
         f"holdout AUC {hold_auc:.5f}（应与 15 号 0.78604 一致）",
         f"解释样本 {len(X_ex):,} 行（早停内集抽 {N_IES_SAMPLE:,} + holdout {N_RECENT:,}，未参与训练）",
         f"偏置（基准 log-odds）{bias:.4f}",
         "=" * 76, "",
         "| 排名 | 特征 | 平均|SHAP| | 占Top20比 | 方向 |",
         "|---|---|---|---|---|"]
for r, (nm, v, s, d) in enumerate(zip(top_names, mean_abs[top_idx], share, direction), 1):
    lines.append(f"| {r} | {nm} | {v:.4f} | {s:.1%} | {d} |")
lines.append("")
lines.append("说明：SHAP 为 log-odds 空间贡献；正 = 推高违约打分，负 = 拉低。")
lines.append("方向列：'↑值=↑风险' 表示特征取值越大、违约打分越高。")
with open(os.path.join(OUT, "shap_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\n".join(lines[:6]))
print(f"\n3 张图 + 摘要已输出，总耗时 {time.time()-t0:.0f}s")
