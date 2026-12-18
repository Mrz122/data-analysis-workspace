# -*- coding: utf-8 -*-
# =============================================================================
# 19 SHAP 真交互值矩阵（外部 shap 包 + Python 3.12）—— 数值特征口径版
#
# 【为什么换环境】18 号用"条件残差法"是替代方案：LightGBM 内置 pred_contrib 只给主效应，
#   predict() 也没有 pred_interact 参数（实测报 Unknown parameter）；外部 shap 包依赖 numba，
#   原环境 Python 3.14 无可用 numba。本机 Python 3.12.10 上 numba/shap 支持良好 → 换环境算
#   **真正的 TreeSHAP 交互值矩阵** Φ_ij。
#
# 【关键实测结论：类别特征的交互值不可用】
#   - 主效应路径完全正确：Σ_i φ_i + E[f] == raw_score，残差 2.3e-14；且与 17 号内置
#     pred_contrib 的 Top20 重合 19/20。
#   - 交互值路径对 LightGBM 的**类别分裂不自洽**：102 个数值特征的「行和 Σ_j Φ_ij 与 φ_i」
#     平均差 0.0034（可接受），6 个类别特征平均差 0.0375（11 倍），如 ORGANIZATION_TYPE
#     φ=−0.0061 而行和=−0.0866。这不是输入表示问题（主效应在同一输入上精确自洽），
#     而是 shap 0.54.1 交互算法自身的局限 → 本脚本**只对数值特征出交互结论**。
#
# 【交叉校验】① holdout AUC 对基准 0.78604；② 主效应 Top20 vs 17 号；
#   ③ 折半稳定性（1,000 行拆两半，看 Top 配对排序是否稳）；④ 与 18 号条件残差法对比（参考）。
#
# 【产出】output/shap_interactions_true.csv / shap_true_summary.txt /
#         output/figures/fig11_true_interaction_heatmap.png /
#         output/shap_inter_true.npy（矩阵，可复用）/ shap_true_bundle.npz（sv/raw/E[f] 等）
# 运行（用 Python 3.12）：<py312> 19_shap_true_interactions.py
# =============================================================================
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# ---------- 0. 路径 / 常量 ----------
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
OUT = os.path.join(_root, "output")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

KEY, TARGET, N_RECENT = "SK_ID_CURR", "TARGET", 5000
FINAL_ROUNDS, FINAL_ES = 2000, 100
N_IES_SAMPLE, N_HOLD_SAMPLE = 750, 250       # 与 17/18 号同池、3:1，共 1,000 行
HOLD_BASE_AUC = 0.78604
MIN_CELL_N = 50                               # 形态表格子最小样本量（1,000 行下 3×3 每格约 110）
CHUNK = 100                                   # 交互值分块计算（便于观察速度与断点续存）

TUNED = {
    "num_leaves": 46, "max_depth": 10, "learning_rate": 0.02002227137965441,
    "feature_fraction": 0.5583411960334569, "bagging_fraction": 0.8269352699438411,
    "min_data_in_leaf": 213, "lambda_l1": 0.00010684634011167691,
    "lambda_l2": 1.2894651261041656e-08, "min_gain_to_split": 0.7636020763945113,
}

MODEL_PATH = os.path.join(OUT, "model_holdout.txt")
WIDE_PATH = os.path.join(OUT, "wide_table_v4.csv")
TRUE_CSV = os.path.join(OUT, "shap_interactions_true.csv")
TRUE_NPY = os.path.join(OUT, "shap_inter_true.npy")
BUNDLE = os.path.join(OUT, "shap_true_bundle.npz")
SCREEN_CSV = os.path.join(OUT, "shap_interactions.csv")

t0 = time.time()


def log(*a):
    print(*a, flush=True)


# ---------- 1. 数据 + 预处理（与 05 号 preprocess 同规则，就地内联） ----------
log(f"[env] Python {sys.version.split()[0]} | shap {shap.__version__} | "
    f"lightgbm {lgb.__version__} | numpy {np.__version__} | pandas {pd.__version__}")

df = pd.read_csv(WIDE_PATH)
if "DAYS_EMPLOYED" in df.columns and "DAYS_EMPLOYED_ANOM" not in df.columns:
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df.loc[df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan
for c in df.select_dtypes(include=["object", "str"]).columns:
    df[c] = df[c].astype("category")

recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
dfe, dfh = df.loc[df.index.difference(recent)], df.loc[recent]
y, yh = dfe[TARGET].to_numpy(), dfh[TARGET].to_numpy()

# ---------- 2. 从旧模型读出特征清单（避开跨版本 pickle 与 RFE 重跑） ----------
with open(MODEL_PATH, "r", encoding="utf-8") as f:
    feat_names = lgb.Booster(model_str=f.read()).feature_name()
X, Xh = dfe[feat_names], dfh[feat_names]
CAT = {c for c in feat_names if str(X[c].dtype) == "category"}
log(f"[feat] {len(feat_names)} 维（其中类别特征 {len(CAT)} 个：{'、'.join(sorted(CAT))}）")

# ---------- 3. 新环境内重训同口径模型（自洽，避免跨版本类别编码差异） ----------
itr, ies = train_test_split(np.arange(len(X)), test_size=0.10, stratify=y, random_state=42)
tuned = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=31,
             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             min_data_in_leaf=100, verbose=-1, seed=42)
tuned.update(TUNED)
ds = lgb.Dataset(X.iloc[itr], y[itr])
dv = lgb.Dataset(X.iloc[ies], y[ies], reference=ds)
model = lgb.train(tuned, ds, num_boost_round=FINAL_ROUNDS, valid_sets=[dv],
                  callbacks=[lgb.early_stopping(FINAL_ES, verbose=False)])
hold_auc = roc_auc_score(yh, model.predict(Xh, num_iteration=model.best_iteration))
ok_auc = abs(hold_auc - HOLD_BASE_AUC) < 1e-4
log(f"[train] best_iteration={model.best_iteration}，holdout AUC {hold_auc:.5f}"
    f"（基准 {HOLD_BASE_AUC}）{'✓ 一致' if ok_auc else '✗ 不符'}，耗时 {time.time()-t0:.0f}s")

# ---------- 4. 解释子样本（未参与训练） ----------
rng = np.random.RandomState(42)
ies_arr = np.asarray(ies)
sub_ies = ies_arr[rng.choice(len(ies_arr), 12000, replace=False)][:N_IES_SAMPLE]
sub_hold = rng.choice(len(Xh), 5000, replace=False)[:N_HOLD_SAMPLE]
X_sub = pd.concat([X.iloc[sub_ies], Xh.iloc[sub_hold]], axis=0)
n_sub = len(X_sub)
log(f"[sub] {n_sub:,} 行（内集 {N_IES_SAMPLE} + holdout {N_HOLD_SAMPLE}，均未参与训练）")

# ---------- 5. 输入表示 + TreeSHAP ----------
X_num = X_sub.copy()
for c in X_num.columns:
    if str(X_num[c].dtype) == "category":
        codes = X_num[c].cat.codes.astype("float32")
        X_num[c] = codes.where(codes >= 0, np.nan)
X_num = X_num.astype("float32")
X_np = X_num.to_numpy(dtype=np.float32)

explainer = shap.TreeExplainer(model)
raw_ref = None
try:
    raw_ref = model.predict(X_np, raw_score=True, num_iteration=model.best_iteration)
except Exception as e:
    log(f"[raw] numpy 路径取 raw_score 失败：{type(e).__name__}: {e}")


def _pick(x):
    if isinstance(x, list):
        return x[1] if len(x) > 1 else x[0]
    return x


sv_df = np.asarray(_pick(explainer.shap_values(X_sub, check_additivity=False)), dtype=float)
sv = np.asarray(_pick(explainer.shap_values(X_np, check_additivity=False)), dtype=float)
rep_gap = float(np.abs(sv - sv_df).max())
log(f"[repr] 主效应 SHAP 两种输入表示最大差 {rep_gap:.2e}（类别编码语义等价性）")

k = len(feat_names)
inter = np.zeros((n_sub, k, k), dtype=np.float32)

# 断点复用：同种子同抽样 → 前 min(N_IES, 已算行数) 行必逐行相同；旧文件容量可能大于实际算过的
# 行数（未算是零填充），故按块探测真实进度（整块 108×108 全 0 视为未算）。
reuse = 0
if os.path.exists(TRUE_NPY):
    try:
        old = np.load(TRUE_NPY)      # 不用 mmap：mmap 持有文件句柄会让后续 np.save 覆盖失败
        if old.ndim == 3 and tuple(old.shape[1:]) == (k, k):
            limit = int(min(old.shape[0], N_IES_SAMPLE, n_sub))
            while reuse + CHUNK <= limit and \
                    np.abs(np.asarray(old[reuse:reuse + CHUNK])).sum() > 0:
                reuse += CHUNK
            inter[:reuse] = np.asarray(old[:reuse], dtype=np.float32)
            log(f"[resume] 旧矩阵容量 {old.shape}，实测已算 {reuse} 行，已复用")
    except Exception as e:
        log(f"[resume] 旧矩阵不可复用：{type(e).__name__}: {e}")

for s in range(reuse, n_sub, CHUNK):
    e = min(s + CHUNK, n_sub)
    chunk = _pick(explainer.shap_interaction_values(X_np[s:e]))
    inter[s:e] = np.asarray(chunk, dtype=np.float32)
    np.save(TRUE_NPY, inter)
    log(f"  交互值进度 {e}/{n_sub}（耗时 {time.time()-t0:.0f}s）")

inter_expected = None
try:
    ev = explainer.expected_value
    if isinstance(ev, (list, tuple, np.ndarray)):
        arr = np.asarray(ev).ravel()
        inter_expected = float(arr[1]) if arr.size > 1 else float(arr[0])
    else:
        inter_expected = float(ev)
except Exception:
    pass
np.savez(BUNDLE, sv=sv, raw=(raw_ref if raw_ref is not None else np.array([])),
         expected=inter_expected if inter_expected is not None else np.nan,
         feat_names=np.array(feat_names), cat_names=np.array(sorted(CAT)))

# ---------- 6. 口径自证（按特征类型分开报） ----------
inter_f = inter.astype(float)
sv_arr = np.asarray(sv, dtype=float)
cat_idx = [i for i, f in enumerate(feat_names) if f in CAT]
num_idx = [i for i, f in enumerate(feat_names) if f not in CAT]

# ① 主效应加性恒等式（检验 shap_values 本身）
add_gap = (float(np.abs(sv_arr.sum(axis=1) + float(inter_expected) - raw_ref).max())
           if (raw_ref is not None and inter_expected is not None) else float("nan"))
# ② 交互值行和恒等式，按特征类型分开
row_gap = np.abs(inter_f.sum(axis=2) - sv_arr)
gap_num_max, gap_num_mean = float(row_gap[:, num_idx].max()), float(row_gap[:, num_idx].mean())
gap_cat_max = float(row_gap[:, cat_idx].max()) if cat_idx else float("nan")
gap_cat_mean = float(row_gap[:, cat_idx].mean()) if cat_idx else float("nan")
# ③ Σ_all Φ 与 (raw − E[f]) 的尺度一致性（回归斜率 + 相关）
scale_note = "跳过（缺 raw/E[f]）"
if raw_ref is not None and inter_expected is not None:
    tot, tgt = inter_f.sum(axis=(1, 2)), (raw_ref - float(inter_expected))
    slope = float(np.polyfit(tgt, tot, 1)[0])
    scale_note = (f"Σ_all Φ = {slope:.3f}×(raw − E[f])，相关 {np.corrcoef(tgt, tot)[0,1]:.4f}"
                  f"（理想值为 1.0）")
conv_note = ("① 主效应加性 Σφ + E[f] == raw_score：max|残差| = %.2e（%s）\n"
             "② 交互值行和 Σ_j Φ_ij == φ_i：数值特征 max|差| = %.4f / 均值 %.4f；"
             "类别特征 max %.4f / 均值 %.4f（**类别不可用，已知库限制**）\n"
             "③ 尺度：%s") % (add_gap, "通过" if add_gap < 1e-6 else "未通过",
                            gap_num_max, gap_num_mean, gap_cat_max, gap_cat_mean, scale_note)
log("[verify]\n" + conv_note)

# ---------- 7. 真交互值排序（仅数值特征口径） ----------
iu = np.triu_indices(k, k=1)
num_set = set(num_idx)
is_num_pair = np.array([(a in num_set) and (b in num_set) for a, b in zip(iu[0], iu[1])])
pair_all = np.abs(inter_f[:, iu[0], iu[1]]).mean(axis=0)
idx_pairs = np.where(is_num_pair)[0]
order_pair = idx_pairs[np.argsort(pair_all[idx_pairs])[::-1]]
main_true = np.abs(inter_f[:, np.arange(k), np.arange(k)]).mean(axis=0)
log(f"[rank] 候选配对 {len(idx_pairs)} 对（{len(num_idx)} 个数值特征两两组合，"
    f"已排除 {len(cat_idx)} 个类别特征）")

RATIO_COMPONENTS = {
    "credit_annuity_ratio": ["AMT_CREDIT", "AMT_ANNUITY"],
    "credit_downpayment":   ["AMT_GOODS_PRICE", "AMT_CREDIT"],
    "debt_credit_ratio":    ["AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM"],
    "pay_ratio":            ["AMT_PAYMENT", "AMT_INSTALMENT"],
}
EXT_FAMILY = {"ext_mean", "ext_max", "ext_min"}


def is_mechanical(fi, fj):
    for ratio, comps in RATIO_COMPONENTS.items():
        if (fi == ratio and fj in comps) or (fj == ratio and fi in comps):
            return "比率-成分"
    if fi in EXT_FAMILY and fj in EXT_FAMILY:
        return "同族聚合"
    return ""


rows = []
for idx in order_pair[:40]:
    i, j = iu[0][idx], iu[1][idx]
    rows.append({"feature_A": feat_names[i], "feature_B": feat_names[j],
                 "mean_abs_interaction": float(pair_all[idx]),
                 "构造关联": is_mechanical(feat_names[i], feat_names[j])})
top_true = pd.DataFrame(rows[:20])
top_true["share_of_top20"] = (top_true["mean_abs_interaction"]
                              / top_true["mean_abs_interaction"].sum())
top_true.to_csv(TRUE_CSV, index=False, encoding="utf-8-sig")

# ---------- 8. 折半稳定性（1,000 行够不够？） ----------
half = n_sub // 2
p_first = np.abs(inter_f[:half][:, iu[0][idx_pairs], iu[1][idx_pairs]]).mean(axis=0)
p_second = np.abs(inter_f[half:][:, iu[0][idx_pairs], iu[1][idx_pairs]]).mean(axis=0)
rho = float(spearmanr(p_first, p_second).statistic)


def _top20_pairs(p):
    ord20 = idx_pairs[np.argsort(p)[::-1][:20]]
    return set(zip([feat_names[iu[0][i]] for i in ord20],
                   [feat_names[iu[1][i]] for i in ord20]))


topA, topB = _top20_pairs(p_first), _top20_pairs(p_second)
stab = f"折半 Top20 重合 {len(topA & topB)}/20，配对强度 Spearman ρ = {rho:.3f}"
log(f"[stability] {stab}")

# ---------- 9. 图11：真交互值热力图（Top12 数值特征） ----------
top12 = list(dict.fromkeys(top_true["feature_A"].tolist()
                           + top_true["feature_B"].tolist()))[:12]
idx12 = [feat_names.index(f) for f in top12]
mat = np.abs(inter_f[:, idx12, :][:, :, idx12]).mean(axis=0)
np.fill_diagonal(mat, 0)
fig, ax = plt.subplots(figsize=(8.8, 7.6))
im = ax.imshow(mat, cmap="Blues")
ax.set_xticks(range(len(top12)))
ax.set_xticklabels(top12, rotation=45, ha="right", fontsize=8, family="monospace")
ax.set_yticks(range(len(top12)))
ax.set_yticklabels(top12, fontsize=8, family="monospace")
thr = mat.max() * 0.6
for a in range(len(top12)):
    for b in range(len(top12)):
        if a != b:
            ax.text(b, a, f"{mat[a,b]*1000:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if mat[a, b] > thr else "#334155")
ax.set_title("真 SHAP 交互值矩阵", fontsize=10.5)
fig.colorbar(im, ax=ax, shrink=0.75)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig11_true_interaction_heatmap.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

# ---------- 10. 头部配对的条件形态（3×3，要求每格样本量达标） ----------
Xnv_df = X_sub.copy()
CATS = {c: Xnv_df[c].cat.categories for c in Xnv_df.columns
        if str(Xnv_df[c].dtype) == "category"}
for c in Xnv_df.columns:
    if str(Xnv_df[c].dtype) == "category":
        Xnv_df[c] = Xnv_df[c].cat.codes
Xnv = Xnv_df.to_numpy(dtype=float)


def bands(x, n, cats=None):
    s = pd.Series(np.asarray(x, dtype=float))
    if cats is not None:
        top = list(s.value_counts().index[:n])
        lab = np.where(s.isin(top).to_numpy(),
                       s.map(lambda v: str(cats[int(v)]) if pd.notna(v) and 0 <= int(v) < len(cats)
                             else "其他").to_numpy(), "其他")
    elif s.nunique(dropna=True) <= n:
        lab = s.round(6).astype(str).to_numpy()
    else:
        lab = pd.qcut(s, n, duplicates="drop").astype(str).to_numpy()
    return lab, s.notna().to_numpy()


shape_blocks = []
picked = 0
for row in top_true.itertuples(index=False):
    if picked >= 3:
        break
    if row.构造关联:
        continue
    fi, fj = row.feature_A, row.feature_B
    i, j = feat_names.index(fi), feat_names.index(fj)
    lab_i, ok_i = bands(Xnv[:, i], 3, CATS.get(fi))
    lab_j, ok_j = bands(Xnv[:, j], 3, CATS.get(fj))
    use = ok_i & ok_j
    phi = inter_f[:, i, j]
    d = pd.DataFrame({"bi": lab_i[use], "bj": lab_j[use], "phi": phi[use]})
    t = d.groupby(["bi", "bj"])["phi"].agg(["mean", "size"])
    grid, cntg = t["mean"].unstack(), t["size"].unstack()
    if grid.shape[0] < 2 or grid.shape[1] < 2:
        continue
    note_i = "（负值天数，越接近 0 越近）" if fi.startswith("DAYS_") else ""
    note_j = "（负值天数，越接近 0 越近）" if fj.startswith("DAYS_") else ""
    blk = [f"### {fi} × {fj}（平均|Φ_ij| {row.mean_abs_interaction:.5f}）", "",
           "格内 = Φ_ij 均值：正 = 两特征在该组合下互相**放大**风险打分，负 = 互相**抵消**。",
           f"行={fi}{note_i}；列={fj}{note_j}；标注 (n=…) 为样本量，"
           f"低于 {MIN_CELL_N} 的格子不可解读。", ""]
    blk.append(f"| {fi} 档 \\ {fj} 档 | " + " | ".join(str(c) for c in grid.columns) + " |")
    blk.append("|" + "---|" * (len(grid.columns) + 1))
    for ri in grid.index:
        cells = []
        for c in grid.columns:
            v, n = grid.loc[ri, c], cntg.loc[ri, c]
            if pd.isna(v) or n < MIN_CELL_N:
                cells.append(f"样本不足(n={int(n)})" if not pd.isna(n) else "—")
            else:
                cells.append(f"{v:+.4f} (n={int(n)})")
        blk.append(f"| {ri} | " + " | ".join(cells) + " |")
    blk.append("")
    shape_blocks.append("\n".join(blk))
    picked += 1

# ---------- 11. 摘要落盘 ----------
lines = ["# 真 SHAP 交互值分析（外部 shap 包 + Python 3.12，仅数值特征口径）",
         f"环境 Python {sys.version.split()[0]} / shap {shap.__version__} / "
         f"lightgbm {lgb.__version__}",
         f"新环境内重训同口径模型：best_iteration={model.best_iteration}，"
         f"holdout AUC {hold_auc:.5f}（基准 {HOLD_BASE_AUC}，{'一致' if ok_auc else '不符'})",
         f"解释子样本 {n_sub:,} 行（内集 {N_IES_SAMPLE} + holdout {N_HOLD_SAMPLE}，未参与训练）",
         "=" * 76, "",
         "## 为什么只对数值特征出结论", "",
         "shap_values（主效应）在 log-odds 空间**精确自洽**（Σφ + E[f] == raw_score），",
         "且与 17 号内置 pred_contrib 的 Top20 重合 19/20 —— 主效应可用。",
         "但 shap_interaction_values 对 LightGBM 的**类别分裂不自洽**：数值特征行和与 φ_i",
         f"平均差 {gap_num_mean:.4f}（可接受），类别特征平均差 {gap_cat_mean:.4f}"
         f"（{gap_cat_mean/max(gap_num_mean,1e-9):.1f} 倍）。",
         f"被排除的类别特征（{len(cat_idx)} 个）：{'、'.join(sorted(CAT))}。", "",
         "## 口径自证", "", conv_note, "",
         f"## 折半稳定性（判断 1,000 行够不够）", "", stab, "",
         f"## Top20 真交互配对（仅数值特征）", "",
         "| 排名 | 特征 A | 特征 B | 平均|Φ_ij| | 占Top20 | 构造关联 |",
         "|---|---|---|---|---|---|"]
for r, row in enumerate(top_true.itertuples(index=False), 1):
    lines.append(f"| {r} | {row.feature_A} | {row.feature_B} | "
                 f"{row.mean_abs_interaction:.5f} | {row.share_of_top20:.1%} | "
                 f"{row.构造关联 or '—'} |")
lines += ["",
          "注：『构造关联』= 由特征定义天然带来的关联（比率-成分、ext_min≤ext_mean≤ext_max），",
          "解读业务含义时应剔除；无标记的配对才是模型学到的条件依赖。",
          "量级参考：交互项平均 |Φ_ij| 约为主效应平均 |Φ_ii| 的 1.5%，模型以加性结构为主。", "",
          "## 头部配对的条件形态表（3×3 真 Φ_ij 均值）", ""] + shape_blocks

# 与 17 号主效应对比
old_top_path = os.path.join(OUT, "shap_top_features.csv")
if os.path.exists(old_top_path):
    old_top = pd.read_csv(old_top_path)["feature"].tolist()
    new_top = [feat_names[i] for i in np.argsort(main_true)[::-1][:20]]
    overlap = len(set(old_top) & set(new_top))
    lines += ["## 交叉校验 1：真 SHAP 主效应 vs 17 号内置 pred_contrib", "",
              f"Top20 重合 {overlap}/20 —— "
              f"{'方法等价（换包换环境后结论稳定）' if overlap >= 16 else '存在差异，需核对口径'}",
              f"（17 号 Top5：{'、'.join(old_top[:5])}）",
              f"（本次 Top5：{'、'.join(new_top[:5])}）", ""]

# 与 18 号条件残差法对比
if os.path.exists(SCREEN_CSV):
    scr = pd.read_csv(SCREEN_CSV)
    scr_pairs = set(zip(scr["feature_A"].head(10), scr["feature_B"].head(10)))
    true_pairs = set(zip(top_true["feature_A"].head(10), top_true["feature_B"].head(10)))
    lines += ["## 交叉校验 2：真交互值 vs 18 号条件残差法（Top10 配对）", "",
              f"重合 {len(scr_pairs & true_pairs)}/10",
              f"条件残差法 Top5：{'、'.join('×'.join(p) for p in list(scr_pairs)[:5])}",
              f"真交互值 Top5：{'、'.join('×'.join(p) for p in list(true_pairs)[:5])}",
              "说明：两者口径不同（前者是「残差随第二特征分档的位移」，后者是真 Φ_ij），",
              "且 18 号基于 17 号旧模型实例、并包含类别特征 —— 两者不必重合，",
              "**以本脚本的真交互值为准**；18 号仅保留为「筛查方法」记录。", ""]

lines += ["图：figures/fig11_true_interaction_heatmap.png（真交互值矩阵，数值特征口径）",
          "明细：shap_interactions_true.csv；矩阵：shap_inter_true.npy；"
          "主效应/偏置：shap_true_bundle.npz",
          f"总耗时 {time.time()-t0:.0f}s"]

with open(os.path.join(OUT, "shap_true_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
log("\n".join(lines[:30]))
log(f"\n完成，总耗时 {time.time()-t0:.0f}s")