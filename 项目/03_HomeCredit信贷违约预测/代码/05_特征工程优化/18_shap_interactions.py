# -*- coding: utf-8 -*-
# =============================================================================
# 18 SHAP 交互筛查：把 17 号只到"相关性代理"级别的交互线索做成可解释的交互结论
#
# 【已被 19 号取代，本脚本仅保留为"方法记录"——不要再引用它的结论】
#   19 号在 Python 3.12 + 外部 shap 0.54.1 上算出了**真正的 Φ_ij 交互值矩阵**，实测：
#     ① 本脚本的 Top10 配对与真交互值 Top10 **重合 0/10** → 条件残差位移只是"筛查指标"，
#        不能代表交互强度；
#     ② 本脚本排名最高的两对都涉及**类别特征**（CODE_GENDER×DAYS_ID_PUBLISH /
#        CODE_GENDER×ORGANIZATION_TYPE），而真交互值口径下 shap 对 LightGBM 类别分裂
#        **不自洽**（数值特征自洽度差 0.0034 vs 类别特征 0.0375），这两条结论已撤下。
#   保留原因：作为"近似方法的失效记录"（相关性代理≠交互、残差位移≠Φ_ij），
#   评审若被问"你怎么逐步收敛到正确方法"时是现成素材。
#
# 【为什么不是"真交互值"】原计划用 LightGBM 原生 pred_interact=True 算 SHAP 交互值矩阵，
#   实测不成立：LightGBM 4.6.0 的 Booster.predict() 报 `[Warning] Unknown parameter:
#   pred_interact` ——该参数不存在，LightGBM 官方不提供交互值分解（推荐 shap 包，而 shap
#   依赖 numba，本机 Python 3.14 无可用版本）。故改用**主效应 SHAP 的条件残差法**。
#
# 【方法】全部基于 17 号落盘的真实主效应 SHAP 值（17,000 行，未参与训练）：
#   ① 残差化：把 x_i 切档，各档 SHAP_i 均值 = "x_i 自身的依赖曲线"；
#      残差 r_i = SHAP_i − E[SHAP_i | x_i 档]，抹掉单调共动（如 ext_mean 与 ext_min 同向），
#      只留"x_i 自身解释不了的部分"。
#   ② 筛查：把 r_i 按第二个特征 x_j 分档，取各档均值的**极差**；极差越大说明 x_j 会
#      系统性改变 x_i 的影响力 = 存在条件依赖（交互）。双向取大者。
#   ③ 噪声基线：把 x_j 标签**随机打乱**后重算同一指标，得到"假位移"分布作为噪声参照
#      （同项目既有的噪声带纪律）。
#   ④ 稳健性：分档最小样本量 MIN_BAND_N=100（首版无此约束时排名被 n=1 极值档主导，
#      属方法论缺陷，已修正）；**名义型类别特征按真实类目分组（Top-N 类目 + 其他），
#      不按编码值分位切**（码值顺序无业务含义，是首版的第二处缺陷，已修正）。
#   ⑤ 形态确认：头部非构造关联对输出 3×3 残差表（行=x_i 档、列=x_j 档），
#      直接看出交互的形状与方向。
#
# 数据来源（17 号落盘、已验证归属最终 holdout 协议模型）：
#   output/shap_values.npy（主效应 SHAP）、output/shap_X.pkl（同序特征矩阵）
# 产出：output/figures/fig10_shap_interaction_heatmap.png
#       output/shap_interactions.csv / shap_interactions_summary.txt
# 运行：python 18_shap_interactions.py   （约 10~30 秒，纯读盘计算，不重训模型）
# =============================================================================
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------- 0. 路径 / 字体 / 常量 ----------
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
OUT = os.path.join(_root, "output")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N_CAND = 20          # 候选特征数（按平均|SHAP|取 Top20）
N_TOP_REPORT = 10    # 报告前 10 对
N_SHAPE_TABLES = 3   # 输出 3 张 3×3 形态表
MIN_BAND_N = 100     # 分档最小样本量（防小样本极值主导排名）
SEED = 42

RATIO_COMPONENTS = {                       # 比率特征与其分子/分母成分
    "credit_annuity_ratio": ["AMT_CREDIT", "AMT_ANNUITY"],
    "credit_downpayment":   ["AMT_GOODS_PRICE", "AMT_CREDIT"],
    "debt_credit_ratio":    ["AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM"],
    "pay_ratio":            ["AMT_PAYMENT", "AMT_INSTALMENT"],
}
EXT_FAMILY = {"ext_mean", "ext_max", "ext_min"}   # ext_min ≤ ext_mean ≤ ext_max 为数学必然


def is_mechanical(fi, fj):
    """构造关联对判定：比率-成分对 / 外部评分聚合族内部。"""
    for ratio, comps in RATIO_COMPONENTS.items():
        if (fi == ratio and fj in comps) or (fj == ratio and fi in comps):
            return "比率-成分"
    if fi in EXT_FAMILY and fj in EXT_FAMILY:
        return "同族聚合(min≤mean≤max)"
    return ""


def label_bands(x, n, cats=None):
    """切 n 档，返回 (标签数组, 有效掩码)。
    类别特征（传入 cats=类目名列表）：按真实类目名分组（取出现最多的 n 个类目，其余归"其他"）；
    数值特征：按分位切。缺失值不参与分组。"""
    s = pd.Series(np.asarray(x, dtype=float))
    ok = s.notna().to_numpy()
    if cats is not None:
        top = list(s.value_counts().index[:n])
        vals = np.where(s.isin(top).to_numpy(), s.to_numpy(), np.nan)

        def _nm(v):
            if pd.isna(v):
                return "其他"
            iv = int(v)
            return str(cats[iv]) if 0 <= iv < len(cats) else f"代码{iv}"
        lab = pd.Series(vals).map(_nm)
    elif s.nunique(dropna=True) <= n:
        lab = s.round(6).astype(str)
    else:
        lab = pd.qcut(s, n, duplicates="drop").astype(str)
    return lab.to_numpy(), ok


def residualize(shap_i, x_i, cats, n_bins=10):
    """返回 (残差数组, 有效掩码)：残差 = SHAP_i − E[SHAP_i | x_i 档]。"""
    lab, ok = label_bands(x_i, n_bins, cats)
    d = pd.DataFrame({"lab": lab[ok], "s": np.asarray(shap_i)[ok]})
    g = d.groupby("lab")["s"].agg(["mean", "size"])
    g = g[g["size"] >= MIN_BAND_N]                  # 小档剔除，防极值主导
    d = d[d["lab"].isin(g.index)]
    res = pd.Series(np.nan, index=range(len(shap_i)), dtype=float)
    res.loc[d.index] = d["s"].to_numpy() - g.loc[d["lab"].to_numpy(), "mean"].to_numpy()
    return res.to_numpy(), res.notna().to_numpy()


def spread_by(res, mask, x_j, cats_j, n_bins=3):
    """残差按 x_j 分档后的各档均值极差（仅用样本量达标的档）。"""
    lab, ok = label_bands(x_j, n_bins, cats_j)
    use = mask & ok
    d = pd.DataFrame({"lab": lab[use], "r": res[use]})
    g = d.groupby("lab")["r"].agg(["mean", "size"])
    g = g[g["size"] >= MIN_BAND_N]
    if len(g) < 2:
        return 0.0, g
    return float(g["mean"].max() - g["mean"].min()), g


# ---------- 1. 读入 17 号落盘的主效应 SHAP 值 ----------
shap_vals = np.load(os.path.join(OUT, "shap_values.npy"))
X_df = pd.read_pickle(os.path.join(OUT, "shap_X.pkl"))
feat_names = X_df.columns.tolist()
n_rows = len(X_df)
assert shap_vals.shape == (n_rows, len(feat_names)), "SHAP 值与特征矩阵形状不匹配"

CAT = {c for c in X_df.columns if str(X_df[c].dtype) == "category"}
CATS = {c: X_df[c].cat.categories for c in CAT}      # 编码 → 真实类目名（表格可读性）
Xnv_df = X_df.copy()
for c in Xnv_df.columns:
    if c in CAT:
        Xnv_df[c] = Xnv_df[c].cat.codes              # 类别列转编码，缺失为 -1
Xnv = Xnv_df.to_numpy(dtype=float)

mean_abs = np.abs(shap_vals).mean(axis=0)
shap_std = shap_vals.std(axis=0)
cand = np.argsort(mean_abs)[::-1][:N_CAND]
nm = lambda i: feat_names[i]
print(f"[载入] {n_rows:,} 行 × {len(feat_names)} 特征（其中类别特征 {len(CAT)} 个）")
print(f"[候选] {'、'.join(nm(i) for i in cand)}")

# ---------- 2. 预计算候选特征的残差（每个特征只算一次） ----------
res_cache, mask_cache = {}, {}
for i in cand:
    res_cache[i], mask_cache[i] = residualize(shap_vals[:, i], Xnv[:, i], CATS.get(nm(i)))

# ---------- 3. 真实配对指标 + 打乱对照 ----------
rng = np.random.RandomState(SEED)
pair_rows, null_vals = [], []
for a in range(len(cand)):
    for b in range(a + 1, len(cand)):
        i, j = cand[a], cand[b]
        sp_ij, _ = spread_by(res_cache[i], mask_cache[i], Xnv[:, j], CATS.get(nm(j)))
        sp_ji, _ = spread_by(res_cache[j], mask_cache[j], Xnv[:, i], CATS.get(nm(i)))
        proxy, d1, d2 = (sp_ij, i, j) if sp_ij >= sp_ji else (sp_ji, j, i)
        # 打乱对照：把 x_j 标签随机打乱后重算（破坏真实关联，只留采样噪声）
        sp_ij_n, _ = spread_by(res_cache[i], mask_cache[i], rng.permutation(Xnv[:, j]),
                               CATS.get(nm(j)))
        sp_ji_n, _ = spread_by(res_cache[j], mask_cache[j], rng.permutation(Xnv[:, i]),
                               CATS.get(nm(i)))
        null_vals.append(max(sp_ij_n, sp_ji_n))
        pair_rows.append({
            "feature_A": nm(d1), "feature_B": nm(d2),
            "残差位移": proxy,
            "归一化位移": proxy / max(shap_std[d1], 1e-9),
            "构造关联": is_mechanical(nm(d1), nm(d2)),
        })

pairs = pd.DataFrame(pair_rows)
pairs["打乱对照位移"] = null_vals
pairs["背景倍数"] = pairs["残差位移"] / np.maximum(pairs["打乱对照位移"], 1e-9)
# 先按"真实位移 ÷ 自身打乱对照"的倍数排序（做了配对级噪声归一，比裸位移更公平），
# 再以残差位移作次级排序，避免把量级过小的对排到前面
pairs = pairs.sort_values(["背景倍数", "残差位移"], ascending=False)
pairs.to_csv(os.path.join(OUT, "shap_interactions.csv"), index=False,
             encoding="utf-8-sig")

noise_med = float(np.median(null_vals))
noise_q90 = float(np.percentile(null_vals, 90))
print(f"[噪声基线] 打乱标签后的假位移：中位 {noise_med:.4f}、90 分位 {noise_q90:.4f}；"
      f"真实配对最高 {pairs['残差位移'].iloc[0]:.4f}")
print(f"[最强配对] {pairs['feature_A'].iloc[0]} × {pairs['feature_B'].iloc[0]}"
      f"（背景倍数 {pairs['背景倍数'].iloc[0]:.1f}×）")

# ---------- 4. 图10：Top12 特征的交互筛查矩阵 ----------
top12 = [nm(i) for i in cand[:12]]
mat = np.zeros((len(top12), len(top12)))
for row in pairs.itertuples(index=False):
    if row.feature_A in top12 and row.feature_B in top12:
        a, b = top12.index(row.feature_A), top12.index(row.feature_B)
        mat[a, b] = mat[b, a] = row.残差位移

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
            ax.text(b, a, f"{mat[a,b]:.3f}", ha="center", va="center", fontsize=6.5,
                    color="white" if mat[a, b] > thr else "#334155")
ax.set_title(f"Top12 特征的交互筛查指标（残差位移，{n_rows:,} 行未训练样本）\n"
             f"打乱对照噪声中位 {noise_med:.3f} —— 越亮 = 两特征联合作用越强",
             fontsize=10.5)
fig.colorbar(im, ax=ax, shrink=0.75, label="残差位移（log-odds）")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig10_shap_interaction_heatmap.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

# ---------- 5. 头部非构造关联对的 3×3 残差形态表 ----------
def band_note(name):
    """给 DAYS_* 类特征补方向说明，方便阅读区间。"""
    return "（负值天数，越接近 0 越近）" if name.startswith("DAYS_") else ""


shape_blocks = []
picked = 0
for row in pairs.itertuples(index=False):
    if picked >= N_SHAPE_TABLES:
        break
    if row.构造关联:
        continue
    fi, fj = row.feature_A, row.feature_B
    i, j = feat_names.index(fi), feat_names.index(fj)
    res_i, m_i = res_cache[i], mask_cache[i]
    lab_i, ok_i = label_bands(Xnv[:, i], 3, CATS.get(fi))
    lab_j, ok_j = label_bands(Xnv[:, j], 3, CATS.get(fj))
    use = m_i & ok_i & ok_j
    d = pd.DataFrame({"bi": lab_i[use], "bj": lab_j[use], "r": res_i[use]})
    tbl = d.groupby(["bi", "bj"])["r"].agg(["mean", "size"])
    grid, cnt = tbl["mean"].unstack(), tbl["size"].unstack()

    def _key(label, labels, raw):        # 按各档内原始数值均值排序，避免字符串排序错位
        m = labels == label
        return float(np.nanmean(raw[m])) if m.any() else np.inf
    row_order = sorted(grid.index, key=lambda v: _key(v, lab_i[use], Xnv[use, i]))
    col_order = sorted(grid.columns, key=lambda v: _key(v, lab_j[use], Xnv[use, j]))
    grid, cnt = grid.loc[row_order, col_order], cnt.loc[row_order, col_order]
    if grid.shape[0] < 2 or grid.shape[1] < 2:
        continue

    blk = [f"### {fi} × {fj}（残差位移 {row.残差位移:.4f}，打乱对照 "
           f"{row.打乱对照位移:.4f}，背景倍数 {row.背景倍数:.1f}×）", "",
           f"格内 = {fi} 的 SHAP 残差均值（已扣除 {fi} 自身单调贡献，单位 log-odds）。",
           f"同一行内跨列的变化 = {fj} 对 {fi} 影响力的条件调节；空白 = 该格样本不足。",
           f"行={fi}{band_note(fi)}；列={fj}{band_note(fj)}。", ""]
    blk.append(f"| {fi} 档 \\ {fj} 档 | " + " | ".join(str(c) for c in grid.columns) + " |")
    blk.append("|" + "---|" * (len(grid.columns) + 1))
    for idx_row in grid.index:
        cells = []
        for c in grid.columns:
            v, n = grid.loc[idx_row, c], cnt.loc[idx_row, c]
            cells.append("—" if pd.isna(v) else f"{v:+.3f} (n={int(n)})")
        blk.append(f"| {idx_row} | " + " | ".join(cells) + " |")
    blk.append("")
    shape_blocks.append("\n".join(blk))
    picked += 1

# ---------- 6. 文本摘要落盘 ----------
lines = ["# SHAP 交互筛查（最终模型 = holdout 协议，17 号落盘的 108 维主效应 SHAP）",
         f"样本 {n_rows:,} 行（均未参与训练）；候选 Top{N_CAND} 特征两两配对共 "
         f"{len(pairs)} 对；分档最小样本量 {MIN_BAND_N}",
         "=" * 76, "",
         "## 方法（为什么不是『交互值矩阵』）", "",
         "LightGBM 不提供 SHAP 交互值分解（predict 无 pred_interact 参数，实测报"
         " Unknown parameter）；",
         "shap 包依赖 numba，本机 Python 3.14 无可用版本。故改用条件残差法：",
         "先扣掉每个特征被自身依赖解释的部分，再把残差按第二个特征分档看系统性位移。",
         "类别特征按真实类目分组（Top-N 类目 + 其他），不按编码值分位切。", "",
         "## 噪声基线（把标签打乱后的『假位移』）", "",
         f"打乱对照：中位 {noise_med:.4f}、90 分位 {noise_q90:.4f}（log-odds）；"
         f"真实配对最高 {pairs['残差位移'].iloc[0]:.4f}。",
         f"参照：Top1 主效应 ext_mean 的平均|SHAP| = {mean_abs[cand[0]]:.4f} —— "
         f"交互量级明显小于主效应，模型以加性结构为主。", "",
         f"## Top{N_TOP_REPORT} 交互配对", "",
         "| 排名 | 特征 A | 特征 B | 残差位移 | 打乱对照 | 背景倍数 | 构造关联 |",
         "|---|---|---|---|---|---|---|"]
for r, row in enumerate(pairs.head(N_TOP_REPORT).itertuples(index=False), 1):
    lines.append(f"| {r} | {row.feature_A} | {row.feature_B} | {row.残差位移:.4f} | "
                 f"{row.打乱对照位移:.4f} | {row.背景倍数:.1f}× | {row.构造关联 or '—'} |")
lines += ["",
          "注：『背景倍数』= 真实位移 ÷ 打乱标签后的假位移；『构造关联』= 由特征定义天然",
          "带来的关联（比率-成分、ext_min≤ext_mean≤ext_max），解读业务含义时应剔除。", "",
          "## 头部配对的条件依赖形态表（3×3）", ""] + shape_blocks + [
          "图：figures/fig10_shap_interaction_heatmap.png（Top12 筛查矩阵）",
          "明细：shap_interactions.csv（190 对全量指标与打乱对照）", ""]

with open(os.path.join(OUT, "shap_interactions_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\n".join(lines[:18]))
print(f"\n完成：Top{N_TOP_REPORT} 见 shap_interactions.csv，形态表见 shap_interactions_summary.txt")
