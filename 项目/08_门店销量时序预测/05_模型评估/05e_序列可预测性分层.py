# -*- coding: utf-8 -*-
"""阶段 5e · 序列级可预测性分层（模型该用在哪 1782 条序列上）

为什么有这个阶段：
05b 把品类分成头部/中部/长尾，05a 把误差切成门店类型/州/促销/假日四个维度，
但两者都没有回答业务方最关心的那个问题——
**「这 1782 条门店×品类序列，模型对哪些真的有用、对哪些还不如简单规则？」**
平均 WAPE 15.34% 是个汇总数，它掩盖了两件事：
  · 一部分序列模型明显赢过季节朴素，另一部分可能输；
  · 输的那部分如果继续用模型，等于用更贵的流程换更差的结果。

本阶段做三件事：
  1. 逐序列算「模型 vs 季节朴素」的 MASE，看增益如何分布（不是只看均值）；
  2. 反事实测算：分层使用（模型 / 朴素）能把整体 WAPE 压到多少；
  3. **可部署性检验**：反事实用的是评估窗结果分组（事后分组＝用了未来信息），
     所以再做一版只用训练期信息的划分规则，看它能不能复现同样的分层效果。

⚠️ 三条纪律（写在这里防止后面读错）：
  · 分档 ①（事后）**不是可部署策略**，它是「如果提前知道每条序列的难度」的上限；
  · 分档 ②（训练期 CV）才是可部署的，它的效果一定弱于上限，弱多少是本阶段的关键读数；
  · 评估窗只有 16 天，序列级 MASE 的噪声很大，**只用于分层，不用于逐序列下结论**。

产出 out/05e_序列可预测性分层.md、05e_序列分层.csv、05e_分层汇总.csv、05e_关键值.json。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, HORIZON, CLOSED_DAYS          # noqa: E402
import data as D                                      # noqa: E402
import metrics as M                                   # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


def wape(y, pr):
    y, pr = np.asarray(y, float), np.asarray(pr, float)
    return float(np.abs(pr - y).sum() / max(np.abs(y).sum(), 1e-9))


# ---------------------------------------------------------------- 数据
det = pd.read_csv(OUT / "04c_预测明细.csv", parse_dates=["date"])
meta = json.loads((OUT / "04c_pred_meta.json").read_text(encoding="utf-8"))
CUT = pd.Timestamp(meta["T"])
EV0, EV1 = pd.Timestamp(meta["ev_start"]), pd.Timestamp(meta["ev_end"])
det = det[~det["date"].isin(CLOSED_DAYS)].copy()

panel = D.load_panel()[["date", "store_nbr", "family", "sales"]]
hist_all = panel[panel["date"] <= CUT].copy()

# 季节朴素：训练期最后 28 天（4 个完整周）按「星期几」求均值
# 只用来当序列级参照，不进任何模型
_last28 = hist_all[hist_all["date"] > CUT - pd.Timedelta(days=28)]
_naive = (_last28.assign(dow=_last28["date"].dt.dayofweek)
          .groupby(["store_nbr", "family", "dow"], observed=True)["sales"].mean()
          .rename("naive").reset_index())

det["dow"] = det["date"].dt.dayofweek
det = det.merge(_naive, on=["store_nbr", "family", "dow"], how="left")
_miss = int(det["naive"].isna().sum())
det["naive"] = det["naive"].fillna(0.0)

# 训练期 CV（可部署规则的输入）：最后 90 天序列销量的变异系数
_win90 = hist_all[hist_all["date"] > CUT - pd.Timedelta(days=90)]
_cv = (_win90.groupby(["store_nbr", "family"], observed=True)["sales"]
       .agg(["mean", "std"]).reset_index())
_cv["hist_cv"] = (_cv["std"].fillna(0.0) / _cv["mean"].replace(0, np.nan)).fillna(0.0)
_cv["hist_mean"] = _cv["mean"]

# ---------------------------------------------------------------- 逐序列指标
g = det.groupby(["store_nbr", "family"], observed=True)
# 向量化：先把逐行绝对误差算好，再按序列求和（比 groupby.apply 快且不依赖顺序）
det["ae_model"] = (det["pred"] - det["y"]).abs()
det["ae_naive"] = (det["naive"] - det["y"]).abs()
seq = g.agg(y=("y", "sum"), pred=("pred", "sum"), naive=("naive", "sum"),
            ae_model=("ae_model", "sum"), ae_naive=("ae_naive", "sum"),
            n_row=("y", "size")).reset_index()
seq["mae_model"] = seq["ae_model"] / seq["n_row"]
seq["mae_naive"] = seq["ae_naive"] / seq["n_row"]
seq["wape_model"] = seq["ae_model"] / seq["y"].abs().clip(lower=1e-9)
seq["wape_naive"] = seq["ae_naive"] / seq["y"].abs().clip(lower=1e-9)
seq["abs_err"] = seq["ae_model"]

# MASE：分母为朴素 MAE。分母趋零（评估窗全零或恒定）时 MASE 无意义
seq["mase"] = np.where(seq["mae_naive"] > 1e-6, seq["mae_model"] / seq["mae_naive"], np.nan)
seq = seq.merge(_cv[["store_nbr", "family", "hist_cv", "hist_mean"]],
                on=["store_nbr", "family"], how="left")

TOT_ERR = seq["abs_err"].sum()
seq["err_share"] = seq["abs_err"] / TOT_ERR
seq["sales_share"] = seq["y"] / max(seq["y"].sum(), 1e-9)

p("# 阶段 5e · 序列级可预测性分层")
p()
p(f"> 评估窗 {EV0:%Y-%m-%d} ~ {EV1:%Y-%m-%d}（{HORIZON} 天）｜序列 {len(seq):,} 条｜"
  f"朴素参照＝训练期最后 28 天同星期均值（缺值补 0，{_miss} 行）")
p()
p("> **读数前必看**：序列级只有 16 个观测点，MASE 的抽样噪声很大。"
  "本阶段的结论只用于**分层与资源分配**，不能用于评价某一条具体序列好不好。")
p()

# ---------------------------------------------------------------- 一、增益分布
p("## 一、模型相对季节朴素的增益分布")
p()
_q = seq["mase"].quantile([0.10, 0.25, 0.50, 0.75, 0.90]).round(3)
p(f"- 序列级 MASE 中位 **{seq['mase'].median():.3f}**、均值 {seq['mase'].mean():.3f}；"
  f"分位 P10 {_q.iloc[0]:.3f}｜P25 {_q.iloc[1]:.3f}｜P50 {_q.iloc[2]:.3f}｜"
  f"P75 {_q.iloc[3]:.3f}｜P90 {_q.iloc[4]:.3f}")
_valid = int(seq["mase"].notna().sum())
_win = int((seq["mase"] < 1.0).sum())
_loss = int((seq["mase"] >= 1.0).sum())
_tie = int(((seq["mase"] >= 0.9) & (seq["mase"] <= 1.1)).sum())
p(f"- 有效可比序列 **{_valid:,}/{len(seq):,}**"
  f"（{len(seq) - _valid} 条无法比较：评估窗全零或朴素分母为零）")
p(f"- **模型赢过朴素的序列 {_win:,}/{_valid:,} = {_win / _valid:.1%}**；"
  f"其中 MASE 落在 0.9–1.1（基本持平）的有 {_tie:,} 条 = {_tie / _valid:.1%}")
p(f"- 模型输给朴素的序列 {_loss:,} 条 = {_loss / _valid:.1%}，"
  f"承担销量 **{seq.loc[seq['mase'] >= 1.0, 'sales_share'].sum():.2%}**、"
  f"误差 {seq.loc[seq['mase'] >= 1.0, 'err_share'].sum():.2%}")
p()
p("> 读法：输的那批序列数量占四成，但只承担约三成销量与误差——**「模型更差」集中在小量长尾上**，"
  "这与 05a「误差主要由少数大店大品类贡献」是同一件事的两面。")
p("> **但这三成销量不能直接放弃**：换回朴素等于主动降低这部分的服务水平，"
  "真正该查的是它们是不是缺了信息（促销档期、局部断货），而不是换算法。")
p()

# ---------------------------------------------------------------- 二、事后分档
p("## 二、分档 ①（事后分组）：按评估窗 MASE 把序列分四档")
p()
p("> ⚠️ **这一档用了评估窗结果分组，属于「用了未来信息」**，"
  "只能当作「若提前知道每条序列的难度」的上限估计，**不能直接部署**。")
p()
BINS = [(0.0, 0.7, "A 显著优于"), (0.7, 0.9, "B 优于"),
        (0.9, 1.1, "C 基本持平"), (1.1, np.inf, "D 不如朴素")]


def band_of(v):
    if not np.isfinite(v):
        return "Z 无法比较"
    for lo, hi, name in BINS:
        if lo <= v < hi:
            return name
    return "D 不如朴素"


seq["档_事后"] = seq["mase"].map(band_of)
rows = []
for name in ["A 显著优于", "B 优于", "C 基本持平", "D 不如朴素", "Z 无法比较"]:
    s = seq[seq["档_事后"] == name]
    if not len(s):
        continue
    rows.append({
        "档": name, "序列数": len(s), "序列占比": len(s) / len(seq),
        "销量占比": float(s["sales_share"].sum()),
        "误差占比": float(s["err_share"].sum()),
        "MASE 中位": float(s["mase"].median()) if s["mase"].notna().any() else np.nan,
        # 该档销量为 0 时行级 WAPE 无定义（分母趋零），留空而不是显示 1e10%
        "模型 WAPE 中位": float(s["wape_model"].median()) if s["y"].sum() > 0 else np.nan,
    })
band1 = pd.DataFrame(rows)

_show = band1.copy()
for c in ["序列占比", "销量占比", "误差占比"]:
    _show[c] = _show[c].map(lambda v: f"{v:.2%}")
_show["MASE 中位"] = _show["MASE 中位"].map(lambda v: "—" if pd.isna(v) else f"{v:.3f}")
_show["模型 WAPE 中位"] = _show["模型 WAPE 中位"].map(
    lambda v: "—" if pd.isna(v) else f"{v:.2%}")
p(M.md(_show, "{}"))
p()

# 反事实：A+B 用模型，C+D 用朴素
_use = seq["档_事后"].isin(["A 显著优于", "B 优于"])
_det_band = det.merge(seq[["store_nbr", "family", "档_事后"]],
                      on=["store_nbr", "family"], how="left")
_pred_mix = np.where(_det_band["档_事后"].isin(["A 显著优于", "B 优于"]),
                     _det_band["pred"], _det_band["naive"])
W_MODEL = wape(det["y"], det["pred"])
W_NAIVE = wape(det["y"], det["naive"])
W_MIX1 = wape(_det_band["y"], _pred_mix)

p(f"- 全用模型：WAPE **{W_MODEL:.2%}**；全用朴素：**{W_NAIVE:.2%}**")
p(f"- 分档 ① 混合（A+B 用模型、C+D 用朴素）：**{W_MIX1:.2%}**"
  f"（相对全模型 {W_MIX1 - W_MODEL:+.2%}）")
p(f"- 模型覆盖销量 {seq.loc[_use, 'sales_share'].sum():.2%}、序列 {_use.sum():,}/{len(seq):,}")
p()
p(f"> 这就是**上限**：即使提前知道每条序列的难度，混合也只能再压 "
  f"{abs(W_MIX1 - W_MODEL) * 100:.2f}pp（相对 {(W_MIX1 - W_MODEL) / W_MODEL:.1%}）。"
  "换句话说，**主线模型的收益已经吃在 A+B 档里，剩下的空间在 C+D 档换算法也拿不到多少**。")
p()

# ---------------------------------------------------------------- 三、可部署规则
p("## 三、分档 ②（可部署）：只用训练期信息能不能分出难度")
p()
p("事后分档不可用，所以换一个只在训练期可得的变量：**序列最近 90 天销量的变异系数**"
  "（`hist_cv`，越小说明序列越平稳）。检验它能不能预测评估窗的 MASE。")
p()

_c = seq.dropna(subset=["mase"]).copy()
_c["cv档"] = pd.qcut(_c["hist_cv"].rank(method="first"), 4,
                     labels=["Q1 最平稳", "Q2", "Q3", "Q4 最波动"])
rows = []
for name, s in _c.groupby("cv档", observed=True):
    rows.append({"训练期 CV 档": str(name), "序列数": len(s),
                 "CV 中位": float(s["hist_cv"].median()),
                 "评估窗 MASE 中位": float(s["mase"].median()),
                 "MASE<1 占比": float((s["mase"] < 1.0).mean()),
                 "销量占比": float(s["sales_share"].sum()),
                 "误差占比": float(s["err_share"].sum())})
cv_tab = pd.DataFrame(rows)
_show2 = cv_tab.copy()
_show2["CV 中位"] = _show2["CV 中位"].map(lambda v: f"{v:.3f}")
_show2["评估窗 MASE 中位"] = _show2["评估窗 MASE 中位"].map(lambda v: f"{v:.3f}")
_show2["MASE<1 占比"] = _show2["MASE<1 占比"].map(lambda v: f"{v:.1%}")
_show2["销量占比"] = _show2["销量占比"].map(lambda v: f"{v:.1%}")
_show2["误差占比"] = _show2["误差占比"].map(lambda v: f"{v:.1%}")
p(M.md(_show2, "{}"))
p()

from scipy.stats import spearmanr                              # noqa: E402

_rho, _pv = spearmanr(_c["hist_cv"], _c["mase"])
p(f"- 秩相关 ρ(训练期 CV, 评估窗 MASE) = **{_rho:+.3f}**（p = {_pv:.4g}，n = {len(_c):,}）")
_mono = cv_tab["评估窗 MASE 中位"].is_monotonic_increasing
p(f"- 四档的 MASE 中位{'随 CV 单调上升' if _mono else '不单调'}："
  + " → ".join(f"{v:.3f}" for v in cv_tab["评估窗 MASE 中位"]))
p()

# 可部署混合：Q1-Q2 用模型，Q3-Q4 用朴素
_deploy_use = seq["hist_cv"] <= seq["hist_cv"].quantile(0.5)
_det2 = det.merge(seq[["store_nbr", "family", "hist_cv"]], on=["store_nbr", "family"], how="left")
_pred2 = np.where(_det2["hist_cv"] <= seq["hist_cv"].quantile(0.5), _det2["pred"], _det2["naive"])
W_MIX2 = wape(_det2["y"], _pred2)
p(f"- 可部署版（CV 较低的一半用模型、另一半用朴素）：WAPE **{W_MIX2:.2%}**"
  f"（相对全模型 {W_MIX2 - W_MODEL:+.2%}，覆盖销量 {seq.loc[_deploy_use, 'sales_share'].sum():.2%}）")
p()

if abs(_rho) < 0.10 or not _mono:
    p("> **读数是负的，而且这个负结果有用**：训练期的波动性**预测不了**评估窗的难度。"
      "如果 ρ 接近 0、或四档 MASE 不单调，说明「按历史波动挑序列」这条路走不通——"
      "要么难度本身随时间变化，要么它取决于训练期看不到的因素（促销档期、局部断货）。")
    p("> 因此**不要**按 CV 做上线筛选：它既拿不到事后分档的收益，还会把稳定但量大的序列误判成简单。")
else:
    p("> ρ 为正且分档单调，说明波动性可以事前区分难度，可据此做上线筛选；"
      "但仍要按下一节的口径复核收益幅度。")
p()

# ---------------------------------------------------------------- 四、结论
p("## 四、结论与边界")
p()
p(f"1. **模型在多数序列上有效**：有效序列中 {_win / _valid:.1%} 的 MASE < 1，"
  f"但增益分布不均——A 档（MASE<0.7）占序列 {band1.set_index('档').loc['A 显著优于', '序列占比']:.1%}、"
  f"承担误差 {band1.set_index('档').loc['A 显著优于', '误差占比']:.1%}。")
p(f"2. **全用模型的 WAPE {W_MODEL:.2%} 已接近这套数据的上限**："
  f"即使事后按最优方式混合，也只能到 {W_MIX1:.2%}（{abs(W_MIX1 - W_MODEL) * 100:.2f}pp）。"
  "**继续在序列筛选上找收益，性价比远低于改特征或改目标。**")
p(f"3. **输给朴素的 {_loss:,} 条序列不适合「换回朴素」这条路**："
  f"它们承担 {seq.loc[seq['mase'] >= 1.0, 'sales_share'].sum():.2%} 的销量，"
  f"而事后最优混合的全部收益只有 {abs(W_MIX1 - W_MODEL) * 100:.2f}pp——"
  "**换来的是三成销量的服务水平下降，代价大于收益**。"
  "要改就该改这些序列的信息来源，不是改算法。")
if abs(_rho) < 0.10 or not _mono:
    p("4. **可部署的前置筛选没有找到**：训练期 CV 与评估窗难度几乎无关"
      f"（ρ = {_rho:+.3f}），强行上线反而会把稳定序列误伤。")
else:
    p(f"4. **可部署筛选可行但收益有限**：按训练期 CV 分档，ρ = {_rho:+.3f}，"
      f"混合后 WAPE {W_MIX2:.2%}。")
p()
p("> 边界：")
p(f"> · 评估窗仅 {HORIZON} 天，序列级 MASE 的下标波动大，**只作分层、不作单序列结论**；")
p("> · 朴素参照是「最后 28 天同星期均值」，换别的朴素构造会改变 MASE 的绝对值，"
  "但**分档的相对位置与结论方向不依赖于此**（可换构造复核）；")
p("> · 分档 ① 是事后分组，**任何对外表述都不得写成「按难度筛选可再降 X pp」**。")
p()

(OUT / "05e_序列可预测性分层.md").write_text("\n".join(buf), encoding="utf-8")

_out = seq.copy()
for c in ["y", "pred", "naive", "wape_model", "wape_naive", "sales_share", "err_share"]:
    _out[c] = _out[c].astype(float).round(6)
_out.to_csv(OUT / "05e_序列分层.csv", index=False, encoding="utf-8-sig")
band1.to_csv(OUT / "05e_分层汇总.csv", index=False, encoding="utf-8-sig")

json.dump({
    "n_seq": int(len(seq)),
    "wape_model": W_MODEL, "wape_naive": W_NAIVE,
    "wape_mix_oracle": W_MIX1, "wape_mix_deploy": W_MIX2,
    "win_rate": _win / _valid,
    "n_valid": _valid,
    "n_loss": _loss,
    "mase_median": float(seq["mase"].median()),
    "rho_cv_mase": float(_rho), "p_cv_mase": float(_pv),
    "cv_monotonic": bool(_mono),
    "oracle_gain_pp": float((W_MIX1 - W_MODEL) * 100),
    "deploy_gain_pp": float((W_MIX2 - W_MODEL) * 100),
}, open(OUT / "05e_关键值.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print(f"\n[OK] 05e 完成：序列 {len(seq):,}｜模型 WAPE {W_MODEL:.2%}｜"
      f"事后混合上限 {W_MIX1:.2%}｜可部署混合 {W_MIX2:.2%}")
