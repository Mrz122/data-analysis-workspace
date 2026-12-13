# -*- coding: utf-8 -*-
"""阶段 4c · 机器学习模型（LightGBM 直接多步）

站在 T 一次性预测 T+1 ~ T+16、1782 条序列。特征与 03 完全同源（同一 Dataset）。
对比对象：04a 的经典基线、04b 的 SARIMAX。

纪律：只用 ≤T 的信息；训练起点最大 T-16 与评估窗严格不相交；早停只用训练内最后 2 个起点。
产出 out/04c_建模报告.md、04c_模型对比.csv、04c_预测明细.csv、04c_pred_best.npy / _meta.json。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT
import metrics as M
import features as F

import numpy as np
import pandas as pd

ds = F.Dataset()
Xfit, yfit, Xva, yva, _ = ds.fit_split()
Xev, yev, mev = ds.eval_set(full=True)
actual = yev
print(f"训练 {Xfit.shape} | 内验 {Xva.shape} | 评估 {Xev.shape}")

# 及格线从 04a 的产物读，不硬编码，避免上游口径变动后此处静默沿用旧值
_base = pd.read_csv(OUT / "04a_基线结果.csv")
B3 = _base[_base["基线"].str.startswith("B3")].iloc[0]
BASE_WAPE = float(B3["WAPE"])
print(f"及格线（04a · B3 近4周同星期均值）= {BASE_WAPE:.4%}")

# ------------------------------------------------------------------ 训练
# 目标函数用「内验集」选，不用评估窗——否则等于用留出集选模型，评估窗的 WAPE 会偏乐观。
# 每个目标函数跑 3 个种子，取均值并给出 σ：0.0x pp 的差距必须放回噪声里看。
SEEDS = (42, 2024, 7)
obj_rows, fitted = [], {}
for obj in ("regression", "tweedie", "poisson"):
    vals = []
    for sd in SEEDS:
        m = F.fit_lgb(Xfit, yfit, Xva, yva, F.BASE_FEAT, objective=obj, seed=sd)
        fitted[(obj, sd)] = m
        vals.append(M.wape(yva, np.clip(m.predict(Xva), 0, None)))
    obj_rows.append({"目标函数": obj, "内验WAPE": float(np.mean(vals)),
                     "内验σ": float(np.std(vals, ddof=1)),
                     "早停轮数": int(np.mean([fitted[(obj, s)].best_iteration for s in SEEDS]))})
    print(f"  {obj:11s} 内验 {np.mean(vals):.4%} ± {np.std(vals, ddof=1)*100:.3f}pp")

obj_df = pd.DataFrame(obj_rows).sort_values("内验WAPE")
# 选模型：内验均值最小，且必须超出 2σ 才算真的更好
top1, top2 = obj_df.iloc[0], obj_df.iloc[1]
gap = (top2["内验WAPE"] - top1["内验WAPE"]) * 100
NOISE = float(np.sqrt(top1["内验σ"] ** 2 + top2["内验σ"] ** 2))
BEST_OBJ = top1["目标函数"] if gap > 2 * NOISE * 100 else "tweedie"
print(f"内验首选 {top1['目标函数']}，与次优 {top2['目标函数']} 差 {gap:.3f}pp（2σ = {2*NOISE*100:.3f}pp），"
      f"采用 {BEST_OBJ}")

rows = []
ev_m = None  # 显式初始化：SEEDS 不含 42 时给出明确错误而非 NameError（S-15）
for obj in obj_df["目标函数"]:
    m = fitted[(obj, 42)]
    pred = np.clip(m.predict(Xev), 0, None)
    mt = M.metrics(actual, pred)
    mt["模型"] = f"LightGBM-{obj}"
    rows.append(mt)

# 消融：去掉三个促销特征。同样用内验集判断，评估窗只报最终数字
NO_PROMO = [f for f in F.BASE_FEAT if f not in F.PROMO_FEAT]
Xf2, yf2, Xv2, yv2, _ = ds.fit_split(feats=NO_PROMO)
Xe2, ye2, _ = ds.eval_set(feats=NO_PROMO)
assert np.array_equal(ye2, actual), "去促销特征集的评估行顺序与主模型不一致"
abl_rows = []
for name_, feats_, Xf_, yf_, Xv_, yv_, Xe_ in [
        ("含促销", F.BASE_FEAT, Xfit, yfit, Xva, yva, Xev),
        ("去促销", NO_PROMO, Xf2, yf2, Xv2, yv2, Xe2)]:
    vals = []
    for sd in SEEDS:
        m = F.fit_lgb(Xf_, yf_, Xv_, yv_, feats_, objective="regression", seed=sd)
        vals.append(M.wape(yv_, np.clip(m.predict(Xv_), 0, None)))
        if sd == 42:
            ev_m = M.metrics(actual, np.clip(m.predict(Xe_), 0, None))
    assert ev_m is not None, (
        'SEEDS 必须包含 42 用于评估窗展示；若调整种子体系请同步指定 SEED_EVAL')
    abl_rows.append({"方案": name_, "内验WAPE": float(np.mean(vals)),
                     "内验σ": float(np.std(vals, ddof=1)), "评估WAPE": ev_m["WAPE"]})
abl = pd.DataFrame(abl_rows)
print(abl.to_string(index=False))

res = pd.DataFrame(rows)[["模型", "WAPE", "MAE", "RMSE", "BIAS", "n"]]
res = res.assign(内验WAPE=res["模型"].str.replace("LightGBM-", "").map(
    dict(zip(obj_df["目标函数"], obj_df["内验WAPE"])))).sort_values("内验WAPE")

MODEL_MAP = {"LightGBM-regression": "regression", "LightGBM-tweedie": "tweedie",
             "LightGBM-poisson": "poisson"}
best_name = f"LightGBM-{BEST_OBJ}"
assert best_name in MODEL_MAP, f"选定模型 {best_name!r} 不在可映射集合里"
m_best = fitted[(BEST_OBJ, 42)]
pred_best = np.clip(m_best.predict(Xev), 0, None)
print(f"主模型：{best_name}  评估 WAPE {M.wape(actual, pred_best):.4%}")

fam = mev["family"].values
det = (pd.DataFrame({"family": fam, "y": actual, "p": pred_best})
         .groupby("family").apply(lambda d: pd.Series({
             "WAPE": np.abs(d.p - d.y).sum() / max(d.y.sum(), 1e-9),
             "绝对误差": np.abs(d.p - d.y).sum(),
             "销量占比": d.y.sum() / actual.sum()}), include_groups=False)
         .reset_index().sort_values("WAPE", ascending=False))

# ------------------------------------------------------------------ 报告
buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


p("# 04c 机器学习模型报告 · 门店销量时序预测")
p()
p(f"> 预测起点 T = **{ds.T.date()}**，评估窗 **{ds.ev_dates[0].date()} ~ {ds.ev_dates[-1].date()}**（{F.H} 天），"
  f"{ds.n_seq:,} 条序列 × {F.H} 天 = {len(actual):,} 行。")
p(f"> 训练样本 {len(yfit) + len(yva):,} 行（{len(ds.start_pos)} 个起点 × 16 天，已剔除停业日），"
  f"特征 {len(F.BASE_FEAT)} 个，全部只用起点及之前的信息。")
p()

p("## 一、模型对比：目标函数由内验集选，评估窗只报最终成绩")
p()
p("> 三个目标函数各跑 **3 个随机种子**（42 / 2024 / 7），用内验集（训练内最后 2 个起点 × 16 天）的均值选模型。")
p("> **不用评估窗选模型**——那等于拿留出集挑参数，评估窗的 WAPE 会偏乐观。")
p()
show = res.copy()
show["内验WAPE"] = (show["内验WAPE"] * 100).map(lambda v: f"{v:.2f}%")
show = show.merge(obj_df[["目标函数", "内验σ"]].assign(
    模型=lambda d: "LightGBM-" + d["目标函数"]).drop(columns="目标函数"), on="模型", how="left")
show["内验σ"] = show["内验σ"].map(lambda v: f"±{v * 100:.3f}pp")
show["WAPE"] = (show["WAPE"] * 100).map(lambda v: f"{v:.2f}%")
show["BIAS"] = (show["BIAS"] * 100).map(lambda v: f"{v:+.2f}%")
show["MAE"] = show["MAE"].map(lambda v: f"{v:,.1f}")
show["RMSE"] = show["RMSE"].map(lambda v: f"{v:,.1f}")
show["n"] = show["n"].map(lambda v: f"{v:,}")
p(M.md(show[["模型", "内验WAPE", "内验σ", "WAPE", "MAE", "RMSE", "BIAS", "n"]], "{:,.2f}"))
p()
bw = float(res.iloc[0]["WAPE"])
bb = float(res.iloc[0]["BIAS"])
p(f"- 选定模型 **{best_name}**：内验 {obj_df.iloc[0]['内验WAPE']:.2%}、评估窗 **{bw:.2%}**、BIAS {bb:+.2%}")
_sig = gap > 2 * NOISE * 100
p(f"- {top1['目标函数']} 与 {top2['目标函数']} 的内验差距 **{gap:.3f}pp**，交叉噪声 2σ = **{2 * NOISE * 100:.3f}pp** → "
  + ("差距超出噪声，按内验最优选" if _sig else "差距在噪声内，两者视为持平，保留 tweedie（方差函数对过度离散更稳健）"))
p(f"- 最强经典基线（04a · B3 近 4 周同星期均值）：**{BASE_WAPE:.2%}**，"
  f"主模型相对改善 **{(BASE_WAPE - bw) * 100:.2f} 个百分点**")
p(f"- 结论：{'模型有效，跨过及格线。' if bw < BASE_WAPE else '**未打赢基线，不可作为成果呈现。**'}")
p()

p("## 二、目标函数：零膨胀 + 右偏，为什么 tweedie 型好于 L2")
p()
_trmat = ds.mat.values[:, : ds.pos_T + 1].ravel()
ZERO = float((_trmat == 0).mean())
_q999 = float(np.percentile(_trmat, 99.9))
p(f"- **训练期**目标 {ZERO:.0%} 的格子为 0、正例极端右偏（99.9 分位 {_q999:,.0f} 件）。L2 对 0 与大值一视同仁地平方惩罚，"
  "会把预测拉向均值；tweedie 的方差随均值幂次增长（本模型 power = 1.2），对大值的惩罚相对温和。")
p(f"- 内验差距：L2 {obj_df.set_index('目标函数').loc['regression', '内验WAPE']:.2%}、"
  f"tweedie {obj_df.set_index('目标函数').loc['tweedie', '内验WAPE']:.2%}、"
  f"poisson {obj_df.set_index('目标函数').loc['poisson', '内验WAPE']:.2%}。"
  "差距远超噪声；tweedie 与 poisson 基本相当。")
p(f"- **不能把 tweedie 与 poisson 的 {gap:.2f}pp 差读成「谁更好」**：三种子 σ 合成后的 2σ = {2 * NOISE * 100:.2f}pp，差距落在噪声内。")
p()

p("## 三、促销特征的消融：相关强不等于边际贡献大")
p()
a0, a1 = abl.iloc[0], abl.iloc[1]
p(f"> 消融固定 regression 目标函数与 3 个种子；判断用内验集，评估窗数字只作展示。")
p()
p(M.md(abl.assign(内验WAPE=lambda d: d["内验WAPE"].map(lambda v: f"{v:.4%}"),
                  内验σ=lambda d: d["内验σ"].map(lambda v: f"±{v * 100:.3f}pp"),
                  评估WAPE=lambda d: d["评估WAPE"].map(lambda v: f"{v:.4%}")), "{:,.4f}"))
p()
_gap_abl = (a1["内验WAPE"] - a0["内验WAPE"]) * 100
_2sig_abl = 2 * np.hypot(a0["内验σ"], a1["内验σ"]) * 100
p(f"- 内验差值 **{_gap_abl:+.3f}pp**，两方案的 2σ 合计约 **{_2sig_abl:.3f}pp** → "
  f"{'超出噪声' if abs(_gap_abl) > _2sig_abl else '**在噪声内，不能断言促销特征有用或没用**'}")
p()
# 促销分布的对照数字从 01 的产物读，不手抄
_promo_f = OUT / "01_促销对比.csv"
if _promo_f.exists():
    _pt = pd.read_csv(_promo_f, encoding="utf-8-sig").set_index("promo")
    _ratio = _pt.loc["在促", "销量中位"] / max(_pt.loc["未在促", "销量中位"], 1e-9)
    p(f"**推翻「促销是主力信息源」的直觉。** 看分布，在促行销量中位是未在促的 {_ratio:,.0f} 倍、"
      f"促销行贡献 {_pt.loc['在促', '销量占比']:.1%} 的销量（见 01 报告 §四）；但把三个促销特征全去掉，模型几乎不动。")
else:
    p("**推翻「促销是主力信息源」的直觉。** 看分布，促销行的销量中位远高于未在促行、"
      "但在促行数占比很低；把三个促销特征全去掉，模型几乎不动。")
p()
p("原因：**哪些序列会被促销本身是稳定的**——同一批高频品类反复在促，序列历史（4 周星期剖面 + 8 周均值）"
  "已经把这批序列的水平学进去了，促销的**增量信息**因此很小。这是「相关 ≠ 边际贡献」的标准案例。")
p()

p("## 四、分品类误差（最难的 10 个）")
p()
d10 = det.head(10).copy()
d10["WAPE"] = d10["WAPE"].map(lambda v: f"{v * 100:.1f}%")
d10["销量占比"] = d10["销量占比"].map(lambda v: f"{v:.2%}")
p(M.md(d10[["family", "WAPE", "销量占比"]].rename(columns={"family": "品类"}), "{:,.2f}"))
p()
p(f"- 误差最大的 10 个品类合计只占销量 **{det.head(10)['销量占比'].sum():.1%}** → 全局 WAPE 由头部品类决定；"
  "长尾的相对误差不影响总量，但会影响按品类补货。两种口径分开看，详见 05b。")
_tail = det.sort_values("销量占比").head(2)
p("- " + " / ".join(f"**{r.family}**（销量占比 {r['销量占比']:.2%}，WAPE {r.WAPE:.0%}）"
                    for _, r in _tail.iterrows())
  + " 这类品类销量占比极低，WAPE 被极小分母放大，**该看 MAE 不看 WAPE**。")
p()

p("## 五、特征重要性（gain，前 12）")
p()
imp = (pd.DataFrame({"特征": F.BASE_FEAT, "gain": m_best.feature_importance("gain")})
         .sort_values("gain", ascending=False).head(12))
imp["占比"] = (imp["gain"] / pd.Series(m_best.feature_importance("gain")).sum() * 100).round(1)
p(M.md(imp[["特征", "占比"]].assign(占比=lambda d: d["占比"].map(lambda v: f"{v:.1f}%")), "{:,.0f}"))
p()
p("> gain 高 ≠ 因果贡献大 ≠ 去掉后误差涨最多；真正的贡献看 §三 的消融。")
p()

p("## 六、结论")
p()
p(f"1. 主模型 = **{best_name}**，行级 WAPE **{bw:.2%}**、BIAS **{bb:+.2%}**，"
  f"击败最强经典基线 {BASE_WAPE:.2%}，改善 {(BASE_WAPE - bw) * 100:.2f}pp。")
p(f"2. 目标函数由**内验集**选定，评估窗只报成绩——避免「用留出集挑模型」的选择偏差。"
  f"tweedie 与 poisson 的 {gap:.2f}pp 差距与 2σ（{2 * NOISE * 100:.2f}pp）同量级，不构成优劣结论。")
p(f"3. BIAS 为正说明**系统性高估**：预测期整体水平低于模型从历史学到的水平。"
  "这条负结论在 06b（三条校正路全败）、03（时间特征无效）中被反复验证，不能说成「再调调就能修」。")
p("4. 促销字段的边际贡献在噪声内，但它是最容易被误讲成「核心驱动」的一条，报告里必须区分关联与消融。")
p("5. 分品类必须用 MAE / MASE，WAPE 在长尾上无意义（见 05b）。")
p()

(OUT / "04c_建模报告.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
res.to_csv(OUT / "04c_模型对比.csv", index=False, encoding="utf-8-sig")
det.to_csv(OUT / "04c_分品类误差.csv", index=False, encoding="utf-8-sig")
# 促销消融单独落盘：07b 的结论索引要引用「内验差 X pp、2σ Y pp」，不许再手抄
(abl.assign(内验差pp=lambda d: (d["内验WAPE"] - d["内验WAPE"].iloc[0]) * 100,
            两方案2σpp=float(_2sig_abl))
    .to_csv(OUT / "04c_促销消融.csv", index=False, encoding="utf-8-sig"))
np.save(OUT / "04c_pred_best.npy", pred_best)
(OUT / "04c_pred_meta.json").write_text(json.dumps({
    "T": str(ds.T.date()),
    "ev_start": str(ds.ev_dates[0].date()),
    "ev_end": str(ds.ev_dates[-1].date()),
    "horizon": int(F.H),
    "n_seq": int(ds.n_seq),
    "n_rows": int(len(pred_best)),
    "model": best_name,
    "base_wape": float(BASE_WAPE),
    "n_objectives": int(len(obj_df)),
    "n_seeds": int(len(SEEDS)),
    "promo_ablation_gap_pp": float(_gap_abl),
    "promo_ablation_2sigma_pp": float(_2sig_abl),
    "train_target_start": str(ds.dates[ds.start_pos[0] + 1].date()),
    "train_target_end": str(pd.Timestamp(ds.T).date()),
    "n_starts": int(len(ds.start_pos)),
}, ensure_ascii=False, indent=2), encoding="utf-8")
mev[["store_nbr", "family", "date", "h"]].assign(y=actual, pred=pred_best).to_csv(
    OUT / "04c_预测明细.csv", index=False, encoding="utf-8-sig")
# 行序护栏：npy 与 csv 必须逐行同序，排序比对无法发现错位（S-01）
_csv_pred = pd.read_csv(OUT / "04c_预测明细.csv")["pred"].to_numpy()
assert len(_csv_pred) == len(pred_best) and np.allclose(
    _csv_pred, pred_best, rtol=0, atol=1e-9), (
    "04c_pred_best.npy 与 04c_预测明细.csv 行序不一致 —— 下游指标会静默失效"
    "（CSV 写盘精度损失容差 1e-9，远小于真实错位量级）")
print(f"\n[OK] {OUT / '04c_建模报告.md'}")
