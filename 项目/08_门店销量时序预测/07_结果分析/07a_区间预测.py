# -*- coding: utf-8 -*-
"""阶段 7a · 区间预测（分位数 LightGBM）

点预测回答「大概多少」，区间回答「按多少备货」。训练 q05/q10/q50/q90/q95 五个分位数模型，
同一特征集同一训练集，只换目标函数。三条口径：
  1. 行级覆盖率会被零膨胀抬高 → 必须分零销量行 / 有销量行报
  2. 独立训练的分位数会交叉 → 统计交叉率并做 rearrangement
  3. 日总量覆盖率只有 16 个观测，且逐序列相加必然过宽，不能当区间准确的证据

产出 out/07a_区间预测.md、07a_分位数预测.csv、07a_分位数指标.csv。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, FIG, HORIZON, CLOSED_DAYS, N_STARTS
import data as D
import metrics as M
import features as F
import numpy as np
import pandas as pd


QS = [0.05, 0.10, 0.50, 0.90, 0.95]

ds = F.Dataset()
Xfit, yfit, Xva, yva, _ = ds.fit_split()
Xev, yev, mev = ds.eval_set(full=True)
print(f"训练 {Xfit.shape} | 内验 {Xva.shape} | 评估 {Xev.shape}")

# 04c 的点预测（tweedie）作为参照
p_point = np.load(OUT / "04c_pred_best.npy")

# 跨脚本对齐断言：03 的 npy 是按它自己的评估窗顺序存的，
# 若 HORIZON / 窗口变了而这里没跟上，两份预测会静默错位，指标全错但不报错。
import json
META = json.loads((OUT / "04c_pred_meta.json").read_text(encoding="utf-8"))
assert len(p_point) == len(yev), f"04c 预测 {len(p_point):,} 行 ≠ 本脚本评估 {len(yev):,} 行"
assert META["ev_start"] == str(ds.ev_dates[0].date()) and META["ev_end"] == str(ds.ev_dates[-1].date()), (
    f"评估窗不一致：04c 为 {META['ev_start']}~{META['ev_end']}，本脚本为 "
    f"{ds.ev_dates[0].date()}~{ds.ev_dates[-1].date()}——请先重跑 04c_机器学习模型.py")
assert META["n_rows"] == len(yev) and int(META["horizon"]) == F.H
print(f"[对齐校验通过] 04c 与本脚本同一评估窗 {META['ev_start']}~{META['ev_end']}，{len(yev):,} 行")

# ---------------------------------------------------------------- 训练分位数模型
preds = {}
for q in QS:
    m = F.fit_lgb(Xfit, yfit, Xva, yva, F.BASE_FEAT, objective="quantile", alpha=q)
    preds[q] = np.clip(m.predict(Xev), 0, None)
    print(f"  q{q:<5} best_iter={m.best_iteration}")

q05, q10, q50, q90, q95 = (preds[q] for q in QS)

# ---------------------------------------------------------------- 交叉检查与修正
raw = np.column_stack([q05, q10, q50, q90, q95])
cross = float(np.mean(np.any(np.diff(raw, axis=1) < 0, axis=1)))
fixed = np.sort(raw, axis=1)          # rearrangement：逐样本排序
q05f, q10f, q50f, q90f, q95f = (fixed[:, i] for i in range(5))

def pin_sum(pred_mat):
    return sum(M.pinball(yev, pred_mat[:, i], q) for i, q in enumerate(QS))

pin_before, pin_after = pin_sum(raw), pin_sum(fixed)

# ---------------------------------------------------------------- 指标
rows = []
for q in QS:
    rows.append({"分位数": f"q{int(q*100):02d}", "pinball": M.pinball(yev, preds[q], q),
                 "WAPE": np.abs(preds[q] - yev).sum() / yev.sum(),
                 "BIAS": (preds[q] - yev).sum() / yev.sum()})
pin_df = pd.DataFrame(rows)
pin_df["WAPE"] = (pin_df["WAPE"] * 100).round(2).astype(str) + "%"
pin_df["BIAS"] = (pin_df["BIAS"] * 100).round(2).astype(str) + "%"
pin_df["pinball"] = pin_df["pinball"].round(3)

pt = M.metrics(yev, p_point)

def band(lo, hi, name, alpha):
    """序列达标率：把 28,512 行按 (h, 序列) 还原成 H×n_seq，逐序列算覆盖率，
    再统计有多少条序列自身能达到名义覆盖率。行级覆盖率与序列均值必然相等，
    真正有增量的是「达标序列占比」——它回答的是「区间能否可靠地用在每一条序列上」。"""
    y = yev
    nz = y > 0
    hit = ((y >= lo) & (y <= hi)).reshape(F.H, ds.n_seq)
    return {
        "区间": name,
        "名义覆盖": f"{1-alpha:.0%}",
        "行级覆盖": f"{hit.mean():.1%}",
        "零销量行覆盖": f"{M.coverage(y[~nz], lo[~nz], hi[~nz]):.1%}",
        "有销量行覆盖": f"{M.coverage(y[nz], lo[nz], hi[nz]):.1%}",
        "平均宽度": float(np.mean(hi - lo)),
        "宽度/中位预测": float((hi - lo).sum() / max(q50f.sum(), 1e-9)),
        "序列达标率": f"{np.mean(hit.mean(0) >= 1 - alpha):.1%}",
        "Winkler": M.winkler(y, lo, hi, alpha),
    }

b80 = band(q10f, q90f, "q10–q90", 0.20)
b90 = band(q05f, q95f, "q05–q95", 0.10)
band_df = pd.DataFrame([b80, b90])

# 日总量级覆盖率（16 天）
dd = pd.DataFrame({"date": mev["date"].values, "y": yev,
                   "lo80": q10f, "hi80": q90f, "lo90": q05f, "hi90": q95f})
dag = dd.groupby("date").sum()
cov_d80 = float(np.mean((dag.y >= dag.lo80) & (dag.y <= dag.hi80)))
cov_d90 = float(np.mean((dag.y >= dag.lo90) & (dag.y <= dag.hi90)))

# 备货上界的代价（业务口径）
zero_q50 = float(np.mean(q50f == 0))
zero_y = float(np.mean(yev == 0))
# 格子数口径的备货不足率：首版在正文里直接写「仍有一半格子备货不足」，
# 但从未算过这个数——实测是 38.2%，不是 50%（2026-10-30 审计修正）
cell_short = float(np.mean(yev > q50f))
cell_short90 = float(np.mean(yev > q90f))
wape_seq = [float(np.abs(preds[q] - yev).sum() / yev.sum()) for q in QS]
mono = all(a < b for a, b in zip(wape_seq, wape_seq[1:]))

short = {k: float(np.maximum(yev - v, 0).sum() / yev.sum()) for k, v in
         {"pred": p_point, "q50": q50f, "q90": q90f, "q95": q95f}.items()}
over = {k: float(np.maximum(v - yev, 0).sum() / yev.sum()) for k, v in
        {"pred": p_point, "q50": q50f, "q90": q90f, "q95": q95f}.items()}

# 分品类：头部 10 品类 vs 其余
# 分组只用**训练期**销量（与 07 同纪律）：拿评估窗销量挑头部＝用结果给样本分组，属选择偏倚。
# 首版用的是 `pd.Series(yev).groupby(fam).sum()`，被 2026-10-30 审计改为训练期口径。
fam = mev["family"].values
_fam_of_seq = ds.mat.index.get_level_values("family")
train_vol = (pd.Series(ds.mat.values[:, : ds.pos_T + 1].sum(1), index=_fam_of_seq)
               .groupby(level=0).sum())
top10 = train_vol.nlargest(10).index
in_top = np.isin(fam, top10)
seg = pd.DataFrame([
    {"分组": "头部 10 品类", "行数": int(in_top.sum()),
     "80% 区间覆盖": f"{M.coverage(yev[in_top], q10f[in_top], q90f[in_top]):.1%}",
     "平均宽度": float(np.mean((q90f - q10f)[in_top])),
     "占比宽度": float((q90f - q10f)[in_top].sum() / max(q50f[in_top].sum(), 1e-9))},
    {"分组": "其余品类", "行数": int((~in_top).sum()),
     "80% 区间覆盖": f"{M.coverage(yev[~in_top], q10f[~in_top], q90f[~in_top]):.1%}",
     "平均宽度": float(np.mean((q90f - q10f)[~in_top])),
     "占比宽度": float((q90f - q10f)[~in_top].sum() / max(q50f[~in_top].sum(), 1e-9))},
])

# 周末 / 工作日
wd = pd.Series(mev["date"].values).dt.weekday.values
we = wd >= 5
wdg = pd.DataFrame([
    {"分组": "周末", "行数": int(we.sum()),
     "80% 区间覆盖": f"{M.coverage(yev[we], q10f[we], q90f[we]):.1%}",
     "宽度/中位预测": float((q90f - q10f)[we].sum() / max(q50f[we].sum(), 1e-9))},
    {"分组": "工作日", "行数": int((~we).sum()),
     "80% 区间覆盖": f"{M.coverage(yev[~we], q10f[~we], q90f[~we]):.1%}",
     "宽度/中位预测": float((q90f - q10f)[~we].sum() / max(q50f[~we].sum(), 1e-9))},
])

# ---------------------------------------------------------------- 报告
buf = []
def p(s=""):
    buf.append(s); print(s)

p("# 07a 区间预测报告 · 门店销量时序预测")
p()
p(f"> 评估窗 **{ds.ev_dates[0].date()} ~ {ds.ev_dates[-1].date()}**，{ds.n_seq:,} 条序列 × {F.H} 天 = {len(yev):,} 行。")
p(f"> 五个分位数模型（q05/q10/q50/q90/q95）共用同一特征集（{len(F.BASE_FEAT)} 个）与同一训练集"
  f"（{len(yfit):,} 行），只换目标函数 → 相互可比。")
p()
p("## 一、分位数模型各自的表现")
p()
p(M.md(pin_df, "{:,.3f}"))
p()
p(f"- 点预测（04c 的 LightGBM-tweedie）：WAPE **{pt['WAPE']:.1%}**、MAE **{pt['MAE']:.1f}**、BIAS **{pt['BIAS']:+.1%}**")
q50_wape = float(np.abs(q50f - yev).sum() / yev.sum())
q50_mae = float(np.abs(q50f - yev).mean())
p(f"- q50：WAPE **{q50_wape:.1%}**、MAE **{q50_mae:.1f}**，"
  f"{'低于' if q50_mae < pt['MAE'] else '高于'}点预测的 MAE **{pt['MAE']:.1f}**")
if q50_mae >= pt['MAE']:
    p("  **这条与「L1 目标应给最小 MAE」的直觉不一致**：q50 的早停用 quantile 损失、tweedie 用 MAE，"
      "两者停在不同的迭代点；在零膨胀数据上，分布均值目标对这批格子的拟合更贴合。"
      "所以**点预测继续用 tweedie，q50 只为区间服务**，不能拿它替代点预测。")
else:
    p("  q50 的 MAE 低于点预测，但 WAPE 更高，说明它在小值格子更准、大值格子偏差更大。")
p()
p(f"- **WAPE 在 q50 最低（{wape_seq[2]:.1%}），向两侧都升高**：q05 {wape_seq[0]:.1%}、q10 {wape_seq[1]:.1%}、"
  f"q90 {wape_seq[3]:.1%}、q95 {wape_seq[4]:.1%}。零膨胀数据上，偏离中位越远绝对误差越大"
  + ("，所以中位数附近最小。" if mono else "。")
  + "**这也说明不能拿 WAPE 挑分位数**——选哪个分位数取决于缺货与积压的相对成本，不是精度。")
p()

p("## 二、分位数交叉：必须修，不能忽略")
p()
p(f"- 五个分位数独立训练后，**{cross:.2%} 的行出现交叉**（后一个分位数小于前一个，即区间宽度为负）")
p(f"- rearrangement（逐行排序）修正：pinball 总和 {pin_before:.2f} → **{pin_after:.2f}**"
  f"（{'改善' if pin_after <= pin_before else '变差'} {abs(pin_after-pin_before):.2f}）")
p()
p("> rearrangement 在理论上不会让 pinball 变差（Chernozhukov et al. 2010），本数据实测一致。"
  "**所有覆盖率与宽度指标都用修正后的区间**，用原始输出会算出负宽度。")
p()

p("## 三、区间质量：覆盖率、宽度、得分")
p()
p(M.md(band_df, "{:,.3f}"))
p()
_gap_row = float(b80["行级覆盖"].rstrip("%")) - float(b80["有销量行覆盖"].rstrip("%"))
_gap_zero = float(b80["零销量行覆盖"].rstrip("%")) - float(b80["有销量行覆盖"].rstrip("%"))
if abs(_gap_zero) < 2.0:
    p(f"- **零膨胀红利已经消失，区间是系统性偏窄**：80% 区间的名义覆盖是 80%，"
      f"但行级只到 {b80['行级覆盖']}、有销量行只有 {b80['有销量行覆盖']}，"
      f"零销量行 {b80['零销量行覆盖']} 也只比有销量行高 {_gap_zero:.1f} 个百分点"
      f"（行级相对有销量行仅高 {_gap_row:.1f} 个百分点）。"
      "旧版本里「零膨胀把覆盖率抬高 8.6pp」的说法已不成立——"
      "现在三个口径全部低于名义值，问题不再是口径被抬高，而是**区间本身偏窄**。")
else:
    p(f"- **行级覆盖率被零膨胀抬高**：80% 区间在零销量行上覆盖 {b80['零销量行覆盖']}，"
      f"但在有销量行上只有 {b80['有销量行覆盖']} —— 相差 {_gap_zero:.1f} 个百分点。")
p(f"- **有销量行的真实覆盖率低于名义值**，说明模型对「卖得动的那些行」的区间偏窄，"
  f"补货场景恰恰只看这些行 → 决策时应按**有销量行覆盖率**判断，不能用全局覆盖率自我安慰。")
p(f"- **日总量覆盖率**（16 天）：80% 区间 {cov_d80:.1%}、90% 区间 {cov_d90:.1%}。"
  "**这个数字不能当作区间准确的证据**——日总量的上下界是把 1,782 条序列的上下界直接相加得到的，"
  "等价于假设所有序列的误差同向叠加；实际误差会互相抵消，所以区间必然过宽、覆盖率必然接近 100%。")
p()
p("> 要给日总量做真区间，必须**单独对日总量训练分位数模型**，不能拿逐条区间相加。"
  "这条本次未做，记为遗留（也是「聚合层级变了，口径就得重做」的又一个例子，见 07 报告的层级 WAPE）。")
p()
p(f"- **序列达标率**：{b80['序列达标率']} 的序列（共 {ds.n_seq:,} 条）其自身 16 天覆盖率能达到 80%，"
  "其余序列的区间系统性偏窄——即区间对部分序列不可靠，需按品类分别定标。")
p()

p("## 四、区间在不同分组上的表现")
p()
p(M.md(seg, "{:,.3f}"))
p()
p(f"- 头部 10 品类覆盖 {seg.iloc[0]['80% 区间覆盖']}、其余品类 {seg.iloc[1]['80% 区间覆盖']}："
  "**长尾覆盖率反而更高，但这不是更准**——长尾以零销量为主，下界为 0 就自动覆盖，"
  "且它的绝对误差只有几件。")
p(f"- 真实差别在**相对宽度**：长尾 {seg.iloc[1]['占比宽度']:.2f} vs 头部 {seg.iloc[0]['占比宽度']:.2f}"
  "（总宽度 ÷ 总中位预测）。长尾区间相对其自身量级宽得多 → 同样 5 件的误差，在量级小的品类上就是几十个百分点。")
p()
p(M.md(wdg, "{:,.3f}"))
p()
w_we = float(wdg.iloc[0]["宽度/中位预测"]); w_wk = float(wdg.iloc[1]["宽度/中位预测"])
# 点预测在周末/工作日上的强弱：按 05a 同口径（先逐提前期算 WAPE，再按星期类取均值）
_hv = np.unique(mev["h"].values)
_wdv = pd.to_datetime(mev["date"]).dt.weekday.values
_hw = {k: pd.to_datetime(mev.loc[mev["h"] == k, "date"]).dt.weekday.iloc[0] for k in _hv}


def _wape_h(mask):
    return float(np.abs(p_point[mask] - yev[mask]).sum() / yev[mask].sum())


_wk_we = np.mean([_wape_h((mev["h"].values == k) & (_wdv >= 5)) for k in _hv if _hw[k] >= 5])
_wk_wd = np.mean([_wape_h((mev["h"].values == k) & (_wdv < 5)) for k in _hv if _hw[k] < 5])
p(f"- 周末区间相对宽度 {w_we:.2f}，工作日 {w_wk:.2f}（{'周末更宽' if w_we > w_wk else '工作日更宽'}）。"
  f"点预测上是周末更差（逐提前期均值：周末 {_wk_we:.1%} vs 工作日 {_wk_wd:.1%}），"
  "区间与点预测的强弱方向"
  f"{'一致' if w_we > w_wk else '**不一致**，说明两个口径不能互相替代'}。")
p()

p("## 五、落到业务：不同备货依据的代价对比")
p()
LBL = {"pred": "点预测（tweedie 均值）", "q50": "q50", "q90": "q90", "q95": "q95"}
tab = pd.DataFrame([
    {"备货依据": LBL[k], f"缺货暴露（实际超出备货量）": f"{short[k]:.1%}",
     "过量备货（备货超出实际）": f"{over[k]:.1%}"} for k in ("pred", "q50", "q90", "q95")])
p(M.md(tab, "{:,.1%}"))
p()
p(f"- 按 **q50** 备货：按销量加权的缺货暴露 **{short['q50']:.1%}**，但**不能读成「一半的缺口」**——"
  f"q50 只有 {zero_q50:.1%} 的格子取 0，而评估窗实际有 {zero_y:.1%} 的格子为 0，"
  "说明 q50 在零膨胀下被整体抬到了 0 以上（对本来不卖的格子也给了正数），"
  f"所以按件数加权算出来的缺口小。**换格子口径：{cell_short:.1%} 的格子备货不足**"
  f"（q90 口径 {cell_short90:.1%}），低于点预测作为条件中位数应有的 50%——"
  "说明 q50 在这份数据上偏保守（偏高），与它 BIAS 为正一致。")
p()
p("> 这就是「按销量加权的指标」在零膨胀数据上的局限：**它会把长尾的备货不足藏起来**。"
  "要判断服务水平，得同时看格子数和件数两个口径——"
  f"本例里件数口径只报 {short['q50']:.1%}，格子口径 {cell_short:.1%}，差 "
  f"{(cell_short-short['q50'])*100:.1f} 个百分点。")
p()
p(f"- 按 **q90** 备货：缺货暴露降到 **{short['q90']:.1%}**，代价是 {over['q90']:.1%} 的过量备货")
p(f"- 按 **q95** 备货：缺货暴露 **{short['q95']:.1%}**，过量备货升到 {over['q95']:.1%}")
p()
p("**本节不给「该用哪个分位数」的结论。** 上表只是把不同备货依据的**代价摆出来**："
  "抬高分位数买到的是服务水平，付出的是备货与积压成本，属于成本权衡，**不是模型精度问题**。"
  "具体选哪个，必须先把缺货与积压的成本系数定下来——这属于阶段 8 的决策范围。")
p()
p("> 阶段 8 在「缺货 : 积压 = 2 : 1」及 1:1 / 4:1 敏感性下做了统一决策，"
  "结论与直觉不同：**三个成本比下最优的备货依据都是模型点预测**，而不是任何分位数；"
  "q90 的加权成本反而比点预测高近五成。详见 `08_业务落地报告.md` §一。"
  "**不要引用本节表格去论证「q90 更优」**——那需要额外的成本假设，且实测不成立。")
p()

p("## 六、这份区间可用到什么程度")
p()
p("| 用途 | 是否可用 | 依据 |")
p("|---|---|---|")
p(f"| 日总量层面的备货上下限 | **不宜直接用** | 上下界由逐序列区间相加，覆盖率 {cov_d80:.1%} 是「过宽」造成的，不是准确；需对日总量单独建模 |")
p(f"| 单店单品层面的补货上下限 | **谨慎** | 有销量行覆盖率仅 {b80['有销量行覆盖']}，低于名义 80% |")
p(f"| 长尾品类的区间 | **不可直接用** | 相对宽度 {seg.iloc[1]['占比宽度']:.2f}（头部 {seg.iloc[0]['占比宽度']:.2f}），需按品类单独定标 |")
p("| 作为「误差上界」对外承诺 | **禁止** | 区间是统计区间，不是保证值 |")
p()

(OUT / "07a_区间预测.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
pd.DataFrame({"date": mev["date"].values, "h": mev["h"].values,
              "store_nbr": mev["store_nbr"].values, "family": mev["family"].values,
              "y": yev, "q05": q05f, "q10": q10f, "q50": q50f, "q90": q90f, "q95": q95f,
              "pred_point": p_point}).to_csv(OUT / "07a_分位数预测.csv", index=False, encoding="utf-8-sig")
pin_df.to_csv(OUT / "07a_分位数指标.csv", index=False, encoding="utf-8-sig")
# 覆盖率另存一份，供 07b 现场引用（避免 07b 再写死数字）
band_df.to_csv(OUT / "07a_覆盖率.csv", index=False, encoding="utf-8-sig")
# 交叉率与 rearrangement 前后 pinball 也落盘，供结论索引引用
pd.DataFrame([{"交叉行比例": cross, "pinball_修正前": pin_before,
               "pinball_修正后": pin_after,
               "pinball变化": pin_after - pin_before}]).to_csv(
    OUT / "07a_rearrangement.csv", index=False, encoding="utf-8-sig")
print(f"\n[OK] {OUT/'07a_区间预测.md'}")
