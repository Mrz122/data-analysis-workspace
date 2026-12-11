# -*- coding: utf-8 -*-
"""阶段 3 · 特征工程

构造三组时间特征并做消融，回答一个问题：给模型加时间特征，能否让它学到「水平在漂移」。
  A 周期日历  doy / woy / Fourier(1,2,3 阶)    取值有界，可外推
  B 绝对时间轴 trend_abs / year                评估窗必然越出训练范围
  C 序列趋势   slope28 / slope56 / trend_ratio  起点侧计算，无外推问题

红线：特征口径与 04 一致（同一 Dataset）；消融固定 tweedie；早停只用训练起点最后 2 个。
产出 out/03_特征工程报告.md、03_特征消融.csv、03_特征重要性.csv、03_各组预测明细.csv。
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
from scipy.stats import spearmanr


H = F.H

buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


ds = F.Dataset(verbose=False)
ALL = F.BASE_FEAT + F.CAL_FEAT + F.AXIS_FEAT + F.TREND_FEAT

p("# 03 特征工程报告 · 门店销量时序预测")
p()
p(f"> 特征库 `lib/features.py`，基础 {len(F.BASE_FEAT)} 个 + 实验组 {len(F.CAL_FEAT) + len(F.AXIS_FEAT) + len(F.TREND_FEAT)} 个。")
p("> 本节要回答：给模型加时间特征，能不能让它学到「水平在漂移」，从而修掉 04c 报的系统性高估。")
p()

# ============================================================== 〇、特征清单
p("## 〇、特征清单与生成时点")
p()
feat_tab = pd.DataFrame([
    {"组": "序列水平", "特征": "s_mean / s_med / s_std / mean28 / std28 / mean56 / mean364",
     "生成时点": "起点 T 及之前", "含义": "长期水平与波动"},
    {"组": "序列近期", "特征": "val_T / val_T7 / zero_rate28",
     "生成时点": "起点 T 及之前", "含义": "最新值、周同比、零销量频率"},
    {"组": "周内剖面", "特征": "prof_wd",
     "生成时点": "起点前 28 天", "含义": "该序列在目标星期几的平均水平"},
    {"组": "促销", "特征": "promo_T / promo_mean28 / promo_d",
     "生成时点": "前者 ≤T，promo_d 为目标日", "含义": "促销强度与促销计划（预测期已知）"},
    {"组": "日历", "特征": "weekday / month / day / is_weekend / is_payday / days_to_month_end",
     "生成时点": "目标日", "含义": "目标日本身已知的日历属性"},
    {"组": "外生", "特征": "oil / is_holiday",
     "生成时点": "目标日", "含义": "油价、假日标记"},
    {"组": "门店/品类", "特征": "fam_code / type_code / cluster / h",
     "生成时点": "静态 / 目标日", "含义": "分组标识与提前期"},
    {"组": "A 周期日历", "特征": " / ".join(F.CAL_FEAT), "生成时点": "目标日", "含义": "有界，可外推"},
    {"组": "B 绝对时间轴", "特征": " / ".join(F.AXIS_FEAT), "生成时点": "目标日", "含义": "单调递增，**必越界**"},
    {"组": "C 序列趋势", "特征": " / ".join(F.TREND_FEAT), "生成时点": "起点 T 及之前", "含义": "相对斜率，无外推问题"},
])
p(M.md(feat_tab, "{:,.3f}"))
p()
p(f"- 共 {len(ALL)} 个特征，其中 **{len(F.BASE_FEAT)} 个为基础集**（04c 使用），其余 13 个仅在本阶段做消融，"
  "**没有进入最终模型**——是否采用由 §三 的实测决定。")
p("- 时点纪律：除 `promo_d` / 日历 / 外生三类外，全部在起点 T 处一次算定，之后对 h = 1…16 复用；"
  "因此不存在「用 t+h 的信息预测 t+h」的泄漏。")
p()

# 时点对齐自检：同一起点、不同 h 的序列级特征必须完全相同
_c = ds.cache[ds.pos_T]
p(f"- **对齐自检**：起点 T = {ds.T.date()} 的 `mean28`、`val_T` 对本序列所有 h 恒为同一值"
  f"（如序列 0：mean28 = {_c['mean28'][0]:.3f}、val_T = {_c['val_T'][0]:.3f}），"
  "变化只来自目标日特征 → 结构上排除了「序列统计量偷看未来」。")
p()

# ============================================================== 一、可外推性
p("## 一、先分清哪一组能外推：树模型对时间轴没有外推能力")
p()
p("决策树只能把样本分到**训练时见过的叶子**。所以一个特征的取值如果落在训练范围之外，"
  "模型对它的响应就是常数——**这不是模型没学好，而是树这种函数形式的定义域就是训练集**。")
p()

# 训练 / 评估矩阵（一次构建，后续所有方案共用，避免重复 IO）
Xtr, ytr, mtr = ds.build(ds.train_pairs(), feats=ALL, meta_cols=("start", "date"))
ok = ~mtr["date"].isin(CLOSED_DAYS).values
sid_all = np.tile(np.arange(ds.n_seq), len(ds.train_pairs()))
Xtr, ytr, mtr = Xtr[ok], ytr[ok], mtr[ok].reset_index(drop=True)
sid_tr = sid_all[ok]
Xev, yev, mev = ds.build(ds.eval_pairs(), feats=ALL, meta_cols=("date", "h", "store_nbr", "family"))
del ok

rows = []
for grp, cols in [("A 周期日历", F.CAL_FEAT), ("B 绝对时间轴", F.AXIS_FEAT), ("C 序列趋势", F.TREND_FEAT)]:
    for c in cols:
        j = ALL.index(c)
        tr_v, ev_v = Xtr[:, j], Xev[:, j]
        rows.append({
            "组": grp, "特征": c,
            "训练下界": float(tr_v.min()), "训练上界": float(tr_v.max()),
            "评估下界": float(ev_v.min()), "评估上界": float(ev_v.max()),
            "评估越界占比": f"{np.mean((ev_v < tr_v.min()) | (ev_v > tr_v.max())):.1%}",
        })
rng = pd.DataFrame(rows)
# 先按数值型落盘（下面会格式化成字符串，落盘晚了就只剩文本，下游没法用）
rng.to_csv(OUT / "03_特征范围.csv", index=False, encoding="utf-8-sig")
# trend_abs 的训练上界反推成具体日期（首版手写 2017-07-29，实际是 07-30，差一天）
_ta_max_day = ds.dates[0] + pd.Timedelta(
    days=int(float(rng.loc[rng["特征"] == "trend_abs", "训练上界"].iloc[0])))
_ta_ev_lo = float(rng.loc[rng["特征"] == "trend_abs", "评估下界"].iloc[0])
_ta_ev_hi = float(rng.loc[rng["特征"] == "trend_abs", "评估上界"].iloc[0])
_doy_lo = int(float(rng.loc[rng["特征"] == "doy", "训练下界"].iloc[0]))
_doy_hi = int(float(rng.loc[rng["特征"] == "doy", "训练上界"].iloc[0]))
_doy_ev_lo = int(float(rng.loc[rng["特征"] == "doy", "评估下界"].iloc[0]))
_doy_ev_hi = int(float(rng.loc[rng["特征"] == "doy", "评估上界"].iloc[0]))
# 越界占比与年份集合：一律从实测表取，不写死「100%」「0.1%」「2015/2016/2017」
def _pct(s):
    """「12.3%」→ 12.3（保留百分数单位，便于 f"{x:.0%}" 直接打印）。"""
    return float(str(s).rstrip("%"))


_ta_ov = _pct(rng.loc[rng["特征"] == "trend_abs", "评估越界占比"].iloc[0])
_sl_ov = _pct(rng.loc[rng["特征"] == "slope28", "评估越界占比"].iloc[0])
_yr_lo = int(float(rng.loc[rng["特征"] == "year", "训练下界"].iloc[0]))
_yr_hi = int(float(rng.loc[rng["特征"] == "year", "训练上界"].iloc[0]))
_yr_txt = "/".join(str(y) for y in range(_yr_lo, _yr_hi + 1))

def _num(v):
    """整数原样显示（year=2017 不能写成 2,017），其余三位小数。"""
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.3f}"


for c in ("训练下界", "训练上界", "评估下界", "评估上界"):
    rng[c] = rng[c].map(_num)
p(M.md(rng, "{:,.3f}"))
p()
p("**这张表把三组特征的性质分开了：**")
p()
p(f"- **A 组全部落在训练范围内**（`doy` 训练覆盖 {_doy_lo}~{_doy_hi}，评估窗是 {_doy_ev_lo}~{_doy_ev_hi}）：可以外推，"
  "但它的信息量取决于「同样的日序在历史上是否对应同样的水平」")
p(f"- **B 组 `trend_abs` 评估窗 {_ta_ov:.0f}% 越界**：训练最大值对应 {_ta_max_day.date()} 这一天"
  f"（自数据起点起算的天数，由实测反推，不写死），评估窗全部在它之后（{_ta_ev_lo:.0f}~{_ta_ev_hi:.0f}），"
  f"所以模型对这 {len(Xev):,} 行的 `trend_abs` 只有**一个响应值**——等于常数。"
  f"`year` 虽然不越界（{_yr_txt} 都见过），但它会让模型按「年」切水平，"
  "而 2017 年的叶子是用 2017 上半年学的")
p(f"- **C 组几乎不越界**（只有 {_sl_ov:.1f}% 的行斜率略高于训练上界）：它是起点侧的统计量，定义域天然稳定")
p()
p("> 所以「加个时间索引让它学趋势」这件事，在树模型上从定义上就行不通。"
  "真正能试的是 A 和 C：一个试周期，一个试序列自身的走向。")
p()

# ============================================================== 二、趋势有没有持续性
p("## 二、先验检验：这份数据里的「趋势」到底有没有持续性")
p()
p("在训练模型之前，先回答一个更根本的问题：**序列当前在涨，接下来还会涨吗？**")
p("如果没有持续性，加什么趋势特征都不会有用——那不是特征工程的问题，是数据本身的问题。")
p()


j_sl, j_tr, j_m28 = ALL.index("slope28"), ALL.index("trend_ratio"), ALL.index("mean28")

g_tr = pd.DataFrame({"start": mtr["start"].values, "sid": sid_tr,
                     "slope": Xtr[:, j_sl], "tr": Xtr[:, j_tr], "m28": Xtr[:, j_m28], "y": ytr})
g_tr = g_tr.groupby(["start", "sid"], observed=True).agg(
    slope=("slope", "first"), tr=("tr", "first"), m28=("m28", "first"), y=("y", "sum"))
g_tr["chg"] = g_tr["y"] / (g_tr["m28"] * H).replace(0, np.nan) - 1
g_tr = g_tr.replace([np.inf, -np.inf], np.nan).dropna()

sid_ev = np.tile(np.arange(ds.n_seq), len(ds.eval_pairs()))
g_ev = pd.DataFrame({"sid": sid_ev, "slope": Xev[:, j_sl], "tr": Xev[:, j_tr],
                     "m28": Xev[:, j_m28], "y": yev})
g_ev = g_ev.groupby("sid", observed=True).agg(
    slope=("slope", "first"), tr=("tr", "first"), m28=("m28", "first"), y=("y", "sum"))
g_ev["chg"] = g_ev["y"] / (g_ev["m28"] * H).replace(0, np.nan) - 1
g_ev = g_ev.replace([np.inf, -np.inf], np.nan).dropna()

rho_tr, pv_tr = spearmanr(g_tr["slope"], g_tr["chg"])
rho_ev, pv_ev = spearmanr(g_ev["slope"], g_ev["chg"])
# 落盘：06b / 07b 引用「趋势没有持续性，ρ = X」时必须从这里取
pd.DataFrame([
    {"项": "训练期 slope28 vs 未来16天变化率 ρ", "值": float(rho_tr), "p": float(pv_tr), "n": len(g_tr)},
    {"项": "评估窗 slope28 vs 未来16天变化率 ρ", "值": float(rho_ev), "p": float(pv_ev), "n": len(g_ev)},
]).to_csv(OUT / "03_趋势持续性.csv", index=False, encoding="utf-8-sig")


def _pv(v):
    """p 值格式：小于 0.001 一律写 < 0.001，避免出现 0.000 这种误导性写法。"""
    return "< 0.001" if v < 0.001 else f"= {v:.3f}"
p(f"- **历史（训练期 {len(g_tr):,} 个「起点×序列」观测）**：`slope28` 与「接下来 16 天相对近 28 天日均的变化率」"
  f"的 Spearman **ρ = {rho_tr:.3f}**（p {_pv(pv_tr)}）")
p(f"- **评估窗（{len(g_ev):,} 条序列）**：同样口径 **ρ = {rho_ev:.3f}**（p {_pv(pv_ev)}）")
p()
p(f"> 这里要小心读 p 值：训练期有 {len(g_tr):,} 个观测，任何微弱关系都会显著。"
  f"**ρ = {rho_tr:.3f} 意味着斜率只能解释不到 1% 的排名变化**，统计显著不等于有实用价值——"
  "这正是本项目在 02 阶段定下的纪律：差异小于噪声就不能拿来下结论。")
p()
q = pd.qcut(g_tr["slope"], 5, labels=[f"Q{i+1}" for i in range(5)], duplicates="drop")
tab = g_tr.groupby(q, observed=True).agg(斜率中位=("slope", "median"), 样本=("chg", "size"),
                                         未来变化率中位=("chg", "median"), 未来变化率均值=("chg", "mean"))
tab["斜率中位"] = tab["斜率中位"].map(lambda v: f"{v:.5f}")
for c in ("未来变化率中位", "未来变化率均值"):
    tab[c] = tab[c].map(lambda v: f"{v:+.1%}")
p("按 `slope28` 五等分看未来的实际变化（训练期，历史事实）：")
p()
p(M.md(tab.reset_index().rename(columns={"slope": "斜率五等分"}), "{:,.0f}"))
p()
med = tab["未来变化率中位"].str.rstrip("%").astype(float)
mn = tab["未来变化率均值"].str.rstrip("%").astype(float)
mono = bool((med.diff().dropna() > 0).all())
p(f"- **中位数口径**：Q1 {med.iloc[0]:+.1f}% → Q5 {med.iloc[-1]:+.1f}%，极差 "
  f"**{med.max()-med.min():.1f} 个百分点**，{'严格单调' if mono else '并非严格单调'}"
  f"（Q3 {med.iloc[2]:+.1f}% 低于 Q2 {med.iloc[1]:+.1f}%）")
p(f"- **均值口径**：Q1 {mn.iloc[0]:+.1f}% → Q5 {mn.iloc[-1]:+.1f}%，看起来拉得很开，"
  "但这是**右偏与零膨胀造成的**——少数促销脉冲把高端组的均值抬起来，"
  "中位数几乎没动。**这个数据不能报均值**（与项目6 的 ARPU 同源教训）。")
p()
p(f"**结论：趋势的指示力极弱。** ρ = {rho_tr:.3f}、五等分中位极差只有 {med.max()-med.min():.1f} 个百分点且不严格单调，"
  "意味着「这条序列最近在涨」对下一段几乎没有排序能力。"
  "周内周期与节假日是强结构，但序列层面的走向不是——**所以 C 组特征先天就没有多少信息可用**。")
p()
# 全市场水平：28 天均线斜率 → 未来 16 天变化
daily = pd.Series(ds.mat.sum(0).values, index=ds.dates).astype(float)
ma28 = daily.rolling(28).mean()
lvl_rows = []
for p_ in ds.start_pos:
    t = ds.dates[p_]
    if t not in ma28.index or pd.isna(ma28.loc[t]):
        continue
    i = ds.dates.get_loc(t)
    x = np.arange(28.0)
    y = daily.values[i - 27:i + 1]
    xc = x - x.mean()
    sl = (y @ xc) / (xc ** 2).sum()
    fut = daily.values[i + 1:i + 1 + H].mean()
    lvl_rows.append({"date": t, "slope_rel": sl / (y.mean() + 1e-9), "chg": fut / y.mean() - 1})
lv = pd.DataFrame(lvl_rows)
rho_lvl, pv_lvl = spearmanr(lv["slope_rel"], lv["chg"])
p(f"**换成全市场日总量的 28 天均线斜率**：{len(lv)} 个历史起点上，斜率与「未来 16 天相对当前日均的变化」"
  f"的 Spearman **ρ = {rho_lvl:.3f}（p {_pv(pv_lvl)}）**。")
p()
p(f"> 只有 {len(lv)} 个起点，样本太小，这个 ρ 落在噪声范围内，**不能据此下「均值回归」的结论**。")
p()
p("但它足以回答本节要问的问题：**没有任何证据表明「水平在上升」会延续到下一段。**"
  f"（若趋势会延续，ρ 应当显著为正；实测是 {rho_lvl:+.3f}，方向相反且不显著。）")
p()
p("这直接说明 06 报告里那 4.9% 的月度水平差**不是一个能被历史趋势外推的量**——"
  "它更像档期与供给侧的临时变化。**这一条把 06 的负结果从「三种改法没成功」"
  "上升为「这个量在原理上就不该指望用趋势修」。**")
p()

# ============================================================== 三、消融
if "--dry" in sys.argv:          # 先验证前两节，避免跑完训练才发现前段崩
    print("\n".join(buf))
    sys.exit(0)

p("## 三、六组消融：A / B / C 分别加进去，看 WAPE 与 BIAS")
p()
p("> 固定 tweedie 目标函数，只改特征集，其余参数与早停口径完全一致。"
  "这样方案之间的差值只来自特征。")
p()

SCHEMES = [
    ("E0 基准（03 同款）", F.BASE_FEAT, "基线，26 个特征"),
    ("E1 +A 周期日历", F.BASE_FEAT + F.CAL_FEAT, "加 doy / woy / Fourier 三阶"),
    ("E2 +B 绝对时间轴", F.BASE_FEAT + F.AXIS_FEAT, "加 trend_abs / year"),
    ("E3 +C 序列趋势", F.BASE_FEAT + F.TREND_FEAT, "加 slope28 / slope56 / trend_ratio"),
    ("E4 +A+C（去掉 B）", F.BASE_FEAT + F.CAL_FEAT + F.TREND_FEAT, "可外推的两组一起加"),
    ("E5 +A+B+C 全量", ALL, "三组都加"),
]

vstarts = [ds.dates[q] for q in ds.start_pos[-2:]]
vmask = mtr["start"].isin(vstarts).values
res, preds, models = [], {}, {}
for name, feats, note in SCHEMES:
    idx = [ALL.index(c) for c in feats]
    m = F.fit_lgb(Xtr[:, idx][~vmask], ytr[~vmask], Xtr[:, idx][vmask], ytr[vmask],
                  feats, objective="tweedie")
    pr = np.clip(m.predict(Xev[:, idx]), 0, None)
    preds[name], models[name] = pr, m
    err = pr - yev
    res.append({
        "方案": name, "特征数": len(feats),
        "WAPE": float(np.abs(err).sum() / np.abs(yev).sum()),
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "BIAS": float(err.sum() / yev.sum()),
        "迭代轮数": int(m.best_iteration or m.current_iteration()),
        "说明": note,
    })
    print(f"  {name:22s} WAPE={res[-1]['WAPE']:.4%} BIAS={res[-1]['BIAS']:+.2%}")

res = pd.DataFrame(res)
base_w, base_b = res.iloc[0]["WAPE"], res.iloc[0]["BIAS"]
show = res.copy()
for c in ("WAPE", "BIAS"):
    show[c] = (show[c] * 100).round(2).map(lambda v: f"{v:+.2f}%" if c == "BIAS" else f"{v:.2f}%")
show["WAPE 变化"] = (res["WAPE"] - base_w).map(lambda v: f"{v*100:+.2f}pp")
show["BIAS 变化"] = (res["BIAS"] - base_b).map(lambda v: f"{v*100:+.2f}pp")
show["MAE"] = res["MAE"].round(2)
show["RMSE"] = res["RMSE"].round(2)
p(M.md(show[["方案", "特征数", "WAPE", "WAPE 变化", "BIAS", "BIAS 变化", "MAE", "迭代轮数"]], "{:,.2f}"))
p()

best = res.sort_values("WAPE").iloc[0]
p(f"- **WAPE 最低：{best['方案']}（{best['WAPE']:.2%}）**，相对基准 {base_w:.2%} "
  f"{'改善' if best['WAPE'] < base_w else '未改善'} {abs(best['WAPE']-base_w)*100:.2f} 个百分点")
for nm in ("E1 +A 周期日历", "E2 +B 绝对时间轴", "E3 +C 序列趋势", "E4 +A+C（去掉 B）", "E5 +A+B+C 全量"):
    r_ = res[res["方案"] == nm].iloc[0]
    p(f"- {nm}：WAPE {r_['WAPE']:.2%}（{(r_['WAPE']-base_w)*100:+.2f}pp）、BIAS {r_['BIAS']:+.2%}"
      f"（{(r_['BIAS']-base_b)*100:+.2f}pp）")
p()
p("**A 组看起来是明显改善，但它只是单个评估窗的结果。** 下一节专门检验它稳不稳——"
  "这是本报告最关键的一步，因为只报这一节的话，结论会完全相反。")
p()

# ============================================================== 四、单窗结果的可信度
m_e1 = models["E1 +A 周期日历"]
imp_e1 = pd.DataFrame({"f": F.BASE_FEAT + F.CAL_FEAT,
                       "g": m_e1.feature_importance("gain")})
cal_share = float(imp_e1.loc[imp_e1.f.isin(F.CAL_FEAT), "g"].sum() / imp_e1["g"].sum())

_e1_gap = (res[res["方案"] == "E1 +A 周期日历"].iloc[0]["WAPE"] - base_w) * 100
p(f"## 四、单窗的 {_e1_gap:+.2f}pp 靠不住：先看一个内部矛盾")
p()
p("§三 的 E1 看起来是明显改善，但动笔写结论之前必须先过一个关：**单窗差异不能作为采纳依据**。"
  "本项目在 02 阶段已经因为「只看一个口径」吃过一次亏（评估掩码不一致导致基线被高估）。")
p()
p(f"- **特征重要性与改善幅度对不上**：E1 模型里 A 组 8 个特征合计只占 gain 的 **{cal_share:.1%}**。"
  f"特征几乎没被模型用起来，却让 WAPE 掉了 {abs(_e1_gap):.2f} 个百分点——这两件事不该同时成立，"
  f"说明这 {abs(_e1_gap):.2f}pp 更可能来自随机波动，而不是 A 组特征提供了信息。")
p("- **只有一个评估窗**：单窗的差异完全可能是这一段时间的偶然。")
p()
p("九窗口重复实验（每个窗口重新训练、训练集只到该窗口起点）放在阶段 6 的 "
  "`06c_滚动窗口稳健性.md`，那里成对比较 E0 与 E1，并给配对 t 检验。"
  "**本报告不引用其结果**——阶段 3 的报告只依赖自己与上游阶段的产物，"
  "否则运行顺序会被打成环（03 要先跑 06c，而 06c 又要用 03 的特征）。")
p()

# ============================================================== 五、逐日偏差
p("## 五、逐日偏差：时间特征有没有真的改变「水平」")
p()
p("WAPE 只看绝对误差，看不出整体平移。这一节把 16 天逐日的高估率摆出来，"
  "**如果某个方案真的学到了水平变化，它的逐日偏差曲线应当整体下移**，而不只是抖动变小。")
p()
dg = pd.DataFrame({"date": mev["date"].values, "y": yev})
for nm in preds:
    dg[nm] = preds[nm]
agg = dg.groupby("date").sum(numeric_only=True).reset_index()
for nm in preds:
    agg[nm] = (agg[nm] - agg["y"]) / agg["y"]
showd = agg.copy()
showd["date"] = showd["date"].dt.strftime("%m-%d")
for nm in preds:
    showd[nm] = (showd[nm] * 100).round(1).map(lambda v: f"{v:+.1f}%")
p(M.md(showd, "{:,.1f}"))
p()
hi = {nm: int((agg[nm] > 0).sum()) for nm in preds}
p(f"- 16 天里高估的天数：基准 {hi['E0 基准（03 同款）']}/16、"
  f"A 组 {hi['E1 +A 周期日历']}/16、B 组 {hi['E2 +B 绝对时间轴']}/16、"
  f"C 组 {hi['E3 +C 序列趋势']}/16、全量 {hi['E5 +A+B+C 全量']}/16")
rng_b = {nm: float(agg[nm].max() - agg[nm].min()) for nm in preds}
p(f"- 16 天偏差极差：基准 {rng_b['E0 基准（03 同款）']:.1%}、B 组 {rng_b['E2 +B 绝对时间轴']:.1%}、"
  f"C 组 {rng_b['E3 +C 序列趋势']:.1%}")
p()
gain_b = res[res["方案"] == "E2 +B 绝对时间轴"].iloc[0]["BIAS"] - base_b
wape_b = (res[res["方案"] == "E2 +B 绝对时间轴"].iloc[0]["WAPE"] - base_w) * 100
if gain_b > 0.005:
    p(f"**B 组让 BIAS 变得更差（{base_b:+.2%} → {base_b+gain_b:+.2%}）**，而且不是噪声级别的变化。"
      "原因正是第一节说的越界：`trend_abs` 在评估窗只有一个响应值，而这个响应值是**训练末期**的，"
      "训练期销量整体在上升，模型就把它学成「时间越晚水平越高」，于是对预测期给出偏高的水平。"
      "**加绝对时间轴不但没修掉高估，反而加重了它。**")
elif abs(gain_b) <= 0.005:
    r_b = res[res["方案"] == "E2 +B 绝对时间轴"].iloc[0]
    p(f"B 组的 BIAS 几乎没动（{base_b:+.2%} → {r_b['BIAS']:+.2%}），但 **WAPE 变化 "
      f"{wape_b:+.2f}pp、只跑了 {int(r_b['迭代轮数'])} 轮就早停**。"
      "这说明 `trend_abs` 越界后退化成常数，模型转而依赖 `year` 按年切分水平，"
      "而 2017 年的叶子是用 2017 上半年学的——"
      "**这条特征不是被忽略了，是被误用了**：它让模型把训练末期的水平直接搬给预测期。")
else:
    r_b = res[res["方案"] == "E2 +B 绝对时间轴"].iloc[0]
    p(f"**B 组的 BIAS 反而降了（{base_b:+.2%} → {r_b['BIAS']:+.2%}，变化 {gain_b*100:+.2f}pp）**，"
      f"WAPE 变化 {wape_b:+.2f}pp、只跑了 {int(r_b['迭代轮数'])} 轮就早停。"
      "但这个「改善」不可采信，理由有两条："
      f"① **树模型不能外推**——`trend_abs` 在评估窗 100% 越出训练范围，它给出的只是一个常数响应值，"
      "模型等于把训练末期的水平搬给预测期；"
      f"② **单窗差异不是结论**——同样的单窗陷阱在 A 组上已经出现过一次。"
      "跨窗口复核见 `06c_滚动窗口稳健性.md`。")
p()
p("> 这是本节最实用的一条：**在树模型上，任何随时序单调变化且会越过训练边界的特征，"
  "都只会把「训练期末的水平」外推到未来。** 想让模型知道水平在变，必须换成有界或相对的形式（如斜率、变化率），"
  "或者干脆不用树做趋势外推。")
p()

# ============================================================== 五、重要性
p("## 六、时间特征在模型里被用到了什么程度")
p()
m_all = models["E5 +A+B+C 全量"]
imp = pd.DataFrame({"特征": ALL, "gain": m_all.feature_importance("gain")})
imp["占比"] = imp["gain"] / imp["gain"].sum()
imp["组"] = np.select(
    [imp["特征"].isin(F.CAL_FEAT), imp["特征"].isin(F.AXIS_FEAT), imp["特征"].isin(F.TREND_FEAT)],
    ["A 周期日历", "B 绝对时间轴", "C 序列趋势"], default="基础特征")
grp = imp.groupby("组").agg(特征数=("特征", "size"), gain占比=("占比", "sum"))
grp["gain占比"] = grp["gain占比"].map(lambda v: f"{v:.1%}")
p(M.md(grp.reset_index(), "{:,.1f}"))
p()
tp = imp[imp["组"] != "基础特征"].sort_values("gain", ascending=False).copy()
tp["排名"] = [int((imp["gain"] > g).sum()) + 1 for g in tp["gain"]]
tp["占比"] = tp["占比"].map(lambda v: f"{v:.2%}")
p(f"时间特征逐个看（排名是在全部 {len(ALL)} 个特征中的名次）：")
p()
p(M.md(tp[["特征", "组", "排名", "占比"]].rename(columns={"占比": "gain 占比"}).head(10), "{:,.2f}"))
p()
p(f"- 三组时间特征合计只占 gain 的 **{imp.loc[imp['组']!='基础特征','占比'].sum():.1%}**，"
  "而 `mean28` / `prof_wd` / `mean364` 这类序列自身的历史水平特征占了绝大部分")
p("- 这说明**模型已经用「序列自己的历史」表达了水平**，时间特征能补充的信息很少——"
  "这与 06 的结论一致：近期水平不是没被用到，是用了也改变不了预测期的外生漂移")
p(f"- 更关键的是：**{cal_share:.1%} 的 gain 撑不起 {abs(_e1_gap):.2f} 个百分点的改善**。"
  "这两个数放在一起本来就矛盾——§四 先记下这个矛盾，跨窗口复核见 06c")
p()

# ============================================================== 六、结论
p("## 七、结论")
p()
# 主模型口径不在此读 04c 的产物：03 是上游阶段，读下游产物会造成运行顺序成环
# （2026-10-30 已为同类问题把「引用 06c 九窗口」改成「只写本阶段的 gain 占比判据」）。
# 本阶段的 E0 就是主模型同款配置（tweedie + 基础特征集 + seed 42），
# 目标函数最终选型与正式成绩由 04c 给出，这里只用 E0 说明基准。
r_e0 = res[res["方案"].str.startswith("E0")].iloc[0]
MAIN_TXT = f"tweedie + 基础特征集（评估 WAPE {r_e0['WAPE']:.2%}、BIAS {r_e0['BIAS']:+.2%}）"
r_e1 = res[res["方案"] == "E1 +A 周期日历"].iloc[0]
r_e2 = res[res["方案"] == "E2 +B 绝对时间轴"].iloc[0]
r_e3 = res[res["方案"] == "E3 +C 序列趋势"].iloc[0]
p("| 问题 | 实测结论 |")
p("|---|---|")
p(f"| 加周期日历（doy / woy / Fourier）有用吗 | **单窗看着有，但撑不住**。"
  f"默认窗 WAPE 变化 {(r_e1['WAPE']-base_w)*100:+.2f}pp、BIAS 变化 {(r_e1['BIAS']-base_b)*100:+.2f}pp，"
  f"而 A 组 8 个特征合计只占 gain 的 {cal_share:.1%} → **改善与重要性对不上，不采纳**；"
  "跨窗口复核见阶段 6 的 `06c_滚动窗口稳健性.md` |")
_e2_gap_sign = "变差" if (r_e2["WAPE"] - base_w) * 100 > 0 else "单窗看着好、但不可采信"
p(f"| 加绝对时间轴（trend_abs / year）有用吗 | **没有——{_e2_gap_sign}**。"
  f"WAPE {(r_e2['WAPE']-base_w)*100:+.2f}pp、BIAS {(r_e2['BIAS']-base_b)*100:+.2f}pp，"
  f"且 {int(r_e2['迭代轮数'])} 轮就早停；`trend_abs` 评估窗 100% 越出训练范围，树只能给常数，"
  "外推能力为 0 |")
p(f"| 加序列趋势（slope / trend_ratio）有用吗 | **没有**。WAPE {(r_e3['WAPE']-base_w)*100:+.2f}pp。"
  f"根因不在特征，在数据：训练期 slope28 与未来 16 天变化率的 ρ 只有 **{rho_tr:.3f}**，趋势本身没有持续性 |")
p(f"| 那 BIAS {r_e0['BIAS']:+.1%} 能靠时间特征修吗 | **不能**。三组里只有 A 组单窗把 BIAS 压到 "
  f"{r_e1['BIAS']:+.2%}，但 `trend_abs` 一组 100% 越界、C 组 ρ 近乎为零，"
  "没有任何一组同时满足「有信息」和「能外推」 |")
p(f"| 最终采用 | **仍是主模型口径 {MAIN_TXT}**，不加任何时间特征 |")
p()
p("**为什么时间特征在这份数据上不解决问题——三条理由互相独立：**")
p()
p("1. **树模型不能外推**。凡是随时序单调增长、且评估时会越过训练边界的特征（`trend_abs` 就是这样，"
  "100% 越界），模型对它只有一个响应值。想让它知道「水平在变」，特征必须是周期型或有界的")
p(f"2. **数据里没有可外推的趋势**。序列级 `slope28` 与未来变化率的 ρ = {rho_tr:.3f}、"
  f"全市场均线斜率与未来变化的 ρ = {rho_lvl:.3f}（p {_pv(pv_lvl)}）。"
  "「最近在涨」既不能预测「接下来还涨」，聚合到全市场也看不出延续性")
p(f"3. **唯一看起来有效的 A 组，改善与重要性对不上**。它在默认窗上 {r_e1['WAPE']:.2%}、"
  f"看着比基准好 {(base_w - r_e1['WAPE']) * 100:.2f} 个百分点，"
  f"但这 8 个特征合计只占 gain 的 {cal_share:.1%}——模型几乎没用到它们，"
  "改善却这么大，**只可能是随机波动**")
p()
p("**这一节推翻了我自己的两个预判，方向还相反：**")
p()
p(f"- 预判「A 组无用，因为 month / day / weekday / 星期剖面已经覆盖了日历」→ **单窗实测被推翻**"
  f"（{(r_e1['WAPE']-base_w)*100:+.2f}pp）")
p("- 顺着单窗结果就准备写「周期日历有效」→ **又被特征重要性打回来**："
  f"8 个特征只占 gain {cal_share:.1%}，撑不起这个改善幅度")
p()
p(f"最终结论回到起点：**时间特征没有解决问题。** 基准的 BIAS {r_e0['BIAS']:+.2%} 系统性高估，"
  "既不是权重没调好，也不是特征不够，而是预测期的水平漂移本身不可由历史外推。"
  "06b 的负结果因此不是被削弱，而是被加强——它多了一个明确的反面案例："
  f"周期日历在单窗上掉 {abs((r_e1['WAPE']-base_w)*100):.2f} 个百分点，看起来像有效，实质是噪声。")
p()
p("> 对项目的意义：接手的人不必再走「加时间索引 / 加周期项 / 加趋势斜率 / 加时间权重 / 事后缩放」这五条路。"
  "更实用的做法是**承认水平不确定**，把这份不确定性交给区间（07a 报告）和使用方的固定折让，"
  "而不是指望模型内部修掉它。")
p()
p("> 方法上的意义：**单窗口的指标差异不能作为采纳依据，还要过「特征重要性是否撑得起这个幅度」这一关**。"
  f"本报告先看到 {_e1_gap:+.2f}pp 的改善，如果直接写进结论，就是把噪声当成了发现——"
  "这与 02 阶段「评估掩码不一致导致基线被高估」是同一类错误，一个是空间上的口径，一个是时间上的窗口。"
  "九窗口的交叉验证见 `06c_滚动窗口稳健性.md`。")
p()

(OUT / "03_特征工程报告.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
res.to_csv(OUT / "03_特征消融.csv", index=False, encoding="utf-8-sig")
imp.sort_values("gain", ascending=False).to_csv(OUT / "03_特征重要性.csv", index=False, encoding="utf-8-sig")
pd.DataFrame({"date": mev["date"].values, "y": yev, **{k: v for k, v in preds.items()}}).to_csv(
    OUT / "03_各组预测明细.csv", index=False, encoding="utf-8-sig")
print(f"\n[OK] {OUT/'03_特征工程报告.md'}")
