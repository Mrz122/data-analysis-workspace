# -*- coding: utf-8 -*-
"""阶段 5a · 误差诊断

主模型 WAPE 已达标，但 BIAS 持续为正（系统性高估）。本脚本把高估拆到
「天 / 提前期 / 月份 / 品类」四个维度，判断它是随机误差还是可解释的结构问题。

产出 out/05a_误差诊断.md。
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


import json
det = pd.read_csv(OUT / "04c_预测明细.csv", parse_dates=["date"])
tr = D.load_raw("train")
# 训练样本覆盖范围从 04c 的元信息读，不写死——首版写成「2015-10 起」，
# 实际最早的目标日是 2015-08-11，差两个月（2026-10-30 审计修正）。
META = json.loads((OUT / "04c_pred_meta.json").read_text(encoding="utf-8"))
TRAIN_START = META["train_target_start"]
TRAIN_END = META["train_target_end"]
N_STARTS = META["n_starts"]
_mp = pd.read_csv(OUT / "04c_模型对比.csv")
_mp = _mp[_mp["模型"] == META["model"]].iloc[0]
MAIN_WAPE, MAIN_BIAS = float(_mp["WAPE"]), float(_mp["BIAS"])

buf = []
def p(s=""):
    buf.append(s); print(s)

p("# 05a 误差诊断报告 · 门店销量时序预测")
p()
p(f"> 数据源：`04c_预测明细.csv`（{len(det):,} 行）。主模型 WAPE **{MAIN_WAPE:.2%}**、BIAS **{MAIN_BIAS:+.2%}**。")
p()

# ---------------------------------------------------------------- 1 逐日
p("## 一、逐日误差：高估是不是集中在某几天")
p()
dd = (det.groupby("date").agg(y=("y", "sum"), pred=("pred", "sum")).reset_index())
dd["误差率"] = (dd["pred"] - dd["y"]) / dd["y"]
dd["weekday"] = dd["date"].dt.weekday.map(
    dict(enumerate(["周一", "周二", "周三", "周四", "周五", "周六", "周日"])))
show = dd.copy()
show["y"] = show["y"].round(0)
show["pred"] = show["pred"].round(0)
show["误差率"] = (show["误差率"] * 100).round(1).astype(str) + "%"
show["date"] = show["date"].dt.strftime("%m-%d")
p(M.md(show[["date", "weekday", "y", "pred", "误差率"]], "{:,.0f}"))
p()
p(f"- 16 天里 **{(dd['误差率'] > 0).sum()} 天高估**、{(dd['误差率'] <= 0).sum()} 天低估，"
  f"误差率区间 [{dd['误差率'].min():+.1%}, {dd['误差率'].max():+.1%}]")
p(f"- 误差率与星期相关：周末（周六日）平均 {(dd[dd.weekday.isin(['周六','周日'])]['误差率'].mean()):+.1%}，"
  f"工作日平均 {(dd[~dd.weekday.isin(['周六','周日'])]['误差率'].mean()):+.1%}")
p()

# ---------------------------------------------------------------- 2 按提前期
p("## 二、按提前期 h：误差到底随距离怎么变")
p()
h_ = det.groupby("h").apply(lambda d: pd.Series({
    "WAPE": np.abs(d.pred - d.y).sum() / d.y.sum(),
    "BIAS": (d.pred - d.y).sum() / d.y.sum(),
    "实际日均": d.y.mean()}), include_groups=False).reset_index()
h_show = h_.copy()
h_show["WAPE"] = (h_show["WAPE"] * 100).round(1).astype(str) + "%"
h_show["BIAS"] = (h_show["BIAS"] * 100).round(1).astype(str) + "%"
p(M.md(h_show, "{:,.1f}"))
p()
# 把 weekday 挂到 h 上（每个 h 对应固定的一天，所以一一对应）
h_["wd"] = h_["h"].map(det.assign(wd=det.date.dt.weekday).groupby("h")["wd"].first())
we, wk = h_[h_.wd >= 5], h_[h_.wd < 5]
# 逐日最大误差的两天（不写死日期，防止报告与产物脱节）
_top = dd.sort_values("误差率", ascending=False).head(2)
_top2 = [(r["date"].strftime("%m-%d"), r["weekday"], r["误差率"]) for _, r in _top.iterrows()]
p(f"- **误差不随提前期上升**：h=1 时 {h_.iloc[0]['WAPE']:.1%}、h=8 时 {h_.iloc[7]['WAPE']:.1%}，"
  f"16 个提前期在 **[{h_.WAPE.min():.1%}, {h_.WAPE.max():.1%}]** 之间波动，与 h 无单调关系")
p(f"- **波动由星期驱动**：周末 4 个提前期 WAPE 均值 **{we.WAPE.mean():.1%}**，工作日 **{wk.WAPE.mean():.1%}**，相差 {(we.WAPE.mean()-wk.WAPE.mean())*100:.1f} 个百分点")
p()
p("→ 这个任务的难点不是「预测多远」，而是「预测周末」。周六日的销量形态更难从历史外推，"
  f"逐日误差最大的两天 {_top2[0][0]}（{_top2[0][1]}）{_top2[0][2]:+.1%}、"
  f"{_top2[1][0]}（{_top2[1][1]}）{_top2[1][2]:+.1%} 都落在周末，就是同一个原因。")
p()

# ---------------------------------------------------------------- 3 季节性水平
p("## 三、高估的根因：8 月是不是淡季")
p()
d0 = tr.groupby("date").sales.sum()
_EV_YEAR = int(dd["date"].dt.year.iloc[0])          # 评估窗年份，不写死
rows = []
for y in range(_EV_YEAR - 2, _EV_YEAR + 1):
    for m in (6, 7, 8):
        seg = d0[(d0.index.year == y) & (d0.index.month == m)]
        if len(seg) == 0:
            continue
        rows.append({"年": str(y), "月": f"{m}月", "日均销量": seg.mean(),
                     "相对该年已知日均": seg.mean() / d0[d0.index.year == y].mean()})
p(M.md(pd.DataFrame(rows), "{:,.2f}"))
p()
p("> 分母是「该年数据里已有的全部天数」的日均。2017 年只到 8 月 15 日，所以它的分母不含 9–12 月，"
  "与其他三年不完全可比——**这张表只用于看「8 月相对 7 月」的方向，不用于跨年比较**。")
p()
_ev_m = int(dd["date"].dt.month.iloc[0])
aug = d0[(d0.index.year == _EV_YEAR) & (d0.index.month == _ev_m)]
jul = d0[(d0.index.year == _EV_YEAR) & (d0.index.month == _ev_m - 1)]
p(f"- {_EV_YEAR} 年 {_ev_m} 月前 {len(aug)} 天日均 **{aug.mean():,.0f}** 件，"
  f"{_ev_m - 1} 月日均 **{jul.mean():,.0f}** 件，"
  f"**{_ev_m} 月比 {_ev_m - 1} 月低 {(1-aug.mean()/jul.mean()):.1%}**")
p()
_dec_years = sorted({int(d.year) for d in d0.index if pd.Timestamp(d).month == 12})
p(f"模型的训练样本横跨 **{TRAIN_START} ~ {TRAIN_END}**（{N_STARTS} 个起点 × 16 天），"
  f"其中含 {len(_dec_years)} 个 12 月旺季（{'、'.join(map(str, _dec_years))}）。")
p("**模型学到的「水平」是这批样本的加权平均，比 8 月的真实水平略高** → 预测整体上浮。")
p()
p("这就是 BIAS 为正的来源：**不是模型偏了，是训练期的水平分布与预测期不匹配**（分布漂移）。")
p()

# ---------------------------------------------------------------- 4 分品类
p("## 四、分品类 BIAS：高估是普遍的还是集中在少数品类")
p()
fc = (det.groupby("family").apply(lambda d: pd.Series({
    "销量": d.y.sum(),
    "BIAS": (d.pred - d.y).sum() / max(d.y.sum(), 1e-9),
    "WAPE": np.abs(d.pred - d.y).sum() / max(d.y.sum(), 1e-9)}), include_groups=False)
      .reset_index().sort_values("销量", ascending=False).head(12))
fs = fc.copy()
fs["销量"] = (fs["销量"] / det.y.sum() * 100).round(2).astype(str) + "%"
fs["BIAS"] = (fs["BIAS"] * 100).round(1).astype(str) + "%"
fs["WAPE"] = (fs["WAPE"] * 100).round(1).astype(str) + "%"
fs["销量"] = "占比 " + fs["销量"]
p(M.md(fs.rename(columns={"销量": "销量占比"}), "{:,.0f}"))
p()
p(f"- 头部 12 个品类中 **{(fc.BIAS > 0).sum()} 个高估**，BIAS 区间 [{fc.BIAS.min():+.1%}, {fc.BIAS.max():+.1%}]")
p("- 高估是**普遍现象**，不是个别品类拖累 → 进一步说明是全局水平问题，而不是品类结构问题。")
p()

# ---------------------------------------------------------------- 5 多维分解
p("## 五、误差的多维分解：哪些维度真的解释误差")
p()
p("单看总 WAPE 会说「误差 15%」，但它回答不了「错在哪些店、哪种状态下」。"
  "这一节把评估窗的误差按**门店属性 / 促销状态 / 假日**拆开，判断误差是均匀分布还是有结构。")
p()
p("> 四个读法约定：**WAPE** 看该组内的相对误差；**误差贡献**看该组占总绝对误差的份额"
  "（样本多的大组天然贡献大）；**销量份额**是它的对照基准；"
  "**超额 = 误差贡献 − 销量份额**，正值表示这一类的误差比它的体量更重、负值表示更轻。")
p("> 只有超额明显偏离 0 的维度才值得下结论，否则只能说「误差跟着体量走」。")
p()

# 维度表合并：只取评估窗那 16 天的面板切片，避免整表 join
_ev_dates = pd.DatetimeIndex(sorted(det["date"].dt.normalize().unique()))
_pn = D.load_panel()
_pn = _pn[_pn["date"].isin(_ev_dates)][["date", "store_nbr", "family", "onpromotion"]]
dm = det.merge(_pn, on=["date", "store_nbr", "family"], how="left")
_st = D.load_stores()
dm = dm.merge(_st[["store_nbr", "type", "state", "cluster", "city"]], on="store_nbr", how="left")
_hd = D.holiday_daily(D.load_raw("holidays"))
dm = dm.merge(_hd[["date", "is_holiday", "h_locale"]], on="date", how="left")
dm["is_holiday"] = dm["is_holiday"].fillna(0).astype(int)
dm["h_locale"] = dm["h_locale"].fillna("非假日")
dm["促销状态"] = np.where(dm["onpromotion"] > 0, "在促", "未在促")
dm["假日状态"] = np.where(dm["is_holiday"] > 0, dm["h_locale"] + "假日", "非假日")
assert dm["type"].notna().all(), "门店属性未全部匹配上，检查 02_stores.parquet"
assert dm["onpromotion"].notna().all(), "促销位未全部匹配上，检查 02_panel.parquet"

_TAE = float((dm["pred"] - dm["y"]).abs().sum())


def dim_stat(col, top=None):
    g = (dm.groupby(col).apply(lambda d: pd.Series({
        "行数": len(d),
        "销量": d.y.sum(),
        "WAPE": np.abs(d.pred - d.y).sum() / max(d.y.sum(), 1e-9),
        "BIAS": (d.pred - d.y).sum() / max(d.y.sum(), 1e-9),
        "绝对误差": np.abs(d.pred - d.y).sum()}), include_groups=False)
        .reset_index().sort_values("绝对误差", ascending=False))
    g["销量份额"] = g["销量"] / dm.y.sum()
    g["误差贡献"] = g["绝对误差"] / _TAE
    if top is not None and len(g) > top:
        head = g.head(top)
        rest = g.iloc[top:]
        head = pd.concat([head, pd.DataFrame([{
            col: f"其余 {len(rest)} 组", "行数": int(rest["行数"].sum()),
            "销量": rest["销量"].sum(), "WAPE": rest["绝对误差"].sum() / max(rest["销量"].sum(), 1e-9),
            "BIAS": float("nan"), "绝对误差": rest["绝对误差"].sum(),
            "销量份额": rest["销量份额"].sum(), "误差贡献": rest["误差贡献"].sum()}])],
            ignore_index=True)
        g = head
    return g


_DIM_ROWS = []


def show_dim(g, label, col):
    for _, _r in g.iterrows():
        _DIM_ROWS.append({"维度": label, "组": _r[col], "行数": int(_r["行数"]),
                          "销量份额": float(_r["销量份额"]),
                          "WAPE": float(_r["WAPE"]), "BIAS": float(_r["BIAS"]),
                          "误差贡献": float(_r["误差贡献"]),
                          "超额误差pp": float((_r["误差贡献"] - _r["销量份额"]) * 100)})
    t = g.copy()
    # 超额误差先算（此时两列还是数值），再统一转字符串——顺序反了会变成 str - str 报错
    t["超额"] = ((t["误差贡献"] - t["销量份额"]) * 100).map(lambda v: f"{v:+.1f}pp")
    t["WAPE"] = (t["WAPE"] * 100).round(1).astype(str) + "%"
    t["BIAS"] = t["BIAS"].map(lambda v: "—" if pd.isna(v) else f"{v * 100:+.1f}%")
    t["销量份额"] = (t["销量份额"] * 100).round(1).astype(str) + "%"
    t["误差贡献"] = (t["误差贡献"] * 100).round(1).astype(str) + "%"
    t["行数"] = t["行数"].map(lambda v: f"{int(v):,}")
    t["销量"] = t["销量"].map(lambda v: f"{v:,.0f}")
    p(f"**{label}**")
    p()
    p(M.md(t[[col, "行数", "销量份额", "WAPE", "BIAS", "误差贡献", "超额"]], "{:,.1f}"))
    p()
    return g


# --- 判读工具：超额误差 = 误差贡献 − 销量份额
# 只有「超额」显著的两个方向才值得写结论：>+2pp 说明这类被高估权重地错；
# 绝对值 <2pp 只能说「误差跟着体量走」，不能编叙事。
def excess_txt(g, col):
    r = g.copy()
    r["超额"] = (r["误差贡献"] - r["销量份额"]) * 100
    worst = r.loc[r["超额"].idxmax()]
    best = r.loc[r["超额"].idxmin()]
    span = float(r["超额"].max() - r["超额"].min())
    return worst, best, span


# --- 门店类型
g_type = show_dim(dim_stat("type"), "按门店类型", "type")
_w, _b, _span = excess_txt(g_type, "type")
p(f"- 类型间 WAPE 极差 **{(g_type['WAPE'].max() - g_type['WAPE'].min()) * 100:.1f}pp**"
  f"（{g_type.loc[g_type['WAPE'].idxmax(), 'type']} 最差 {g_type['WAPE'].max():.1%}、"
  f"{g_type.loc[g_type['WAPE'].idxmin(), 'type']} 最好 {g_type['WAPE'].min():.1%}）。")
p(f"- 超额误差（误差贡献 − 销量份额）跨度 **{_span:.1f}pp**，最大是 {_w['type']}（{_w['超额']:+.1f}pp）、"
  f"最小是 {_b['type']}（{_b['超额']:+.1f}pp）→ "
  + ("**误差基本跟着门店体量走**，不需要按店型分别建模。"
     if _span < 4 else
     ("**存在偏差但幅度有限**：单靠店型解释不了全部误差，可作为分店型监控的依据，不足以支撑分店型建模。"
      if _span < 8 else "**存在明显的店型偏差**，值得按店型分别看模型表现。")))
p()

# --- 州
g_state = show_dim(dim_stat("state", top=6), "按州（误差贡献前 6 + 其余合计）", "state")
_s0 = g_state.iloc[0]
_rest = g_state.iloc[-1]
_is_rest = str(_rest["state"]).startswith("其余")
_w2, _b2, _span2 = excess_txt(g_state[~g_state["state"].astype(str).str.startswith("其余")], "state")
_ex0 = (_s0['误差贡献'] - _s0['销量份额']) * 100
p(f"- 误差贡献最大的州是 **{_s0['state']}**：销量份额 {_s0['销量份额']:.1%}、误差贡献 {_s0['误差贡献']:.1%}"
  f"（超额 {_ex0:+.1f}pp）→ "
  + ("**与体量匹配，不是异常项。**" if abs(_ex0) < 3 else
     ("**误差贡献低于其销量体量**，说明该州相对好预测；要看的是超额为正的州。" if _ex0 < 0
      else "**误差贡献超出其销量体量**，需要单独排查。")))
_pos = g_state[(g_state["误差贡献"] - g_state["销量份额"]) * 100 > 3]
if len(_pos):
    p("- 超额为正（>3pp）的州：" + "、".join(
        f"**{r['state']}**（{r['误差贡献']:.1%} vs 销量 {r['销量份额']:.1%}）" for _, r in _pos.iterrows())
      + " —— 这些才是需要单独看的，但要先扣掉它们占总误差的份额再判断优先级。")
    p()
if _is_rest:
    p(f"- 其余 {str(_rest['state']).replace('其余 ', '').replace(' 组', '')} 个州合计只占误差 "
      f"{_rest['误差贡献']:.1%}、销量 {_rest['销量份额']:.1%}；各州之间超额误差跨度 {_span2:.1f}pp。"
      "→ **不构成「某个地区拖垮全局」的证据**，不必按地区做差异化建模。")
p()

# --- 促销
g_promo = show_dim(dim_stat("促销状态"), "按促销状态", "促销状态")
_pp = g_promo.set_index("促销状态")
_n_promo_rows = int(_pp.loc["在促", "行数"]) if "在促" in _pp.index else 0
_promo_row_share = _n_promo_rows / len(dm)
_ex_promo = (_pp.loc["在促", "误差贡献"] - _pp.loc["在促", "销量份额"]) * 100
p(f"- 在促行占 **{_promo_row_share:.1%}** 的行数、**{_pp.loc['在促', '销量份额']:.1%}** 的销量、"
  f"**{_pp.loc['在促', '误差贡献']:.1%}** 的绝对误差（超额 {_ex_promo:+.1f}pp）。")
_we_p = _pp.loc["在促", "WAPE"]
_we_np = _pp.loc["未在促", "WAPE"]
p(f"- 在促 WAPE **{_we_p:.1%}** vs 未在促 **{_we_np:.1%}** → "
  + ("**促销期并没有更难预测**；误差贡献高只是因为促销行占了绝大多数销量。"
     "这与 04c §三「去掉促销特征模型几乎不动」互相印证：促销决定销量在哪，不决定误差在哪。"
     if _we_p <= _we_np else
     "**促销期相对误差更高**，与 04c §三的消融结论要分开读：促销特征无增量 ≠ 促销期好预测。"))
p()

# --- 假日
g_hol = show_dim(dim_stat("假日状态"), "按假日状态", "假日状态")
_hh = g_hol.set_index("假日状态")
_non = _hh.loc["非假日"] if "非假日" in _hh.index else None
_hol_rows = _hh.drop(index=["非假日"], errors="ignore")
_row_share_h = _hol_rows["行数"].sum() / len(dm)
_err_share_h = _hol_rows["误差贡献"].sum()
_ex_h = (_err_share_h - _hol_rows["销量份额"].sum()) * 100
p(f"- 假日行占 **{_row_share_h:.1%}** 的行数、**{_hol_rows['销量份额'].sum():.1%}** 的销量，"
  f"贡献 **{_err_share_h:.1%}** 的绝对误差（超额 {_ex_h:+.1f}pp）。")
if _non is not None:
    _worst_h = _hol_rows["WAPE"].idxmax()
    p(f"- 其中 {_worst_h} 的 WAPE 最高（{_hol_rows.loc[_worst_h, 'WAPE']:.1%}），"
      f"非假日为 {_non['WAPE']:.1%} → "
      + ("假日行误差偏高，但占比小，不改变全局结论。"
         if _ex_h < 3 else "**假日是误差的结构性来源**，应作为单独口径上报（假日/非假日分开算）。"))
p()

# --- 水平漂移的量化
_T = pd.Timestamp(META["T"])
_base28 = float(d0[(d0.index > _T - pd.Timedelta(days=28)) & (d0.index <= _T)].mean())
_ev_act = float(dd["y"].mean())
_ev_pred = float(dd["pred"].mean())
p("### 5.1 水平漂移有多大：把 BIAS 拆成「预测水平 vs 真实水平」")
p()
p("| 口径 | 日总量日均（件） | 相对训练末 28 天 |")
p("|---|---|---|")
p(f"| 训练末 28 天（≤ T = {_T.date()}） | {_base28:,.0f} | 100.0% |")
p(f"| 评估窗实际 | {_ev_act:,.0f} | {_ev_act / _base28:.1%} |")
p(f"| 模型预测 | {_ev_pred:,.0f} | {_ev_pred / _base28:.1%} |")
p()
_r_act, _r_pred = _ev_act / _base28 - 1, _ev_pred / _base28 - 1
p(f"- 评估窗真实水平相对训练末 28 天是 **{_r_act:+.1%}**，模型给出的预测水平是 **{_r_pred:+.1%}**"
  f" → 预测 ÷ 实际 = **{(1 + MAIN_BIAS):.4f}**，与 BIAS {MAIN_BIAS:+.2%} 一致。")
if _r_pred > 0 and _r_act < 0:
    p(f"- **方向是反的**：真实水平下滑 {_r_act:.1%}，模型却把水平抬高了 {_r_pred:.1%}"
      "（因为它学到的是训练样本的加权平均水平，而训练集含旺季月份）。"
      "这比「模型跟着近期走但幅度不够」更严重——**模型根本没跟随近期的下行**，"
      "所以 06b 的三条「让模型更信近期」的改法只能改变它信多少，改不了它信的是一段含旺季的历史。")
elif _r_pred < 0 and _r_act < 0:
    p(f"- **方向一致但幅度不够**：模型跟着近期下调了 {abs(_r_pred):.1%}，真实下滑 {abs(_r_act):.1%}"
      f" → 差额 {abs(_r_pred - _r_act):.1%} 就是 BIAS 的来源。"
      "这也解释了 06b 的改法为什么不够：它们能修正方向，改不了幅度。")
else:
    p(f"- 预测水平 {_r_pred:+.1%} vs 真实水平 {_r_act:+.1%}：差额 {_r_pred - _r_act:+.1%} 即 BIAS 来源。")
p()

# ---------------------------------------------------------------- 6 结论
p("## 六、要不要改模型")
p()
p("| 方案 | 做法 | 预期 | 代价 |")
p("|---|---|---|---|")
p("| A 时间衰减权重 | 训练样本按距今远近给权重，让模型更信近期水平 | 可能压低 BIAS | 需重训，且要重新验证不会伤 WAPE |")
p("| B 加更近期特征 | 补 mean7 / mean14 | 同上 | 同上 |")
p("| C 事后水平校正 | 用训练末期水平与样本均值的比率做缩放 | 直接消 BIAS | 等于人为调参，需在验证集上证明 |")
p("| D 不动 | 如实报告 BIAS | 无 | 部署时需说明「整体略高估」 |")
p()
p(f"**当前结论：先如实记录 BIAS（{MAIN_BIAS:+.2%}），不急着调。** 理由：这个量级在零售补货场景可由安全库存吸收；"
  f"但如果用途是「按预测值直接下采购单」，{MAIN_BIAS:.2%} 的系统性高估会逐期累积成库存积压，那时必须处理。")
p()

pd.DataFrame(_DIM_ROWS).to_csv(OUT / "05a_多维误差.csv", index=False, encoding="utf-8-sig")

# 水平漂移量化单独落盘：07b 与契约要引用「预测水平 vs 真实水平」，不许手抄
pd.DataFrame([
    {"项": "训练末28天日总量日均", "值": _base28},
    {"项": "评估窗实际日均", "值": _ev_act},
    {"项": "模型预测日均", "值": _ev_pred},
    {"项": "实际相对训练末", "值": _r_act},
    {"项": "预测相对训练末", "值": _r_pred},
    {"项": "预测÷实际", "值": _ev_pred / _ev_act},
]).to_csv(OUT / "05a_水平漂移.csv", index=False, encoding="utf-8-sig")

(OUT / "05a_误差诊断.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
print(f"\n[OK] {OUT/'05a_误差诊断.md'}")
