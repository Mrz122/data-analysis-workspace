# -*- coding: utf-8 -*-
"""阶段 4a · 经典零基线（直接多步口径）

先钉死「不做任何学习能到什么水平」，后续模型必须显著低于它才算有效。

口径纪律：真实场景是站在 T 日一次性预测 T+1 ~ T+16。所有基线只允许用 T 及之前的数据；
另附 B7 滚动口径作对照（用到窗口内真值，不可上线），仅用于量化口径差异。

产出 out/04a_经典基线报告.md、04a_基线结果.csv、04a_分品类基线.csv。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, HORIZON
import data as D
import metrics as M

import numpy as np
import pandas as pd

H = HORIZON

panel = D.load_panel()
mat = D.to_matrix(panel, "sales")
dates = mat.columns
ev_dates = dates[-H:]            # T+1 ~ T+16
T = dates[-H - 1]                # 预测起点
tr_dates = dates[dates <= T]
hist = mat[tr_dates]
actual = mat[ev_dates].values.ravel()

print(f"序列 {len(mat):,} | T = {T.date()} | 预测 {ev_dates[0].date()} ~ {ev_dates[-1].date()}（{H} 天）")

wd_ev = np.array([d.weekday() for d in ev_dates])


def profile(df):
    """对给定窗口求「序列 × weekday」均值剖面。"""
    wd = pd.Series(df.columns.weekday, index=df.columns)
    p = df.T.groupby(wd).mean().T
    # groupby 会丢掉窗口内没出现过的星期几，此时列数 < 7，
    # 下面再把列名强行改成 range(n) 就会让星期标签整体错位。
    assert p.shape[1] == 7, f"窗口未覆盖全部 7 个星期（只有 {p.shape[1]} 个），标签会错位"
    p.columns = range(p.shape[1])
    return p


preds = {}

# B1 序列历史均值（T 前全部）
preds["B1 序列历史均值"] = np.repeat(hist.mean(axis=1).values[:, None], H, axis=1)

# B2 朴素·最后一次同星期（T 前 7 天内的对应 weekday）
p1 = profile(mat.loc[:, (dates > T - pd.Timedelta(days=7)) & (dates <= T)])
preds["B2 朴素·上周同日"] = p1[wd_ev].values

# B3 近 4 周同星期均值（T 前 28 天）
p4 = profile(mat.loc[:, (dates > T - pd.Timedelta(days=28)) & (dates <= T)])
preds["B3 近4周同星期均值"] = p4[wd_ev].values

# B4 序列 × weekday 剖面（全历史）
pA = profile(hist)
preds["B4 序列×星期剖面"] = pA[wd_ev].values

# B5 品类 × weekday 剖面（跨店均值，忽略门店差异）
fam = mat.index.get_level_values("family")
fam_prof = profile(hist.groupby(level=1).mean())
fam_map = {f: i for i, f in enumerate(fam_prof.index)}
rows = np.array([fam_map[f] for f in fam])
preds["B5 品类×星期剖面"] = fam_prof.values[np.ix_(rows, wd_ev)]

# B6 平推：全部用 T 当日值
preds["B6 T日值平推"] = np.repeat(hist.iloc[:, -1].values[:, None], H, axis=1)

# B7 【对照，不计入结论】与 B3 同方法、仅口径不同：评估窗内滚动取"前 28 天"均值
# 预测 T+h 时用到 T+1..T+h-1 的真实销量——线上拿不到，故不可上线
# ⚠️ 窗口必须与 B3 严格等长：B3 用 T-27..T（28 天），B7 必须用 d-28..d-1（28 天）。
#    首版写成 `dates > d - 28d` 只得 27 天，恰好丢掉与 d 同星期的 d-28，
#    使这一条对照的 WAPE 虚高 1.02pp，直接把结论写反（2026-10-30 审计修正）。
WIN = pd.Timedelta(days=28)


def roll_window(d):
    """滚动口径下预测日 d 所用的历史窗口（严格 28 天，且全部早于 d）。"""
    m = (dates >= d - WIN) & (dates < d)
    assert m.sum() == 28, f"{d.date()} 的滚动窗口只有 {m.sum()} 天，与 B3 的 28 天不等长"
    return m


preds["B7 B3同法·滚动口径（不可上线）"] = np.column_stack([
    profile(mat.loc[:, roll_window(d)])[d.weekday()].values for d in ev_dates])

# 口径自检：写进报告，防止以后又把窗口长度改错
_b3_days = int(((dates > T - WIN) & (dates <= T)).sum())
_b7_days = int(roll_window(ev_dates[0]).sum())

# ---------------------------------------------------------------- 评估
rows_out = []
for name, P_ in preds.items():
    m = M.metrics(actual, P_.ravel()); m["基线"] = name
    rows_out.append(m)
res = pd.DataFrame(rows_out)[["基线", "WAPE", "MAE", "RMSE", "BIAS", "n"]]

valid = res[~res["基线"].str.contains("不可上线")].sort_values("WAPE").reset_index(drop=True)
best = valid.iloc[0]
b7 = res[res["基线"].str.contains("不可上线")].iloc[0]

detail = []
for name, P_ in preds.items():
    df = pd.DataFrame({"family": np.repeat(fam.values, H), "y": actual, "p": P_.ravel()})
    g = (df.groupby("family")
           .apply(lambda d: pd.Series({"wape": np.abs(d.p - d.y).sum() / max(d.y.sum(), 1e-9)}),
                  include_groups=False))
    g["基线"] = name
    detail.append(g.reset_index())
det = pd.concat(detail, ignore_index=True)
det_v = det[~det["基线"].str.contains("不可上线")]
win = det_v.sort_values("wape").groupby("family").first()["基线"].value_counts()

# ---------------------------------------------------------------- 报告
buf = []
def p(s=""):
    buf.append(s); print(s)

p("# 零基线报告 · 项目8 门店销量时序预测")
p()
p(f"> 序列 {len(mat):,} 条；预测起点 **T = {T.date()}**，评估窗 **{ev_dates[0].date()} ~ {ev_dates[-1].date()}**（{H} 天，与 test 同长度）。")
p(f"> **所有基线只使用 T 日及之前的数据**，与线上一次性预测 16 天的场景同口径。")
p()
p("## 一、口径修正说明（先说清楚，否则数字会被误读）")
p()
p("本报告第一版用 `shift(7)` 在评估窗内滚动取值，得到最优基线 WAPE 17.31%")
p("（**该数字已作废**，是错误口径下的历史值，仅留痕说明为什么改；现行口径见下方实测值。）")
p(f"但这样预测 T+8 时会用到 T+1 的真实销量——**线上拿不到**。修正为「全部只用 T 前数据」后，"
  f"同一套方法的最优基线变成 **{best['WAPE']:.1%}**。")
p()
p(f"- 同一方法改用滚动口径（不可上线）：WAPE **{b7['WAPE']:.2%}**")
p(f"- 同一方法改用直接多步（真实场景）：WAPE **{best['WAPE']:.2%}**")
_d = (best['WAPE'] - b7['WAPE']) * 100
_roll_better = b7['WAPE'] < best['WAPE']
p(f"- 差值 **{_d:+.2f} 个百分点**（正数＝直接多步更差；滚动侧"
  f"{'略好' if _roll_better else '略差'}）")
p()
p(f"> **口径自检**：B3 窗口 {_b3_days} 天、B7 窗口 {_b7_days} 天，严格等长，差值的唯一来源是「是否用到窗口内真值」。"
  "这一行是护栏：首版 B7 误写成 27 天（丢掉了与预测日同星期的 d-28），WAPE 虚高到 18.3%（**已作废的历史值**），"
  "把「差异在噪声内」写成了「滚动反而更差 0.7pp」——方向正好相反。")
p()
if abs(_d) < 1.0:
    p(f"**结论：{abs(_d):.2f} 个百分点落在单窗噪声范围内，两者没有实质差别。**"
      "这既不能说「偷用未来把基线抬高了」，也不能说「滚动反而更差」——"
      "本数据集的星期剖面是从 28 天里 4 个同星期样本估的，多看到窗口内几天真值并不能实质改变这个估计。")
    p()
    p("**但口径仍必须与线上一致**：滚动口径在预测 T+16 时会用到 T+15 的真实销量，那是部署时拿不到的信息。"
      "两种口径的差异大小，不改变「不可用」这个判断——**差多少是一回事，能不能拿到是另一回事**。")
    p()
    p("> 这条记录了两个方向相反的坑：先是误以为「多看到真值必然更准」，"
      "改写时又把窗口长度写错、得出「滚动必然更差」。**两个方向的预判都不能代替等长口径下的实测。**")
else:
    p(f"**滚动口径{'更差' if b7['WAPE'] > best['WAPE'] else '更好'} {abs(_d):.1f} 个百分点。**"
      "口径仍要与线上一致——滚动在预测靠后的日期时会用到预测期内的真实销量，部署时拿不到。")
p()
p("## 二、整体表现（按 WAPE 升序，B7 为对照不计入）")
p()
show = res.copy()
# 统一两位小数：用 round().astype(str) 会让 0.176 显示成 "17.6%"、0.1731 显示成 "17.31%"，
# 同一列里精度不一致，读起来像两个不同量级的数
show["WAPE"] = (show["WAPE"] * 100).map(lambda v: f"{v:.2f}%")
show["BIAS"] = (show["BIAS"] * 100).map(lambda v: f"{v:+.2f}%")
p(M.md(show, "{:,.2f}"))
p()
p(f"**最强基线（{H} 天直接多步）：{best['基线']}，WAPE {best['WAPE']:.1%}、MAE {best['MAE']:,.1f} 件、BIAS {best['BIAS']:+.1%}。**")
p()
p("## 三、按品类拆：整体最优不等于每个品类最优")
p()
p(M.md(pd.DataFrame({"胜出品类数": win}).reset_index().rename(columns={"基线": "基线"}), "{:,}"))
p()
p(f"共 {det_v.family.nunique()} 个品类，冠军分散在 {len(win)} 条基线上——**没有单一基线通吃**，"
  "这是模型必须按品类/门店分层学习的直接依据。")
p()
p("## 四、这六条基线在说什么")
p()
p("- **B1 序列历史均值**：忽略星期与季节。胜出品类多为长尾、低销量、以噪声为主。")
p("- **B2 朴素·上周同日**：只抓 7 天周期，对水平漂移最敏感。")
p("- **B3 近 4 周同星期均值**：近期水平 + 周周期，本次最强基线。")
p("- **B4 序列×星期剖面**：全历史估计星期形状，稳定但对近期变化迟钝。")
p("- **B5 品类×星期剖面**：放弃门店差异，是**下界**——打不赢它说明门店信息没被用上。")
p("- **B6 T日值平推**：完全不管星期，只在品类极稳定时才有效。")
p()
p("## 五、对建模的约束")
p()
p(f"1. 模型必须在同一评估窗、同一「只用 T 前数据」口径下 **WAPE 低于 {best['WAPE']:.1%}**，否则无效。")
p("2. 特征中所有 lag / rolling **必须 ≥ HORIZON 或严格落在 T 之前**，禁止跨过预测起点。")
p("3. 分品类必须同口径比较：小销量品类 WAPE 天然更高，不能用全局 WAPE 掩盖单品类失败。")
p()

(OUT / "04a_经典基线报告.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
res.to_csv(OUT / "04a_基线结果.csv", index=False, encoding="utf-8-sig")
det.to_csv(OUT / "04a_分品类基线.csv", index=False, encoding="utf-8-sig")
print(f"\n[OK] {OUT/'04a_经典基线报告.md'}")
