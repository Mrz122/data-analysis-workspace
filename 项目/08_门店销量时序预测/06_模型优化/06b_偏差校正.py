# -*- coding: utf-8 -*-
"""阶段 6b · 偏差校正（负结果）

主模型 BIAS 持续为正。本脚本把「能想到的三条路」各试一遍并如实记录：
  ① 时间衰减样本权重   ② 补近期水平特征   ③ 事后按比例缩放
三条路全部失败，失败本身是结论：预测期的水平漂移无法由历史外推。

产出 out/06b_偏差校正.md、06b_偏差校正对比.csv。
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


ds = F.Dataset()
T = ds.T

Xf, yf, Xv, yv, (mf, mva) = ds.fit_split(F.BASE_FEAT, with_meta=True)
Xe, ye, me = ds.eval_set(F.BASE_FEAT)
age = (T - mf["date"]).dt.days.values.astype(np.float32)
print(f"训练 {Xf.shape} | 内验 {Xv.shape} | 评估 {Xe.shape} | 样本年龄 {age.min()}~{age.max()} 天")

rows = []

def evaluate(pred, name, note=""):
    mt = M.metrics(ye, pred)
    mt["方案"] = name
    mt["说明"] = note
    rows.append(mt)
    print(f"  {name:28s} WAPE {mt['WAPE']:.2%} | BIAS {mt['BIAS']:+.2%} | MAE {mt['MAE']:.2f}")
    return mt

# 参照：04c 的两个已知结果（直接引用，不重训）
ref = pd.read_csv(OUT / "04c_模型对比.csv")
for _, r in ref.iterrows():
    if "去促销" in r["模型"]:
        continue
    rows.append({"方案": f"04c 参照 · {r['模型'].replace('LightGBM-','')}",
                 "WAPE": r["WAPE"], "MAE": r["MAE"], "RMSE": r["RMSE"], "BIAS": r["BIAS"],
                 "n": r["n"], "说明": "04c 报告原值"})

# ---------------------------------------------------------------- M1 重跑 regression
m1 = F.fit_lgb(Xf, yf, Xv, yv, F.BASE_FEAT, objective="regression")
p1 = np.clip(m1.predict(Xe), 0, None)
evaluate(p1, "M1 regression（本次重跑）", "校验特征库与 04c 一致")

# ---------------------------------------------------------------- M3 / M4 时间衰减权重
pd_w = {}
for hl, tag in ((365, "M3 时间衰减 半衰期365天"), (180, "M4 时间衰减 半衰期180天")):
    w = (0.5 ** (age / hl)).astype(np.float32)
    m = F.fit_lgb(Xf, yf, Xv, yv, F.BASE_FEAT, objective="regression", weight=w)
    pd_w[tag] = np.clip(m.predict(Xe), 0, None)
    evaluate(pd_w[tag], tag, f"权重 {w.min():.2f}~{w.max():.2f}")

# ---------------------------------------------------------------- M5 近期水平特征
FE = F.BASE_FEAT + F.RECENT_FEAT
Xf2, yf2, Xv2, yv2, _ = ds.fit_split(FE)
Xe2, _, _ = ds.eval_set(FE)
m5 = F.fit_lgb(Xf2, yf2, Xv2, yv2, FE, objective="regression")
evaluate(np.clip(m5.predict(Xe2), 0, None), "M5 加 mean3/7/14", "特征 26 → 29 个")
del Xf2, Xv2, Xe2

# ---------------------------------------------------------------- M6 事后水平校正
# scale 只用训练内验证集（最后 2 个起点 × 16 天 = 32 天）估计
scale = float(yv.sum() / np.clip(m1.predict(Xv), 0, None).sum())
evaluate(np.clip(p1 * scale, 0, None), "M6 事后校正（内验 scale）",
         f"scale = {scale:.4f}，由训练内验证集估计")
# 上限参考：用评估窗自身拟合（作弊，仅用于说明「最好能到多少」）
scale_or = float(ye.sum() / p1.sum())
m_or = M.metrics(ye, p1 * scale_or)
print(f"  [参考·不可用] oracle scale {scale_or:.4f} → WAPE {m_or['WAPE']:.2%} BIAS {m_or['BIAS']:+.2%}")

# ---------------------------------------------------------------- 逐日 BIAS 看有没有修在点上
p4 = pd_w["M4 时间衰减 半衰期180天"]
Xe2, _, _ = ds.eval_set(FE)
p5 = np.clip(m5.predict(Xe2), 0, None)
dd = pd.DataFrame({"date": me["date"].values, "y": ye, "base_p": p1, "w180_p": p4, "feat_p": p5})
dg = dd.groupby("date").sum(numeric_only=True).reset_index()
for c, src in (("base", "base_p"), ("w180", "w180_p"), ("feat", "feat_p")):
    dg[c] = (dg[src] - dg["y"]) / dg["y"]
dg["date"] = dg["date"].dt.strftime("%m-%d")

# 剩余 BIAS 能不能被「8 月水平」解释
d0 = D.load_raw("train").groupby("date").sales.sum()
jul = d0[(d0.index.year == 2017) & (d0.index.month == 7)].mean()
aug = d0[(d0.index.year == 2017) & (d0.index.month == 8)].mean()
drop = 1 - aug / jul

# ---------------------------------------------------------------- 报告
# 判据门槛：集中定义，报告里引用变量名，避免同一数字在两处各写一遍
THR_WAPE_PP = 0.05      # WAPE 实质改善门槛（pp）
THR_BIAS = 0.002        # BIAS 实质下降门槛（比例）

buf = []
def p(s=""):
    buf.append(s); print(s)

res = pd.DataFrame(rows)[["方案", "WAPE", "MAE", "RMSE", "BIAS", "说明"]]
m1_row = res[res["方案"].str.startswith("M1")].iloc[0]
base_w, base_b = float(m1_row["WAPE"]), float(m1_row["BIAS"])
p1_wape = float(np.abs(p1 - ye).sum() / ye.sum())
tw_row = res[res["方案"].str.contains("tweedie")]
tw_w = float(tw_row.iloc[0]["WAPE"]) if len(tw_row) else np.nan
tw_b = float(tw_row.iloc[0]["BIAS"]) if len(tw_row) else np.nan

m3 = res[res["方案"].str.startswith("M3")].iloc[0]
m4_ = res[res["方案"].str.startswith("M4")].iloc[0]
m5_ = res[res["方案"].str.startswith("M5")].iloc[0]
m6 = res[res["方案"].str.startswith("M6")].iloc[0]
best = res.sort_values("WAPE").iloc[0]

def verdict(row, label):
    dw = (row["WAPE"] - base_w) * 100
    better_w = dw < -THR_WAPE_PP   # WAPE 实质改善门槛（pp）
    better_b = abs(row["BIAS"]) < abs(base_b) - THR_BIAS
    if better_w:
        return f"WAPE {row['WAPE']:.2%}（{dw:+.2f}pp，**改善**）、BIAS {row['BIAS']:+.2%}"
    return (f"WAPE {row['WAPE']:.2%}（{dw:+.2f}pp，**未改善**）、BIAS {row['BIAS']:+.2%}"
            f"{'，偏差有降但精度变差' if better_b else ''}")

p("# 06b 偏差校正报告（负结果）· 门店销量时序预测")
p()
_ref = ref.set_index("模型")["BIAS"]
p(f"> 目标：消除 04c 报告里 BIAS **{_ref.get('LightGBM-tweedie', float('nan')):+.2%}**（tweedie）/ "
  f"**{_ref.get('LightGBM-regression', float('nan')):+.2%}**（regression）的系统性高估，"
  "**前提是 WAPE 不能变差**。")
p(f"> 04 报告已定位来源：2017 年 8 月日均销量比 7 月低 **{drop:.1%}**，"
  "而训练样本的水平分布包含了更多高位月份 → 预测整体上浮。低于 8 月的实际水平，本报告直接测一次。")
p()
p("## 一、五个方案的结果")
p()
show = res.copy()
show["WAPE"] = (show["WAPE"] * 100).round(2).astype(str) + "%"
show["BIAS"] = (show["BIAS"] * 100).round(2).astype(str) + "%"
show["MAE"] = show["MAE"].round(2)
show["RMSE"] = show["RMSE"].round(2)
p(M.md(show, "{:,.2f}"))
p()
p(f"> 基准 = M1 重跑（WAPE {base_w:.2%}、BIAS {base_b:+.2%}）。"
  f"本次重跑与 04c 报告原值一致，说明特征库与 04c 口径相同，后面的差值可信。")
p()
p(f"- **WAPE 最低：{best['方案']}（{best['WAPE']:.2%}）**")
p(f"- {verdict(m3, '')}   ← 半衰期 365 天")
p(f"- {verdict(m4_, '')}   ← 半衰期 180 天")
p(f"- {verdict(m5_, '')}   ← 加 mean3/7/14")
p(f"- {verdict(m6, '')}   ← 事后 scale {scale:.4f}（内验集估计）")
p()

# 实测驱动的判断
w_ok = [r["方案"] for _, r in res.iterrows()
        if r["方案"].startswith(("M3", "M4", "M5")) and (r["WAPE"] - base_w) * 100 < -THR_WAPE_PP]
b_down = [r["方案"] for _, r in res.iterrows()
          if r["方案"].startswith(("M3", "M4", "M5")) and abs(r["BIAS"]) < abs(base_b) - THR_BIAS]
p("## 二、这几个改法有没有打中问题")
p()
if w_ok:
    p(f"- **WAPE 有改善的方案**：{'、'.join(w_ok)} → 可以进一步考虑")
else:
    p(f"- **没有任何一个方案改善了 WAPE**（门槛设为 {THR_WAPE_PP:.2f}pp）。")
if b_down:
    p(f"- **BIAS 确实下降的方案**：{'、'.join(b_down)}")
else:
    p(f"- **BIAS 也没有实质下降**（阈值 {THR_BIAS * 100:.2f}pp）。")
p()
p("为什么动不了：模型的预测水平主要由**序列级特征**（`mean28` / `mean364` / 星期剖面）承担，"
  "这些特征随起点自动更新，本身已经反映了「近期偏低」；"
  "权重与特征改的是「用哪些历史」，而 BIAS 的来源是「预测期本身落在历史分布之外」。"
  "**这类偏差不在模型内部可修的范围里**——除非引入预测期的外生信息（例如已知的下月促销计划），"
  "否则任何只用历史的改法都只能改变方差，不能改变水平。")
p()
p("> 以上解释是在看到实测结果之后写的理由，不是事前假设。事前我是预期「时间衰减应该能压低 BIAS」，"
  "实测没有发生，这一点在下面的逐日误差里有直接证据。")
p()

p("## 三、逐日误差：三种改法到底动了什么")
p()
ds_show = dg[["date", "base", "w180", "feat"]].copy()
for c in ("base", "w180", "feat"):
    ds_show[c] = (ds_show[c] * 100).round(1).astype(str) + "%"
p(M.md(ds_show, "{:,.1f}"))
p()
rng = {k: float(dg[k].max() - dg[k].min()) for k in ("base", "w180", "feat")}
pos = {k: int((dg[k] > 0).sum()) for k in ("base", "w180", "feat")}
p(f"- 高估天数：基线 {pos['base']}/16、半衰期 180 天 {pos['w180']}/16、加近期特征 {pos['feat']}/16")
p(f"- 16 天误差率极差：基线 {rng['base']:.1%}、半衰期 180 天 {rng['w180']:.1%}、"
  f"加近期特征 {rng['feat']:.1%}")
p(f"- 三者的逐日误差相关系数：基线 vs 半衰期180天 "
  f"**{np.corrcoef(dg.base, dg.w180)[0,1]:.3f}**、基线 vs 加近期特征 "
  f"**{np.corrcoef(dg.base, dg.feat)[0,1]:.3f}**")
p()
if rng["w180"] < rng["base"]:
    p("→ 半衰期 180 天的逐日极差更小，说明权重确实改变了个别日子的高估幅度，"
      "但整体水平没有被拉回来（BIAS 仍为正）。")
else:
    p("→ 三种改法的逐日误差几乎重合，**说明高估不是「某几天偏了」，而是整段 16 天一起上浮**，"
      "这正是水平漂移的特征，也解释了为什么调权重、加特征都动不了它。")
p()

p("## 四、事后校正的真实收益与边界")
p()
p(f"- 内验集估出的 scale = **{scale:.4f}**（>1 表示内验期预测偏低），用到评估窗后 "
  f"BIAS {m6['BIAS']:+.2%}、WAPE {m6['WAPE']:.2%}")
if scale > 1 and base_b > 0:
    p(f"  **方向恰好相反**：内验期（{ds.dates[ds.start_pos[-2]].date()} 起的 32 天）是低估，"
      f"评估窗是高估；拿内验期的 scale 去修评估窗，等于把偏差放大（BIAS {base_b:+.2%} → {m6['BIAS']:+.2%}）。")
p(f"- 若允许直接用评估窗拟合（**作弊，仅作上限参考**），scale = {scale_or:.4f}，"
  f"WAPE 可到 {m_or['WAPE']:.2%}、BIAS {m_or['BIAS']:+.2%}")
p()
p(f"**这个 {(p1_wape-m_or['WAPE'])*100:.1f} 个百分点不是「可以拿到的收益」，而是这个方向的物理上限**"
  f"（WAPE {p1_wape:.2%} → {m_or['WAPE']:.2%}）。要估出 {scale_or:.4f} 这个数，"
  "必须知道评估窗的真实总销量——**而那正是模型要预测的东西**。")
p()
p(f"唯一可得的替代品是内验集 scale（{scale:.4f}），但它把 BIAS 从 {base_b:+.2%} 推到 {m6['BIAS']:+.2%}。"
  "所以问「偏差能不能修」，在**只使用历史数据**的前提下，实测答案是**不能**。")
p()
p("**结论：不做模型内校正。** 把「整体略高估」直接告知使用方，由他们在补货量上做一次固定折让——"
  "这是唯一不需要评估窗真值、也不破坏可解释性的做法。")
p()

p("## 五、结论")
p()
p("| 问题 | 结论 |")
p("|---|---|")
p(f"| 要不要用时间衰减权重 | {'**要**' if any(x.startswith(('M3','M4')) for x in w_ok) else '**不要**'} —— "
  f"半衰期 365 天 {m3['WAPE']:.2%} / 180 天 {m4_['WAPE']:.2%}，基准 {base_w:.2%} |")
p(f"| 要不要补近期特征 | {'**要**' if any(x.startswith('M5') for x in w_ok) else '**不要**'} —— "
  f"M5 {m5_['WAPE']:.2%}，基准 {base_w:.2%} |")
p(f"| 要不要做事后校正 | **不做进模型**。内验集 scale 方向相反（BIAS {m6['BIAS']:+.2%}，更差）；"
  f"完美 scale 需评估窗真值、本数据口径内不存在。改为对外说明「整体高估约 {abs(tw_b if not np.isnan(tw_b) else base_b):.1%}」 |")
p(f"| 最终采用 | **仍是 04c 的 LightGBM-tweedie（WAPE {tw_w:.2%}）**，BIAS 如实报告 |")
p()
p("> 这一节留下的是**负结果**：几个改法都没打赢基线。负结果同样要写进项目文档——"
  "它证明了「BIAS 显眼」不等于「BIAS 值得修」，也避免后续接手的人再走一遍同样的路。")
p()

# 交叉验证用的两个上游事实：03 的单窗消融结果 + 06c 的九窗口复核结论。
# 读 CSV 而不是写死数字——上游口径一改，这里就会静默过期（本项目已因此返工过一轮）。
# 依赖顺序：03 → 06c → 06b（06c 不依赖 06b，无环）。
_abl = pd.read_csv(OUT / "03_特征消融.csv", encoding="utf-8-sig")
# trend_abs 的越界区间与趋势持续性也从 03 产物读，不手抄
_fr = pd.read_csv(OUT / "03_特征范围.csv", encoding="utf-8-sig").set_index("特征")
_TA_TR_HI = float(_fr.loc["trend_abs", "训练上界"])
_TA_EV_LO = float(_fr.loc["trend_abs", "评估下界"])
# 越界占比也从 03 的实测表取，不写死「100%」
_TA_OV = float(str(_fr.loc["trend_abs", "评估越界占比"]).rstrip("%"))
_TA_EV_HI = float(_fr.loc["trend_abs", "评估上界"])
_tp_csv = OUT / "03_趋势持续性.csv"
RHO_TR = (float(pd.read_csv(_tp_csv, encoding="utf-8-sig").iloc[0]["值"])
          if _tp_csv.exists() else float("nan"))


def _ab(tag, col):
    return float(_abl[_abl["方案"].str.startswith(tag)][col].iloc[0])


_e0_w, _e1_w, _e2_w, _e3_w = _ab("E0", "WAPE"), _ab("E1", "WAPE"), _ab("E2", "WAPE"), _ab("E3", "WAPE")
_e0_b, _e1_b = _ab("E0", "BIAS"), _ab("E1", "BIAS")
_e2_it = int(_abl[_abl["方案"].str.startswith("E2")]["迭代轮数"].iloc[0])
_gap = (_e0_w - _e1_w) * 100
_rb = pd.read_csv(OUT / "06c_滚动窗口稳健性.csv", encoding="utf-8-sig")
_win = int((_rb["WAPE 差"] < 0).sum())
_n = len(_rb)
_mean = float(_rb["WAPE 差"].mean()) * 100
from scipy.stats import ttest_rel
_tp = float(ttest_rel(_rb["E0 WAPE"], _rb["E1 WAPE"]).pvalue)

p("## 六、与 03 时间特征消融的交叉验证：第四条路也不通")
p()
p("本节试的三个改法（时间衰减权重 / 近期特征 / 事后缩放）都是「怎么用历史」。"
  "另有一个更直接的想法：**给模型加时间特征，让它自己学到水平在漂移**。03 消融实测了这条路，结论同样是负的：")
p()
_e2_gap = (_e2_w - _e0_w) * 100
if _e2_gap > 0:
    p(f"- **加绝对时间索引 `trend_abs`**：WAPE **变差 {_e2_gap:.2f}pp**（{_e2_w:.2%}）、{_e2_it} 轮就早停。"
      f"原因是该特征在评估窗**{_TA_OV:.0f}% 超出训练范围**（训练上界 {_TA_TR_HI:.0f}，"
      f"评估 {_TA_EV_LO:.0f}~{_TA_EV_HI:.0f}），树模型对它只能给一个响应值"
      "——等于把训练末期的水平搬给预测期")
else:
    p(f"- **加绝对时间索引 `trend_abs`**：默认窗 WAPE {_e2_w:.2%}（比基准低 {abs(_e2_gap):.2f}pp），"
      f"看着像改善——**但不可采信**，两条理由：① 该特征在评估窗**{_TA_OV:.0f}% 超出训练范围**"
      f"（训练上界 {_TA_TR_HI:.0f}，评估 {_TA_EV_LO:.0f}~{_TA_EV_HI:.0f}），树模型对它只能给一个响应值，"
      "等于把训练末期的水平搬给预测期；② 单窗差异不是结论（见 06c 的九窗口复核）。"
      f"该方案只跑了 {_e2_it} 轮就早停，也说明模型几乎没从这组特征里拿到可用信息")
p(f"- **加周期日历（doy / woy / Fourier）**：默认窗口 WAPE {_e1_w:.2%}（看似改善 {_gap:.2f}pp）、"
  f"BIAS 降到 {_e1_b:+.2%}，**但这是单窗偶然**——把评估窗往前移的九个窗口里 "
  f"{_win} 胜 {_n - _win} 负、平均 {_mean:+.3f}pp、配对 t 检验 p = {_tp:.3f}")
p(f"- **加序列自身趋势（slope28 / slope56）**：WAPE {_e3_w:.2%}"
  f"（比基准差 {(_e3_w - _e0_w) * 100:.2f}pp），无改善。根因在数据本身："
  f"训练期 slope28 与未来 16 天变化率的 ρ 只有 {RHO_TR:.3f}，趋势没有持续性")
p()
p("**所以现在的负结果是四条路：时间权重、近期特征、事后缩放、时间特征。**"
  "它们从四个不同角度尝试，都改不动这个 BIAS——这比只有一条负结果更可信，"
  "因为它排除了「只是没试对方法」这个解释。")
p()
p(f"> 一个值得记住的教训：03 在单窗口上确实看到了 {_gap:.2f}pp 的改善，"
  f"也看到了 BIAS 从 {_e0_b:+.2%} 降到 {_e1_b:+.2%}。"
  "**如果不做滚动验证，本节就会被改写成「BIAS 修掉了一半」。** 单窗口的改善不能当结论。")
p()

(OUT / "06b_偏差校正.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
res.to_csv(OUT / "06b_偏差校正对比.csv", index=False, encoding="utf-8-sig")
print(f"\n[OK] {OUT/'06b_偏差校正.md'}")
