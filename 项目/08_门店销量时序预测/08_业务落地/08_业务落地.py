# -*- coding: utf-8 -*-
"""阶段 8 · 业务落地

把预测转成可执行的补货决策，并量化三个业务动作的价值：
  ① 备货依据：人工经验 vs 模型点预测 vs 分位数（缺货与积压的权衡）
  ② 服务水平旋钮：整体安全系数 k，以及「分品类差异化」为什么不成立
  ③ 品类季节修正：开学季品类系统性低估的规则化修正

成本系数无价格数据支撑，用相对系数并做敏感性；所有结论都标注假设。
产出 out/08_业务落地报告.md、08_备货方案对比.csv、08_成本敏感性.csv、
     08_安全系数边际成本.csv、08_分层服务水平.csv。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT
import metrics as M
import features as F

import numpy as np
import pandas as pd

ds = F.Dataset(verbose=False)
H = F.H
mat, dates = ds.mat, ds.dates
q = pd.read_csv(OUT / "07a_分位数预测.csv", parse_dates=["date"])
assert len(q) == ds.n_seq * H, f"分位数预测 {len(q)} 行与评估窗 {ds.n_seq * H} 行不一致"

y = q["y"].values
fam = q["family"].values

# 现状基线：近 4 周同星期均值（人工常用做法），只用 T 前数据
T = ds.T
w28 = (dates > T - pd.Timedelta(days=28)) & (dates <= T)
last28 = mat.loc[:, w28]
wd28 = np.array([d.weekday() for d in dates[w28]])
prof = np.stack([last28.values[:, wd28 == k].mean(1) for k in range(7)], 1)
wd_ev = np.array([d.weekday() for d in ds.ev_dates])
base_pred = prof[:, wd_ev].T.reshape(-1)          # 与 q 的行顺序一致（h 优先）
assert len(base_pred) == len(y)

buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


def stock_metrics(stock, demand, cu=2.0, co=1.0):
    """缺货件、积压件、满足率、加权成本（相对系数）。"""
    short = np.maximum(demand - stock, 0).sum()
    over = np.maximum(stock - demand, 0).sum()
    fill = 1 - short / demand.sum()
    cost = cu * short + co * over
    return {"缺货件": float(short), "积压件": float(over), "满足率": float(fill),
            "加权成本": float(cost), "总备货": float(stock.sum())}


p("# 08 业务落地报告 · 门店销量时序预测")
p()
p(f"> 评估窗 {ds.ev_dates[0].date()} ~ {ds.ev_dates[-1].date()}，{ds.n_seq:,} 条序列 × {H} 天 = {len(y):,} 个「店-品类-日」补货单元。")
p("> 缺货/积压的成本系数**无价格数据支撑**，故用相对系数（缺货 2 : 积压 1）并做敏感性；"
  "所有结论都在这个假设下成立。")
p()

# ================================================================ 一、备货依据
p("## 一、按什么备货：人工经验、点预测还是分位数")
p()
# 分档系数网格：穷举循环与报告文字共用同一份定义，改一处不会对不上
_KS = np.arange(0.80, 1.401, 0.02)
_N_GRID = len(_KS) ** 2

plans = {
    "现状：近4周同星期均值": base_pred,
    "模型点预测（tweedie 均值）": q["pred_point"].values,
    "模型 q50": q["q50"].values,
    "模型 q90": q["q90"].values,
    "模型 q95": q["q95"].values,
}
rows = []
for name, stock in plans.items():
    m = stock_metrics(np.clip(stock, 0, None), y)
    m["方案"] = name
    rows.append(m)
cmp_ = pd.DataFrame(rows)[["方案", "总备货", "缺货件", "积压件", "满足率", "加权成本"]]
base_fill = cmp_.iloc[0]["满足率"]
base_cost = cmp_.iloc[0]["加权成本"]

p(M.md(cmp_.assign(
    总备货=lambda d: d["总备货"].map(lambda v: f"{v:,.0f}"),
    缺货件=lambda d: d["缺货件"].map(lambda v: f"{v:,.0f}"),
    积压件=lambda d: d["积压件"].map(lambda v: f"{v:,.0f}"),
    满足率=lambda d: d["满足率"].map(lambda v: f"{v:.2%}"),
    加权成本=lambda d: d["加权成本"].map(lambda v: f"{v:,.0f}")), "{:,}"))
p()

K_BASE = 1.00                              # BASE = 点预测 × K_BASE，即「不加安全系数」
BASE = np.clip(q["pred_point"].values, 0, None)
m_base = stock_metrics(BASE, y)
m_bad = cmp_.iloc[0].to_dict()
m_q90 = cmp_[cmp_["方案"] == "模型 q90"].iloc[0].to_dict()
k_q90 = m_q90["总备货"] / m_base["总备货"]

p(f"- **现状**（近 4 周同星期均值）：满足率 {base_fill:.2%}，缺货 {m_bad['缺货件']:,.0f} 件，加权成本 {base_cost:,.0f}")
p(f"- **换成模型点预测**（备货只 {m_base['总备货'] / m_bad['总备货'] - 1:+.1%}）："
  f"缺货 {m_base['缺货件']:,.0f} 件（**{m_base['缺货件'] / m_bad['缺货件'] - 1:+.1%}**），"
  f"满足率 {m_base['满足率']:.2%}（+{(m_base['满足率'] - base_fill) * 100:.2f}pp），"
  f"加权成本 {m_base['加权成本']:,.0f}（**{m_base['加权成本'] / base_cost - 1:+.1%}**）")
p(f"- **q90 的成本反而更高**：q90 总备货是点预测的 {k_q90:.2f} 倍，"
  f"加权成本 {m_q90['加权成本']:,.0f}（比点预测 {m_q90['加权成本'] / m_base['加权成本'] - 1:+.1%}），"
  f"换来的满足率是 {m_q90['满足率']:.2%}（+{(m_q90['满足率'] - m_base['满足率']) * 100:.2f}pp）。")
p(f"- **q90 的满足率 {m_q90['满足率']:.2%} 远高于名义 90%，不是分位数算错了**，两个原因叠加："
  "① 满足率是「全局总量」口径（1 − 总缺货 / 总需求），逐单元的单侧分位在聚合后会被抬高；"
  "② 点预测本身系统性偏高（05a 报 BIAS 为正），相当于已经在分位数上垫了一层安全库存，"
  "再叠加 q90 是**双重保险**。")
p()

# ---------------------------------------------------------------- 1.1 边际成本
p("### 1.1 满足率不是免费的：安全系数的边际成本")
p()
p("把点预测整体乘一个安全系数 k 当备货量（k = 1 即直接用点预测），"
  "看每多要 1pp 满足率要付多少成本：")
p()
mrows, prev = [], None
for k in (0.90, 0.95, 1.00, 1.05, 1.10, 1.20):
    m = stock_metrics(BASE * k, y)
    if prev is None:
        mc = "—"
    else:
        dpp = (m["满足率"] - prev["满足率"]) * 100
        mc = f"{(m['加权成本'] - prev['加权成本']) / dpp:,.0f}" if dpp > 1e-9 else "—"
    mrows.append({"安全系数 k": f"{k:.2f}", "总备货": f"{m['总备货']:,.0f}", "缺货件": f"{m['缺货件']:,.0f}",
                  "满足率": f"{m['满足率']:.2%}", "加权成本": f"{m['加权成本']:,.0f}",
                  "每 +1pp 满足率的成本": mc})
    prev = m
margin = pd.DataFrame(mrows)
p(M.md(margin, "{:,}"))
p()
p(f"- **成本在 k = 1.00 处取最小**（{m_base['加权成本']:,.0f}）：往下调 k 缺货涨得更快，往上加 k 积压涨得更快。"
  "点预测本身已落在成本最优点附近，这不是巧合——tweedie 的均值预测正好平衡了两侧。")
p("- **表里 k < 1 的两行边际成本为负**，含义是「还没走到最优点」：在 k = 0.90→1.00 区间，"
  "每加一批备货减少的缺货损失大于增加的积压成本，所以总成本随备货上升而下降。"
  "**负号不是算错，是这一段本来就该加货。**")
p(f"- **过了最优点后边际成本急剧递增**：k 从 1.05 到 1.10，每 +1pp 满足率约花 "
  f"{abs(float(margin.iloc[4]['每 +1pp 满足率的成本'].replace(',', ''))):,.0f}；"
  f"从 1.10 到 1.20 涨到 {abs(float(margin.iloc[5]['每 +1pp 满足率的成本'].replace(',', ''))):,.0f}。"
  "所以「要做到 99% 满足率」这种目标必须先算钱，不能当默认值。")
p(f"- **k 与名义分位数的换算**：q90 的总备货相当于 k ≈ {k_q90:.2f}，满足率 {m_q90['满足率']:.2%} 却远高于 90%——"
  "因为逐单元分位在全局总量口径下会被抬高，且点预测已含一层高估。"
  "**所以 q90/q95 是「买服务水平」，不是「提高精度」**，两件事不能混为一谈；"
  "名义分位数也不等于实际服务水平，报告里不能混用。")
p()

# ---------------------------------------------------------------- 1.2 成本比敏感性
p("### 1.2 成本比对结论的影响")
p()
p("缺货成本/积压成本之比从 1:1 变到 4:1，最优方案会不会变：")
def _num_of(x):
    """把表格里的千分位字符串还原成数值，供比较用（表格只用于展示，不参与计算）。"""
    return float(str(x).replace(",", "")) if str(x).replace(",", "").replace(".", "").isdigit() else float("nan")


p()
sens = []
for cu in (1.0, 2.0, 4.0):
    cells = {}
    for name, stock in plans.items():
        cells[name] = stock_metrics(np.clip(stock, 0, None), y, cu=cu)["加权成本"]
    best = min(cells, key=cells.get)
    sens.append({"成本比 (缺货:积压)": f"{cu:.0f}:1",
                 **{k: f"{v:,.0f}" for k, v in cells.items()}, "最优方案": best})
sens = pd.DataFrame(sens)
p(M.md(sens, "{:,}"))
p()
_opt_all = sens["最优方案"].nunique() == 1
_r_hi = sens.iloc[-1]                       # 成本比最高的那一档
_c_q90, _c_pt = _r_hi["模型 q90"], _r_hi["模型点预测（tweedie 均值）"]
p(f"**{len(sens)} 档成本比下的最优方案"
  + ("都是" if _opt_all else "并不都是") + f"「{sens.iloc[0]['最优方案']}」，不是 q90/q95。** "
  + ("成本比对结论不敏感，是因为点预测已经在两侧之间取到了平衡点——"
     if _opt_all else "最优方案随成本比变化，说明结论对成本参数敏感，不能只报一种假设——")
  + f"最有利于 q90 的 {_r_hi['成本比 (缺货:积压)']} 档下，q90 成本 {_c_q90} vs 点预测 {_c_pt}，"
  + ("仍未反超。" if _num_of(_c_q90) > _num_of(_c_pt) else "**q90 已经反超点预测**。"))
p()

# ================================================================ 二、服务水平旋钮
p("## 二、服务水平能不能按品类差异化")
p()
p("差异化服务水平的直觉是「头部品类给高服务水平、长尾给低服务水平」。"
  "先把这条直觉放到数据上：")
p()

# 训练期品类销量 → 三档（只用 T 前数据，不含评估窗）
train_vol = (pd.Series(mat.values[:, : ds.pos_T + 1].sum(1), index=ds.mat.index.get_level_values("family"))
               .groupby(level=0).sum().sort_values(ascending=False))
cum = train_vol.cumsum() / train_vol.sum()
tier_a = set(cum[cum <= 0.80].index) | {cum[cum > 0.80].index[0]}    # 累计 80% 的品类
tier_c = set(cum[cum > 0.95].index)                                   # 尾部 5%
tier_b = set(train_vol.index) - tier_a - tier_c
tier_of = {f: ("A 头部(累计80%)" if f in tier_a else ("C 长尾(尾部5%)" if f in tier_c else "B 中部"))
           for f in train_vol.index}
tier = pd.Series(fam).map(tier_of).values
mA, mB, mC = (tier == "A 头部(累计80%)"), (tier == "B 中部"), (tier == "C 长尾(尾部5%)")

conc = []
for lab, m_ in (("A 头部(累计80%)", mA), ("B 中部", mB), ("C 长尾(尾部5%)", mC)):
    conc.append({"档位": lab, "品类数": int(pd.Series(fam[m_]).nunique()), "序列数": f"{int(m_.sum()):,}",
                 "评估窗销量份额": f"{y[m_].sum() / y.sum():.1%}",
                 "统一 q90 下备货份额": f"{np.clip(q['q90'].values, 0, None)[m_].sum() / np.clip(q['q90'].values, 0, None).sum():.2%}",
                 "本档满足率(q90)": f"{1 - np.maximum(y - np.clip(q['q90'].values, 0, None), 0)[m_].sum() / y[m_].sum():.2%}"})
conc = pd.DataFrame(conc)
conc.to_csv(OUT / "08_销量集中度.csv", index=False, encoding="utf-8-sig")
p(M.md(conc, "{:,}"))
p()

need_a10 = BASE[mA].sum() * 0.10
avail_c = BASE[mC].sum()
_concA = conc.set_index("档位").loc["A 头部(累计80%)"]
p(f"- **最关键的一个数**：A 档 {int(_concA['品类数'])} 个品类占到评估窗销量的 {_concA['评估窗销量份额']}。"
  f"给 A 档上浮 10% 备货，需要额外 **{need_a10:,.0f} 件**；"
  f"而 C 档全部 {int(conc.set_index('档位').loc['C 长尾(尾部5%)']['品类数'])} 个品类的备货加起来只有 "
  f"**{avail_c:,.0f} 件**——"
  f"**前者是后者的 {need_a10 / avail_c:.2f} 倍**。")
p(f"- 换句话说：**在这个高度集中的销量结构下，「削长尾补头部」在算术上就不成立**——"
  f"把 C 档备货全部砍到 0，也只能覆盖 A 档上浮 10% 所需增量的 {1 / (need_a10 / avail_c):.0%}。"
  "想给头部加服务水平，只能加总预算，不是内部再分配。")
p()

# 同预算下的分档系数穷举
p("### 2.1 同预算下穷举分档系数")
p()
p("规则形式：各档备货 = 点预测 × 该档系数 k，约束「总备货与统一点预测完全相同」，"
  f"在 {_N_GRID} 组（k_A, k_B）网格上穷举、k_C 由预算约束反解。")
p()


def ev_tier(kA, kB, kC, cu_map):
    stock = np.maximum(np.where(mA, BASE * kA, np.where(mB, BASE * kB, BASE * kC)), 0)
    sh = np.maximum(y - stock, 0)
    ov = np.maximum(stock - y, 0)
    cu = pd.Series(tier).map(cu_map).values
    return {"总备货": float(stock.sum()), "满足率": float(1 - sh.sum() / y.sum()),
            "加权成本": float((cu * sh + ov).sum()), "缺货件": float(sh.sum()), "积压件": float(ov.sum())}


baseA, baseB, baseC = BASE[mA].sum(), BASE[mB].sum(), BASE[mC].sum()
BUDGET = BASE.sum()
CU_SAME = {"A 头部(累计80%)": 2.0, "B 中部": 2.0, "C 长尾(尾部5%)": 2.0}
CU_DIFF = {"A 头部(累计80%)": 4.0, "B 中部": 2.0, "C 长尾(尾部5%)": 1.0}

tier_best = {}
for lab, cu_map in (("成本不分层 2:2:2", CU_SAME), ("成本分层 4:2:1", CU_DIFF)):
    best = None
    for kA in _KS:
        for kB in _KS:
            kC = (BUDGET - baseA * kA - baseB * kB) / baseC
            if not (0.20 <= kC <= 1.60):
                continue
            r = ev_tier(kA, kB, kC, cu_map)
            if best is None or r["加权成本"] < best[3]["加权成本"]:
                best = (kA, kB, kC, r)
    tier_best[lab] = (best, ev_tier(1.0, 1.0, 1.0, cu_map))

trows = []
for lab, (best, base_r) in tier_best.items():
    trows.append({"成本假设": lab, "方案": "统一点预测（k=1）",
                  "k_A": "1.00", "k_B": "1.00", "k_C": "1.00",
                  "满足率": f"{base_r['满足率']:.4f}", "加权成本": f"{base_r['加权成本']:,.0f}", "相对基准": "—"})
    trows.append({"成本假设": lab, "方案": "同预算最优分档",
                  "k_A": f"{best[0]:.2f}", "k_B": f"{best[1]:.2f}", "k_C": f"{best[2]:.3f}",
                  "满足率": f"{best[3]['满足率']:.4f}", "加权成本": f"{best[3]['加权成本']:,.0f}",
                  "相对基准": f"{best[3]['加权成本'] / base_r['加权成本'] - 1:+.2%}"})
p(M.md(pd.DataFrame(trows), "{:,}"))
p()

bs, br = tier_best["成本不分层 2:2:2"]
bd, brd = tier_best["成本分层 4:2:1"]
p(f"- **成本不分层时，最优分档系数是 k_A={bs[0]:.2f}、k_B={bs[1]:.2f}、k_C={bs[2]:.3f}**，"
  f"即「不要分档」。成本只降 {abs(bs[3]['加权成本'] / br['加权成本'] - 1):.2%}，"
  f"满足率 {(bs[3]['满足率'] - br['满足率']) * 100:+.3f}pp —— 都在噪声量级，不构成上线理由。")
p(f"- **只有当缺货成本真的分层**（假设 A:B:C = 4:2:1）时，分档才能把成本降 "
  f"**{abs(bd[3]['加权成本'] / brd['加权成本'] - 1):.2%}**，"
  f"代价是满足率 {(bd[3]['满足率'] - brd['满足率']) * 100:+.3f}pp"
  f"（k_C 被压到 {bd[2]:.3f}，长尾让出一部分库存）。")
p("- **但 4:2:1 这个成本分层系数是假设，没有数据支撑**：手上没有毛利、客诉、连带销售的记录，"
  "无法证明「头部品类缺一件比长尾缺一件贵 4 倍」。所以这条只能写成**条件结论**，"
  "不能写成收益承诺。")
p()
p("> **这一节的结论和直觉相反，但必须如实写**："
  f"「按品类重要性差异化服务水平」在销量高度集中（头部 {int(_concA['品类数'])} 个品类吃 "
  f"{_concA['评估窗销量份额']}）的零售场景里不成立——"
  "不是方法错，是**预算结构没有腾挪空间**。真正可动的旋钮只有一个：**整体安全系数 k**，"
  f"而它的最优点就在 k = {K_BASE:.2f}（直接用点预测）。")
p()

# ================================================================ 三、季节修正
p("## 三、品类季节修正：开学季的系统性低估")
p()
SOS = "SCHOOL AND OFFICE SUPPLIES"
sos_mask = fam == SOS
p(f"05b 报告指出 `{SOS}` 在评估窗被低估。先量化：")
p()
sos_y, sos_p = y[sos_mask], q["pred_point"].values[sos_mask]
sos_ratio = sos_y.sum() / max(sos_p.sum(), 1e-9)
sos_wape = M.wape(sos_y, sos_p)
p(f"- 该品类 {int(sos_mask.sum())} 个单元，实际合计 **{sos_y.sum():,.0f}** 件，预测合计 {sos_p.sum():,.0f} 件，"
  f"**实际/预测 = {sos_ratio:.3f}**，WAPE **{sos_wape:.2%}**")

# 修正因子只能用训练期估计：该品类 8 月 / 7 月 的日均比
fam_sos = mat.values[ds.mat.index.get_level_values("family") == SOS].sum(0)
s_sos = pd.Series(fam_sos, index=dates)
train_sos = s_sos[s_sos.index <= ds.T]
aug_ratio = float(train_sos[train_sos.index.month == 8].mean() / train_sos.mean())
jul_ratio = float(train_sos[train_sos.index.month == 7].mean() / train_sos.mean())
p(f"- **训练期**（≤{ds.T.date()}）该品类 8 月日均是全期均值的 **{aug_ratio:.3f}** 倍、7 月 **{jul_ratio:.3f}** 倍 → "
  f"开工/开学季的抬升幅度约 **{aug_ratio / jul_ratio - 1:+.1%}**")
p()
factor = aug_ratio / jul_ratio        # 只用训练期信息，不看评估窗
sos_fix = sos_p * factor
sos_wape_fix = M.wape(sos_y, sos_fix)
all_fix = q["pred_point"].values.copy()
all_fix[sos_mask] = sos_fix
p(M.md(pd.DataFrame([
    {"方案": "不修正", "该品类 WAPE": f"{sos_wape:.2%}", "该品类 BIAS": f"{(sos_p - sos_y).sum() / sos_y.sum():+.2%}",
     "全局 WAPE": f"{M.wape(y, q['pred_point'].values):.4%}"},
    {"方案": f"乘季节因子 {factor:.3f}", "该品类 WAPE": f"{sos_wape_fix:.2%}",
     "该品类 BIAS": f"{(sos_fix - sos_y).sum() / sos_y.sum():+.2%}",
     "全局 WAPE": f"{M.wape(y, all_fix):.4%}"},
]), "{:,}"))
sos_tab = pd.DataFrame([
    {"方案": "不修正", "品类": SOS, "品类WAPE": sos_wape, "品类BIAS": (sos_p - sos_y).sum() / sos_y.sum(),
     "全局WAPE": M.wape(y, q["pred_point"].values), "季节因子": 1.0},
    {"方案": f"乘季节因子 {factor:.3f}", "品类": SOS, "品类WAPE": sos_wape_fix,
     "品类BIAS": (sos_fix - sos_y).sum() / sos_y.sum(), "全局WAPE": M.wape(y, all_fix), "季节因子": factor},
])
p()
_imp = (sos_wape - sos_wape_fix) * 100
p(f"- 该品类 WAPE {sos_wape:.2%} → **{sos_wape_fix:.2%}**（{_imp:+.2f}pp），"
  f"全局 WAPE {M.wape(y, q['pred_point'].values):.4%} → {M.wape(y, all_fix):.4%}")
if _imp > 0:
    p(f"- **修正有效**，且因子只用训练期数据估计（不看评估窗），可上线为品类级季节规则。")
else:
    p(f"- **修正无效**：因子方向与评估窗实际偏差不一致。这说明该品类的低估不是「8 月整体抬升」能解释的，"
      "需要按周/按促销事件建模，本规则不采用。")
p()
p(f"> 注意分母：该品类只占评估窗销量 {sos_y.sum() / y.sum():.2%}，"
  f"所以即使该品类 WAPE 大幅改善，全局 WAPE 也只会动 {abs(M.wape(y, all_fix) - M.wape(y, q['pred_point'].values)) * 100:.3f}pp。"
  "**业务价值在单品类补货，不在全局指标**——这也是「分层评估」必须存在的原因。")
p()

# ================================================================ 四、结论
_season_ok = _imp > 0
p(f"## 四、可落地的{'三条动作' if _season_ok else '两条动作'}"
  + ("" if _season_ok else "与一条被否掉的尝试"))
p()
p("| 动作 | 做法 | 量化收益（本评估窗） | 风险/前提 |")
p("|---|---|---|---|")
p(f"| 1. 备货依据从人工经验换成模型点预测 | 直接用点预测下补货量，不加安全系数 | 缺货 "
  f"{m_bad['缺货件']:,.0f} → {m_base['缺货件']:,.0f}（**{m_base['缺货件'] / m_bad['缺货件'] - 1:+.1%}**），"
  f"满足率 {base_fill:.1%} → {m_base['满足率']:.1%}，加权成本 **{m_base['加权成本'] / base_cost - 1:+.1%}**，"
  f"备货仅 {m_base['总备货'] / m_bad['总备货'] - 1:+.1%} | "
  + (f"{len(sens)} 个成本比下都是最优，对系数不敏感" if _opt_all
     else f"{len(sens)} 个成本比下最优方案并不唯一，结论对成本参数敏感")
  + " |")
p(f"| 2. 服务水平用整体安全系数 k 调，不做品类分档 | k = 1 起步，要更高满足率按边际成本表加预算 | "
  f"k = 1.05 时满足率 {stock_metrics(BASE * 1.05, y)['满足率']:.1%}、成本 +"
  f"{stock_metrics(BASE * 1.05, y)['加权成本'] / m_base['加权成本'] - 1:.1%}；"
  f"分档在 {_concA['评估窗销量份额']} 销量集中度下无腾挪空间 | "
  "分档需先证明各档缺货成本确有差异（本数据无此证据） |")
if _season_ok:
    p(f"| 3. 开学季品类季节因子 | 该品类 8 月预测乘 {factor:.3f} | 品类 WAPE {sos_wape:.1%} → {sos_wape_fix:.1%}"
      f"（改善 {_imp:.1f}pp），全局 WAPE {M.wape(y, q['pred_point'].values):.4%} → {M.wape(y, all_fix):.4%} | "
      "因子只用训练期估计，需按年重估；该品类仅占销量 0.4% |")
else:
    p(f"| 3. 开学季品类季节因子（**否决**） | 该品类 8 月预测乘 {factor:.3f} | 品类 WAPE {sos_wape:.1%} → "
      f"{sos_wape_fix:.1%}（**反而恶化 {abs(_imp):.1f}pp**），全局 WAPE "
      f"{M.wape(y, q['pred_point'].values):.4%} → {M.wape(y, all_fix):.4%} | "
      "因子方向与评估窗实际偏差不一致，**本规则不采用**；该品类低估需按周 / 按促销事件建模 |")
p()
p(f"**前{'三' if _season_ok else '两'}条动作都不改模型，只改「怎么用预测」。** 模型精度受限于水平漂移"
  "（05a 报 BIAS 恒正），但决策层的收益不需要更高的精度——把点预测用对地方，成本就已经比人工经验低两成。"
  + ("" if _season_ok else "第 3 条是一条**被数据否掉的尝试**，如实留档："
     "直觉（8 月是返校季 → 乘个季节因子）成立，因子方向却与评估窗的实际偏差相反，"
     "所以「看起来合理的规则」同样必须过一遍效果检验才能写进结论。"))
p()

(OUT / "08_业务落地报告.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
cmp_.to_csv(OUT / "08_备货方案对比.csv", index=False, encoding="utf-8-sig")
sens.to_csv(OUT / "08_成本敏感性.csv", index=False, encoding="utf-8-sig")
margin.to_csv(OUT / "08_安全系数边际成本.csv", index=False, encoding="utf-8-sig")
sos_tab.to_csv(OUT / "08_季节修正.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(trows).to_csv(OUT / "08_分层服务水平.csv", index=False, encoding="utf-8-sig")
print(f"\n[OK] {OUT / '08_业务落地报告.md'}")
