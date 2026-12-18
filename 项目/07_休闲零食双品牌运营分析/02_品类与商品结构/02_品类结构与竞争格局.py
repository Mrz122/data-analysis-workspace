# -*- coding: utf-8 -*-
"""块2 品类结构与竞争格局：集中度、帕累托、七类目正面竞争对标"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_数据准备"))
import common as C

HERE = Path(__file__).resolve().parent

A, B = C.load_all()
SA, SB = C.analysis_set(A), C.analysis_set(B)
STORES = [("老街口", SA), ("良品铺子", SB)]

lines = []
def w(s=""):
    lines.append(s)

w("# 块2 品类结构与竞争格局")
w("")
w("> 口径：30 天销售额 / 30 天销量；已剔除购物金与占位价商品。老街口 408 SKU、良品铺子 570 SKU。")
w("")

# ---------- 一、集中度总览 ----------
w("## 一 两种打法的量化对比：集中 vs 铺开")
w("")
rows = []
for n, d in STORES:
    g2 = d.groupby("二级类目")["30天销售额"].sum()
    g1 = d.groupby("一级类目")["30天销售额"].sum()
    g3 = d.groupby("三级类目")["30天销售额"].sum()
    top = g2.sort_values(ascending=False)
    rows.append(dict(
        店=n, SKU数=len(d),
        一级类目数=d["一级类目"].nunique(), 二级类目数=d["二级类目"].nunique(), 三级类目数=d["三级类目"].nunique(),
        最大类目=top.index[0], 最大类目GMV占比=top.iloc[0] / top.sum() * 100,
        CR3=C.cr_n(g2.values, 3), CR5=C.cr_n(g2.values, 5),
        HHI_二级=C.hhi(g2.values), HHI_三级=C.hhi(g3.values),
        单类目均SKU=len(d) / d["二级类目"].nunique(),
    ))
df = pd.DataFrame(rows).set_index("店").T.reset_index().rename(columns={"index": "指标"})
w(C.md(df, ",.2f"))
w("")
w("> HHI（赫芬达尔指数）以二级类目 GMV 份额计算，0–10000，越高越集中。经验分界：>2500 为高度集中，1500–2500 中等，<1500 分散。")
w("")
# 动态取值，避免手写数字与实测漂移
def _stat(d):
    g2 = d.groupby("二级类目").agg(SKU=("宝贝id", "count"), GMV=("30天销售额", "sum"))
    g2["share"] = g2.GMV / g2.GMV.sum()
    top = g2.sort_values("GMV", ascending=False).iloc[0]
    return dict(n2=d["二级类目"].nunique(), n1=d["一级类目"].nunique(),
                top=top.name, top_gmv=top.share * 100,
                top_sku=top.SKU / len(d) * 100)
sA, sB = _stat(SA), _stat(SB)

w("**读法**")
w("")
w(f"- 老街口只有 **{sA['n2']} 个二级类目（{sA['n1']} 个一级），{sA['top_sku']:.1f}% 的 SKU 压在「{sA['top']}」一个类目**，"
  f"该类目贡献 **{sA['top_gmv']:.1f}%** GMV；HHI 二级 {C.hhi(SA.groupby('二级类目')['30天销售额'].sum().values):,.0f}，"
  "已属极度集中，是典型的单品爆破型店铺。")
w(f"- 良品铺子 **{sB['n2']} 个二级类目（{sB['n1']} 个一级），最大类目「{sB['top']}」只占 {sB['top_gmv']:.1f}% GMV**，"
  f"HHI 二级 {C.hhi(SB.groupby('二级类目')['30天销售额'].sum().values):,.0f}，落在分散区间，是典型的全品类铺货型店铺。")
w("- 这不是「谁更好」的问题，而是**两种成本结构**：集中＝供应链简单、爆款可复制、但抗风险能力弱；"
  "铺开＝摊薄流量风险、但每个类目都要单独投人投钱。块4 会用单 SKU 产出检验两种打法谁更有效率。")
w("")

# ---------- 二、二级类目结构明细 ----------
w("## 二 二级类目结构明细（两店并列）")
w("")
for n, d in STORES:
    g = d.groupby("二级类目").agg(
        SKU=("宝贝id", "count"), GMV30=("30天销售额", "sum"), 销量30=("30天销量", "sum"),
        库存=("库存", "sum"))
    g["GMV占比%"] = g.GMV30 / g.GMV30.sum() * 100
    g["SKU占比%"] = g.SKU / g.SKU.sum() * 100
    g["单SKU产出"] = g.GMV30 / g.SKU
    g["件均价"] = g.GMV30 / g.销量30.replace(0, np.nan)
    g["库存可售天数"] = g["库存"] / (g["销量30"] / 30).replace(0, np.nan)
    g = g.sort_values("GMV30", ascending=False)
    w(f"### {n}")
    w("")
    w(C.md(g.reset_index(), ",.1f"))
    w("")
pa = SA["30天销售额"].sum() / SA["30天销量"].sum()
pb = SB["30天销售额"].sum() / SB["30天销量"].sum()
w(f"> 「件均价」＝30天销售额÷30天销量，是**实际成交单价**（含满减、券后），不是挂牌价。"
  f"两店件均价为老街口 **{pa:.1f} 元**、良品铺子 **{pb:.1f} 元**，差距不大——"
  f"说明规模差异不在「卖多贵」，而在「卖多少 SKU、每个 SKU 卖多少」。")
w("")
w("> 🔴 **库存可售天数（库存 ÷ 日均销量）在本项目只能作方向参考，不能引绝对值**："
  "老街口单条 SKU 库存高达 777,461 件（约 388 吨瓜子），量级不合常理，说明该字段可能含分销/虚拟库存或原料，"
  "或统计口径为「可售总量」而非「实物在库」。但两店汇总层面的量级差（老街口隐含 37 个月、良品 2.3 个月）"
  "方向上是稳定的：老街口是备货型批发，良品是快周转。")
w("")

# ---------- 三、帕累托与 ABC ----------
w("## 三 帕累托结构：头部依赖度")
w("")
rows = []
for n, d in STORES:
    v = d["30天销售额"].sort_values(ascending=False).values
    tot = v.sum()
    cum = np.cumsum(v) / tot
    n10 = int(np.ceil(len(v) * 0.10))
    n20 = int(np.ceil(len(v) * 0.20))
    rows.append({"店": n, "SKU数": len(v),
                 "前10%SKU贡献": cum[n10 - 1] * 100,
                 "前20%SKU贡献": cum[n20 - 1] * 100,
                 "贡献50%所需SKU占比": float(np.searchsorted(cum, 0.5) + 1) / len(v) * 100,
                 "贡献80%所需SKU占比": float(np.searchsorted(cum, 0.8) + 1) / len(v) * 100,
                 "最大单品GMV占比": v[0] / tot * 100,
                 "零销量SKU占比": (v == 0).mean() * 100})
df = pd.DataFrame(rows).set_index("店").T.reset_index().rename(columns={"index": "指标"})
w(C.md(df, ",.2f"))
w("")
for n, d in STORES:
    abc = d.groupby("ABC").agg(SKU=("宝贝id", "count"), GMV=("30天销售额", "sum"))
    abc["SKU占比%"] = abc.SKU / abc.SKU.sum() * 100
    abc["GMV占比%"] = abc.GMV / abc.GMV.sum() * 100
    abc["单SKU产出"] = abc.GMV / abc.SKU
    w(f"**{n} ABC 分级**（A：累计 GMV ≤70%；B：70–90%；C：其余）")
    w("")
    w(C.md(abc.reset_index(), ",.1f"))
    w("")
w("> **A 类占比是补货与资源分配的直接依据**：A 类 SKU 断货一次的损失，等于上百个 C 类 SKU 全月销售额。"
  "C 类里零销量的部分，是清库存与下架评估的第一批对象（块4 会给具体名单）。")
w("")

# ---------- 四、七类目正面竞争 ----------
a3_tmp = SA.groupby("三级类目")["30天销售额"].sum().sort_values(ascending=False)
a3_top3_share = a3_tmp.head(3).sum() / a3_tmp.sum() * 100

w("## 四 重叠类目的正面竞争（本项目核心）")
w("")
common_cats = [c for c in sorted(set(SA["二级类目"]) & set(SB["二级类目"])) if c != "其它"]
w(f"老街口经营 {SA['二级类目'].nunique()} 个二级类目，良品铺子 {SB['二级类目'].nunique()} 个，"
  f"**交集 {len(common_cats)} 个（剔除「其它」兜底类目）——老街口做的每一个正式类目，良品铺子都在做。**"
  "这是本项目能做逐类目对标的前提，而不只是比总量。")
w("")
w("| 二级类目 | {}".format(" | ".join(["老街口SKU", "老街口GMV(万)", "良品SKU", "良品GMV(万)"]))
  + " | 单SKU产出比 | GMV份额比 |")
w("|---|---|---|---|---|---|")
comp_rows = []
for c in common_cats:
    a = SA[SA["二级类目"] == c]
    b = SB[SB["二级类目"] == c]
    if c in C.NON_GOODS_CATS or len(a) == 0 or len(b) == 0:
        continue
    pa = a["30天销售额"].sum() / len(a)
    pb = b["30天销售额"].sum() / len(b)
    sa = a["30天销售额"].sum() / SA["30天销售额"].sum()
    sb_ = b["30天销售额"].sum() / SB["30天销售额"].sum()
    comp_rows.append(dict(类目=c, 老街口SKU=len(a), 老街口GMV=a["30天销售额"].sum() / 1e4,
                          良品SKU=len(b), 良品GMV=b["30天销售额"].sum() / 1e4,
                          老街口单SKU=pa / 1e4, 良品单SKU=pb / 1e4,
                          单SKU产出比=pb / pa, GMV份额比=sb_ / sa,
                          老街口份额=sa * 100, 良品份额=sb_ * 100))
cr = pd.DataFrame(comp_rows).sort_values("良品GMV", ascending=False)
for r in cr.itertuples():
    w(f"| {r.类目} | {r.老街口SKU} | {r.老街口GMV:,.1f} | {r.良品SKU} | {r.良品GMV:,.1f} | "
      f"{r.单SKU产出比:.2f}x | {r.GMV份额比:.2f}x |")
w("")
w(f"- **单SKU产出比** ＝ 良品铺子该类目单 SKU 30 天产出 ÷ 老街口同数值，>1 表示良品更高效。")
w(f"- ⚠️ **估计量口径**：本表的「单 SKU 产出」是**均值**（类目 30 天 GMV ÷ 类目 SKU 数），会被头部爆款拉动，"
  "不等同于「典型 SKU」的中位产出。块4/块15 用的是全店或分层**中位数**（全店中位差 16.7 倍；块15 同价格带分层标准化见该报告），"
  "两者估计量与比较范围都不同，**不可互换引用**；本表用于同类目同口径的均值对比。")
w(f"- **GMV份额比** ＝ 良品该类目占本店 GMV 比重 ÷ 老街口同比重，用来判断「谁把这类目当主战场」。")
w("")
w("**三条可以直接说出口的结论**")
w("")
best = cr.loc[cr["单SKU产出比"].idxmax()]
worst = cr.loc[cr["单SKU产出比"].idxmin()]
nut = cr.loc[cr["类目"] == "山核桃/坚果/炒货"].iloc[0]
meat = cr.loc[cr["类目"] == "牛肉干/猪肉脯/卤味零食"].iloc[0]
w(f"1. **良品铺子在全部 {len(cr)} 个重叠类目上的单 SKU 产出（均值口径）都高于老街口**"
  f"（最低 {worst['单SKU产出比']:.2f}x 于「{worst['类目']}」，最高 {best['单SKU产出比']:.2f}x 于「{best['类目']}」）。"
  "方向完全一致，说明这是系统性的效率差，不是个别类目的偶然。")
w(f"2. **老街口的主战场反而不占优势**：「山核桃/坚果/炒货」占老街口 {nut['老街口份额']:.1f}% GMV、"
  f"是良品同类目份额（{nut['良品份额']:.1f}%）的 **{1/nut['GMV份额比']:.1f} 倍**，但单 SKU 产出（均值口径）仍只有良品的 **1/{nut['单SKU产出比']:.2f}**。"
  "即在自己最集中、最该有规模效应的类目里，SKU 数量没有转化为单产。")
w(f"3. **良品铺子的「铺开」不是平均用力**：其最大类目「牛肉干/猪肉脯/卤味零食」占 {meat['良品份额']:.1f}% GMV，"
  f"老街口同类目只有 {meat['老街口份额']:.1f}%（{meat['老街口SKU']} 个 SKU）——"
  "老街口在高客单肉类零食上几乎是空白，而这正是良品的第二增长曲线。")
w(f"4. **两类商品的商业逻辑不同**：老街口卖的是「按斤称的量贩炒货」（瓜子＋花生＋腰果合计占 "
  f"{a3_top3_share:.1f}%），良品卖的是「多品类组合的品牌零食」——前者靠单价低走量，后者靠品类宽提频次。")
w("")

# 份额散点数据（供报告画图）
pivot = cr.set_index("类目")[["老街口份额", "良品份额"]].sort_values("良品份额", ascending=False)
w("**份额对照（占各自店铺 30 天 GMV 的比重，%）**")
w("")
w(C.md(pivot.reset_index(), ",.2f"))
w("")
_nA = int((SA.groupby("二级类目")["30天销售额"].sum() / SA["30天销售额"].sum() < 0.05).sum())
_nB = int((SB.groupby("二级类目")["30天销售额"].sum() / SB["30天销售额"].sum() > 0.09).sum())
w(f"> 读法：份额高＝这是该店的主战场。老街口除坚果炒货外，其余 {_nA} 个类目份额全部 <5%；"
  f"良品铺子有 {_nB} 个类目份额超过 9%——这就是「一个爆类目 + 一堆陪衬」与「多类目并列」的直观差别。")
w("")

# ---------- 五、三级类目：老街口的真实战场 ----------
w("## 五 三级类目：老街口在坚果里究竟靠什么")
w("")
a3 = SA.groupby("三级类目").agg(SKU=("宝贝id", "count"), GMV=("30天销售额", "sum"),
                                销量=("30天销量", "sum"))
a3["GMV占比%"] = a3.GMV / a3.GMV.sum() * 100
a3["单SKU产出"] = a3.GMV / a3.SKU
a3["件均价"] = a3.GMV / a3.销量.replace(0, np.nan)
a3 = a3.sort_values("GMV", ascending=False)
w(C.md(a3.reset_index(), ",.1f"))
w("")
top3 = a3.head(3)
w(f"> 老街口 GMV 前三个三级类目是 **{'、'.join(top3.index.tolist())}**，合计占 "
  f"**{top3['GMV占比%'].sum():.1f}%**。集中度已经细到「瓜子＋花生＋腰果」这一层——"
  "这三个都是**低价高频、按斤称重**的炒货，说明老街口的生意本质是「大包装量贩炒货」，不是礼盒或高客单坚果。")
w("")
w(f"> 反过来看，**山核桃/碧根果/夏威夷果/松子**这些高客单坚果合计只占 "
  f"**{a3.loc[['山核桃','长寿果/碧根果','夏威夷果','松子'],'GMV占比%'].sum():.1f}%**，"
  "而这正是良品铺子的强项区间（见块3 价格带）。")
w("")

doc = "\n".join(lines) + "\n"
(HERE / "02_品类结构与竞争格局.md").write_bytes(
    doc.replace("\n", "\r\n").encode("utf-8"))
cr.to_csv(C.OUT / "02_七类目对标.csv", index=False, encoding="utf-8-sig")
print("已生成 02_品类结构与竞争格局.md")
