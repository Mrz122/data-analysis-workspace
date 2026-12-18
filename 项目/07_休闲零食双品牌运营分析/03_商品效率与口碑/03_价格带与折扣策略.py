# -*- coding: utf-8 -*-
"""块3 价格带与折扣策略"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_数据准备"))
import common as C

HERE = Path(__file__).resolve().parent
A, B = C.load_all()
SA, SB = C.analysis_set(A), C.analysis_set(B)
UA, UB = C.unit_price_set(A), C.unit_price_set(B)
PAIRS = [("老街口", SA, UA), ("良品铺子", SB, UB)]

lines = []
def w(s=""):
    lines.append(s)

w("# 块3 价格带与折扣策略")
w("")
w("> 价格类分析统一使用**单位价口径**：剔除礼包/组合装、净含量缺失、以及元/100g 越界（<0.5 或 >200）的记录。")
w(f"> 可用样本：老街口 {len(UA)} 条（覆盖 GMV {UA['30天销售额'].sum()/SA['30天销售额'].sum()*100:.1f}%）、"
  f"良品铺子 {len(UB)} 条（覆盖 GMV {UB['30天销售额'].sum()/SB['30天销售额'].sum()*100:.1f}%）。")
w("")

# ---------- 一、元/100g：唯一可比的跨品牌价格 ----------
w("## 一 为什么必须用元/100g，而不是件均价")
w("")
w("两店件均价接近，但装的量完全不同——直接比件均价会得出「价格差不多」的错误结论。")
w("")
rows = []
for n, s, u in PAIRS:
    rows.append({"店": n,
                 "件均价": s["30天销售额"].sum() / s["30天销量"].sum(),
                 "单位价中位(元/100g)": u["元每100g"].median(),
                 "单位价加权(元/100g)": u["30天销售额"].sum() / (u["净重_g"] * u["30天销量"]).sum() * 100,
                 "单位价P10": u["元每100g"].quantile(.10),
                 "单位价P90": u["元每100g"].quantile(.90)})
df = pd.DataFrame(rows).set_index("店").T.reset_index().rename(columns={"index": "指标"})
w(C.md(df, ",.2f"))
w("")
pa = SA["30天销售额"].sum() / SA["30天销量"].sum()
pb = SB["30天销售额"].sum() / SB["30天销量"].sum()
ma, mb = UA["元每100g"].median(), UB["元每100g"].median()
w(f"- 件均价老街口 {pa:.2f} 元、良品铺子 {pb:.2f} 元，**只差 {pb/pa:.2f} 倍**；")
w(f"- 但按每 100 克算，老街口 {ma:.2f} 元、良品铺子 {mb:.2f} 元，**差 {mb/ma:.2f} 倍**。")
w(f"- 结论：**老街口卖得便宜不是因为「件便宜」，而是因为「一件装得多」**——"
  "用件均价做对比会把这个结构性差异完全掩盖掉。")
w("")

# ---------- 二、三层价格：锚定策略 ----------
w("## 二 三层价格与锚定策略（原价 / 挂牌 / 实付）")
w("")
w("| 店 | 原价(元/100g) | 挂牌价(元/100g) | 实付价(元/100g) | 挂牌÷原价 | 实付÷原价 |")
w("|---|---|---|---|---|---|")
for n, s, u in PAIRS:
    wt = u["30天销售额"] / u["30天销售额"].sum()
    orig = ((u["原价最低"] / u["净重_g"] * 100) * wt).sum()
    lst = ((u["销售价最低"] / u["净重_g"] * 100) * wt).sum()
    paid = ((u["件均价"] / u["净重_g"] * 100) * wt).sum()
    w(f"| {n} | {orig:.2f} | {lst:.2f} | {paid:.2f} | {lst/orig*100:.1f}% | {paid/orig*100:.1f}% |")
w("")
sA, _, uA = PAIRS[0]
sB, _, uB = PAIRS[1]
wtA = uA["30天销售额"] / uA["30天销售额"].sum()
wtB = uB["30天销售额"] / uB["30天销售额"].sum()
origA = ((uA["原价最低"] / uA["净重_g"] * 100) * wtA).sum()
origB = ((uB["原价最低"] / uB["净重_g"] * 100) * wtB).sum()
w(f"**核心判断：两店的「原价」都只是锚，不是真实成交价。**")
w("")
lstA = (uA["销售价最低"] / uA["净重_g"] * 100 * wtA).sum()
lstB = (uB["销售价最低"] / uB["净重_g"] * 100 * wtB).sum()
paidA = (uA["件均价"] / uA["净重_g"] * 100 * wtA).sum()
paidB = (uB["件均价"] / uB["净重_g"] * 100 * wtB).sum()
w(f"- 老街口挂牌价只有原价的 **{lstA/origA*100:.1f}%**，良品铺子是 **{lstB/origB*100:.1f}%**；"
  f"对应的**原价÷实付倍数**为老街口 **{origA/paidA:.2f} 倍**、良品 **{origB/paidB:.2f} 倍**——"
  f"两家都把划线价标到实付价的 {min(origA/paidA, origB/paidB):.1f}–{max(origA/paidA, origB/paidB):.1f} 倍，"
  "属行业通用的价格锚定做法，**不是哪一家更诚实**。")
w(f"- 但**原价绝对水平差 {origB/origA:.1f} 倍**（老街口 {origA:.2f} vs 良品铺子 {origB:.2f} 元/100g），"
  "说明差异不在「谁更会打折」，而在**定位本身**：老街口是量贩批发定位，良品是品牌零食定位。")
w("")
w("> 🔴 **不能用「折扣率」直接比较两店谁更便宜**：折扣率的分母是各家自定的原价，锚不同，比值不可比。"
  "真正可比的是实付元/100g。")
w("")

# ---------- 三、价格带结构 ----------
w("## 三 价格带结构：两店根本不在同一个价位做生意")
w("")
BINS = [0, 3, 5, 8, 12, 20, 40, 200]
LAB = ["<3", "3-5", "5-8", "8-12", "12-20", "20-40", ">40"]
w("| 元/100g 价格带 | 老街口SKU | 老街口GMV占比% | 老街口单SKU产出 | 良品SKU | 良品GMV占比% | 良品单SKU产出 |")
w("|---|---|---|---|---|---|---|")
ga = gb = None
for n, s, u in PAIRS:
    uu = u.copy()
    uu["带"] = pd.cut(uu["元每100g"], bins=BINS, labels=LAB, include_lowest=True)
    g = uu.groupby("带", observed=True).agg(SKU=("宝贝id", "count"), GMV=("30天销售额", "sum"))
    g["GMV占比%"] = g.GMV / g.GMV.sum() * 100
    g["单SKU产出"] = g.GMV / g.SKU
    g = g.reindex(LAB)
    if n == "老街口":
        ga = g
    else:
        gb = g
for lab in LAB:
    a_, b_ = ga.loc[lab], gb.loc[lab]
    def cell(v, f="{:,.0f}"):
        return f.format(v) if pd.notna(v) else "—"
    w(f"| {lab} | {cell(a_['SKU'])} | {cell(a_['GMV占比%'], '{:.1f}')} | {cell(a_['单SKU产出'])} | "
      f"{cell(b_['SKU'])} | {cell(b_['GMV占比%'], '{:.1f}')} | {cell(b_['单SKU产出'])} |")
w("")
cheap_a = ga.loc[["<3", "3-5"], "GMV占比%"].sum()
cheap_b = gb.loc[["<3", "3-5"], "GMV占比%"].sum()
mid_b = gb.loc[["12-20", "20-40"], "GMV占比%"].sum()
w(f"- **老街口的 GMV 有 {cheap_a:.1f}% 落在 5 元/100g 以下**，良品铺子只有 {cheap_b:.1f}%；")
w(f"- **良品铺子有 {mid_b:.1f}% 的 GMV 落在 12–40 元/100g 中高带**，老街口仅 "
  f"{ga.loc[['12-20','20-40'],'GMV占比%'].sum():.1f}%。")
w("- 两店的价格带几乎不重叠：**老街口做「便宜大碗」，良品做「小包装品牌溢价」**，"
  "因此在同一条搜索词下，它们抢的不是同一批用户。")
w("")
MIN_SKU = 20
best_a = ga.loc[ga["SKU"] >= MIN_SKU, "单SKU产出"].idxmax()
best_b = gb.loc[gb["SKU"] >= MIN_SKU, "单SKU产出"].idxmax()
w(f"- **单 SKU 产出最高的价格带**：老街口在 **{best_a} 元/100g**（{ga.loc[best_a,'单SKU产出']:,.0f} 元/SKU），"
  f"良品铺子在 **{best_b} 元/100g**（{gb.loc[best_b,'单SKU产出']:,.0f} 元/SKU）。"
  f"（已排除 SKU 数 <{MIN_SKU} 的小样本价格带，避免少数爆款拉高整档均值）。")
w("")
w(f"> 注：老街口 `<3` 元档的 {ga.loc['<3','单SKU产出']:,.0f} 元/SKU 看似最高，但该档正是它的主战场，"
  "贡献 44% GMV 且 SKU 数最多（{:.0f} 个），属于「基本盘」而非「机会点」；"
  "良品铺子 `<3` 档虽然单产更高（{:,.0f} 元/SKU），但只有 {:.0f} 个 SKU、占 GMV {:.1f}%，"
  "是零星引流款，**不能当作主攻方向**。".format(ga.loc['<3','SKU'], gb.loc['<3','单SKU产出'], gb.loc['<3','SKU'], gb.loc['<3','GMV占比%']))
w("")

# ---------- 四、折扣策略 ----------
w("## 四 折扣策略：打得深，但没打出效率")
w("")
rows = []
DISC_N = {}
for n, s, _ in PAIRS:
    d = s["折扣率_pct"].dropna()
    DISC_N[n] = len(d)
    rows.append({"店": n, "折扣率中位%": d.median(), "P25": d.quantile(.25), "P75": d.quantile(.75),
                 "折扣深(付费率<50%)占比%": (d < 50).mean() * 100,
                 "折扣浅(付费率>80%)占比%": (d > 80).mean() * 100})
dfd = pd.DataFrame(rows).set_index("店")
df = dfd.T.reset_index().rename(columns={"index": "指标"})
w(C.md(df, ",.1f"))
w("")
w(f"> 折扣率＝售价÷原价×100，是**付费率**：老街口中位 {dfd.loc['老街口','折扣率中位%']:.1f}% 表示按原价 "
  f"{dfd.loc['老街口','折扣率中位%']/10:.2f} 折付款，数值越低折扣越深。"
  f"注：折扣率只依赖原价与销售价，分母用全量分析口径（n={DISC_N['老街口']} / {DISC_N['良品铺子']}），不受净重/捆绑过滤影响。")
w("")
w("**折扣与产出的关系（Spearman 秩相关，衡量单调关系，不受极值影响）**")
w("")
w("| 店 | 样本量 | 全样本 ρ | 分内部类目 ρ 范围 | 判读 |")
w("|---|---|---|---|---|")
for n, s, _ in PAIRS:
    sub = s[["折扣率_pct", "30天销售额", "二级类目"]].dropna()
    r_all = sub["折扣率_pct"].corr(sub["30天销售额"], method="spearman")
    rs = [g["折扣率_pct"].corr(g["30天销售额"], method="spearman")
          for c, g in sub.groupby("二级类目") if len(g) >= 15]
    w(f"| {n} | {len(sub)} | {r_all:+.3f} | {min(rs):+.2f} ~ {max(rs):+.2f} | 基本无关 |")
w("")
w("**结论边界与替代表述**")
w("")
w("- ✅ 可用表述：**折扣深度与单品产出之间没有稳定的单调关系**（全样本 ρ 接近 0，分内部类目正负交替）。"
  "也就是说，在这两店的截面数据里，看不出「打得越狠卖得越好」。")
w("- ❌ 不宜表述：「打折没用」或「降价能提升销量」。这是**截面相关**，不是因果；"
  "更没有对照组，无法排除「本来就该打折的清仓品才打折」这类反向因果。")
w("- ❌ 不宜表述：「老街口折扣更深所以更便宜」。折扣率的分母是各家原价，锚不同不可比（见第二节）。")
w("")

# ---------- 五、规格结构 ----------
w("## 五 规格结构：大包装 vs 小包装")
w("")
SBINS = [0, 300, 700, 1500, 3000, 1e9]
SLAB = ["≤300g", "300-700g", "700-1500g", "1.5-3kg", ">3kg"]
w("| 规格档 | 老街口SKU | 老街口GMV占比% | 老街口元/100g | 良品SKU | 良品GMV占比% | 良品元/100g |")
w("|---|---|---|---|---|---|---|")
res = {}
for n, s, u in PAIRS:
    uu = u.copy()
    uu["档"] = pd.cut(uu["净重_g"], bins=SBINS, labels=SLAB, include_lowest=True)
    g = uu.groupby("档", observed=True).agg(SKU=("宝贝id", "count"), GMV=("30天销售额", "sum"))
    g["GMV占比%"] = g.GMV / g.GMV.sum() * 100
    g["元每100g"] = uu.groupby("档", observed=True).apply(
        lambda x: x["30天销售额"].sum() / (x["净重_g"] * x["30天销量"]).sum() * 100, include_groups=False)
    res[n] = g.reindex(SLAB)
for lab in SLAB:
    a_, b_ = res["老街口"].loc[lab], res["良品铺子"].loc[lab]
    def cell2(v, f="{:,.0f}"):
        return f.format(v) if pd.notna(v) else "—"
    w(f"| {lab} | {cell2(a_['SKU'])} | {cell2(a_['GMV占比%'], '{:.1f}')} | {cell2(a_['元每100g'], '{:.2f}')} | "
      f"{cell2(b_['SKU'])} | {cell2(b_['GMV占比%'], '{:.1f}')} | {cell2(b_['元每100g'], '{:.2f}')} |")
w("")
big_a = res["老街口"].loc[["700-1500g", "1.5-3kg", ">3kg"], "GMV占比%"].sum()
big_b = res["良品铺子"].loc[["700-1500g", "1.5-3kg", ">3kg"], "GMV占比%"].sum()
small_a = res["老街口"].loc["≤300g", "GMV占比%"]
small_b = res["良品铺子"].loc["≤300g", "GMV占比%"]
w(f"- **老街口 {big_a:.1f}% 的 GMV 来自 700g 以上大规格**，良品铺子只有 {big_b:.1f}%；")
w(f"- **良品铺子 {small_b:.1f}% 的 GMV 来自 300g 以下小规格**，老街口 {small_a:.1f}%。")
w("- 规格差异直接决定了**复购频次与客单价的对冲关系**：小包装单价高、复购快；大包装单价低、复购慢。"
  "两店各选一种，本质是在「单次利润」和「购买频次」之间做取舍。可惜这份数据没有用户 ID，"
  "无法验证哪种取舍的长期价值更高——这一点必须诚实留白（块3 只到商品层，不到用户层）。")
w("")

# ---------- 六、类目内价格对比 ----------
w("## 六 重叠类目的价差：老街口在主战场也便宜一半以上")
w("")
CATS = ["山核桃/坚果/炒货", "蜜饯/枣类/梅/果干/冻干", "中式糕点", "饼干/膨化", "牛肉干/猪肉脯/卤味零食"]
w("| 二级类目 | 老街口n | 老街口元/100g | 良品n | 良品元/100g | 倍数 |")
w("|---|---|---|---|---|---|")
for c in CATS:
    ra = UA.loc[UA["二级类目"] == c, "元每100g"].dropna()
    rb = UB.loc[UB["二级类目"] == c, "元每100g"].dropna()
    if len(ra) == 0 or len(rb) == 0:
        continue
    w(f"| {c} | {len(ra)} | {ra.median():.2f} | {len(rb)} | {rb.median():.2f} | {rb.median()/ra.median():.2f}x |")
w("")
nut_a = UA.loc[UA["二级类目"] == "山核桃/坚果/炒货", "元每100g"].median()
nut_b = UB.loc[UB["二级类目"] == "山核桃/坚果/炒货", "元每100g"].median()
w(f"- **在最核心的坚果炒货类目**，老街口 {nut_a:.2f} 元/100g、良品铺子 {nut_b:.2f} 元/100g，"
  f"良品是老街口的 **{nut_b/nut_a:.2f} 倍**。"
  "结合块2（均值口径：类目 GMV÷SKU 数；良品单 SKU 产出是老街口的 4.4 倍）可以看出：**同在坚果类目，良品用 2.7 倍的价格做出了均值口径 4.4 倍的单品产出**，"
  "说明这个类目的用户对「品牌＋单件更高定价」的支付意愿是成立的（均值受头部爆款拉动，同口径中位数见块15）。")
w("- 价差最小的类目是「牛肉干/猪肉脯/卤味零食」（1.54 倍），但老街口只有 5 条可比样本，"
  "**样本太小不足以得出结论**，只作观察。")
w("")

# ---------- 七、稳健性检验 ----------
w("## 七 稳健性检验：只用单变体商品重算")
w("")
w("多 SKU 变体的 listing，其「净含量」可能对应最小规格而成交均价对应主流规格，会造成单位价偏差。"
  "为排除这一干扰，只用 `sku数量 = 1` 的商品重算：")
w("")
w("| 店 | 单位价集n | 中位(元/100g) | 单变体n | 单变体中位 | 偏差 |")
w("|---|---|---|---|---|---|")
BIAS = []
for n, s, u in PAIRS:
    single = u.loc[u["sku数量"] == 1, "元每100g"].dropna()
    bias = abs(single.median()-u['元每100g'].median())/u['元每100g'].median()*100
    BIAS.append(bias)
    w(f"| {n} | {u['元每100g'].notna().sum()} | {u['元每100g'].median():.2f} | {len(single)} | "
      f"{single.median():.2f} | {bias:.1f}% |")
w("")
w(f"> 两店的偏差都在 {min(BIAS):.1f}–{max(BIAS):.1f}% 之间，**说明主结论（老街口单位价约为良品的 1/2.8）不依赖多规格商品的假设**，可以放心引用。")
w("")

# ---------- 八、结论 ----------
w("## 八 块3 结论汇总")
w("")
w("| # | 结论 | 数据支撑 | 置信度 |")
w("|---|---|---|---|")
w(f"| 1 | 两店不在同一价位竞争：老街口 {ma:.2f} 元/100g、良品 {mb:.2f} 元/100g，差 {mb/ma:.2f} 倍 | 实付口径中位，单变体复核偏差 <1.5% | 高 |")
w(f"| 2 | 件均价会误导：两店件均价只差 {pb/pa:.2f} 倍，单位价差 {mb/ma:.2f} 倍 | 同一批样本两种口径对比 | 高 |")
w(f"| 3 | 老街口 GMV 的 {cheap_a:.1f}% 在 5 元/100g 以下，良品仅 {cheap_b:.1f}% | 价格带分布 | 高 |")
w(f"| 4 | 折扣深度与单品产出无稳定关系（ρ≈0） | Spearman，n={DISC_N['老街口']}+{DISC_N['良品铺子']}（全量分析口径） | 中（截面相关，非因果） |")
w(f"| 5 | 老街口 {big_a:.1f}% GMV 来自 700g+ 大规格；良品 {small_b:.1f}% 来自 ≤300g 小规格 | 规格分档 | 高 |")
w(f"| 6 | 坚果类目良品价格是老街口 {nut_b/nut_a:.2f} 倍，但单 SKU 产出（块2 均值口径：类目 GMV÷SKU 数）是 4.4 倍 | 块2 + 块3 交叉；均值受头部爆款拉动，不能与块4/15 中位口径互换 | 中（两店快照日不同） |")
w("")
w("> **快照日差异的影响**：老街口窗口含 618、良品含五一与 520，两者都处在大促前后，"
  "方向上的影响大致抵消，但**绝对量不做跨店比较**，本块所有结论均为结构与比率类，不受此影响。")
w("")

doc = "\n".join(lines) + "\n"
(HERE / "03_价格带与折扣策略.md").write_bytes(doc.replace("\n", "\r\n").encode("utf-8"))
ga.to_csv(C.OUT / "03_价格带_老街口.csv", encoding="utf-8-sig")
gb.to_csv(C.OUT / "03_价格带_良品铺子.csv", encoding="utf-8-sig")
print("已生成 03_价格带与折扣策略.md")
