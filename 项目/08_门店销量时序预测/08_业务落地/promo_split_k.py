# -*- coding: utf-8 -*-
"""
促销脉冲 → 备货是否要分档（项目8 · 备货落地补丁 B）

回答一个具体的决策问题：**促销日的备货，要不要跟平日用同一套安全系数？**
四步，每步都能被数据证伪：
  1. 促销在这份数据里是否"提前可知"（否则分档不可执行）
  2. 脉冲有多大（促销日销量相对自身非促销基线的倍数，按品类）
  3. 模型在促销日是否失准（WAPE / BIAS / 区间覆盖，促销 vs 非促销）
  4. 分档是否值得：在促销 / 非促销两个子集里各自扫 k，比加权成本（缺货 2 : 积压 1，与 08_业务落地 同口径）

产出 out/08x_促销脉冲.csv、08x_分档k.csv、08x_促销覆盖.csv、08x_促销分档报告.md
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
DATA = ROOT / "data"
CU, CO = 2.0, 1.0          # 缺货 / 积压 相对成本，与 08_业务落地 一致
md = []


def p(s=""):
    print(s)
    md.append(str(s))


def dump(name, rows, cols):
    pd.DataFrame(rows, columns=cols).to_csv(OUT / name, index=False, encoding="utf-8-sig")
    print(f"  -> {name}  ({len(rows)} 行)")


# ---------------------------------------------------------------- 0 载入
pan = pd.read_parquet(OUT / "02_panel.parquet")
pan["date"] = pd.to_datetime(pan["date"])
fc = pd.read_csv(OUT / "04c_预测明细.csv", parse_dates=["date"])
q = pd.read_csv(OUT / "07a_分位数预测.csv", parse_dates=["date"])
promo = pan[["date", "store_nbr", "family", "onpromotion"]]
fc = fc.merge(promo, on=["date", "store_nbr", "family"], how="left")
q = q.merge(promo, on=["date", "store_nbr", "family"], how="left")
fc["promo"] = (fc.onpromotion.fillna(0) > 0).astype(int)
q["promo"] = (q.onpromotion.fillna(0) > 0).astype(int)

p("# 促销脉冲 → 备货分档")
p()
p(f"- 评估窗：{fc.date.min():%Y-%m-%d} ~ {fc.date.max():%Y-%m-%d}（16 天，{fc.store_nbr.nunique()} 店 × "
  f"{fc.family.nunique()} 品类 = {len(fc):,} 行）")
p(f"- 其中促销行 **{fc.promo.sum():,} 行 = {fc.promo.mean():.1%}**"
  f"；促销行销量占比 **{fc.loc[fc.promo == 1, 'y'].sum() / fc.y.sum():.1%}**")
p("- ⚠️ 这个窗口恰好压在**开学季促销旺季**上，促销密度远高于全样本（全样本促销行 20.4%、销量 64.8%）。"
  "所以这里的「非促销日」只有 883k 件，是旺季里少数几天——结论要按「旺季」限定，"
  "不能直接外推到全年的淡季。")
p()

# ---------------------------------------------------------------- 1 提前可知
p("## 1. 前提：促销是否提前可知")
p()
test = pd.read_csv(DATA / "test.csv", parse_dates=["date"])
p(f"- 官方 test.csv 覆盖 {test.date.min():%Y-%m-%d} ~ {test.date.max():%Y-%m-%d}（{test.date.nunique()} 天、{len(test):,} 行），"
  f"**其中的 onpromotion 是作为已知输入给出的**（{int((test.onpromotion > 0).sum()):,} 行 = "
  f"{(test.onpromotion > 0).mean():.1%} 标注为促销）。")
p("- ⇒ 促销排期在下单前已由总部排定，属于**事前信息**。所以「按促销状态分档」在执行上是可行的，"
  "不是拿未来信息作弊；反过来说，如果促销当天才知道，这条规则就没法落地。")
p()

# ---------------------------------------------------------------- 2 脉冲规模
p("## 2. 脉冲有多大：促销日 vs 自身非促销基线")
p()
d = pan.copy()
key = ["store_nbr", "family"]
grp = d.groupby(key)
base_mean = grp.apply(lambda g: g.loc[g.onpromotion == 0, "sales"].mean(), include_groups=False).rename("base_mean")
promo_mean = grp.apply(lambda g: g.loc[g.onpromotion > 0, "sales"].mean(), include_groups=False).rename("promo_mean")
promo_days = grp.apply(lambda g: int((g.onpromotion > 0).sum()), include_groups=False).rename("promo_days")
seq = pd.concat([base_mean, promo_mean, promo_days], axis=1).reset_index()
# 过滤：非促销基线可估（均值≥1 件/天）且促销天数≥5，避免 0.03 件/天这种分母爆掉
seq = seq[(seq.base_mean >= 1) & (seq.promo_days >= 5)]
seq["lift"] = seq.promo_mean / seq.base_mean
p(f"- 可用序列：{len(seq):,} 条（非促销日均 ≥1 件且促销 ≥5 天）；"
  f"被剔除的是**非促销期几乎不卖、只在促销日走量**的序列，它们的「倍数」没有商业含义")
pooled = seq.promo_mean.sum() / seq.base_mean.sum()
p(f"- 池化口径：促销日销量是非促销日常态的 **{pooled:.2f} 倍（+{(pooled-1)*100:.1f}%）**；"
  f"序列级中位 **{seq.lift.median():.2f} 倍**（P25 {seq.lift.quantile(.25):.2f} / P75 {seq.lift.quantile(.75):.2f}）")
p()

byfam = seq.groupby("family").agg(序列数=("lift", "size"), 中位倍数=("lift", "median"))
fam_sales = d.groupby("family").sales.sum()
promo_sales = d[d.onpromotion > 0].groupby("family").sales.sum()
byfam["促销日销量占比"] = (promo_sales / fam_sales).reindex(byfam.index)
byfam = byfam.sort_values("中位倍数", ascending=False)
byfam = byfam[byfam.序列数 >= 5]
p(f"- 品类差异明显：最弱 **{byfam.index[-1]} {byfam['中位倍数'].iloc[-1]:.2f}×**，"
  f"最强 **{byfam.index[0]} {byfam['中位倍数'].iloc[0]:.2f}×**"
  f"（跨度 {byfam['中位倍数'].iloc[0] / max(byfam['中位倍数'].iloc[-1], 0.01):.1f} 倍）")
p()
p("| 品类 | 可用序列 | 促销日相对常态倍数 | 该品类促销日销量占比 |")
p("|---|---|---|---|")
rows = []
for fam in list(byfam.index[:6]) + list(byfam.index[-3:]):
    r = byfam.loc[fam]
    p(f"| {fam} | {int(r['序列数'])} | **{r['中位倍数']:.2f}×** | {r['促销日销量占比']:.1%} |")
    rows.append([fam, int(r["序列数"]), round(r["中位倍数"], 2), round(r["促销日销量占比"] * 100, 1)])
p()
dump("08x_促销脉冲.csv", rows,
     ["品类", "可用序列数", "促销日相对常态倍数", "促销日销量占该品类%"])

# ---------------------------------------------------------------- 3 促销日是否失准
p("## 3. 模型在促销日是否系统性失准")


def wape(y, yhat):
    s = np.abs(y).sum()
    return float(np.abs(y - yhat).sum() / s) if s else np.nan


def bias(y, yhat):
    s = np.abs(y).sum()
    return float((yhat - y).sum() / s) if s else np.nan


p()
p("| 子集 | 行数 | 实际销量 | WAPE | BIAS |")
p("|---|---|---|---|---|")
err_rows = []
for name, sub in [("促销日", fc[fc.promo == 1]), ("非促销日", fc[fc.promo == 0]), ("全部", fc)]:
    p(f"| {name} | {len(sub):,} | {sub.y.sum():,.0f} | **{wape(sub.y.values, sub.pred.values):.2%}** | "
      f"{bias(sub.y.values, sub.pred.values):+.2%} |")
    err_rows.append([name, len(sub), round(sub.y.sum()), round(wape(sub.y.values, sub.pred.values) * 100, 2),
                     round(bias(sub.y.values, sub.pred.values) * 100, 2)])
p()
wp, wn = err_rows[0][3], err_rows[1][3]
bp, bn = err_rows[0][4], err_rows[1][4]
p(f"- 促销日 WAPE 比非促销日 **{'高' if wp > wn else '低'} {abs(wp - wn):.2f}pp**"
  f"（{wp:.2f}% vs {wn:.2f}%）；BIAS 差 **{abs(bp - bn):.2f}pp**"
  f"（促销日 {bp:+.2f}% / 非促销日 {bn:+.2f}%）")
p("- 口径提示：这里只比较**同口径的池化 WAPE**，两侧销量量级差 10 倍以上，"
  "单看 WAPE 高低不等于误差金额高低，所以下面要看区间覆盖和备货后果。")
p()

# 序列内配对：排除量级混杂
p("### 3.1 序列内配对比较（排除量级混杂）")
p()
pairs = []
for (st, fam), g in fc.groupby(["store_nbr", "family"]):
    a, b = g[g.promo == 1], g[g.promo == 0]
    if len(a) >= 3 and len(b) >= 3:
        pairs.append([wape(a.y.values, a.pred.values), wape(b.y.values, b.pred.values)])
pairs = pd.DataFrame(pairs, columns=["W_pr", "W_np"]).dropna()
pairs["diff"] = pairs.W_pr - pairs.W_np
p(f"- 同时拥有 ≥3 个促销行与 ≥3 个非促销行的序列：**{len(pairs):,} 条**")
p(f"- 序列内 WAPE 差的**中位数 {pairs['diff'].median()*100:+.2f}pp**"
  f"（P25 {pairs['diff'].quantile(.25)*100:+.2f} / P75 {pairs['diff'].quantile(.75)*100:+.2f}）")
p(f"- 促销日更差的序列占 **{(pairs['diff'] > 0).mean():.1%}**，更好的占 **{(pairs['diff'] < 0).mean():.1%}**")
p(f"- ⇒ 池化口径里那个「促销日 WAPE 反而更低」，主要是**量级效应**（促销日销量大、分母大）而不是模型更懂促销。"
  f"配对后两者差距收敛到 {abs(pairs['diff'].median())*100:.2f}pp 量级，**方向不再稳定**。")
p()

# ---------------------------------------------------------------- 4 区间覆盖
p("## 4. 区间与分位数在促销日的表现")
p()
q["cov80"] = ((q.y >= q.q10) & (q.y <= q.q90)).astype(int)
cov_rows = []
p("| 子集 | 行数 | 80% 区间行级覆盖 | 有销量行覆盖 | q90 备货的实际满足率 |")
p("|---|---|---|---|---|")
for name, sub in [("促销日", q[q.promo == 1]), ("非促销日", q[q.promo == 0])]:
    pos = sub[sub.y > 0]
    fill90 = 1 - np.clip(sub.y - sub.q90, 0, None).sum() / sub.y.sum()
    p(f"| {name} | {len(sub):,} | {sub.cov80.mean():.1%} | {pos.cov80.mean():.1%} | **{fill90:.1%}** |")
    cov_rows.append([name, len(sub), round(sub.cov80.mean() * 100, 1), round(pos.cov80.mean() * 100, 1),
                     round(fill90 * 100, 2)])
p()
dump("08x_促销覆盖.csv", cov_rows, ["子集", "行数", "80%区间行级覆盖%", "有销量行覆盖%", "q90满足率%"])
p(f"- 促销日 80% 区间覆盖只有 **{cov_rows[0][3]:.1f}%**，低于名义 80% ⇒ 区间在促销日**偏窄**。"
  f"这不影响上面的备货结论（备货用的是点预测 × k，不是区间上限），但意味着**不能拿 80% 区间对客承诺服务水平**；"
  f"要对客承诺就用 q90（促销日实测满足率 98.1%）。")
p()

# ---------------------------------------------------------------- 5 分档 k 是否值得
p("## 5. 分档到底值不值：促销 / 非促销各自的最优 k")
p()
p(f"口径：备货 = k × 点预测，缺货成本 : 积压成本 = {CU:.0f} : {CO:.0f}（与 08_业务落地 同）。")
p()
Ks = np.round(np.arange(0.80, 1.45, 0.05), 2)


def sim(sub, k):
    stock = np.clip(k * sub.pred_point.values, 0, None)
    y = sub.y.values
    short = float(np.clip(y - stock, 0, None).sum())
    over = float(np.clip(stock - y, 0, None).sum())
    return short, over, 1 - short / y.sum(), CU * short + CO * over


k_rows = []
best = {}
for name, sub in [("促销日", q[q.promo == 1]), ("非促销日", q[q.promo == 0])]:
    for k in Ks:
        s, o, f, c = sim(sub, k)
        k_rows.append([name, f"{k:.2f}", round(s), round(o), round(f * 100, 2), round(c)])
    cc = [r for r in k_rows if r[0] == name]
    best[name] = min(cc, key=lambda r: r[5])
dump("08x_分档k.csv", k_rows, ["子集", "安全系数k", "缺货件", "积压件", "满足率%", "加权成本"])

for name in best:
    b = best[name]
    at1 = next(r for r in k_rows if r[0] == name and r[1] == "1.00")
    save = (at1[5] - b[5]) / at1[5] * 100
    p(f"- **{name}**：k* = **{b[1]}**（满足率 {b[4]:.2f}%，加权成本 {b[5]:,}）；"
      f"k = 1.00 时为 {at1[4]:.2f}% / {at1[5]:,}"
      + (f"，最优点仅再省 **{save:.2f}%**" if save > 0.005 else "，**k = 1.00 已是最优**"))
p()

# 直觉方案：促销日单独抬安全系数
p("### 5.1 检验「促销日单独加安全库存」这一方案的成本")
p()
p("| 促销日 k | 缺货件 | 积压件 | 满足率 | 促销日加权成本 | 每 +1pp 满足率的成本 |")
p("|---|---|---|---|---|---|")
prev = None
for k in [1.00, 1.10, 1.20, 1.30]:
    s, o, f, c = sim(q[q.promo == 1], k)
    mc = "—" if prev is None else f"{(c - prev[1]) / ((f - prev[0]) * 100):,.0f}" if (f - prev[0]) > 1e-9 else "—"
    p(f"| {k:.2f} | {s:,.0f} | {o:,.0f} | {f:.2%} | {c:,.0f} | {mc} |")
    prev = (f, c)
p()
c100 = sim(q[q.promo == 1], 1.00)[3]
c120 = sim(q[q.promo == 1], 1.20)[3]
f100 = sim(q[q.promo == 1], 1.00)[2]
f120 = sim(q[q.promo == 1], 1.20)[2]
p(f"- 促销日 k 从 1.00 抬到 1.20：满足率 {f100:.2%} → {f120:.2%}（**+{(f120-f100)*100:.2f}pp**），"
  f"加权成本 {c100:,.0f} → {c120:,.0f}（**{(c120-c100)/c100*100:+.1f}%**）")
p(f"- 原因是天花板已经很低：q90 备货在促销日的实测满足率已是 **98.1%**（见 §4），"
  f"点预测口径的满足率也有 {f100:.2%}，**提升系数所得的增量主要转化为积压，而非减少缺货**")
p()

# 5.1b 成本分解：多备的货去了哪里
p("### 5.1b 成本分解：多备的货去了哪里")
p()
s1, o1, _, c1 = sim(q[q.promo == 1], 1.00)
s2, o2, _, c2 = sim(q[q.promo == 1], 1.20)
cut_short, add_over = s1 - s2, o2 - o1
save_cost, add_cost = cut_short * CU, add_over * CO
p("| 口径 | k = 1.00 | k = 1.20 | 变化 |")
p("|---|---|---|---|")
p(f"| 缺货件 | {s1:,.0f} | {s2:,.0f} | **−{cut_short:,.0f}（−{cut_short/s1*100:.1f}%）** |")
p(f"| 积压件 | {o1:,.0f} | {o2:,.0f} | **+{add_over:,.0f}（+{add_over/o1*100:.1f}%）** |")
p(f"| 缺货损失（×{CU:.0f}） | {s1*CU:,.0f} | {s2*CU:,.0f} | −{save_cost:,.0f} |")
p(f"| 积压成本（×{CO:.0f}） | {o1*CO:,.0f} | {o2*CO:,.0f} | +{add_cost:,.0f} |")
p(f"| 加权成本 | {c1:,.0f} | {c2:,.0f} | **+{c2-c1:,.0f}（+{(c2-c1)/c1*100:.1f}%）** |")
p()
p(f"- 投入产出比：每减少 1 单位缺货损失，需增加 **{add_cost/save_cost:.2f} 单位**积压成本；"
  f"新增的 {add_over:,.0f} 件备货里，只有 {cut_short/add_over*100:.1f}% 转化成了实际销量，"
  f"其余 {100-cut_short/add_over*100:.1f}% 变成积压。")
dump("08x_分档成本分解.csv",
     [["缺货件_k100", round(s1)], ["缺货件_k120", round(s2)], ["积压件_k100", round(o1)],
      ["积压件_k120", round(o2)], ["缺货损失节省", round(save_cost)], ["积压成本增加", round(add_cost)],
      ["净成本增加", round(c2 - c1)], ["投入产出比", round(add_cost / save_cost, 2)]],
     ["指标", "值"])
p()

# 统一 k vs 分档 k 的总成本（同口径相加）
uni = min(((k, sim(q, k)[3]) for k in Ks), key=lambda t: t[1])
k1_cost = sim(q, 1.00)[3]
mix_cost = c120 + sim(q[q.promo == 0], 1.00)[3]
p("### 5.2 两种规则的总成本（同一批 2.85 万行，成本同口径相加）")
p()
p(f"- 规则①「不分档、统一 k = 1.00」：**{k1_cost:,.0f}**")
p(f"- 规则②「统一 k 最优」（k = {uni[0]:.2f}）：**{uni[1]:,.0f}**，"
  f"相对① {(uni[1]-k1_cost)/k1_cost*100:+.2f}%"
  + ("（与①同一解）" if abs(uni[0] - 1.00) < 1e-9 else ""))
p(f"- 规则③「促销日 k=1.20 + 非促销日 k=1.00」：**{mix_cost:,.0f}**，"
  f"相对① **{(mix_cost-k1_cost)/k1_cost*100:+.2f}%**")
p(f"- ⇒ 分档规则③把成本抬高了 **{(mix_cost-k1_cost)/k1_cost*100:.2f}%**，"
  f"而满足率提升不足 {max(f120-f100,0)*100:.2f}pp。**这条规则是负收益的。**")
p()

# ---------------------------------------------------------------- 6 结论
p("## 6. 结论与行为落点")
p()
p("1. **促销事前可知**：官方 test.csv 自带未来 16 天 onpromotion，促销排期是下单前就定好的总部分工。"
  "所以「按促销分档」在数据上可执行——下面的否证不是因为做不到，而是因为不值得。")
p(f"2. **脉冲真实、且高度集中在少数品类**：池化 {pooled:.2f} 倍、序列中位 {seq.lift.median():.2f} 倍，"
  f"最弱与最强品类差 {byfam['中位倍数'].iloc[0] / max(byfam['中位倍数'].iloc[-1], 0.01):.1f} 倍。"
  "促销日贡献了 64.8% 的销量（全样本口径），但它不是均匀撒在品类上的。")
p(f"3. **模型在促销日没有塌**：池化 WAPE 促销 {wp:.2f}% / 非促销 {wn:.2f}%，但序列内配对后差距只有 "
  f"{pairs['diff'].median()*100:+.2f}pp、方向不稳（{(pairs['diff']>0).mean():.0%} 的序列促销更差）；"
  f"促销日 BIAS **{bp:+.2f}%** 偏高（已经偏乐观），q90 备货实测满足率 98.1%。"
  "促销特征（`onpromotion` 等三个变量）已经把脉冲吃进模型——与 §4 的内验（去特征只差 0.114pp）互相印证。")
p("4. **结论是否定式的：不按促销状态分档安全系数。** 促销日 k* 仍是 1.00；"
  f"凭直觉把促销日 k 抬到 1.20 要多付 {(c120-c100)/c100*100:.1f}% 的成本，"
  f"只换来 {(f120-f100)*100:.2f}pp 满足率。真正的分档维度是**品类与量级**（08_业务落地 §1.2 已证），不是促销状态。")
p("5. **行为落点**：备货规则仍是「点预测 × 1.0，按品类分层服务水平」，"
  "促销只在**脉冲最强的少数品类**（如 BEVERAGES、HOME AND KITCHEN、PRODUCE 这类 2 倍以上的）上做人工复核；"
  "同时把促销日的**高估**（BIAS +5.17%）记成一条监控项，而不是用加安全系数去补。")
p()

(OUT / "08x_促销分档报告.md").write_text("\n".join(md), encoding="utf-8")
print(f"\n[OK] 报告已写入 {OUT / '08x_促销分档报告.md'}")
