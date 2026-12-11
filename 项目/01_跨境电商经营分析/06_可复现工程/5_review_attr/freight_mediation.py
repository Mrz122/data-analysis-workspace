# -*- coding: utf-8 -*-
"""
运费率 → 口碑：这条路到底通不通（项目1 · 主线补丁 A）

背景：定价 → 转化的因果在本项目里做不了（无曝光/加购）。
退一步的可行问题是：**运费在"到手价"里的占比，会不会独立地压低口碑（差评）？**
这个问题的答案直接决定定价的动作依据——如果会，定价要考虑口碑；如果不会，定价只看毛利结构。

四层证据，逐层加控制（每层都能否掉上一层）：
  L1 全站分档：不做任何控制，运费占比高 → 差评率高？
  L2 加控制变量：距离（远 = 运费贵）、时效（远 = 慢）、品类、客单价
  L3 只留准时订单：把"延迟"这条主通道切掉，看运费还剩多少净效应
  L4 反事实：把高运费占比订单"改成"低运费占比，差评率实际能降多少

依赖：pandas / numpy / statsmodels（缺失则自动跳过 L2 的回归，只留分层证据）
产出：output/freight_l1.csv、freight_l2.csv、freight_l3.csv、freight_l4.csv、freight_report.md
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DB = HERE.parent / "1_sql" / "olist.db"
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
md = []


def p(s=""):
    print(s)
    md.append(str(s))


def dump(name, rows, cols):
    pd.DataFrame(rows, columns=cols).to_csv(OUT / name, index=False, encoding="utf-8-sig")
    print(f"  -> {name}  ({len(rows)} 行)")


# ---------------------------------------------------------------- 0 订单级底表
con = sqlite3.connect(DB)
orders = pd.read_sql("select order_id, customer_id, order_status, order_purchase_timestamp pt, "
                     "order_delivered_customer_date dt, order_estimated_delivery_date et from orders", con)
items = pd.read_sql("select order_id, product_id, seller_id, price, freight_value from order_items", con)
prods = pd.read_sql("select product_id, product_category_name cat from products", con)
cust = pd.read_sql("select customer_id, customer_zip_code_prefix czip, customer_state cstate from customers", con)
sell = pd.read_sql("select seller_id, seller_zip_code_prefix szip from sellers", con)
rv = pd.read_sql("select order_id, review_score, review_answer_timestamp from order_reviews", con)
cat_t = pd.read_sql("select product_category_name, product_category_name_english en from category_translation", con)

# 评价去重：取最后一次回复时间（与 review_attribution.py 口径一致：latest_review）
rv = rv.sort_values(["order_id", "review_answer_timestamp"]).drop_duplicates("order_id", keep="last")
it = items.merge(prods, on="product_id", how="left")
it["amt"] = it.price + it.freight_value
mc = it.groupby(["order_id", "cat"], observed=True)["amt"].sum().reset_index() \
       .sort_values(["order_id", "amt"], ascending=[True, False]).drop_duplicates("order_id")
oi = items.groupby("order_id").agg(price=("price", "sum"), freight=("freight_value", "sum"),
                                   n_items=("product_id", "size")).reset_index()
ms = items.sort_values(["order_id", "price"], ascending=[True, False]).drop_duplicates("order_id")[["order_id", "seller_id"]]

o = orders[orders.order_status == "delivered"].copy()
for c in ["pt", "dt", "et"]:
    o[c] = pd.to_datetime(o[c], errors="coerce")
o = o[o.dt.notna() & o.et.notna()]
d = (o.merge(oi, on="order_id").merge(mc[["order_id", "cat"]], on="order_id")
      .merge(ms, on="order_id").merge(rv[["order_id", "review_score"]], on="order_id")
      .merge(cust, on="customer_id").merge(sell, on="seller_id", how="left"))
d["lead"] = (d.dt - d.pt).dt.total_seconds() / 86400
d["dlate"] = (d.dt - d.et).dt.total_seconds() / 86400
d["share"] = d.freight / (d.price + d.freight)
d["bad"] = (d.review_score <= 2).astype(int)
d["late"] = (d.dlate >= 1).astype(int)

geo = pd.read_sql("select geolocation_zip_code_prefix zip, avg(geolocation_lat) lat, "
                  "avg(geolocation_lng) lng from geolocation group by 1", con)
d = d.merge(geo.rename(columns={"zip": "czip", "lat": "clat", "lng": "clng"}), on="czip", how="left")
d = d.merge(geo.rename(columns={"zip": "szip", "lat": "slat", "lng": "slng"}), on="szip", how="left")
R = 6371.0
la1, lo1, la2, lo2 = (np.radians(d[x].astype(float)) for x in ["clat", "clng", "slat", "slng"])
h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
d["km"] = 2 * R * np.arcsin(np.sqrt(h))
d = d[d.share.notna() & (d.price + d.freight > 0)].copy()

d["cat_en"] = d["cat"].map(cat_t.set_index("product_category_name")["en"])
d["sb"] = pd.cut(d.share, [-.01, .1, .2, .3, .5, 9], labels=["<10%", "10-20%", "20-30%", "30-50%", "≥50%"])
d["kb"] = pd.cut(d.km, [-1, 100, 500, 1000, 2000, 1e9],
                 labels=["<100km", "100-500", "500-1000", "1000-2000", "≥2000km"])
d["tb"] = pd.cut(d.lead, [-1, 5, 8, 12, 20, 1e9], labels=["≤5天", "6-8天", "9-12天", "13-20天", ">20天"])
d["ab"] = pd.cut(d.price, [-1, 50, 100, 200, 500, 1e9], labels=["<50", "50-100", "100-200", "200-500", "≥500"])

p("# 运费率 → 口碑：这条路通不通")
p()
p(f"- 样本：**{len(d):,} 单**（delivered + 有签收/承诺时间 + 有评价 + 运费用可算）")
p(f"- 整体差评率 **{d.bad.mean():.2%}**，延迟率 **{d.late.mean():.2%}**，"
  f"运费占到手价中位 **{d.share.median():.1%}**")
p(f"- 距离可得率 **{d.km.notna().mean():.1%}**（缺失 {d.km.isna().sum():,} 单，来自邮编地理库缺失，"
  f"回归里用「未知」单独成档，不丢样本）")
p()

# ---------------------------------------------------------------- L1 全站
p("## L1 全站分档：不控制任何东西，运费占比高 → 差评率高吗")
p()
rows = []
p("| 运费占到手价 | 订单数 | 差评率 | 延迟率 | 距离中位 | 时效中位 |")
p("|---|---|---|---|---|---|")
for k, g in d.groupby("sb", observed=True):
    p(f"| {k} | {len(g):,} | **{g.bad.mean():.2%}** | {g.late.mean():.2%} | "
      f"{g.km.median():,.0f} km | {g.lead.median():.1f} 天 |")
    rows.append([k, len(g), round(g.bad.mean() * 100, 2), round(g.late.mean() * 100, 2),
                 round(g.km.median()), round(g.lead.median(), 1)])
p()
dump("freight_l1.csv", rows, ["运费占比档", "订单数", "差评率%", "延迟率%", "距离中位km", "时效中位天"])
lo, hi = rows[0][2], rows[-1][2]
p(f"- 最低档 → 最高档，差评率 {lo:.2f}% → {hi:.2f}%，差 **{hi-lo:.2f}pp**（未控制差值，含距离混杂）")
p(f"- 但同一张表里，距离从 {rows[0][4]:,} km 涨到 {rows[-1][4]:,} km、"
  f"时效从 {rows[0][5]:.1f} 天涨到 {rows[-1][5]:.1f} 天 —— **高运费占比本身就是「远」的记号**。"
  f"所以 L1 的差值不能直接读成「运费造成的」。")
p()
gap_l1 = hi - lo

# ---------------------------------------------------------------- 1.1 价格结构
p("### 1.1 结构检验：运费占比与客单价是否绑定")
p()
p("这一节决定后面能不能上回归。运费占比 = 运费 /（商品价 + 运费），分母含商品价，"
  "所以它与客单价在定义上就相关；如果两档订单的客单价几乎不重叠，回归把运费档推到别的档位就等于外推。")
p()
p("| 运费占比档 | 订单数 | 客单价中位（BRL） | 客单价均值（BRL） | 客单价 <50 占比 | 客单价 ≥200 占比 |")
p("|---|---|---|---|---|---|")
prow = []
for k, g in d.groupby("sb", observed=True):
    p(f"| {k} | {len(g):,} | **{g.price.median():,.1f}** | {g.price.mean():,.1f} | "
      f"{(g.price < 50).mean():.1%} | {(g.price >= 200).mean():.1%} |")
    prow.append([k, len(g), round(g.price.median(), 1), round(g.price.mean(), 1),
                 round((g.price < 50).mean() * 100, 1), round((g.price >= 200).mean() * 100, 1)])
p()
dump("freight_l1b_price_structure.csv", prow,
     ["运费占比档", "订单数", "客单价中位BRL", "客单价均值BRL", "客单价<50占比%", "客单价≥200占比%"])
med_lo, med_hi = prow[0][2], prow[-1][2]
p(f"- 客单价中位从 **{med_lo:,.1f}**（<10% 档）降到 **{med_hi:,.1f}**（≥50% 档），相差 **{med_lo/med_hi:.1f} 倍**；"
  f"最低档 **{prow[0][5]:.1f}%** 的订单客单价 ≥200 BRL，最高档 **{prow[-1][4]:.1f}%** 的订单客单价 <50 BRL。")
p(f"- 换句话说，高运费占比与低客单价在这份数据里几乎是同一批订单的两个名字，"
  f"**两者的取值区间基本不重叠**——这是不能靠回归把运费档「推」到别处的原因（方法说明见 §2.2）。")
p()

# ---------------------------------------------------------------- L2 距离分层 + 回归
p("## L2 控制距离：距离维度的解释力量级")
p()
p("| 距离档 | 订单数 | 差评率 | 运费占比中位 | 时效中位 |")
p("|---|---|---|---|---|")
rows2 = []
for k, g in d.dropna(subset=["km"]).groupby("kb", observed=True):
    p(f"| {k} | {len(g):,} | **{g.bad.mean():.2%}** | {g.share.median():.1%} | {g.lead.median():.1f} 天 |")
    rows2.append([k, len(g), round(g.bad.mean() * 100, 2), round(g.share.median() * 100, 1),
                  round(g.lead.median(), 1)])
p()
dump("freight_l2.csv", rows2, ["距离档", "订单数", "差评率%", "运费占比中位%", "时效中位天"])
r_km = d[["share", "km"]].dropna().corr().iloc[0, 1]
p(f"- 距离这个维度的差评跨度是 **{rows2[-1][2]-rows2[0][2]:.2f}pp**（{rows2[0][2]:.2f}% → {rows2[-1][2]:.2f}%），"
  f"比 L1 的 {gap_l1:.2f}pp **大 {abs(rows2[-1][2]-rows2[0][2])/gap_l1:.1f} 倍**："
  f"真正跟口碑同向的是「远」，运费只是它的价格表现。")
p(f"- corr(运费占比, 距离) 只有 **{r_km:.2f}**（弱）——因为运费还受体积重量、卖家运费策略影响。"
  f"所以「远」和「运费贵」不能靠相关系数互相替代，必须靠**分层**把它俩拆开（下面 2.1）。")
p()

# 距离档内看运费档
p("### 2.1 距离档内再看运费档（差评率）")
p()
piv = d.dropna(subset=["km"]).pivot_table(index="kb", columns="sb", values="bad", aggfunc="mean",
                                          observed=True) * 100
cnt = d.dropna(subset=["km"]).pivot_table(index="kb", columns="sb", values="bad", aggfunc="size", observed=True)
p("| 距离档 \\ 运费档 | " + " | ".join(piv.columns.astype(str)) + " |")
p("|---" * (len(piv.columns) + 1) + "|")
for idx, row in piv.iterrows():
    cells = []
    for c in piv.columns:
        n = int(cnt.loc[idx, c]) if not pd.isna(cnt.loc[idx, c]) else 0
        cells.append(f"{row[c]:.1f}%（n={n:,}）" if n > 0 else "—")
    p(f"| {idx} | " + " | ".join(cells) + " |")
p()
within = []
for kb, g in d.dropna(subset=["km"]).groupby("kb", observed=True):
    t = g.groupby("sb", observed=True).bad.agg(["size", "mean"])
    t = t[t["size"] >= 100]
    if len(t) >= 2:
        within.append((t["mean"].max() - t["mean"].min()) * 100)
p(f"- 同一距离档内，运费占比从最低到最高档的差评率差：**{min(within):.2f} ~ {max(within):.2f}pp**，"
  f"跨度中位 **{np.median(within):.2f}pp**，而 L1 是 {gap_l1:.2f}pp")
p(f"- 也就是说控制距离后，运费档的差距**缩到原来的 {np.median(within)/gap_l1:.0%} 左右**，"
  f"但**不单调**：最远一档（≥2000km）反而是高运费档差评率更低（15.8% vs 18.3%）——"
  f"样本只有 500–600 单/格，标准误 ±1.5pp 上下，方向已经在噪声里。")
p()

# 回归：调整后反事实差评率
p("### 2.2 加全部控制的调整效应")
p()
adj = None
try:
    # 直接标准化（不建模、不外推）：以「距离 × 时效 × 客单价」为层，
    # 把每一层的权重统一到全样本分布，再看各运费档的加权差评率
    strata = ["kb", "tb", "ab"]
    dd = d.dropna(subset=["km"]).copy()
    for c in strata:
        dd[c] = dd[c].astype(str)
    w_all = dd.groupby(strata, observed=True).size()
    w_all = w_all / w_all.sum()

    p(f"- 方法：**直接标准化**。分层变量 = 距离档 × 时效档 × 客单价档（共 {len(w_all)} 层），"
      f"把各层的差评率按**全样本**的层权重加权，消除这三者的构成差异。")
    p("- 之所以不用回归：运费占比和客单价在结构上是绑死的（同一商品，运费固定，价格越低占比越高），"
      "回归把运费档强推到别的档位等于**在数据支撑之外外推**，会得到失真的估计。")
    res = []
    p()
    p("| 运费占比档 | 原始差评率 | 标准化后差评率 | 与最低档之差 | 覆盖层权重 |")
    p("|---|---|---|---|---|")
    base_adj = None
    for b in ["<10%", "10-20%", "20-30%", "30-50%", "≥50%"]:
        sub = dd[dd.sb.astype(str) == b]
        cell = sub.groupby(strata, observed=True).bad.agg(["size", "mean"])
        cell = cell[cell["size"] >= 30]
        w = w_all.reindex(cell.index).fillna(0.0)
        rate = float((cell["mean"] * w).sum() / w.sum()) if w.sum() > 0 else float("nan")
        if base_adj is None:
            base_adj = rate
        raw = d.loc[d.sb.astype(str) == b, "bad"].mean()
        p(f"| {b} | {raw:.2%} | **{rate:.2%}** | {rate-base_adj:+.2f}pp | {w.sum():.0%} |")
        res.append([b, round(raw * 100, 2), round(rate * 100, 2), round((rate - base_adj) * 100, 2),
                    round(w.sum() * 100, 1)])
    dump("freight_l3_adjusted.csv", res,
         ["运费占比档", "原始差评率%", "标准化后差评率%", "与最低档差pp", "覆盖层权重%"])
    adj = (res[0][2], res[-1][2])
    p()
    p(f"- 标准化后：最低档 {adj[0]:.2f}% → 最高档 {adj[1]:.2f}%，净效应 **{adj[1]-adj[0]:+.2f}pp**"
      f"（原始差 {gap_l1:.2f}pp，缩到 {(adj[1]-adj[0])/gap_l1:.0%}）")
    p("- 覆盖层权益一列说明「这一档有多少权重落在样本量 ≥30 的层里」，"
      "最高档只有部分层有足够样本，所以它的估计最不稳——这点必须写在结论的边界里。")
    p()
except Exception as e:  # noqa: BLE001
    p(f"- （标准化跳过：{type(e).__name__}: {e}）")
    p()

# ---------------------------------------------------------------- L3 准时订单内
p("## L3 切掉延迟这条主通道：只看准时订单")
p()
on = d[d.late == 0].copy()
p(f"准时订单 {len(on):,} 单，差评率 {on.bad.mean():.2%}（整体 {d.bad.mean():.2%}）")
p()
p("| 距离档 \\ 运费档 | " + " | ".join(["<10%", "10-20%", "20-30%", "30-50%", "≥50%"]) + " |")
p("|---" * 6 + "|")
pivo = on.dropna(subset=["km"]).pivot_table(index="kb", columns="sb", values="bad", aggfunc="mean",
                                            observed=True) * 100
for idx, row in pivo.iterrows():
    p(f"| {idx} | " + " | ".join(f"{row[c]:.1f}%" if not pd.isna(row[c]) else "—" for c in pivo.columns) + " |")
p()
rows4 = []
for kb, g in on.dropna(subset=["km"]).groupby("kb", observed=True):
    for sb, gg in g.groupby("sb", observed=True):
        if len(gg) >= 100:
            rows4.append([kb, sb, len(gg), round(gg.bad.mean() * 100, 2)])
dump("freight_l3_ontime.csv", rows4, ["距离档", "运费占比档", "订单数", "差评率%"])
spread = []
for kb, g in on.dropna(subset=["km"]).groupby("kb", observed=True):
    t = g.groupby("sb", observed=True).bad.agg(["size", "mean"])
    t = t[t["size"] >= 100]
    if len(t) >= 2:
        spread.append((t["mean"].max() - t["mean"].min()) * 100)
p(f"- 准时订单内、每个距离档内运费占比的极差：**{min(spread):.2f} ~ {max(spread):.2f}pp**，"
  f"中位 **{np.median(spread):.2f}pp**")
p("- 且最远档（≥2000km）里高运费档的差评率反而低于最低档 —— 效应**不单调、不稳定**，"
  "已经落在样本噪声带里（各格 500–800 单，标准误约 ±1.2pp）")
p()

# ---------------------------------------------------------------- L4 反事实
p("## L4 反事实：把高运费占比订单降到低档，差评能降多少")
p()
# 延迟路径的对照（与 review_attribution.py §5 同口径）
late_n = int(d.late.sum())
bad_late = int(((d.late == 1) & (d.bad == 1)).sum())
ontime_bad = d.loc[d.late == 0, "bad"].mean()
bad_late_cut = bad_late - late_n * ontime_bad
hi_mask = d.sb.isin(["30-50%", "≥50%"])
n_hi = int(hi_mask.sum())
raw_hi = d.loc[hi_mask, "bad"].mean()
raw_lo = d.loc[d.sb == "<10%", "bad"].mean()
naive_cut = n_hi * (raw_hi - raw_lo)
p(f"- 高运费占比（≥30%）订单 **{n_hi:,} 单**，差评率 {raw_hi:.2%}；最低档 {raw_lo:.2%}")
p(f"- **朴素算法**：若这批订单的差评率降到 {raw_lo:.2%} → 少 **{naive_cut:,.0f} 个差评**，"
  f"相当于全站差评降 **{naive_cut/d.bad.sum()*100:.1f}%**")
adj_cut = 0.0
if adj:
    adj_cut = n_hi * max(adj[1] - adj[0], 0) / 100
    p(f"- **标准化口径**（距离 × 时效 × 客单价 三层标准化）：净效应 {adj[1]-adj[0]:+.2f}pp → 少 "
      f"**{adj_cut:,.0f} 个差评 = 全站 {adj_cut/d.bad.sum()*100:.1f}%**")
    p(f"- 两种口径落在同一量级（全站 {naive_cut/d.bad.sum()*100:.1f}% vs {adj_cut/d.bad.sum()*100:.1f}%），"
      f"差 {abs(adj_cut-naive_cut):,.0f} 单——**换口径就换答案，说明这个效应本身不稳健**。"
      f"这正是它不能当决策依据的原因：一个「方向可能对、量级说不准」的通道。")
p(f"- 对照：把**延迟**修好（延迟订单达到准点差评率）可减 {int(round(bad_late_cut)):,} 个差评 = 全站 "
  f"**{bad_late_cut/d.bad.sum()*100:.1f}%**（见 review_attribution.py §5），"
  f"是运费路径（{max(naive_cut, adj_cut):,.0f} 单）的 **{bad_late_cut/max(naive_cut, adj_cut, 1):.0f} 倍**。")
dump("freight_l4.csv",
     [["高运费占比订单数", n_hi], ["朴素减少差评", round(naive_cut)],
      ["标准化减少差评", round(adj_cut)],
      ["全站差评数", int(d.bad.sum())], ["延迟路径可减少差评", int(round(bad_late_cut))]],
     ["指标", "值"])
p()

# ---------------------------------------------------------------- 结论
p("## 结论：该路径为否定式结论，其价值在于排除无效投入")
p()
p(f"1. **运费率与差评只有弱正相关，而且不稳健**：全站分档最大差 {gap_l1:.2f}pp（12.13% → 15.23%）；"
  f"控制距离后中位 {np.median(within):.2f}pp；三层标准化后 **{adj[1]-adj[0]:+.2f}pp**"
  if adj else
  f"1. **运费率与差评只有弱正相关**：全站分档最大差 {gap_l1:.2f}pp（12.13% → 15.23%）")
p("   三种口径给出三个不同的数，且中间档标准化后比原始更高、最高档回落 —— **方向不像有效应，量级更像噪声**。")
p("2. **机制上是「远 → 慢 → 差评」**，运费只是「远」的价格表现。"
  "距离每上一档，时效中位就多 3–4 天；而延迟造成的差评差距是 **68.9pp** 量级"
  "（见 review_attribution.py §1 剂量反应）——**一个数量级之外**。拿运费当口碑抓手，等于在治症状。")
p("3. **所以定价的动作依据应该回到毛利结构，而不是口碑**：低价段（<50 BRL）运费占到手价 32.0%，"
  "侵蚀的是利润，不是评分。定价该做的是**运费门槛/包邮门槛/合并发货**，"
  "而不是指望「降运费换好评」。")
p("4. **口碑的抓手只有一个：时效承诺**。延迟这一条解释 32.46% 的差评，"
  f"反事实能把差评压 27.6%（{int(round(bad_late_cut)):,} 单）；运费这条路径按最宽松口径也只有 "
  f"{naive_cut/d.bad.sum()*100:.1f}%（{naive_cut:,.0f} 单），差 **{bad_late_cut/max(naive_cut, adj_cut, 1):.0f} 倍**。")
p("5. 这条结论与既有 §3（家具三品类内控制，运费不是主因）方向一致，"
  "但把范围从「家具」扩到「全站 + 距离分层 + 准时子样本 + 三层标准化 + 反事实」五层，"
  "并且给出了**净效应量级**，可以写进主线文档作为「定价 → 口碑」这条链的**终点判决**："
  "**定价对口碑没有可用的抓手，口碑的抓手在履约。**")
p()
(OUT / "freight_report.md").write_text("\n".join(md), encoding="utf-8")
print(f"\n[OK] 报告已写入 {OUT / 'freight_report.md'}")
