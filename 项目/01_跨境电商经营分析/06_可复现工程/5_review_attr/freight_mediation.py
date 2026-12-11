# -*- coding: utf-8 -*-
"""运费占比（share = freight / (price + freight)）与订单差评的二值关系，按距离/时效/客单价分层计算。

输入  ../1_sql/olist.db
输出  output/freight_l1.csv                 运费占比档聚合
      output/freight_l2.csv                 距离档聚合
      output/freight_l2_matrix.csv          距离档 × 运费档 差评率与样本量
      output/freight_l1b_price_structure.csv 运费档 × 客单价结构
      output/freight_l1b_price_quantiles.csv  运费档 × 客单价分位
      output/freight_l3_adjusted.csv        三层直接标准化结果
      output/freight_l3_ontime.csv          准时子集 距离档 × 运费档
      output/freight_l4.csv                 反事实计数
"""
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DB = HERE.parent / "1_sql" / "olist.db"
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

SB = ["<10%", "10-20%", "20-30%", "30-50%", "≥50%"]


def dump(name, rows, cols):
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    print(f"\n[{name}] {len(df)} rows")
    print(df.to_string(index=False))


# ---------------------------------------------------------------- 订单级底表
con = sqlite3.connect(DB)
orders = pd.read_sql("select order_id, customer_id, order_status, order_purchase_timestamp pt, "
                     "order_delivered_customer_date dt, order_estimated_delivery_date et from orders", con)
items = pd.read_sql("select order_id, product_id, seller_id, price, freight_value from order_items", con)
prods = pd.read_sql("select product_id, product_category_name cat from products", con)
cust = pd.read_sql("select customer_id, customer_zip_code_prefix czip, customer_state cstate from customers", con)
sell = pd.read_sql("select seller_id, seller_zip_code_prefix szip from sellers", con)
rv = pd.read_sql("select order_id, review_score, review_answer_timestamp from order_reviews", con)
geo = pd.read_sql("select geolocation_zip_code_prefix zip, avg(geolocation_lat) lat, "
                  "avg(geolocation_lng) lng from geolocation group by 1", con)

# 同一订单多条评价取最后一次回复（latest_review）
rv = rv.sort_values(["order_id", "review_answer_timestamp"]).drop_duplicates("order_id", keep="last")

it = items.merge(prods, on="product_id", how="left")
it["amt"] = it.price + it.freight_value
mc = (it.groupby(["order_id", "cat"], observed=True)["amt"].sum().reset_index()
        .sort_values(["order_id", "amt"], ascending=[True, False]).drop_duplicates("order_id"))
oi = items.groupby("order_id").agg(price=("price", "sum"), freight=("freight_value", "sum")).reset_index()
ms = (items.sort_values(["order_id", "price"], ascending=[True, False])
           .drop_duplicates("order_id")[["order_id", "seller_id"]])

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

d = (d.merge(geo.rename(columns={"zip": "czip", "lat": "clat", "lng": "clng"}), on="czip", how="left")
      .merge(geo.rename(columns={"zip": "szip", "lat": "slat", "lng": "slng"}), on="szip", how="left"))
R = 6371.0
la1, lo1, la2, lo2 = (np.radians(d[x].astype(float)) for x in ["clat", "clng", "slat", "slng"])
h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
d["km"] = 2 * R * np.arcsin(np.sqrt(h))
d = d[d.share.notna() & (d.price + d.freight > 0)].copy()

d["sb"] = pd.cut(d.share, [-.01, .1, .2, .3, .5, 9], labels=SB)
d["kb"] = pd.cut(d.km, [-1, 100, 500, 1000, 2000, 1e9],
                 labels=["<100km", "100-500", "500-1000", "1000-2000", "≥2000km"])
d["tb"] = pd.cut(d.lead, [-1, 5, 8, 12, 20, 1e9], labels=["≤5天", "6-8天", "9-12天", "13-20天", ">20天"])
d["ab"] = pd.cut(d.price, [-1, 50, 100, 200, 500, 1e9], labels=["<50", "50-100", "100-200", "200-500", "≥500"])

print(f"sample={len(d):,}  bad={d.bad.mean():.4f}  late={d.late.mean():.4f}  km_ok={d.km.notna().mean():.4f}")

# ---------------------------------------------------------------- L1 全站分档
rows = []
for k, g in d.groupby("sb", observed=True):
    rows.append([str(k), len(g), round(g.bad.mean() * 100, 2), round(g.late.mean() * 100, 2),
                 round(g.km.median()) if g.km.notna().any() else np.nan, round(g.lead.median(), 1)])
dump("freight_l1.csv", rows, ["运费占比档", "订单数", "差评率%", "延迟率%", "距离中位km", "时效中位天"])

# ---------------------------------------------------------------- 1.1 客单价结构
prow, pq = [], []
for k, g in d.groupby("sb", observed=True):
    prow.append([str(k), len(g), round(g.price.median(), 1), round(g.price.mean(), 1),
                 round((g.price < 50).mean() * 100, 1), round((g.price >= 200).mean() * 100, 1)])
    q = g.price.quantile([.05, .25, .5, .75, .95])
    pq.append([str(k), len(g)] + [round(v, 1) for v in q.values])
dump("freight_l1b_price_structure.csv", prow,
     ["运费占比档", "订单数", "客单价中位BRL", "客单价均值BRL", "客单价<50占比%", "客单价≥200占比%"])
dump("freight_l1b_price_quantiles.csv", pq,
     ["运费占比档", "订单数", "P05", "P25", "P50", "P75", "P95"])

# ---------------------------------------------------------------- L2 距离分档
dk = d.dropna(subset=["km"])
rows2 = []
for k, g in dk.groupby("kb", observed=True):
    rows2.append([str(k), len(g), round(g.bad.mean() * 100, 2), round(g.share.median() * 100, 1),
                  round(g.lead.median(), 1)])
dump("freight_l2.csv", rows2, ["距离档", "订单数", "差评率%", "运费占比中位%", "时效中位天"])

# 距离档 × 运费档（差评率与样本量）
mat = []
for kb, g in dk.groupby("kb", observed=True):
    for sb, gg in g.groupby("sb", observed=True):
        mat.append([str(kb), str(sb), len(gg), round(gg.bad.mean() * 100, 2) if len(gg) else np.nan])
dump("freight_l2_matrix.csv", mat, ["距离档", "运费占比档", "订单数", "差评率%"])

within = []
for _, g in dk.groupby("kb", observed=True):
    t = g.groupby("sb", observed=True).bad.agg(["size", "mean"])
    t = t[t["size"] >= 100]
    if len(t) >= 2:
        within.append((t["mean"].max() - t["mean"].min()) * 100)
print(f"\nwithin-distance spread pp: min={min(within):.2f} median={np.median(within):.2f} max={max(within):.2f}")

# ---------------------------------------------------------------- L2.2 三层直接标准化
strata = ["kb", "tb", "ab"]
dd = dk.copy()
for c in strata:
    dd[c] = dd[c].astype(str)
w_all = dd.groupby(strata, observed=True).size()
w_all = w_all / w_all.sum()

res, base_adj = [], None
for b in SB:
    sub = dd[dd.sb.astype(str) == b]
    cell = sub.groupby(strata, observed=True).bad.agg(["size", "mean"])
    cell = cell[cell["size"] >= 30]
    w = w_all.reindex(cell.index).fillna(0.0)
    rate = float((cell["mean"] * w).sum() / w.sum()) if w.sum() > 0 else float("nan")
    base_adj = rate if base_adj is None else base_adj
    res.append([b, round(sub.bad.mean() * 100, 2), round(rate * 100, 2),
                round((rate - base_adj) * 100, 2), round(w.sum() * 100, 1)])
dump("freight_l3_adjusted.csv", res, ["运费占比档", "原始差评率%", "标准化后差评率%", "与最低档差pp", "覆盖层权重%"])
adj_lo, adj_hi = res[0][2], res[-1][2]

# ---------------------------------------------------------------- L3 准时子集
on = d[d.late == 0]
rows4 = []
for kb, g in on.dropna(subset=["km"]).groupby("kb", observed=True):
    for sb, gg in g.groupby("sb", observed=True):
        if len(gg) >= 100:
            rows4.append([str(kb), str(sb), len(gg), round(gg.bad.mean() * 100, 2)])
dump("freight_l3_ontime.csv", rows4, ["距离档", "运费占比档", "订单数", "差评率%"])

spread = []
for _, g in on.dropna(subset=["km"]).groupby("kb", observed=True):
    t = g.groupby("sb", observed=True).bad.agg(["size", "mean"])
    t = t[t["size"] >= 100]
    if len(t) >= 2:
        spread.append((t["mean"].max() - t["mean"].min()) * 100)
print(f"ontime n={len(on):,} bad={on.bad.mean():.4f} spread pp: min={min(spread):.2f} "
      f"median={np.median(spread):.2f} max={max(spread):.2f}")

# ---------------------------------------------------------------- L4 反事实
bad_total = int(d.bad.sum())
late_n = int(d.late.sum())
bad_late = int(((d.late == 1) & (d.bad == 1)).sum())
ontime_bad = d.loc[d.late == 0, "bad"].mean()
late_cut = bad_late - late_n * ontime_bad

hi = d.sb.isin(["30-50%", "≥50%"])
n_hi = int(hi.sum())
naive_cut = n_hi * (d.loc[hi, "bad"].mean() - d.loc[d.sb == "<10%", "bad"].mean())
adj_cut = n_hi * max(adj_hi - adj_lo, 0) / 100

dump("freight_l4.csv",
     [["高运费占比订单数", n_hi], ["朴素减少差评", round(naive_cut)],
      ["标准化减少差评", round(adj_cut)], ["全站差评数", bad_total],
      ["延迟路径可减少差评", int(round(late_cut))]],
     ["指标", "值"])
print(f"late_cut={late_cut:.0f} share={late_cut / bad_total:.4f}  "
      f"naive={naive_cut:.0f} adj={adj_cut:.0f}")
