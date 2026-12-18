# -*- coding: utf-8 -*-
"""S4 国家市场结构与价格带：按客户所在国家/市场与单价带拆分销售和退货。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT  # noqa: E402
from util import save_json, pct  # noqa: E402
from data import load_source, prepare  # noqa: E402

df = prepare(load_source())
merch = df[df["is_merch"]].copy()
merch_pos = float(merch.loc[merch["is_positive_sale"], "amount"].sum())
merch_neg = float(-merch.loc[merch["is_negative"], "amount"].sum())

# 国家表：全量发票与商品正负销售
g = df.groupby("Country").agg(
    rows=("Invoice", "size"),
    gross_amount=("amount", lambda s: float(s.where(df.loc[s.index, "is_positive_sale"] & df.loc[s.index, "is_merch"], 0).sum())),
    neg_amount_abs=("amount", lambda s: float(-s.where(df.loc[s.index, "is_negative"] & df.loc[s.index, "is_merch"], 0).sum())),
    orders=("Invoice", lambda s: int(s[~s.str.upper().str.startswith("C")].nunique())),
    customers=("Customer ID", "nunique"),
)
g["positive_merch_customers"] = (merch[merch["is_positive_sale"] & merch["Customer ID"].notna()]
                                 .groupby("Country")["Customer ID"].nunique().reindex(g.index).fillna(0).astype(int))
g["guest_orders"] = (df[df["Customer ID"].isna() & ~df["is_cancel"]]
                     .groupby("Country")["Invoice"].nunique().reindex(g.index).fillna(0).astype(int))
g["guest_gross_amount"] = (merch[merch["is_positive_sale"] & merch["Customer ID"].isna()]
                           .groupby("Country")["amount"].sum().reindex(g.index).fillna(0.0))
g["identified_gross_amount"] = (merch[merch["is_positive_sale"] & merch["Customer ID"].notna()]
                                .groupby("Country")["amount"].sum().reindex(g.index).fillna(0.0))
g["return_amount_rate"] = g["neg_amount_abs"] / g["gross_amount"].replace(0, np.nan)
g["sales_share"] = g["gross_amount"] / merch_pos
g["aov"] = g["gross_amount"] / g["orders"].replace(0, np.nan)

# Jan-Nov 同比（2010 vs 2011），用商品正向销售额；2011-12 不完整不参与
mp = merch[merch["is_positive_sale"]].copy()
mp["year"] = mp["InvoiceDate"].dt.year
mp["mnum"] = mp["InvoiceDate"].dt.month
y10 = mp[(mp["year"] == 2010) & (mp["mnum"] <= 11)].groupby("Country")["amount"].sum()
y11 = mp[(mp["year"] == 2011) & (mp["mnum"] <= 11)].groupby("Country")["amount"].sum()
growth = pd.DataFrame({"sales_2010_11m": y10, "sales_2011_11m": y11}).reindex(g.index).fillna(0.0)
growth["growth_jan_nov"] = np.where(growth["sales_2010_11m"] > 0, growth["sales_2011_11m"] / growth["sales_2010_11m"] - 1, np.nan)
g = g.join(growth)
g["orders_ge_100"] = g["orders"] >= 100
g["growth_candidate"] = g["orders_ge_100"] & (g["sales_2010_11m"] >= 10000) & (g["sales_2011_11m"] > 0)
g = g.sort_values("gross_amount", ascending=False)

countries = []
for country, r in g.iterrows():
    countries.append({
        "country": str(country),
        "rows": int(r["rows"]),
        "orders": int(r["orders"]),
        "customers": int(r["customers"]) if pd.notna(r["customers"]) else 0,
        "positive_merch_customers": int(r["positive_merch_customers"]),
        "guest_orders": int(r["guest_orders"]),
        "guest_gross_amount": round(float(r["guest_gross_amount"]), 2),
        "identified_gross_amount": round(float(r["identified_gross_amount"]), 2),
        "gross_amount": round(float(r["gross_amount"]), 2),
        "neg_amount_abs": round(float(r["neg_amount_abs"]), 2),
        "return_amount_rate": None if pd.isna(r["return_amount_rate"]) else float(r["return_amount_rate"]),
        "sales_share": float(r["sales_share"]),
        "aov": None if pd.isna(r["aov"]) else float(r["aov"]),
        "sales_2010_11m": round(float(r["sales_2010_11m"]), 2),
        "sales_2011_11m": round(float(r["sales_2011_11m"]), 2),
        "growth_jan_nov": None if pd.isna(r["growth_jan_nov"]) else float(r["growth_jan_nov"]),
        "orders_ge_100": bool(r["orders_ge_100"]),
        "growth_candidate": bool(r["growth_candidate"]),
    })

shares = (g["gross_amount"] / merch_pos).to_numpy()
hhi = float(np.sum((shares * 100) ** 2))

# Spain 退货下钻：13.14% 是否由个别客户/大额取消驱动
es = merch[merch["Country"] == "Spain"].copy()
es_neg = es[es["is_negative"]].copy()
es_pos_amt = float(es.loc[es["is_positive_sale"], "amount"].sum())
es_neg_amt = float(-es_neg["amount"].sum())
neg_by_cust = es_neg.groupby("Customer ID")["amount"].sum().abs().sort_values(ascending=False)
neg_by_inv = (es_neg.groupby("Invoice").agg(
    neg_amount_abs=("amount", lambda s: float(-s.sum())),
    rows=("Invoice", "size"),
    customer_id=("Customer ID", "first"),
    datetime=("InvoiceDate", "min"),
).sort_values("neg_amount_abs", ascending=False))
top_cust_id = int(neg_by_cust.index[0])
es_ex = es[es["Customer ID"] != top_cust_id]
es_ex_pos = float(es_ex.loc[es_ex["is_positive_sale"], "amount"].sum())
es_ex_neg = float(-es_ex.loc[es_ex["is_negative"], "amount"].sum())
spain_drilldown = {
    "country": "Spain",
    "positive_amount": round(es_pos_amt, 2),
    "negative_amount_abs": round(es_neg_amt, 2),
    "return_amount_rate": es_neg_amt / es_pos_amt if es_pos_amt else None,
    "top_customers": [
        {"customer_id": int(cid), "negative_amount_abs": round(float(v), 2), "share_of_country_negative": float(v / es_neg_amt)}
        for cid, v in neg_by_cust.head(5).items()
    ],
    "top_invoices": [
        {
            "invoice": str(inv),
            "customer_id": int(r["customer_id"]),
            "negative_amount_abs": round(float(r["neg_amount_abs"]), 2),
            "rows": int(r["rows"]),
            "datetime": str(r["datetime"]),
            "share_of_country_negative": float(r["neg_amount_abs"] / es_neg_amt),
        }
        for inv, r in neg_by_inv.head(5).iterrows()
    ],
    "top_customer_negative_amount_abs": round(float(neg_by_cust.iloc[0]), 2),
    "top_customer_positive_amount": round(float(es.loc[(es["Customer ID"] == top_cust_id) & es["is_positive_sale"], "amount"].sum()), 2),
    "top3_invoices_share_of_country_negative": float(neg_by_inv["neg_amount_abs"].head(3).sum() / es_neg_amt),
    "return_amount_rate_ex_top_customer": es_ex_neg / es_ex_pos if es_ex_pos else None,
    "note": "Spain 商品退货金额 £12,955.19 中，客户 12454 的 3 张取消发票（C527790/C531557/C571499）合计 £12,360.82，占 Spain 负金额 95.42%；剔除该客户后 Spain 退货金额率降至 0.72%。13.14% 不能直接解读为国家质量风险，需业务核对这笔批发取消。",
}

# 价格带：商品行按单价分箱（Price>0 的商品行；负数量行按同一 Price 分箱）
bands = ["<=1", "1-2", "2-5", "5-10", "10-20", ">20"]
merch["price_band"] = pd.cut(merch["Price"], bins=[0, 1, 2, 5, 10, 20, 10000], right=True, labels=bands)
pb = merch[merch["Price"] > 0].groupby("price_band", observed=False).agg(
    pos_amount=("amount", lambda s: float(s.where(merch.loc[s.index, "is_positive_sale"], 0).sum())),
    neg_amount_abs=("amount", lambda s: float(-s.where(merch.loc[s.index, "is_negative"], 0).sum())),
    pos_rows=("is_positive_sale", "sum"),
    neg_rows=("is_negative", "sum"),
    pos_units=("Quantity", lambda s: int(s.where(merch.loc[s.index, "is_positive_sale"], 0).sum())),
)
pb["return_amount_rate"] = pb["neg_amount_abs"] / pb["pos_amount"].replace(0, np.nan)
pb["return_row_rate"] = pb["neg_rows"] / pb["pos_rows"].replace(0, np.nan)
pb["revenue_share"] = pb["pos_amount"] / merch_pos
price_bands = []
for band, r in pb.iterrows():
    price_bands.append({
        "price_band": str(band),
        "pos_amount": round(float(r["pos_amount"]), 2),
        "neg_amount_abs": round(float(r["neg_amount_abs"]), 2),
        "return_amount_rate": None if pd.isna(r["return_amount_rate"]) else float(r["return_amount_rate"]),
        "return_row_rate": None if pd.isna(r["return_row_rate"]) else float(r["return_row_rate"]),
        "revenue_share": float(r["revenue_share"]),
        "pos_rows": int(r["pos_rows"]),
        "neg_rows": int(r["neg_rows"]),
        "pos_units": int(r["pos_units"]),
    })

out = {
    "definitions": {
        "country": "Country 为客户所在国家/市场（customer location），不是获客渠道或销售渠道；不能把国家差异直接解读为渠道效果。",
        "orders": "非 C 发票去重数（正价/取消前订单口径，含游客发票）；AOV = 商品正向销售额 / 订单数。",
        "customers": "该国家所有交易行中去重 Customer ID（含只有非商品调整行的客户）；与 positive_merch_customers（有正向商品购买的客户）、guest_orders（无 Customer ID 的非 C 发票数）并列，不能把『客户数』与『订单含游客』混为一谈。",
        "gross_amount": "Quantity>0 且 Price>0 且 StockCode 为数字开头的商品行金额；退货率 = 商品负数量行金额绝对值 / 商品正向销售额。",
        "growth_jan_nov": "2010 年 1–11 月 vs 2011 年 1–11 月商品正向销售额同比；不使用不完整的 2011-12；低基数与小样本不参与增长候选排序。",
        "growth_candidate": "样本门槛过滤后的增长候选（不是统计显著/因果意义上的“可靠增长”）：orders>=100 且 2010 年 1–11 月销售额>=£10,000 且 2011 年 1–11 月销售额>0；排序时必须同时展示客户数、订单数与基数。",
    },
    "scope": {
        "total_merch_gross_amount": merch_pos,
        "total_merch_negative_amount_abs": merch_neg,
        "countries": int(len(g)),
        "countries_orders_ge_100": int(g["orders_ge_100"].sum()),
        "orders_ge_100_countries": [str(x) for x in g.index[g["orders_ge_100"]]],
        "share_of_sales_from_orders_ge_100_countries": float(g.loc[g["orders_ge_100"], "gross_amount"].sum() / merch_pos),
        "uk_sales_share": float(g.loc["United Kingdom", "gross_amount"] / merch_pos) if "United Kingdom" in g.index else None,
        "top3_sales_share": float(g["gross_amount"].head(3).sum() / merch_pos),
        "top8_sales_countries": [str(x) for x in g.index[:8]],
        "top8_sales_share": float(g["gross_amount"].head(8).sum() / merch_pos),
        "hhi_0_10000": hhi,
    },
    "countries": countries,
    "top_markets": [c for c in countries if c["orders_ge_100"]],
    "growth_candidates": sorted(
        [c for c in countries if c["growth_candidate"]],
        key=lambda c: c["growth_jan_nov"] if c["growth_jan_nov"] is not None else -9,
        reverse=True,
    ),
    "country_return_drilldowns": {"Spain": spain_drilldown},
    "price_bands": price_bands,
    "boundaries": [
        "国家=客户所在地/市场，不是获客或履约渠道；本数据无法做“渠道评分”。国家间差异混合了客户规模、批发/零售结构、产品组合与季节，不是因果效应。",
        "EIRE 全量去重 Customer ID 5 个，但其中仅 3 个有正向商品购买；626 张非 C 发票中 567 张有 ID、59 张为游客订单；游客商品销售额 £37,391.98 占 EIRE 5.95%。『5 客户』与『626 单』不是同一客户群口径，不能直接当集中大客户结论。",
        "Spain 商品退货率 13.14% 由单一客户 12454 的 3 张取消发票主导（占 Spain 负金额 95.42%），剔除该客户后为 0.72%；不能直接贴“高风险国家”标签，需业务核对取消原因。",
        "增长候选（原 growth_reliable 改名）仅表示通过最低样本门槛：Belgium 2010 年 1–11 月基数仅 £1.98 万、Spain 客户 41 个、EIRE 仅 5 个有 ID 客户（3 个有正向商品）；候选排名不能写成稳定增长结论。",
        "Top8 有两种口径：按销售额 Top8 合计 96.87%（含 Australia、Switzerland 等 orders<100 国家）；orders>=100 的 8 国合计 96.27%（含 Sweden、Belgium）。看板引用时必须写明是哪种 Top8。",
        "小型国家（orders<100）的退货率与同比波动极大（如 Norway、Japan），不进入增长候选/退货率排名；不得据此贴“高风险国家”标签。",
        "价格带按商品行单价（Price）分箱，不是订单客单价；同一订单可跨多个价格带。",
        "无成本、毛利、营销投入、渠道字段：市场表只能支持“规模/增长/退货结构”描述，不能计算 ROI 或国家利润。",
    ],
}
save_json(out, OUT / "04_市场与价格结构.json")
print("saved out/04_市场与价格结构.json")
print("UK share", round(out["scope"]["uk_sales_share"], 4), "top8", round(out["scope"]["top8_sales_share"], 4), "growth candidates", len(out["growth_candidates"]))
print("Spain drilldown", {k: spain_drilldown[k] for k in ["return_amount_rate", "top_customer_negative_amount_abs", "top3_invoices_share_of_country_negative", "return_amount_rate_ex_top_customer"]})
print("price bands", [(p["price_band"], round(p["return_amount_rate"], 4)) for p in price_bands])
