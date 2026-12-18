# -*- coding: utf-8 -*-
"""S2 退货与取消：全量/商品口径、月度、商品与客户维度退货结构。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT  # noqa: E402
from util import save_json, pct, wilson_ci  # noqa: E402
from data import load_source, prepare  # noqa: E402

df = prepare(load_source())
N = len(df)
pos_all = float(df.loc[df["is_positive_sale"], "amount"].sum())
neg_all = float(-df.loc[df["is_negative"], "amount"].sum())
merch = df[df["is_merch"]]
merch_pos = float(merch.loc[merch["is_positive_sale"], "amount"].sum())
merch_neg = float(-merch.loc[merch["is_negative"], "amount"].sum())
merch_pos_rows = int(merch["is_positive_sale"].sum())
merch_neg_rows = int(merch["is_negative"].sum())

# 月度（保留 2011-12 并标记 partial）
all_m = df.groupby("month").agg(
    rows=("Invoice", "size"),
    pos_amount=("amount", lambda s: float(s.where(df.loc[s.index, "is_positive_sale"], 0).sum())),
    neg_amount_abs=("amount", lambda s: float(-s.where(df.loc[s.index, "is_negative"], 0).sum())),
    cancel_rows=("is_cancel", "sum"),
)
all_m["cancel_invoices"] = df[df["is_cancel"]].groupby("month")["Invoice"].nunique()
all_m["cancel_invoices"] = all_m["cancel_invoices"].fillna(0).astype(int)
all_m["return_amount_rate"] = all_m["neg_amount_abs"] / all_m["pos_amount"]

mm = merch.groupby("month").agg(
    merch_pos_amount=("amount", lambda s: float(s.where(merch.loc[s.index, "is_positive_sale"], 0).sum())),
    merch_neg_amount_abs=("amount", lambda s: float(-s.where(merch.loc[s.index, "is_negative"], 0).sum())),
)
mm["merch_return_rate"] = mm["merch_neg_amount_abs"] / mm["merch_pos_amount"]
monthly = all_m.join(mm).reset_index()
monthly["is_partial"] = monthly["month"].eq("2011-12")
monthly_records = []
for r in monthly.to_dict("records"):
    monthly_records.append({
        "month": r["month"],
        "is_partial": bool(r["is_partial"]),
        "rows": int(r["rows"]),
        "pos_amount": round(r["pos_amount"], 2),
        "neg_amount_abs": round(r["neg_amount_abs"], 2),
        "return_amount_rate": r["return_amount_rate"],
        "cancel_rows": int(r["cancel_rows"]),
        "cancel_invoices": int(r["cancel_invoices"]),
        "merch_pos_amount": round(r["merch_pos_amount"], 2),
        "merch_neg_amount_abs": round(r["merch_neg_amount_abs"], 2),
        "merch_return_rate": r["merch_return_rate"],
    })

# 非商品调整行
nonmerch = df[~df["is_merch"]]
nonmerch_neg = float(-nonmerch.loc[nonmerch["is_negative"], "amount"].sum())
nonmerch_top = (nonmerch.loc[nonmerch["is_negative"]]
                .groupby("StockCode").agg(description=("Description", "first"), amount_abs=("amount", lambda s: float(-s.sum())), rows=("Invoice", "size"))
                .sort_values("amount_abs", ascending=False).head(10).reset_index())
nonmerch_top["share_of_all_negative_amount"] = nonmerch_top["amount_abs"] / neg_all

# 极端取消行敏感性
top_neg = df.loc[df["is_negative"]].nsmallest(5, "amount").copy()
top_neg_out = []
for _, r in top_neg.iterrows():
    top_neg_out.append({
        "invoice": str(r["Invoice"]),
        "stock_code": str(r["StockCode"]),
        "description": str(r["Description"]),
        "quantity": int(r["Quantity"]),
        "price": float(r["Price"]),
        "amount": float(r["amount"]),
        "customer_id": None if pd.isna(r["Customer ID"]) else int(r["Customer ID"]),
        "country": str(r["Country"]),
        "datetime": str(r["InvoiceDate"]),
        "month": str(r["month"]),
        "is_cancel": bool(r["is_cancel"]),
    })
top2_neg = float(top_neg.head(2)["amount"].sum())  # negative
merch_neg_ex_top2 = merch_neg + top2_neg  # subtract absolute of top2
top_neg_products = top_neg.head(2)["StockCode"].tolist()

# 商品退货 Top（仅商品口径、gross>0）
prod = merch.groupby("StockCode").agg(
    description=("Description", "first"),
    gross_amount=("amount", lambda s: float(s.where(merch.loc[s.index, "is_positive_sale"], 0).sum())),
    neg_amount_abs=("amount", lambda s: float(-s.where(merch.loc[s.index, "is_negative"], 0).sum())),
    neg_rows=("is_negative", "sum"),
    pos_rows=("is_positive_sale", "sum"),
)
prod = prod[prod["gross_amount"] > 0].copy()
prod["return_amount_rate"] = prod["neg_amount_abs"] / prod["gross_amount"]
prod["return_row_rate"] = prod["neg_rows"] / prod["pos_rows"]
top_products = (prod.sort_values("neg_amount_abs", ascending=False).head(12).reset_index()
                .to_dict("records"))
for r in top_products:
    r["neg_rows"] = int(r["neg_rows"])
    r["pos_rows"] = int(r["pos_rows"])
    r["gross_amount"] = round(r["gross_amount"], 2)
    r["neg_amount_abs"] = round(r["neg_amount_abs"], 2)

# 客户级退货
wc = df[df["Customer ID"].notna()].copy()
wc["Customer ID"] = wc["Customer ID"].astype(int)
all_customers = int(wc["Customer ID"].nunique())
active_customers = int(wc.loc[wc["is_positive_sale"], "Customer ID"].nunique())
ret_customers = set(wc.loc[wc["is_negative"] | wc["is_cancel"], "Customer ID"].unique())
active_set = set(wc.loc[wc["is_positive_sale"], "Customer ID"].unique())
ret_active = len(ret_customers & active_set)
cust_neg = wc[wc["is_negative"]].groupby("Customer ID")["amount"].sum().abs()
cust_neg_sorted = cust_neg.sort_values(ascending=False)

customer_returns = {
    "identified_customers": all_customers,
    "customers_with_positive_sale": active_customers,
    "customers_with_negative_or_cancel_line": len(ret_customers),
    "share_of_identified_customers": pct(len(ret_customers), all_customers),
    "returning_customers_with_positive_sale": ret_active,
    "share_of_positive_buyers": pct(ret_active, active_customers),
    "share_of_positive_buyers_ci95_wilson": wilson_ci(ret_active, active_customers),
    "share_of_identified_customers_ci95_wilson": wilson_ci(len(ret_customers), all_customers),
    "identified_negative_amount_abs": float(cust_neg.sum()),
    "median_customer_negative_amount_abs": float(cust_neg.median()),
    "top10pct_returning_customers_share_of_negative_amount": float(cust_neg_sorted.head(int(np.ceil(len(cust_neg_sorted) * 0.1))).sum() / cust_neg_sorted.sum()),
}

out = {
    "definitions": {
        "return_amount_rate": "|负数量行金额| / 正向销售行金额；正向销售行 = Quantity>0 且 Price>0",
        "cancel_invoice": "Invoice 以 C 开头（大小写不敏感）；代表取消/退货发票",
        "negative_line": "Quantity<0；包含 C 发票退货与非 C 负数量调整",
        "merch_scope": "StockCode 以数字开头（如 85123A 计入，POST/M/AMAZONFEE/BANK CHARGES 等非商品调整行剔除）",
        "merch_scope_rationale": "非商品调整行仅 0.57% 行但贡献 52.4% 负金额，直接混算会把手工调整/费用误读为商品退货。",
        "cancel_amount_semantics": "C 发票金额同时报告：cancel_negative_amount_abs（C 发票负行金额绝对值，1,527,041.43）与 cancel_net_amount_abs（C 发票净额绝对值，1,526,667.86 = 负行绝对值 - 正向调整 373.57）；二者相差 1 行正向调整。",
        "non_cancel_negative": "非 C 负数量行 3,457 行 Price=0、amount=0，属于零金额调整行；不改变金额退货率，但会计入负行数，行率与金额率不可互相校验。",
    },
    "overall": {
        "rows": N,
        "positive_sale_rows": int(df["is_positive_sale"].sum()),
        "negative_rows": int(df["is_negative"].sum()),
        "negative_rows_all_line": int(df["is_negative"].sum()),
        "cancel_rows": int(df["is_cancel"].sum()),
        "cancel_invoice_count": int(df.loc[df["is_cancel"], "Invoice"].nunique()),
        "all_invoices": int(df["Invoice"].nunique()),
        "cancel_invoice_share": pct(int(df.loc[df["is_cancel"], "Invoice"].nunique()), int(df["Invoice"].nunique())),
        "cancel_invoice_share_ci95_wilson": wilson_ci(int(df.loc[df["is_cancel"], "Invoice"].nunique()), int(df["Invoice"].nunique())),
        "positive_amount": pos_all,
        "negative_amount_abs": neg_all,
        "net_amount": pos_all - neg_all,
        "all_line_return_amount_rate": pct(neg_all, pos_all),
        "negative_row_rate_vs_positive_rows": pct(int(df["is_negative"].sum()), int(df["is_positive_sale"].sum())),
        "non_cancel_negative_rows": int((df["is_negative"] & ~df["is_cancel"]).sum()),
        "non_cancel_negative_zero_amount_rows": int((df["is_negative"] & ~df["is_cancel"] & (df["amount"] == 0)).sum()),
        "cancel_negative_amount_abs": float(-df.loc[df["is_cancel"] & df["is_negative"], "amount"].sum()),
        "cancel_positive_amount": float(df.loc[df["is_cancel"] & (df["amount"] > 0), "amount"].sum()),
        "cancel_net_amount_abs": float(-df.loc[df["is_cancel"], "amount"].sum()),
        "merch": {
            "positive_amount": merch_pos,
            "negative_amount_abs": merch_neg,
            "positive_rows": merch_pos_rows,
            "negative_rows": merch_neg_rows,
            "return_amount_rate": pct(merch_neg, merch_pos),
            "return_row_rate": pct(merch_neg_rows, merch_pos_rows),
        },
        "nonmerch": {
            "rows": int(len(nonmerch)),
            "negative_rows": int((nonmerch["is_negative"]).sum()),
            "negative_amount_abs": nonmerch_neg,
            "share_of_all_negative_amount": pct(nonmerch_neg, neg_all),
            "share_of_all_negative_rows": pct(int((nonmerch["is_negative"]).sum()), int(df["is_negative"].sum())),
            "top_codes": nonmerch_top.to_dict("records"),
        },
    },
    "monthly": monthly_records,
    "outlier_sensitivity": {
        "top_negative_rows": top_neg_out,
        "top2_stock_codes": [str(x) for x in top_neg_products],
        "merch_return_amount_rate_ex_top2_rows": pct(merch_neg_ex_top2, merch_pos),
        "merch_return_amount_rate_primary": pct(merch_neg, merch_pos),
        "note": "两笔最大取消行分别是 23843（80,995 件，2011-12-09，£168,469.60）与 23166（74,215 件，2011-01-18，£77,183.60），均为单笔超大额；剔除后商品退货金额率从 3.61% 降至 2.39%。",
    },
    "top_return_products": top_products,
    "customer_returns": customer_returns,
}
save_json(out, OUT / "02_退货与取消.json")
print("saved out/02_退货与取消.json")
print({k: round(v, 4) for k, v in {
    "all_rate": neg_all / pos_all,
    "merch_rate": merch_neg / merch_pos,
    "merch_rate_ex_top2": merch_neg_ex_top2 / merch_pos,
    "cancel_invoice_share": out["overall"]["cancel_invoice_share"],
    "returning_share_active": customer_returns["share_of_positive_buyers"],
}.items()})
