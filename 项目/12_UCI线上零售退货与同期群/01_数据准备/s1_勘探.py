# -*- coding: utf-8 -*-
"""S1 数据准备与勘探：读取 Online Retail II 两个年度 sheet，输出审计 JSON 与清洗缓存。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, ROOT, SRC, LINE_PARQUET  # noqa: E402
from util import save_json, pct  # noqa: E402
from data import load_source, prepare  # noqa: E402

raw = load_source(force_reload=True)
df = prepare(raw)

N = len(df)
base_cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
missing = {}
for c in base_cols:
    if c == "Description":
        cnt = int(df["description_missing"].sum())
    else:
        cnt = int(df[c].isna().sum())
    missing[c] = {"count": cnt, "pct": pct(cnt, N)}

dedup = df.drop_duplicates(subset=base_cols + ["sheet"])
pos_all = float(df.loc[df["is_positive_sale"], "amount"].sum())
neg_all = float(-df.loc[df["is_negative"], "amount"].sum())
merch_mask = df["is_merch"]
merch_pos = float(df.loc[merch_mask & df["is_positive_sale"], "amount"].sum())
merch_neg = float(-df.loc[merch_mask & df["is_negative"], "amount"].sum())
nonmerch_neg = float(-df.loc[~merch_mask & df["is_negative"], "amount"].sum())

sheet_counts = df.groupby("sheet").size().to_dict()
prefix_counts = df["Invoice"].str[0].value_counts().to_dict()
cancel_rows = int(df["is_cancel"].sum())
neg_rows = int(df["is_negative"].sum())
pos_rows = int(df["is_positive_sale"].sum())
cancel_inv = int(df.loc[df["is_cancel"], "Invoice"].nunique())
all_inv = int(df["Invoice"].nunique())
noncancel_inv = int(df.loc[~df["is_cancel"], "Invoice"].nunique())
dup_count = int(df.duplicated(subset=base_cols + ["sheet"]).sum())
top_neg = (df.loc[df["is_negative"]]
           .nsmallest(3, "amount")[["Invoice", "StockCode", "Description", "Quantity", "Price", "amount", "Customer ID", "Country", "InvoiceDate"]]
           .to_dict("records"))
for r in top_neg:
    r["InvoiceDate"] = str(r["InvoiceDate"])

try:
    source_path = SRC.relative_to(ROOT).as_posix()
except ValueError:
    source_path = SRC.name

cancel_neg_abs = float(-df.loc[df["is_cancel"] & df["is_negative"], "amount"].sum())
cancel_pos = float(df.loc[df["is_cancel"] & (df["amount"] > 0), "amount"].sum())
cancel_net_abs = float(-df.loc[df["is_cancel"], "amount"].sum())
non_cancel_neg_zero = int((df["is_negative"] & ~df["is_cancel"] & (df["amount"] == 0)).sum())

out = {
    "source": {
        "path": source_path,
        "sheets": sheet_counts,
        "rows": N,
        "business_columns": base_cols,
        "internal_columns": ["sheet"],
    },
    "time_window": {
        "start": str(df["InvoiceDate"].min()),
        "end": str(df["InvoiceDate"].max()),
        "calendar_months": int(df["month"].nunique()),
        "partial_first_month": "2009-12 从 12-01 开始，基本完整；2009 年只有 12 月",
        "partial_last_month": "2011-12 只到 12-09，属于不完整月，月度/同期群分析需单独处理",
        "countries": int(df["Country"].nunique()),
    },
    "keys": {
        "invoices": all_inv,
        "cancel_invoices": cancel_inv,
        "non_cancel_invoices": noncancel_inv,
        "customers": int(df["Customer ID"].nunique()),
        "stock_codes": int(df["StockCode"].nunique()),
        "countries": int(df["Country"].nunique()),
    },
    "missing": missing,
    "duplicates": {
        "exact_duplicate_rows": dup_count,
        "exact_duplicate_rate": pct(dup_count, N),
        "handling": "不删除主口径：数据无行号/行 ID，完全相同的行可能是同发票同 SKU 多行或重复录入，无法区分；另做去重敏感性对照。",
        "dedup_rows": int(len(dedup)),
        "dedup_positive_amount": float(dedup.loc[dedup["is_positive_sale"], "amount"].sum()),
        "dedup_negative_amount_abs": float(-dedup.loc[dedup["is_negative"], "amount"].sum()),
        "dedup_all_line_return_amount_rate": pct(-dedup.loc[dedup["is_negative"], "amount"].sum(), dedup.loc[dedup["is_positive_sale"], "amount"].sum()),
    },
    "invoice_prefix": {str(k): int(v) for k, v in prefix_counts.items()},
    "value_ranges": {
        "quantity": {"min": float(df["Quantity"].min()), "max": float(df["Quantity"].max()), "zero_rows": int((df["Quantity"] == 0).sum())},
        "price": {"min": float(df["Price"].min()), "max": float(df["Price"].max()), "le_zero_rows": int((df["Price"] <= 0).sum()), "negative_rows": int((df["Price"] < 0).sum())},
        "amount": {"min": float(df["amount"].min()), "max": float(df["amount"].max())},
    },
    "cancellations_and_returns": {
        "cancel_rows": cancel_rows,
        "cancel_row_share": pct(cancel_rows, N),
        "negative_qty_rows": neg_rows,
        "negative_qty_row_share": pct(neg_rows, N),
        "both_cancel_and_negative": int((df["is_cancel"] & df["is_negative"]).sum()),
        "cancel_without_negative": int((df["is_cancel"] & ~df["is_negative"]).sum()),
        "negative_without_cancel": int((df["is_negative"] & ~df["is_cancel"]).sum()),
        "cancel_invoices": cancel_inv,
        "cancel_invoice_share_of_all_invoices": pct(cancel_inv, all_inv),
        "cancel_rows_per_cancel_invoice": pct(cancel_rows, cancel_inv),
        "non_cancel_rows_per_invoice": pct(N - cancel_rows, noncancel_inv),
        "positive_sale_rows": pos_rows,
        "negative_row_rate_vs_positive_rows": pct(neg_rows, pos_rows),
        "cancel_row_nonneg_example": df.loc[df["is_cancel"] & ~df["is_negative"], ["Invoice", "StockCode", "Quantity", "Price", "InvoiceDate"]].assign(InvoiceDate=lambda x: x["InvoiceDate"].astype(str)).to_dict("records"),
    },
    "amounts": {
        "positive_sale_amount": pos_all,
        "negative_amount_abs": neg_all,
        "net_amount": pos_all - neg_all,
        "all_line_return_amount_rate": pct(neg_all, pos_all),
        "cancel_negative_amount_abs": cancel_neg_abs,
        "cancel_positive_amount": cancel_pos,
        "cancel_net_amount_abs": cancel_net_abs,
        "merch_row_count": int(merch_mask.sum()),
        "merch_row_share": pct(int(merch_mask.sum()), N),
        "merch_positive_amount": merch_pos,
        "merch_negative_amount_abs": merch_neg,
        "merch_negative_row_count": int((merch_mask & df["is_negative"]).sum()),
        "merch_return_amount_rate": pct(merch_neg, merch_pos),
        "nonmerch_negative_amount_abs": nonmerch_neg,
        "nonmerch_share_of_all_negative_amount": pct(nonmerch_neg, neg_all),
        "nonmerch_top_codes": df.loc[~merch_mask & df["is_negative"]].groupby("StockCode").agg(amount=("amount", lambda s: -s.sum()), rows=("Invoice", "size")).sort_values("amount", ascending=False).head(8).reset_index().to_dict("records"),
    },
    "top_negative_rows": top_neg,
    "quality_flags": [
        "Customer ID 缺失 243,007 行（22.77%）：客户级同期群/复购只覆盖有 ID 的 77.23% 行，不能外推到全部交易。",
        "Description 缺失 4,382 行（0.41%）；Invoice/StockCode/Quantity/InvoiceDate/Price/Country 无缺失。",
        "存在 12,133 行完全重复（1.14%）：无行 ID 无法判断是否重复录入，主口径保留，另给去重敏感性。",
        "非商品调整行（StockCode 非数字开头，如 M / AMAZONFEE / BANK CHARGES / POST）占 0.57% 行，却贡献 52.4% 的负金额；看板/报告必须区分全量与商品口径。",
        "C 前缀发票行 19,494（1.83%），但独立 C 发票 8,292 张（占全部 53,628 张发票 15.46%）；行占比与发票占比差异大，需同时报告。",
        "C 发票净额 £1,526,667.86 与 C 负行绝对值 £1,527,041.43 相差 £373.57（C 发票中有 1 行正向调整）；金额口径必须说明是净额还是绝对负金额。",
        f"非 C 负数量行中有 {non_cancel_neg_zero:,} 行 Price=0、金额 £0（纯调整行），不影响金额退货率，但会计入负行数，行口径与金额口径不可互相校验。",
        "2011-12 只到 12-09 且含超大取消 23843（£168,469.60，2011-12-09）；另一笔超大取消 23166（£77,183.60）在 2011-01-18，不在 2011-12；月度退货率与同期群右删失需单独处理。",
    ],
}
save_json(out, OUT / "01_数据勘探.json")
print("saved out/01_数据勘探.json; parquet:", LINE_PARQUET)
print("rows", N, "pos_amt", round(pos_all, 2), "neg_abs", round(neg_all, 2), "merch_rate", round(merch_neg / merch_pos, 4))
