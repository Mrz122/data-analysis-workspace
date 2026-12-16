# -*- coding: utf-8 -*-
"""Online Retail II 读取、标准化与派生字段。"""
import pandas as pd

from paths import LINE_PARQUET


def load_source(force_reload=False):
    """优先读 out/data 缓存；缓存不存在时从 SRC 读取并写缓存。"""
    from paths import SRC

    if LINE_PARQUET.exists() and not force_reload:
        return pd.read_parquet(LINE_PARQUET)

    sheets = pd.ExcelFile(SRC).sheet_names
    parts = []
    for sh in sheets:
        d = pd.read_excel(SRC, sheet_name=sh)
        d["sheet"] = sh
        d["description_missing"] = d["Description"].isna()
        d["Invoice"] = d["Invoice"].astype(str)
        d["StockCode"] = d["StockCode"].astype(str)
        d["Description"] = d["Description"].fillna("").astype(str)
        d["InvoiceDate"] = pd.to_datetime(d["InvoiceDate"])
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    LINE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(LINE_PARQUET, index=False)
    return df


def prepare(df):
    """添加口径字段：取消/负数量/金额/正向销售/商品行/月份/季度。"""
    d = df.copy()
    d["is_cancel"] = d["Invoice"].str.upper().str.startswith("C")
    d["is_negative"] = d["Quantity"] < 0
    d["amount"] = d["Quantity"] * d["Price"]
    d["is_positive_sale"] = (d["Quantity"] > 0) & (d["Price"] > 0)
    d["is_merch"] = d["StockCode"].str.match(r"^\d")
    d["month"] = d["InvoiceDate"].dt.to_period("M").astype(str)
    d["quarter"] = d["InvoiceDate"].dt.to_period("Q").astype(str)
    d["year"] = d["InvoiceDate"].dt.year
    d["month_num"] = d["InvoiceDate"].dt.month
    return d
