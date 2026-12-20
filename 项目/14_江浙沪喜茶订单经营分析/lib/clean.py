# -*- coding: utf-8 -*-
"""读取原始 CSV、校验口径、构造 DWD 与维度表。"""
import numpy as np
import pandas as pd

from contract import (
    DATE_MAX, DATE_MIN, PERIOD_ORDER, PRICE_BAND_ORDER, QTY_ORDER,
    RAW_COLS, VALID_STORE_MIN_DAYS, WEEKDAY_ORDER, holiday_map, period_of as make_period,
)
from paths import SRC

# 兼容不同 Python 解释器导入（脚本会把 lib 加入 sys.path）


def load_raw(path=SRC):
    """按 UTF-8 BOM 读取原始 CSV，全部按字符串读入，避免静默类型转换。"""
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    return raw


def _weekday_name(w):
    return WEEKDAY_ORDER[int(w) - 1]


def build_dwd(raw):
    """输入原始 11 列 DataFrame，输出带派生维度的 DWD 与三张维度表。"""
    df = raw.copy()
    for c in ["日期", "省", "市", "区县", "门店名称", "产品名称", "订单ID", "销售时间", "销售渠道"]:
        df[c] = df[c].astype(str).str.strip()

    dt = pd.to_datetime(df["日期"], format="%Y%m%d")
    st = pd.to_datetime(df["销售时间"], format="%Y/%m/%d %H:%M")

    out = pd.DataFrame({
        "sale_date": dt.dt.strftime("%Y-%m-%d"),
        "province": df["省"],
        "city": df["市"],
        "district": df["区县"],
        "store_name": df["门店名称"],
        "product_name": df["产品名称"],
        "order_id": df["订单ID"],
        "sale_time": st.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "channel": df["销售渠道"],
        "qty": df["销售数量"].astype(int),
        "amount": df["销售金额"].astype(float).round(2),
    })

    out["month"] = dt.dt.strftime("%Y-%m")
    out["month_num"] = dt.dt.month.astype(int)
    iso = dt.dt.isocalendar()
    out["iso_week"] = iso["week"].astype(int)
    out["weekday"] = (dt.dt.dayofweek + 1).astype(int)          # 周一=1 … 周日=7
    out["weekday_name"] = out["weekday"].map(_weekday_name)
    out["is_weekend"] = out["weekday"] >= 6
    out["hour"] = st.dt.hour.astype(int)
    out["period"] = out["hour"].map(make_period)

    hmap = holiday_map()
    from contract import MAKEUP_DAYS
    d_only = dt.dt.date
    out["holiday_name"] = d_only.map(hmap).fillna("")
    out["is_holiday"] = out["holiday_name"] != ""
    out["is_makeup"] = d_only.isin(set(MAKEUP_DAYS)).map(bool)
    out["day_type"] = np.select(
        [out["is_holiday"], out["is_makeup"], out["is_weekend"]],
        ["法定节假日", "调休上班", "普通周末"],
        default="普通工作日",
    )

    out["qty_band"] = pd.Categorical(out["qty"].map(lambda q: f"{q}杯"), categories=QTY_ORDER, ordered=True)
    out["is_multi"] = out["qty"] >= 2
    out["unit_price"] = (out["amount"] / out["qty"]).round(4)
    edges = [float("-inf"), 10.0, 15.0, 20.0, float("inf")]
    out["price_band"] = pd.cut(out["unit_price"], bins=edges, right=False,
                               labels=["<10元", "10–14.99元", "15–19.99元", "≥20元"])
    out["price_quartile"] = pd.qcut(out["unit_price"], q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")

    out["order_key"] = (out["order_id"] + "|" + out["sale_date"] + "|" + out["sale_time"] + "|" + out["store_name"])
    out["key_group_size"] = out.groupby("order_key")["order_key"].transform("size").astype(int)
    out["is_key_multi"] = out["key_group_size"] >= 2

    store_days = out.groupby("store_name")["sale_date"].transform("nunique").astype(int)
    out["store_active_days"] = store_days
    out["is_valid_store"] = store_days >= VALID_STORE_MIN_DAYS

    # 维度表
    dim_store = (out.groupby("store_name")
                 .agg(province=("province", "first"), city=("city", "first"), district=("district", "first"),
                      records=("amount", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
                      active_days=("sale_date", "nunique"), first_date=("sale_date", "min"),
                      last_date=("sale_date", "max"), months_covered=("month", "nunique"))
                 .reset_index())
    dim_store["amount"] = dim_store["amount"].round(2)
    dim_store["is_valid_store"] = dim_store["active_days"] >= VALID_STORE_MIN_DAYS
    dim_store["active_day_share"] = (dim_store["active_days"] / 365).round(4)

    dim_product = (out.groupby("product_name")
                   .agg(records=("amount", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
                        stores_count=("store_name", "nunique"), cities_count=("city", "nunique"),
                        months_covered=("month", "nunique"))
                   .reset_index())
    dim_product["amount"] = dim_product["amount"].round(2)
    dim_product["unit_price"] = (dim_product["amount"] / dim_product["qty"]).round(4)

    cal = pd.DataFrame({"sale_date": pd.date_range(DATE_MIN, DATE_MAX).strftime("%Y-%m-%d")})
    cdt = pd.to_datetime(cal["sale_date"])
    cal["month"] = cdt.dt.strftime("%Y-%m")
    cal["weekday"] = (cdt.dt.dayofweek + 1).astype(int)
    cal["weekday_name"] = cal["weekday"].map(_weekday_name)
    cal["is_weekend"] = cal["weekday"] >= 6
    cal["holiday_name"] = cdt.dt.date.map(hmap).fillna("")
    cal["is_holiday"] = cal["holiday_name"] != ""
    cal["is_makeup"] = cdt.dt.date.isin(set(MAKEUP_DAYS)).map(bool)
    cal["day_type"] = np.select(
        [cal["is_holiday"], cal["is_makeup"], cal["is_weekend"]],
        ["法定节假日", "调休上班", "普通周末"], default="普通工作日")
    dim_date = cal

    return out, dim_store, dim_product, dim_date


def to_sqlite(df, dim_store, dim_product, dim_date, db_path):
    """把 DWD 与三张维度表写入本地 SQLite（分析库，不入库）。"""
    import sqlite3
    con = sqlite3.connect(db_path)
    try:
        df.to_sql("dwd_sales_line", con, if_exists="replace", index=False)
        dim_store.to_sql("dim_store", con, if_exists="replace", index=False)
        dim_product.to_sql("dim_product", con, if_exists="replace", index=False)
        dim_date.to_sql("dim_date", con, if_exists="replace", index=False)
        cur = con.cursor()
        cur.execute("CREATE INDEX IF NOT EXISTS idx_dwd_store_date ON dwd_sales_line(store_name, sale_date)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_dwd_month ON dwd_sales_line(month)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_dwd_channel ON dwd_sales_line(channel)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_dwd_product ON dwd_sales_line(product_name)")
        con.commit()
    finally:
        con.close()