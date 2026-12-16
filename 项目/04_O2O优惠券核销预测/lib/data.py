# -*- coding: utf-8 -*-
"""共享数据加载与口径函数：offline/online/test 读取、优惠券字段解析、15 日标签。"""
import numpy as np
import pandas as pd

from paths import OFFLINE, ONLINE, TEST, WINDOW_DAYS

_OFFLINE_DTYPES = {
    "User_id": "int64",
    "Merchant_id": "int64",
    "Coupon_id": "object",
    "Discount_rate": "object",
    "Distance": "float64",
    "Date_received": "float64",
    "Date": "float64",
}
_ONLINE_DTYPES = {
    "User_id": "int64",
    "Merchant_id": "int64",
    "Action": "int8",
    "Coupon_id": "object",
    "Discount_rate": "object",
    "Date_received": "float64",
    "Date": "float64",
}
_TEST_DTYPES = {
    "User_id": "int64",
    "Merchant_id": "int64",
    "Coupon_id": "object",
    "Discount_rate": "object",
    "Distance": "float64",
    "Date_received": "float64",
}


def load_offline():
    return pd.read_csv(OFFLINE, dtype=_OFFLINE_DTYPES)


def load_online():
    return pd.read_csv(ONLINE, dtype=_ONLINE_DTYPES)


def load_test():
    return pd.read_csv(TEST, dtype=_TEST_DTYPES)


def parse_discount(s):
    """Discount_rate 双格式拆解。

    - 满减 `x:y`：full_amt=x（门槛），reduce_amt=y（减额），discount_ratio=y/x（自付比例）
    - 纯折扣 `0.8`：discount_ratio=0.8（自付比例），full_amt/reduce_amt 为空
    两类的 discount_ratio 语义一致：越低表示让利越大。
    """
    s = s.astype(str)
    has_colon = s.str.contains(":", regex=False)
    parts = s.str.split(":", expand=True)
    full = pd.to_numeric(parts[0], errors="coerce")
    red = pd.to_numeric(parts[1], errors="coerce")
    plain = pd.to_numeric(s.where(~has_colon), errors="coerce")
    out = pd.DataFrame(index=s.index)
    out["is_full"] = has_colon.astype("int8")
    out["full_amt"] = full.where(has_colon)
    out["reduce_amt"] = red.where(has_colon)
    out["discount_ratio"] = (red / full).where(has_colon, plain)
    return out


def ymd_to_day(s):
    """YYYYMMDD（float/int）→ 距 2016-01-01 的自然日序号（float，缺失为 NaN）。"""
    x = s.astype("float64")
    dt = pd.to_datetime(x.round().astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    return (dt - pd.Timestamp("2016-01-01")).dt.days.astype("float64").to_numpy()


def add_gap_label(cp):
    """给领券行打 15 日核销标签：gap = Date - Date_received（自然日差），0<=gap<=15 为正例。"""
    recv = pd.to_datetime(cp["Date_received"].astype("float64").round().astype("Int64").astype(str),
                          format="%Y%m%d", errors="coerce")
    use = pd.to_datetime(cp["Date"].astype("float64").round().astype("Int64").astype(str),
                         format="%Y%m%d", errors="coerce")
    gap = (use - recv).dt.days.astype("float64")
    out = cp.copy()
    out["gap"] = gap
    out["label"] = ((gap >= 0) & (gap <= WINDOW_DAYS)).astype("int8")
    out["out_of_window"] = ((gap > WINDOW_DAYS)).astype("int8")
    return out


def build_coupon_base(df):
    """把 offline 表转成领券样本宽表（只做静态解析，不做历史聚合）。"""
    cp = df[df["Coupon_id"].notna()].copy()
    cp = add_gap_label(cp)
    disc = parse_discount(cp["Discount_rate"])
    for c in disc.columns:
        cp[c] = disc[c].values
    cp["distance_missing"] = cp["Distance"].isna().astype("int8")
    d = pd.to_datetime(cp["Date_received"].astype("int64").astype(str), format="%Y%m%d")
    cp["weekday"] = d.dt.weekday.astype("int8")
    cp["month"] = d.dt.month.astype("int8")
    return cp
