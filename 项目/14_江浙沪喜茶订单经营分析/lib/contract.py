# -*- coding: utf-8 -*-
"""需求口径文档 v1.0 的常量契约：期望值、分箱、节假日日历、样本阈值。"""
from datetime import date, timedelta

# 原始数据对账期望值（需求文档 1.1 / 2.2 / 11）
EXPECTED = {
    "rows": 96027,
    "qty": 110275,
    "amt": 1668952.42,
    "cols": 11,
    "provinces": 3,
    "cities": 22,
    "districts": 60,
    "stores": 82,
    "products": 24,
    "channels": 5,
    "days": 365,
    "order_ids": 80465,
    "order_id_multi_row": 12356,
    "order_id_cross_date": 12315,
    "order_keys": 95956,
    "order_key_multi_groups": 71,
    "valid_stores": 79,
}

RAW_COLS = ["日期", "省", "市", "区县", "门店名称", "产品名称",
            "订单ID", "销售时间", "销售渠道", "销售数量", "销售金额"]

DATE_MIN, DATE_MAX = date(2025, 1, 1), date(2025, 12, 31)
YEAR_END = date(2025, 12, 31)

# 样本阈值
VALID_STORE_MIN_DAYS = 90
LOW_SAMPLE_RECORDS = 300
LOW_SAMPLE_MONTHS = 3

# 时段：左闭右闭
PERIODS = [
    (0, 5, "凌晨"),
    (6, 10, "上午"),
    (11, 13, "午间"),
    (14, 16, "下午"),
    (17, 20, "晚间"),
    (21, 23, "深夜"),
]
PERIOD_ORDER = [p[2] for p in PERIODS]

# 成交价带：左闭右开
PRICE_BINS = [
    (float("-inf"), 10, "<10元"),
    (10, 15, "10–14.99元"),
    (15, 20, "15–19.99元"),
    (20, float("inf"), "≥20元"),
]
PRICE_BAND_ORDER = [b[2] for b in PRICE_BINS]

QTY_ORDER = ["1杯", "2杯", "3杯", "4杯"]
WEEKDAY_ORDER = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

# ABC 阈值（金额累计份额）
ABC_MAIN = (0.80, 0.95)
ABC_SENS = (0.70, 0.90)

# 2025 年法定节假日安排（国务院办公厅 2024-11 发布）
HOLIDAY_BLOCKS = [
    ("元旦", date(2025, 1, 1), date(2025, 1, 1)),
    ("春节", date(2025, 1, 28), date(2025, 2, 4)),
    ("清明节", date(2025, 4, 4), date(2025, 4, 6)),
    ("劳动节", date(2025, 5, 1), date(2025, 5, 5)),
    ("端午节", date(2025, 5, 31), date(2025, 6, 2)),
    ("国庆节、中秋节", date(2025, 10, 1), date(2025, 10, 8)),
]
MAKEUP_DAYS = {
    date(2025, 1, 26): "春节调休上班",
    date(2025, 2, 8): "春节调休上班",
    date(2025, 4, 27): "劳动节调休上班",
    date(2025, 9, 28): "国庆节调休上班",
    date(2025, 10, 11): "国庆节调休上班",
}


def holiday_map():
    """返回 {date: 节日名称}。"""
    m = {}
    for name, s, e in HOLIDAY_BLOCKS:
        d = s
        while d <= e:
            m[d] = name
            d += timedelta(days=1)
    return m


def holiday_window(block, pre_days=3, post_days=3):
    """节前/节中/节后窗口（自然日）。"""
    name, s, e = block
    pre = [s - timedelta(days=i) for i in range(pre_days, 0, -1)]
    middle = []
    d = s
    while d <= e:
        middle.append(d)
        d += timedelta(days=1)
    post = [e + timedelta(days=i) for i in range(1, post_days + 1)]
    return {"name": name, "pre": pre, "mid": middle, "post": post}


def period_of(hour: int) -> str:
    for s, e, label in PERIODS:
        if s <= hour <= e:
            return label
    raise ValueError(hour)


def price_band_of(price: float) -> str:
    for lo, hi, label in PRICE_BINS:
        if lo <= price < hi:
            return label
    raise ValueError(price)