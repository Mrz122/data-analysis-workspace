# -*- coding: utf-8 -*-
"""数据访问与预处理：原始表读取、清洗、完整网格重建、外部表日化。

所有下游脚本一律 import 本模块，不各自解析 CSV —— 口径只允许有一处实现。
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from config import RAW, FILES, OUT, CLOSED_DAYS

warnings.filterwarnings("ignore")


def load_panel():
    """读 02 阶段产出的完整网格。下游一律用它，不再解析原始 CSV。"""
    f = OUT / "02_panel.parquet"
    if not f.exists():
        raise FileNotFoundError("缺少 out/02_panel.parquet —— 请先运行 02_数据预处理/02_数据预处理.py")
    return pd.read_parquet(f)


def load_calendar():
    f = OUT / "02_calendar.parquet"
    if not f.exists():
        raise FileNotFoundError("缺少 out/02_calendar.parquet —— 请先运行 02_数据预处理")
    return pd.read_parquet(f)


def load_stores():
    f = OUT / "02_stores.parquet"
    if not f.exists():
        raise FileNotFoundError("缺少 out/02_stores.parquet —— 请先运行 02_数据预处理")
    return pd.read_parquet(f)


def load_raw(name):
    df = pd.read_csv(RAW / FILES[name])
    for col in ("date",):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


def load_all():
    return {k: load_raw(k) for k in FILES if k != "submission"}


# ------------------------------------------------------------------ 假日
def holiday_daily(hd):
    """假日表 → 每日标记。

    transferred=True 的行表示假期被移走，当日按普通日处理；
    真正的庆祝日记在 type == 'Transfer' 那一行。
    """
    h = hd.copy()
    h["date"] = pd.to_datetime(h["date"])
    moved = h[(h["transferred"]) & (h["type"] != "Transfer")]
    real = h[~h.index.isin(moved.index)]

    prio = {"National": 3, "Regional": 2, "Local": 1}
    real = real.assign(_p=real["locale"].map(prio).fillna(0))
    agg = (real.sort_values("_p", ascending=False).groupby("date")
               .agg(n_holiday=("description", "size"),
                    h_locale=("locale", "first"),
                    h_type=("type", "first"))
               .reset_index())
    agg["is_holiday"] = 1
    return agg


def holiday_spill(hday, lead=1, lag=1):
    """假日前后窗口标记（促销与客流常发生位移）。"""
    h = (hday.set_index("date")["is_holiday"]
         .reindex(pd.date_range(hday["date"].min(), hday["date"].max(), freq="D"))
         .fillna(0).astype(int))
    out = pd.DataFrame({"date": h.index, "is_holiday": h.values})
    for k in range(1, lead + 1):
        out[f"holiday_lead{k}"] = h.shift(-k).fillna(0).astype(int).values
    for k in range(1, lag + 1):
        out[f"holiday_lag{k}"] = h.shift(k).fillna(0).astype(int).values
    return out


# ------------------------------------------------------------------ 油价
def oil_daily(oil):
    """油价日序列：补全日期 + 前向填充，保留填充标记与填充天数。"""
    o = oil.copy()
    o["date"] = pd.to_datetime(o["date"])
    full = pd.DataFrame({"date": pd.date_range(o["date"].min(), o["date"].max(), freq="D")})
    o = full.merge(o, on="date", how="left")
    o["oil_filled"] = o["dcoilwtico"].isna().astype(int)
    o["dcoilwtico"] = o["dcoilwtico"].ffill()
    return o.rename(columns={"dcoilwtico": "oil"})


# ------------------------------------------------------------------ 面板
def build_panel(train, stores=None, fill_missing=True):
    """date × store_nbr × family 完整网格。

    原始 train 不记录零销量日 → 缺行即当日零销量，补 0；
    重复键不允许静默丢弃，先聚合再继续。
    """
    tr = train.copy()
    tr["date"] = pd.to_datetime(tr["date"])

    if tr.duplicated(subset=["date", "store_nbr", "family"]).any():
        tr = (tr.groupby(["date", "store_nbr", "family"], as_index=False)
                .agg(sales=("sales", "sum"), onpromotion=("onpromotion", "sum")))

    if not fill_missing:
        return tr

    dates = pd.date_range(tr["date"].min(), tr["date"].max(), freq="D")
    idx = pd.MultiIndex.from_product(
        [dates, np.sort(tr["store_nbr"].unique()), np.sort(tr["family"].unique())],
        names=["date", "store_nbr", "family"])
    panel = (tr.set_index(["date", "store_nbr", "family"])[["sales", "onpromotion"]]
               .reindex(idx).reset_index())
    panel["is_filled"] = panel["sales"].isna().astype(int)
    panel["sales"] = panel["sales"].fillna(0.0)
    panel["onpromotion"] = panel["onpromotion"].fillna(0.0)
    panel["is_closed"] = panel["date"].isin(CLOSED_DAYS).astype(int)

    if stores is not None:
        panel = panel.merge(stores[["store_nbr", "city", "state", "type", "cluster"]],
                            on="store_nbr", how="left")
    return panel


def to_matrix(panel, value="sales"):
    """面板 → (序列 × 日期) 宽表，序列 = store_nbr × family。"""
    return (panel.pivot_table(index=["store_nbr", "family"], columns="date",
                              values=value, aggfunc="sum", fill_value=0.0)
                 .sort_index())


def add_calendar(df):
    d = df["date"].dt
    return df.assign(
        year=d.year, month=d.month, day=d.day, weekday=d.weekday,
        dayofyear=d.dayofyear, week=d.isocalendar().week.astype(int),
        is_weekend=(d.weekday >= 5).astype(int),
        is_payday=((d.day == 15) | d.is_month_end).astype(int),
        days_to_month_end=d.days_in_month - d.day,
    )


def promo_nan_check(train):
    """验证 onpromotion 的 NaN 能否当 0：比较 NaN 行与 =0 行的销量分布。"""
    tr = train.copy()
    tr["promo_state"] = np.where(tr["onpromotion"].isna(), "NaN",
                                 np.where(tr["onpromotion"] > 0, ">0", "=0"))
    return (tr.groupby("promo_state")["sales"]
              .agg(n="size", mean="mean", median="median",
                   zero_rate=lambda s: float((s == 0).mean()),
                   neg_rate=lambda s: float((s < 0).mean()))
              .reset_index())
