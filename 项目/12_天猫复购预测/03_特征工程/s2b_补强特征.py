# -*- coding: utf-8 -*-
"""s2b · 补强特征：补三类此前完全空白的信号。

锐评指出「54 维已饱和于交易深度，缺的是形态（间隔、迁移、时间）」。
本脚本不动原有 54 维，只在其上追加：

1. 间隔形态（关系级 / 用户级）：真实购买日间隔的均值、标准差、变异系数、
   最近一次间隔、间隔趋势、到期比（距今天数 / 平均间隔）、逾期比；
2. 品类结构：该对主品类占用户购买比重、用户品类赫芬达尔指数、头部品类占比；
3. 时间位置：观察窗末距双 11 的天数（大促临近度），近 7/30 天购买占比。

纪律：全部只用观察窗内数据，标签窗（1001~1031）不参与任何计算。

输出：out/data/feat2_{W}.parquet
运行：python 03_特征工程/s2b_补强特征.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from paths import DATA, OUT, WINDOWS  # noqa: E402

PROMO_DAY = 184  # 11-01 距 5-01 的天序号


def interval_stats(keys: np.ndarray, days: np.ndarray, prefix: str) -> pd.DataFrame:
    """按 key 汇总购买日间隔：均值 / 标准差 / 变异 / 最近一次 / 首次。"""
    order = np.lexsort((days, keys))
    k, d = keys[order], days[order].astype(np.int32)
    new = np.r_[True, k[1:] != k[:-1]]
    gid = np.cumsum(new) - 1
    diff = np.r_[0, np.diff(d)]
    diff[new] = 0
    n = np.bincount(gid)
    s1 = np.bincount(gid, weights=diff)
    s2 = np.bincount(gid, weights=diff.astype(np.float64) ** 2)
    last_pos = np.r_[new[1:], True]
    last_d = np.zeros(len(n))
    last_d[gid[last_pos]] = diff[last_pos]
    first_d = np.zeros(len(n))
    first_pos = new.copy()
    first_pos[-1] = False
    first_d[gid[first_pos]] = diff[first_pos]
    mean = np.where(n > 1, s1 / np.maximum(n - 1, 1), np.nan)
    var = np.where(n > 2, (s2 - (s1 ** 2) / np.maximum(n - 1, 1)) / np.maximum(n - 2, 1), np.nan)
    std = np.sqrt(np.clip(var, 0, None))
    uniq_keys = k[new]
    out = pd.DataFrame({
        f"{prefix}_interval_mean": mean,
        f"{prefix}_interval_std": std,
        f"{prefix}_interval_cv": std / np.where(mean > 0, mean, np.nan),
        f"{prefix}_last_interval": np.where(n > 1, last_d, np.nan),
        f"{prefix}_first_interval": np.where(n > 1, first_d, np.nan),
    })
    out[prefix + "_n_buy_days"] = n
    out["_key"] = uniq_keys
    return out


def build(win: dict) -> dict:
    df = pd.read_parquet(os.path.join(DATA, f"feat_{win['name']}.parquet"))
    buy = pd.read_parquet(os.path.join(DATA, "buy_all.parquet"))
    lo, hi = win["obs"]
    b = buy[(buy["time_stamp"] >= lo) & (buy["time_stamp"] <= hi)].copy()
    b["pair_key"] = b["user_id"].astype(np.int64) * 1_000_000 + b["seller_id"]

    end_day = int(b["day"].max())
    kp = b["pair_key"].to_numpy()
    dp = b["day"].to_numpy()

    pstats = interval_stats(kp, dp, "p")
    pstats = pstats.rename(columns={"_key": "key"})
    df = df.merge(pstats, on="key", how="left")

    # 到期比 / 逾期比 / 间隔趋势
    df["p_due_ratio"] = df["p_last_lag"] / df["p_interval_mean"].replace(0, np.nan)
    df["p_overdue_ratio"] = np.clip(df["p_due_ratio"] - 1, 0, None)
    df["p_interval_trend"] = df["p_last_interval"] / df["p_interval_mean"].replace(0, np.nan)
    df["p_share_last7"] = df["p_buys_last7"] / df["p_buy_cnt"]
    df["p_share_last30"] = df["p_buys_last30"] / df["p_buy_cnt"]

    # 用户级间隔
    ustats = interval_stats(b["user_id"].to_numpy(), dp, "u")
    ustats = ustats.rename(columns={"_key": "user_id"})
    df = df.merge(ustats, on="user_id", how="left")
    df["u_due_ratio"] = df["u_last_buy_lag"] / df["u_interval_mean"].replace(0, np.nan)
    # 只买过一次的对（占 8 成）也有定义：用「用户自身购买节奏」衡量这对是否到了该复购的点
    df["p_due_ratio_user"] = df["p_last_lag"] / df["u_interval_mean"].replace(0, np.nan)
    df["p_rhythm_vs_user"] = df["p_last_interval"] / df["u_interval_mean"].replace(0, np.nan)

    # 品类结构：该对主品类占用户购买比重、用户品类集中度
    cat = (b.groupby(["user_id", "cat_id"]).size().rename("n").reset_index())
    cat["u_cat_total"] = cat.groupby("user_id")["n"].transform("sum")
    cat["share"] = cat["n"] / cat["u_cat_total"]
    u_hhi = (cat.assign(sq=cat["share"] ** 2).groupby("user_id")["sq"].sum().rename("u_cat_hhi"))
    u_top = cat.groupby("user_id")["share"].max().rename("u_top_cat_share")
    main_cat = (cat.sort_values(["user_id", "n"], ascending=[True, False])
                   .drop_duplicates("user_id")[["user_id", "cat_id"]]
                   .rename(columns={"cat_id": "main_cat"}))
    pair_cat = (b.groupby(["pair_key", "cat_id"]).size().rename("n").reset_index()
                  .sort_values(["pair_key", "n"], ascending=[True, False])
                  .drop_duplicates("pair_key")[["pair_key", "cat_id"]]
                  .rename(columns={"pair_key": "key", "cat_id": "pair_main_cat"}))
    share_map = cat.rename(columns={"cat_id": "pair_main_cat", "share": "p_cat_share"})
    df = (df.merge(pair_cat, on="key", how="left")
            .merge(share_map[["user_id", "pair_main_cat", "p_cat_share"]],
                   on=["user_id", "pair_main_cat"], how="left")
            .merge(pd.concat([u_hhi, u_top], axis=1).reset_index(), on="user_id", how="left")
            .merge(main_cat, on="user_id", how="left"))
    df["p_is_main_cat"] = (df["pair_main_cat"] == df["main_cat"]).astype("int8")

    # 时间位置：距双 11 的天数
    df["days_to_promo"] = PROMO_DAY - end_day

    new_cols = [c for c in df.columns if c.startswith(("p_interval", "p_due", "p_overdue", "p_rhythm", "p_share_last",
                                                       "p_cat_share", "p_is_main_cat", "u_interval",
                                                       "u_due_ratio", "u_n_buy_days", "u_cat_hhi",
                                                       "u_top_cat_share", "days_to_promo"))]
    df[new_cols] = df[new_cols].replace([np.inf, -np.inf], np.nan).astype("float32")
    path = os.path.join(DATA, f"feat2_{win['name']}.parquet")
    df.to_parquet(path, index=False)
    return {"rows": int(len(df)), "new_features": len(new_cols), "cols": new_cols,
            "end_day": end_day, "nan_share": {c: round(float(df[c].isna().mean()), 3) for c in new_cols}}


def main():
    log = {}
    for win in WINDOWS:
        info = build(win)
        log[win["name"]] = {k: v for k, v in info.items() if k != "cols"}
        print(win["name"], "new features", info["new_features"], "end_day", info["end_day"])
        print("  nan:", json.dumps({k: v for k, v in list(info["nan_share"].items())[:8]}, ensure_ascii=False))
    with open(os.path.join(OUT, "11_补强特征日志.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
