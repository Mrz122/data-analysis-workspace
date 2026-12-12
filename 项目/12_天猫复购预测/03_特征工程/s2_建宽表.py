# -*- coding: utf-8 -*-
"""s2 · 建宽表：按滚动窗口生成「用户 × 商家」级候选样本、特征与复购标签。

口径（关键，勿改）：
- 候选样本 = 观察窗内在该商家发生过购买（action_type=3）的用户×商家对；
- 特征只用观察窗内（time_stamp ≤ obs_end）的行为；
- 标签 = 该对在标签窗内是否再次购买（标签窗不参与任何特征）；
- 时间字段为 MMDD，按 2015 年真实日历换算为「距 5 月 1 日的天数」，避免字符串排序错序与天数差失真。

产物：out/data/buy_all.parquet、out/data/feat_{W}.parquet、out/data/02_建宽表日志.json
运行：python 03_特征工程/s2_建宽表.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from paths import (ACT_BROWSE, ACT_BUY, ACT_CART, ACT_FAV, DATA, LOG_CSV, OUT,  # noqa: E402
                   PROMO_LABEL, USER_CSV, WINDOWS)

CHUNK = 3_000_000
DLOG = {5: 0, 6: 31, 7: 61, 8: 92, 9: 123, 10: 153, 11: 184}  # 距 5-01 的月份偏移（2015 年）


def ts_to_day(ts: np.ndarray) -> np.ndarray:
    m = (ts // 100).astype(np.int16)
    d = (ts % 100).astype(np.int16)
    off = np.zeros_like(m)
    for k, v in DLOG.items():
        off[m == k] = v
    return off + d - 1


def ts_to_dow(ts: np.ndarray) -> np.ndarray:
    m = (ts // 100).astype(np.int16)
    d = (ts % 100).astype(np.int16)
    # 2015-05-01 为周五(4)
    base = np.zeros_like(m)
    for k, v in DLOG.items():
        base[m == k] = v
    return (4 + base + d - 1) % 7


def load_buy_all() -> pd.DataFrame:
    """一次性抽取全部购买明细（约 300 万行），供标签与特征共用。"""
    path = os.path.join(DATA, "buy_all.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    parts = []
    reader = pd.read_csv(
        LOG_CSV,
        dtype={"user_id": "int32", "item_id": "int32", "cat_id": "float32",
               "seller_id": "int32", "brand_id": "float32",
               "time_stamp": "int32", "action_type": "int8"},
        chunksize=CHUNK,
    )
    for ch in reader:
        b = ch[ch["action_type"] == ACT_BUY]
        if len(b):
            parts.append(b[["user_id", "seller_id", "item_id", "cat_id", "brand_id", "time_stamp"]])
    buy = pd.concat(parts, ignore_index=True)
    buy["cat_id"] = buy["cat_id"].fillna(-1).astype("int32")
    buy["brand_id"] = buy["brand_id"].fillna(-1).astype("int32")
    buy["day"] = ts_to_day(buy["time_stamp"].to_numpy()).astype("int16")
    buy["dow"] = ts_to_dow(buy["time_stamp"].to_numpy()).astype("int8")
    buy.to_parquet(path, index=False)
    return buy


def label_pairs(buy: pd.DataFrame, lo: int, hi: int) -> set:
    sel = buy[(buy["time_stamp"] >= lo) & (buy["time_stamp"] <= hi)]
    return set((sel["user_id"].astype(np.int64) * 1_000_000 + sel["seller_id"]).tolist())


def build_window(buy: pd.DataFrame, win: dict) -> pd.DataFrame:
    obs_lo, obs_hi = win["obs"]
    end_day = int(ts_to_day(np.array([obs_hi]))[0])

    # ---------- 观察窗内购买明细 ----------
    b = buy[(buy["time_stamp"] >= obs_lo) & (buy["time_stamp"] <= obs_hi)].copy()
    b["key"] = b["user_id"].astype(np.int64) * 1_000_000 + b["seller_id"]

    pair = (b.groupby(["user_id", "seller_id"], as_index=False)
              .agg(p_buy_cnt=("item_id", "size"),
                   p_buy_days=("day", "nunique"),
                   p_buy_items=("item_id", "nunique"),
                   p_buy_cats=("cat_id", "nunique"),
                   p_buy_brands=("brand_id", "nunique"),
                   p_first_day=("day", "min"),
                   p_last_day=("day", "max"),
                   p_n_weekend=("dow", lambda s: int(((s.values == 5) | (s.values == 6)).sum()))))
    pair["p_span"] = pair["p_last_day"] - pair["p_first_day"]
    pair["p_last_lag"] = end_day - pair["p_last_day"]
    pair["p_first_lag"] = pair["p_first_day"] - int(ts_to_day(np.array([obs_lo]))[0])
    pair["p_weekend_share"] = pair["p_n_weekend"] / pair["p_buy_cnt"]
    pair["p_avg_interval"] = np.where(pair["p_buy_cnt"] > 1,
                                      pair["p_span"] / np.maximum(pair["p_buy_cnt"] - 1, 1), np.nan)

    for w in (7, 30):
        recent = (b[b["day"] > end_day - w].groupby(["user_id", "seller_id"]).size()
                  .rename(f"p_buys_last{w}"))
        pair = pair.merge(recent, on=["user_id", "seller_id"], how="left")
        pair[f"p_buys_last{w}"] = pair[f"p_buys_last{w}"].fillna(0).astype("int16")

    # ---------- 用户级（观察窗） ----------
    u = (b.groupby("user_id", as_index=False)
           .agg(u_buy_cnt=("item_id", "size"),
                u_buy_days=("day", "nunique"),
                u_buy_items=("item_id", "nunique"),
                u_buy_sellers=("seller_id", "nunique"),
                u_buy_cats=("cat_id", "nunique"),
                u_first_day=("day", "min"),
                u_last_day=("day", "max")))
    u["u_buy_span"] = u["u_last_day"] - u["u_first_day"]
    u["u_last_buy_lag"] = end_day - u["u_last_day"]
    for w in (7, 30):
        recent = (b[b["day"] > end_day - w].groupby("user_id").size().rename(f"u_buys_last{w}"))
        u = u.merge(recent, on="user_id", how="left")
        u[f"u_buys_last{w}"] = u[f"u_buys_last{w}"].fillna(0).astype("int32")

    # ---------- 商家级（观察窗） ----------
    s = (b.groupby("seller_id", as_index=False)
           .agg(s_buy_rows=("item_id", "size"),
                s_buy_users=("user_id", "nunique"),
                s_items=("item_id", "nunique"),
                s_cats=("cat_id", "nunique"),
                s_days=("day", "nunique")))
    rep = pair.groupby("seller_id")["p_buy_cnt"].apply(lambda x: float((x >= 2).mean())).rename("s_repeat_pair_rate")
    s = s.merge(rep, on="seller_id", how="left")
    s["s_avg_buy_per_user"] = s["s_buy_rows"] / s["s_buy_users"]

    # ---------- 非购买行为：用户级与「用户×商家」级 ----------
    cand_key = pd.Index(pair["user_id"].astype(np.int64) * 1_000_000 + pair["seller_id"])
    n_cand = len(pair)
    p_browse = np.zeros(n_cand, dtype=np.int32)
    p_cart = np.zeros(n_cand, dtype=np.int32)
    p_fav = np.zeros(n_cand, dtype=np.int32)
    br_parts = []  # (候选序号, 天) → 浏览条数，用于刻画「同日反复看」的犹豫强度
    max_uid = 0
    u_browse_chunks, u_cart_chunks, u_fav_chunks = [], [], []
    day_rows, day_cols = [], []

    reader = pd.read_csv(
        LOG_CSV,
        dtype={"user_id": "int32", "item_id": "int32", "cat_id": "float32",
               "seller_id": "int32", "brand_id": "float32",
               "time_stamp": "int32", "action_type": "int8"},
        chunksize=CHUNK,
    )
    for ch in reader:
        ch = ch[(ch["time_stamp"] >= obs_lo) & (ch["time_stamp"] <= obs_hi)]
        if not len(ch):
            continue
        uid = ch["user_id"].to_numpy()
        act = ch["action_type"].to_numpy()
        didx = ts_to_day(ch["time_stamp"].to_numpy())
        max_uid = max(max_uid, int(uid.max()))
        day_rows.append(uid.copy())
        day_cols.append(didx.astype(np.int16))

        for a, acc in ((ACT_BROWSE, u_browse_chunks), (ACT_CART, u_cart_chunks), (ACT_FAV, u_fav_chunks)):
            m = act == a
            if m.any():
                acc.append(np.bincount(uid[m], minlength=max_uid + 1))

        nb = act != ACT_BUY
        if nb.any():
            keys = uid[nb].astype(np.int64) * 1_000_000 + ch["seller_id"].to_numpy()[nb]
            idx = cand_key.get_indexer(keys)
            ok = idx >= 0
            if ok.any():
                idx_ok, act_ok = idx[ok], act[nb][ok]
                p_browse += np.bincount(idx_ok[act_ok == ACT_BROWSE], minlength=n_cand).astype(np.int32)
                p_cart += np.bincount(idx_ok[act_ok == ACT_CART], minlength=n_cand).astype(np.int32)
                p_fav += np.bincount(idx_ok[act_ok == ACT_FAV], minlength=n_cand).astype(np.int32)
                mb = act_ok == ACT_BROWSE
                if mb.any():
                    dsel = didx[nb][ok][mb]
                    br_parts.append(pd.DataFrame({"ci": idx_ok[mb], "d": dsel})
                                    .groupby(["ci", "d"], sort=False).size())

    def fold_sum(parts, n):
        out = np.zeros(n, dtype=np.int64)
        for p in parts:
            out[:len(p)] += p
        return out

    u_browse = fold_sum(u_browse_chunks, max_uid + 1).astype(np.int32)
    u_cart = fold_sum(u_cart_chunks, max_uid + 1).astype(np.int32)
    u_fav = fold_sum(u_fav_chunks, max_uid + 1).astype(np.int32)
    uf = pd.DataFrame({"user_id": np.arange(max_uid + 1, dtype=np.int32),
                       "u_browse_cnt": u_browse, "u_cart_cnt": u_cart, "u_fav_cnt": u_fav})

    # 活跃天数与最近活跃日：用户 × 天 的布尔矩阵（约 110 万 × 200）
    rows = np.concatenate(day_rows)
    cols = np.concatenate(day_cols).astype(np.int32)
    n_days = end_day + 1
    mat = np.zeros((max_uid + 1, n_days), dtype=bool)
    mat[rows, cols] = True
    uf["u_active_days"] = mat.sum(axis=1).astype(np.int16)
    has_act = uf["u_active_days"].to_numpy() > 0
    last_active = np.where(has_act, mat[:, ::-1].argmax(axis=1), -1)
    uf["u_last_active_lag"] = np.where(has_act, end_day - (n_days - 1 - last_active), np.nan)
    del mat

    pair["p_browse_cnt"] = p_browse
    pair["p_cart_cnt"] = p_cart
    pair["p_fav_cnt"] = p_fav

    # 犹豫强度：同一商品在同一天被反复浏览的条数（时间戳仅到天，条数即「当天看了几次」的代理）
    # 与「跨天关注度」分开：前者刻画集中反复，后者不受采集重复影响
    p_browse_days = np.zeros(n_cand, dtype=np.int32)
    p_browse_max_day = np.zeros(n_cand, dtype=np.int32)
    if br_parts:
        bt = pd.concat(br_parts).groupby(level=[0, 1]).sum()  # 跨块合并同一 (候选, 天)
        agg = bt.groupby(level=0).agg(days="size", mx="max")
        ci = agg.index.to_numpy()
        p_browse_days[ci] = agg["days"].to_numpy()
        p_browse_max_day[ci] = agg["mx"].to_numpy()
    pair["p_browse_days"] = p_browse_days
    pair["p_browse_max_day"] = p_browse_max_day
    pair["p_browse_max_day_cap"] = np.minimum(p_browse_max_day, 10).astype("int16")  # 右尾截尾
    pair["p_browse_per_day"] = p_browse / np.maximum(p_browse_days, 1)

    # ---------- 合并与派生 ----------
    df = pair.merge(u, on="user_id", how="left").merge(uf, on="user_id", how="left").merge(s, on="seller_id", how="left")
    df["p_intent_nobuy"] = df["p_browse_cnt"] + df["p_cart_cnt"] + df["p_fav_cnt"]
    df["p_share_user_buys"] = df["p_buy_cnt"] / df["u_buy_cnt"]
    df["p_share_user_sellers"] = 1.0 / df["u_buy_sellers"]
    df["p_conv"] = df["p_buy_cnt"] / (df["p_browse_cnt"] + 1)
    df["p_buy_per_browse"] = df["p_buy_cnt"] / (df["p_browse_cnt"] + 1)
    df["p_vs_s_avg"] = df["p_buy_cnt"] / df["s_avg_buy_per_user"]
    df["u_buy_per_active_day"] = df["u_buy_cnt"] / df["u_active_days"].clip(lower=1)
    df["u_buy_per_browse"] = df["u_buy_cnt"] / (df["u_browse_cnt"] + 1)
    df["u_cart_per_browse"] = df["u_cart_cnt"] / (df["u_browse_cnt"] + 1)
    df["u_fav_per_browse"] = df["u_fav_cnt"] / (df["u_browse_cnt"] + 1)
    df["u_sellers_per_buy"] = df["u_buy_sellers"] / df["u_buy_cnt"]

    # 人口属性（静态，打分时可得）
    ui = pd.read_csv(USER_CSV)
    ui = ui.rename(columns={"age_range": "age_range", "gender": "gender"})
    df = df.merge(ui, on="user_id", how="left")
    df["age_range"] = df["age_range"].fillna(-1).astype("int8")
    df["gender"] = df["gender"].fillna(-1).astype("int8")

    # ---------- 标签 ----------
    lab = label_pairs(buy, *win["label"])
    df["key"] = df["user_id"].astype(np.int64) * 1_000_000 + df["seller_id"]
    df["label"] = df["key"].isin(lab).astype("int8")
    return df


def main():
    buy = load_buy_all()
    log = {"buy_rows": int(len(buy)), "buy_time_range": [int(buy["time_stamp"].min()), int(buy["time_stamp"].max())],
           "windows": {}}
    # 标签期单独留档，供外推检验（双 11）复用
    lab_tbl = []
    periods = [(w["name"], w["label"]) for w in WINDOWS] + [("PROMO_1111", PROMO_LABEL)]
    for name, (lo, hi) in periods:
        sel = buy[(buy["time_stamp"] >= lo) & (buy["time_stamp"] <= hi)]
        lab_tbl.append(pd.DataFrame({"period": name,
                                     "key": (sel["user_id"].astype(np.int64) * 1_000_000 + sel["seller_id"]).unique()}))
    pd.concat(lab_tbl, ignore_index=True).to_parquet(os.path.join(DATA, "label_pairs.parquet"), index=False)

    for win in WINDOWS:
        df = build_window(buy, win)
        path = os.path.join(DATA, f"feat_{win['name']}.parquet")
        df.to_parquet(path, index=False)
        log["windows"][win["name"]] = {
            "obs": win["obs"], "label": win["label"],
            "rows": int(len(df)), "users": int(df["user_id"].nunique()),
            "sellers": int(df["seller_id"].nunique()),
            "positives": int(df["label"].sum()),
            "pos_rate": round(float(df["label"].mean()), 4),
            "n_features": int(df.shape[1] - 4),
        }
        print(win["name"], log["windows"][win["name"]])

    with open(os.path.join(OUT, "02_建宽表日志.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
