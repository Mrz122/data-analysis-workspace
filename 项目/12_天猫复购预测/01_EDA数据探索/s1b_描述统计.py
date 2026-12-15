# -*- coding: utf-8 -*-
"""s1b：数据清洗检查 + 描述性统计（一次遍历原始日志）。

产出：
  out/15_描述统计.json       —— 清洗检查项、规模、分布分位数、集中度、月度序列
  out/data/user_profile.parquet —— 每用户聚合画像（供官方标签支线复用）
"""
import json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
import paths

t0 = time.time()
MAXU = 424_171
u_rows = np.zeros(MAXU, np.int64)
u_buy = np.zeros(MAXU, np.int64)
u_browse = np.zeros(MAXU, np.int64)
u_cart = np.zeros(MAXU, np.int64)
u_fav = np.zeros(MAXU, np.int64)
u_max = np.zeros(MAXU, np.int32)
u_min = np.full(MAXU, 9999, np.int32)

act_total = np.zeros(4, np.int64)
month_rows, month_users_parts = {}, []
n_rows = 0
brand_miss = 0
bad_id = 0
ts_values = set()
h_parts, k_parts = [], []

cols = ["user_id", "seller_id", "item_id", "cat_id", "brand_id", "action_type", "time_stamp"]
dtypes = {"user_id": "int32", "seller_id": "int32", "item_id": "int32",
          "cat_id": "int32", "brand_id": "float32", "action_type": "int8", "time_stamp": "int32"}

reader = pd.read_csv(paths.LOG_CSV, usecols=cols, dtype=dtypes, chunksize=4_000_000)
for ch in reader:
    uid = ch["user_id"].to_numpy(np.int32)
    act = ch["action_type"].to_numpy(np.int8)
    ts = ch["time_stamp"].to_numpy(np.int32)
    n_rows += len(uid)

    # 用户画像与用户-日聚合剔除 11-12 残行（时间窗截止 11-11），供官方标签支线复用
    vt = ts <= 1111
    uidv, actv, tsv = uid[vt], act[vt], ts[vt]
    u_rows += np.bincount(uidv, minlength=MAXU)
    u_buy += np.bincount(uidv[actv == 3], minlength=MAXU)
    u_browse += np.bincount(uidv[actv == 0], minlength=MAXU)
    u_cart += np.bincount(uidv[actv == 2], minlength=MAXU)
    u_fav += np.bincount(uidv[actv == 1], minlength=MAXU)
    np.maximum.at(u_max, uidv, tsv)
    np.minimum.at(u_min, uidv, tsv)

    act_total += np.bincount(act, minlength=4)
    m = ts // 100
    for mm, cnt in zip(*np.unique(m, return_counts=True)):
        month_rows[int(mm)] = month_rows.get(int(mm), 0) + int(cnt)
    month_users_parts.append(np.unique(uid.astype(np.int64) * 100 + m))

    brand_miss += int(ch["brand_id"].isna().sum())
    bad_id += int((ch["user_id"] <= 0).sum() + (ch["seller_id"] <= 0).sum() + (ch["item_id"] <= 0).sum())
    ts_values.update(np.unique(ts).tolist())

    a = ch.fillna(-1).to_numpy(dtype=np.int64)
    h = np.zeros(len(ch), dtype=np.uint64)
    for j in range(a.shape[1]):
        h = h * np.uint64(1000003) + a[:, j].astype(np.uint64)
    h_parts.append(h)
    k_parts.append(uidv.astype(np.uint64) * np.uint64(10000) + tsv.astype(np.uint64))
    del a, h
    print(f"  chunk {len(uid):,} rows | {time.time()-t0:.0f}s", flush=True)

hh = np.concatenate(h_parts); del h_parts
uniq_rows = int(np.unique(hh).size); del hh
kk = np.concatenate(k_parts); del k_parts
kk_u = np.unique(kk)
user_day = int(kk_u.size)
u_days = np.bincount((kk_u // 10000).astype(np.int64), minlength=MAXU)
del kk, kk_u

mu = np.concatenate(month_users_parts)
month_users = {}
for mm in sorted(month_rows):
    month_users[str(mm)] = int(np.unique(mu[mu % 100 == mm]).size)
del mu

ts_sorted = sorted(int(v) for v in ts_values)
ts_idx = {v: i + 1 for i, v in enumerate(ts_sorted)}
print(f"pass done {time.time()-t0:.0f}s rows={n_rows:,} uniq={uniq_rows:,} user_days={user_day:,}")

# ---------------- 购买层 ----------------
buy = pd.read_parquet(os.path.join(paths.DATA, "buy_all.parquet"))
buy["dayi"] = buy["time_stamp"].map(ts_idx)

b_user = buy.groupby("user_id").agg(b_cnt=("item_id", "size"), b_days=("dayi", "nunique"),
                                    b_items=("item_id", "nunique"), b_sellers=("seller_id", "nunique"),
                                    b_cats=("cat_id", "nunique"), b_last=("dayi", "max"))
b_seller = buy.groupby("seller_id").agg(s_cnt=("item_id", "size"), s_users=("user_id", "nunique"),
                                        s_items=("item_id", "nunique"), s_cats=("cat_id", "nunique"))
b_cat = buy.groupby("cat_id").agg(c_cnt=("item_id", "size"), c_users=("user_id", "nunique"),
                                  c_sellers=("seller_id", "nunique"))
b_pair = buy.groupby(["user_id", "seller_id"]).agg(p_cnt=("item_id", "size"), p_days=("dayi", "nunique"),
                                                   p_last=("dayi", "max"), p_first=("dayi", "min"))

d = buy[["user_id", "dayi"]].drop_duplicates().sort_values(["user_id", "dayi"])
gap = d.groupby("user_id")["dayi"].diff().dropna()

isales = buy.groupby("item_id").size().sort_values(ascending=False)
sc = b_seller["s_cnt"].sort_values(ascending=False)
cc = b_cat["c_cnt"].sort_values(ascending=False)

q = [0.5, 0.75, 0.9, 0.99]
def qs(s):
    return {f"p{int(p*100)}": float(s.quantile(p)) for p in q}

idx = np.arange(MAXU)
pmask = u_rows > 0
prof = pd.DataFrame({"user_id": idx[pmask], "u_rows": u_rows[pmask], "u_days": u_days[pmask],
                     "u_buy": u_buy[pmask], "u_browse": u_browse[pmask], "u_cart": u_cart[pmask],
                     "u_fav": u_fav[pmask], "u_max_ts": u_max[pmask], "u_min_ts": u_min[pmask]})
prof.to_parquet(os.path.join(paths.DATA, "user_profile.parquet"), index=False)

# 长尾曲线（按降序累计占比，取 200 个点）
def curve(series, n=200):
    v = series.to_numpy(dtype=float)
    cum = np.cumsum(v) / v.sum()
    pos = np.unique(np.linspace(0, len(v) - 1, n).astype(int))
    return {"x": (pos / len(v) * 100).round(2).tolist(), "y": (cum[pos] * 100).round(2).tolist()}

daily = (pd.DataFrame({"ts": np.concatenate([np.array([], np.int32)])}) if False else None)
# 逐日行数（用购买表 + 频次近似不行，这里单独再算一次：按 chunk 聚合到 dict）
day_rows = {}
reader = pd.read_csv(paths.LOG_CSV, usecols=["time_stamp"], dtype={"time_stamp": "int32"}, chunksize=8_000_000)
for ch in reader:
    ts = ch["time_stamp"].to_numpy(np.int32)
    for v, c in zip(*np.unique(ts, return_counts=True)):
        day_rows[int(v)] = day_rows.get(int(v), 0) + int(c)
print(f"daily done {time.time()-t0:.0f}s")

out = {
    "generated_by": "01_EDA数据探索/s1b_描述统计.py",
    "scale": {"rows": n_rows, "unique_rows": uniq_rows, "dup_rows": n_rows - uniq_rows,
              "dup_share": (n_rows - uniq_rows) / n_rows,
              "n_users": int(pmask.sum()), "n_items_bought": int(buy["item_id"].nunique()),
              "n_sellers_bought": int(buy["seller_id"].nunique()), "n_cats_bought": int(buy["cat_id"].nunique()),
              "user_days": user_day, "n_days": len(ts_sorted),
              "ts_min": int(min(ts_sorted)), "ts_max": int(max(ts_sorted)),
              "brand_missing_rows": brand_miss, "bad_id_rows": bad_id},
    "action": {"rows": {k: int(v) for k, v in zip(["browse", "favorite", "cart", "buy"], act_total)},
               "users": {"browse": int((u_browse > 0).sum()), "favorite": int((u_fav > 0).sum()),
                         "cart": int((u_cart > 0).sum()), "buy": int((u_buy > 0).sum())}},
    "user_dist": {"rows": {"mean": float(u_rows[pmask].mean()), "max": int(u_rows.max()), **qs(pd.Series(u_rows[pmask]))},
                  "days": {"mean": float(u_days[pmask].mean()), "max": int(u_days.max()), **qs(pd.Series(u_days[pmask]))},
                  "buy_cnt": {"mean": float(b_user["b_cnt"].mean()), "max": int(b_user["b_cnt"].max()), **qs(b_user["b_cnt"])},
                  "buy_days": {"mean": float(b_user["b_days"].mean()), **qs(b_user["b_days"])}},
    "gap": {"median": float(gap.median()), "mean": float(gap.mean()), "p90": float(gap.quantile(0.9)),
            "share_le7": float((gap <= 7).mean()), "n": int(gap.size),
            "hist2d": {"edges": list(range(0, 62, 2)),
                       "counts": [int(c) for c in np.histogram(gap, bins=list(range(0, 62, 2)))[0]],
                       "gt60": int((gap > 60).sum())}},
    "hist": {"rows": {"bins": [1, 10, 30, 60, 100, 200, 400, 800, 1600, 100000],
                      "counts": [int(c) for c in np.histogram(u_rows[pmask], bins=[1, 10, 30, 60, 100, 200, 400, 800, 1600, 1e5])[0]]},
             "buy_cnt": {"bins": [1, 2, 5, 10, 20, 50, 100, 200, 1000, 100000],
                         "counts": [int(c) for c in np.histogram(b_user["b_cnt"], bins=[1, 2, 5, 10, 20, 50, 100, 200, 1000, 1e5])[0]]}},
    "concentration": {"seller_top1pct": float(sc.iloc[:max(1, int(len(sc)*0.01))].sum()/sc.sum()),
                      "seller_top10pct": float(sc.iloc[:max(1, int(len(sc)*0.10))].sum()/sc.sum()),
                      "seller_top10": float(sc.iloc[:10].sum()/sc.sum()),
                      "seller_median_users": float(b_seller["s_users"].median()),
                      "cat_top10": float(cc.iloc[:10].sum()/cc.sum()),
                      "item_top1pct": float(isales.iloc[:max(1, int(len(isales)*0.01))].sum()/isales.sum()),
                      "item_median_buy": float(isales.median()),
                      "pairs": int(len(b_pair)), "pairs_repeat_share": float((b_pair["p_cnt"] >= 2).mean())},
    "month": {str(mm): {"rows": month_rows[mm], "users": month_users[str(mm)]} for mm in sorted(month_rows)},
    "month_buy": {str(mm): {"rows": int(v), "users": int(u)} for mm, (v, u) in
                  buy.assign(mon=buy["time_stamp"] // 100).groupby("mon")
                  .agg(rows=("item_id", "size"), users=("user_id", "nunique")).iterrows()},
    "daily": {"ts": [int(k) for k in sorted(day_rows)], "rows": [day_rows[k] for k in sorted(day_rows)]},
    "curves": {"seller": curve(sc), "item": curve(isales), "cat": curve(cc)},
    "top_cats": {str(k): int(v) for k, v in cc.head(10).items()},
}

json.dump(out, open(os.path.join(paths.OUT, "15_描述统计.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("saved 15_描述统计.json", round(time.time() - t0), "s")
