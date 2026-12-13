# -*- coding: utf-8 -*-
"""s1 · 数据勘探：源表结构、时间覆盖、行为分布、规模与官方标签对齐检查。

输出：out/01_数据勘探.json
运行：python 01_EDA数据探索/s1_数据勘探.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from paths import LOG_CSV, TRAIN_CSV, USER_CSV, OUT, ROOT  # noqa: E402

CHUNK = 3_000_000


def rel_path(p):
    """记录数据源时统一写成仓库内相对路径，不落本机绝对路径。"""
    return os.path.relpath(p, ROOT).replace("\\", "/")


def main():
    res = {"source": {"log": rel_path(LOG_CSV), "train": rel_path(TRAIN_CSV),
                      "user_info": rel_path(USER_CSV)}}

    n_rows = 0
    act_cnt = np.zeros(4, dtype=np.int64)
    month_rows = {}
    month_users = {}
    ts_min, ts_max = 10_000, 0
    items, sellers, cats, users = [], [], [], []
    pairs_obs_w10, pairs_lab_w10 = [], []
    pairs_obs_w08, pairs_obs_w09 = [], []
    pairs_lab_w08, pairs_lab_w09 = [], []
    users_obs_w10, users_lab_w10 = [], []

    reader = pd.read_csv(
        LOG_CSV,
        dtype={"user_id": "int32", "item_id": "int32", "cat_id": "float32",
               "seller_id": "int32", "brand_id": "float32",
               "time_stamp": "int32", "action_type": "int8"},
        chunksize=CHUNK,
    )
    for i, ch in enumerate(reader):
        n_rows += len(ch)
        ts = ch["time_stamp"].to_numpy()
        month = (ts // 100).astype(np.int16)
        act = ch["action_type"].to_numpy()
        act_cnt += np.bincount(act, minlength=4)
        ts_min = min(ts_min, int(ts.min()))
        ts_max = max(ts_max, int(ts.max()))
        for m, c in zip(*np.unique(month, return_counts=True)):
            month_rows[int(m)] = month_rows.get(int(m), 0) + int(c)
            month_users.setdefault(int(m), []).append(ch["user_id"].to_numpy()[month == m])

        items.append(ch["item_id"].to_numpy())
        sellers.append(ch["seller_id"].to_numpy())
        cats.append(ch["cat_id"].fillna(-1).to_numpy().astype(np.int32))
        users.append(ch["user_id"].to_numpy())

        key = ch["user_id"].to_numpy().astype(np.int64) * 1_000_000 + ch["seller_id"].to_numpy()
        buy = act == 3  # action_type 3 = 购买
        m_obs10 = (ts >= 501) & (ts <= 930)
        m_lab10 = (ts >= 1001) & (ts <= 1031)
        m_lab09 = (ts >= 901) & (ts <= 930)
        m_lab08 = (ts >= 801) & (ts <= 831)
        pairs_obs_w10.append(key[buy & m_obs10])
        pairs_obs_w09.append(key[buy & (ts >= 501) & (ts <= 831)])
        pairs_obs_w08.append(key[buy & (ts >= 501) & (ts <= 731)])
        pairs_lab_w10.append(key[buy & m_lab10])
        pairs_lab_w09.append(key[buy & m_lab09])
        pairs_lab_w08.append(key[buy & m_lab08])
        users_obs_w10.append(ch["user_id"].to_numpy()[buy & m_obs10])
        users_lab_w10.append(ch["user_id"].to_numpy()[buy & m_lab10])

    def nunique(parts):
        return int(np.unique(np.concatenate(parts)).size)

    obs_w10 = np.unique(np.concatenate(pairs_obs_w10))
    lab_w10 = np.unique(np.concatenate(pairs_lab_w10))
    lab_w09 = np.unique(np.concatenate(pairs_lab_w09))
    lab_w08 = np.unique(np.concatenate(pairs_lab_w08))

    res["log"] = {
        "rows": n_rows,
        "ts_min": ts_min,
        "ts_max": ts_max,
        "action_rows": {"browse_0": int(act_cnt[0]), "favorite_1": int(act_cnt[1]),
                        "cart_2": int(act_cnt[2]), "buy_3": int(act_cnt[3])},
        "action_share": {k: round(v / n_rows, 4) for k, v in
                         zip(["browse_0", "favorite_1", "cart_2", "buy_3"], act_cnt / n_rows)},
        "month_rows": {str(k): v for k, v in sorted(month_rows.items())},
        "month_users": {str(k): nunique(v) for k, v in sorted(month_users.items())},
        "n_users": nunique(users),
        "n_items": nunique(items),
        "n_sellers": nunique(sellers),
        "n_cats": nunique(cats),
        "buy_pairs_obs_0501_0930": int(obs_w10.size),
        "buy_pairs_label_1001_1031": int(lab_w10.size),
        "buy_pairs_label_0901_0930": int(lab_w09.size),
        "buy_pairs_label_0801_0831": int(lab_w08.size),
        "buy_users_label_1001_1031": nunique(users_lab_w10),
        "buy_users_obs_0501_0930": nunique(users_obs_w10),
    }

    # 主窗口样本：观察期内买过该商家 → 标签窗是否再买
    lab_set = set(lab_w10.tolist())
    pos = np.array([1 if k in lab_set else 0 for k in obs_w10], dtype=np.int8)
    obs_w08 = np.unique(np.concatenate(pairs_obs_w08))
    obs_w09 = np.unique(np.concatenate(pairs_obs_w09))
    s08, s09 = set(lab_w08.tolist()), set(lab_w09.tolist())
    res["window_w10_selflabel"] = {
        "candidates": int(obs_w10.size),
        "positives": int(pos.sum()),
        "pos_rate": round(float(pos.mean()), 4),
    }
    res["rolling_windows"] = {
        "W_08": {"obs": "0501-0731", "label": "0801-0831", "candidates": int(obs_w08.size),
                 "pos_rate": round(sum(k in s08 for k in obs_w08) / obs_w08.size, 4)},
        "W_09": {"obs": "0501-0831", "label": "0901-0930", "candidates": int(obs_w09.size),
                 "pos_rate": round(sum(k in s09 for k in obs_w09) / obs_w09.size, 4)},
        "W_10": {"obs": "0501-0930", "label": "1001-1031", "candidates": int(obs_w10.size),
                 "pos_rate": round(float(pos.mean()), 4)},
    }

    # 官方 train 标签
    tr = pd.read_csv(TRAIN_CSV)
    ui = pd.read_csv(USER_CSV)
    tr_key = tr["user_id"].astype(np.int64) * 1_000_000 + tr["merchant_id"]
    tr_in_obs = tr_key.isin(set(obs_w10.tolist()))
    res["official"] = {
        "train_rows": int(len(tr)),
        "train_pos_rate": round(float(tr["label"].mean()), 4),
        "train_unique_users": int(tr["user_id"].nunique()),
        "train_unique_merchants": int(tr["merchant_id"].nunique()),
        "train_pairs_in_obs_window": int(tr_in_obs.sum()),
        "train_pos_rate_in_obs": round(float(tr.loc[tr_in_obs, "label"].mean()), 4) if tr_in_obs.any() else None,
        "train_pos_rate_not_in_obs": round(float(tr.loc[~tr_in_obs, "label"].mean()), 4) if (~tr_in_obs).any() else None,
        "user_info_rows": int(len(ui)),
        "user_info_age_share": {str(k): round(float(v), 4) for k, v in
                                ui["age_range"].value_counts(normalize=True).sort_index().items()},
        "user_info_gender_share": {str(k): round(float(v), 4) for k, v in
                                   ui["gender"].value_counts(normalize=True).sort_index().items()},
        "user_info_coverage_of_train_users": round(
            float(tr["user_id"].isin(ui["user_id"]).mean()), 4),
    }

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "01_数据勘探.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
