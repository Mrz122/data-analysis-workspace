# -*- coding: utf-8 -*-
"""s3 · 规则基线：五条零模型对照组，同口径评估 AUC / KS / Top-K 提升。

设计意图：先确立「规则能做到什么水位」，再判断模型增量是否真实。
输出：out/03_基线.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from metrics import auc_ks, topk_table  # noqa: E402
from paths import DATA, MAIN_WINDOW, OUT, WINDOWS  # noqa: E402


def rules(df: pd.DataFrame) -> dict:
    n = len(df)
    return {
        "B1_商家复购先验": df["s_repeat_pair_rate"].fillna(0).to_numpy(),
        "B2_历史购买频次": df["p_buy_cnt"].to_numpy(),
        "B3_最近购买间隔": -df["p_last_lag"].to_numpy(),
        "B4_频次+近期规则": 0.5 * rankdata(df["p_buy_cnt"].to_numpy())
                            + 0.5 * rankdata(-df["p_last_lag"].to_numpy()),
        "B5_购车意图加总": 2 * df["p_cart_cnt"].to_numpy()
                            + df["p_fav_cnt"].to_numpy() + df["p_buy_cnt"].to_numpy(),
    }


def main():
    res = {"windows": {}}
    for win in WINDOWS:
        df = pd.read_parquet(os.path.join(DATA, f"feat_{win['name']}.parquet"))
        y = df["label"].to_numpy()
        block = {}
        for name, s in rules(df).items():
            auc, ks = auc_ks(y, s)
            tk = topk_table(y, s)
            block[name] = {"auc": round(auc, 4), "ks": round(ks, 4),
                           "top5_lift": tk["5%"]["lift"], "top10_lift": tk["10%"]["lift"],
                           "top10_capture": tk["10%"]["capture"]}
        block["_base"] = {"rows": int(len(df)), "pos_rate": round(float(y.mean()), 4)}
        res["windows"][win["name"]] = block
        print(win["name"], json.dumps(block, ensure_ascii=False))

    with open(os.path.join(OUT, "03_基线.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
