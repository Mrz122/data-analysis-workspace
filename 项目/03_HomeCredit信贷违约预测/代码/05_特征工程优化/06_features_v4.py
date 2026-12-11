# -*- coding: utf-8 -*-
"""
Home Credit —— 特征工程 v4（P1 批次：两级聚合 + 差分切片 + 窗口 + 滞后）

来源：《02_优化路线图.md》第三节（对接冠军方案的 Ryan 手法）。
本脚本把 P1 拆成 5 个**可独立评测**的子批次，各自落盘成单独 block.csv，
便于「一次只加一类、单独跑同口径 CV 再决定去留」的归因纪律。

  P1a 两级聚合      inst / POS_CASH / credit_card：先按 SK_ID_PREV，再按 SK_ID_CURR
  P1b prev_app 切片 previous_application 最近 3 / 5 笔申请聚合
  P1c prev_app 滞后 previous_application 最近 5 笔的滞后值（lag1..lag5）
  P1d inst 切片与多窗 installments 最近 2/3/5 笔、期数 1-4、60/90/180 天窗、逾期分期
  P1e pos/card 窗口  POS_CASH 与 credit_card 的最近 3/5 期 + 3/6/12 月窗

时间方向纪律（《04_特征工程方法论_可迁移.md》陷阱 2）：
  负值天数类字段（DAYS_DECISION / DAYS_INSTALMENT / MONTHS_BALANCE）——
  「最近」= 值最大（最接近 0），排序一律用 **降序**，不得用 min。

运行（在 05_特征工程优化 目录下）：
    python 06_features_v4.py
产出：
    ../output/p1_blocks/p1a_two_level.csv  … p1e_pos_card.csv
    ../output/wide_table_v4.csv            （v3 + 全部 P1，供整表对照）
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

KEY = "SK_ID_CURR"
PREV = "SK_ID_PREV"
TARGET = "TARGET"
EXPECTED_ROWS = 307511

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)

# 只读需要的列，避免把 3GB 明细全塞进内存
COLS = {
    "inst": ["SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_NUMBER",
             "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
             "AMT_INSTALMENT", "AMT_PAYMENT"],
    "pos": ["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE",
            "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE", "SK_DPD"],
    "card": ["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "AMT_BALANCE",
             "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_CURRENT", "SK_DPD"],
    "prev": ["SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_ANNUITY",
             "AMT_APPLICATION", "AMT_CREDIT", "DAYS_DECISION"],
}


def load(data_dir: str) -> dict:
    t = {}
    for k, cols in COLS.items():
        path = os.path.join(data_dir, {"inst": "installments_payments.csv",
                                       "pos": "POS_CASH_balance.csv",
                                       "card": "credit_card_balance.csv",
                                       "prev": "previous_application.csv"}[k])
        t0 = time.time()
        t[k] = pd.read_csv(path, usecols=cols)
        print(f"  载入 {k}: {t[k].shape} ({time.time()-t0:.0f}s)")
    t["prev"]["refused"] = (t["prev"]["NAME_CONTRACT_STATUS"] == "Refused").astype(np.int8)
    return t


def two_level(df: pd.DataFrame, lvl1_spec: dict, prefix: str) -> pd.DataFrame:
    """两级聚合：第一级按 SK_ID_PREV，第二级按 SK_ID_CURR 取 mean/std。"""
    g1 = df.groupby(PREV).agg(lvl1_spec)
    g1.columns = [f"l1_{c}_{s}" for c, s in g1.columns]
    g1["l1_n"] = df.groupby(PREV).size()          # 第一级笔数（不能对分组列做 agg）
    g1 = g1.reset_index()
    l1_cols = [c for c in g1.columns if c != PREV]
    # SK_ID_PREV -> SK_ID_CURR（一对一）
    lvl1 = g1.merge(df[[PREV, KEY]].drop_duplicates(PREV), on=PREV, how="left")
    out = lvl1.groupby(KEY)[l1_cols].agg(["mean", "std"])
    out.columns = [f"{prefix}_{c[3:]}_{s}" for c, s in out.columns]  # 去掉 l1_ 前缀
    return out.reset_index()


def recent_k(df: pd.DataFrame, sort_col: str, k: int, spec: dict, prefix: str):
    """按时间降序取「最近 k 条」后聚合（负值天数：最大 = 最近）。"""
    top = (df.sort_values([KEY, sort_col], ascending=[True, False])
             .groupby(KEY, sort=True).head(k))
    out = top.groupby(KEY).agg(spec)
    out.columns = [f"{prefix}{k}_{c}_{s}" for c, s in out.columns]
    return out.reset_index()


def window_agg(df: pd.DataFrame, mask: pd.Series, spec: dict, prefix: str):
    sub = df[mask]
    out = sub.groupby(KEY).agg(spec)
    out.columns = [f"{prefix}_{c}_{s}" for c, s in out.columns]
    return out.reset_index()


# ------------------------------------------------------------------ P1a
def p1a_two_level(t: dict) -> pd.DataFrame:
    inst, pos, card = t["inst"].copy(), t["pos"].copy(), t["card"].copy()
    inst["pay_diff"] = inst["AMT_PAYMENT"] - inst["AMT_INSTALMENT"]
    inst["late"] = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
    inst["pay_ratio"] = inst["AMT_PAYMENT"] / inst["AMT_INSTALMENT"].replace(0, np.nan)
    pos["util_fut"] = pos["CNT_INSTALMENT_FUTURE"] / pos["CNT_INSTALMENT"].replace(0, np.nan)
    card["util"] = card["AMT_BALANCE"] / card["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)

    a = two_level(inst, {"pay_diff": ["mean", "max"], "late": ["max"],
                         "pay_ratio": ["mean"], "SK_ID_PREV": ["count"]}, "tl_inst")
    b = two_level(pos, {"SK_DPD": ["max", "mean"], "util_fut": ["mean"],
                        "SK_ID_PREV": ["count"]}, "tl_pos")
    c = two_level(card, {"AMT_BALANCE": ["mean"], "util": ["mean"], "SK_DPD": ["max"],
                         "SK_ID_PREV": ["count"]}, "tl_card")
    out = a.merge(b, on=KEY, how="outer").merge(c, on=KEY, how="outer")
    return out


# ------------------------------------------------------------------ P1b
def p1b_prev_slices(t: dict) -> pd.DataFrame:
    prev = t["prev"]
    spec = {"AMT_APPLICATION": ["mean"], "AMT_CREDIT": ["mean"],
            "AMT_ANNUITY": ["mean"], "DAYS_DECISION": ["mean"],
            "refused": ["mean"]}
    f3 = recent_k(prev, "DAYS_DECISION", 3, spec, "prevt")
    f5 = recent_k(prev, "DAYS_DECISION", 5, spec, "prevt")
    return f3.merge(f5, on=KEY, how="outer")


# ------------------------------------------------------------------ P1c
def p1c_prev_lags(t: dict) -> pd.DataFrame:
    prev = t["prev"].sort_values([KEY, "DAYS_DECISION"], ascending=[True, False])
    prev["rk"] = prev.groupby(KEY).cumcount() + 1
    sub = prev[prev["rk"] <= 5]
    piv = sub.pivot(index=KEY, columns="rk",
                    values=["AMT_APPLICATION", "AMT_CREDIT", "DAYS_DECISION", "refused"])
    piv.columns = [f"prevlag{c[1]}_{c[0]}" for c in piv.columns]
    return piv.reset_index()


# ------------------------------------------------------------------ P1d
def p1d_inst_slices(t: dict) -> pd.DataFrame:
    inst = t["inst"].copy()
    inst["late"] = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
    inst["pay_diff"] = inst["AMT_PAYMENT"] - inst["AMT_INSTALMENT"]
    inst["pay_ratio"] = inst["AMT_PAYMENT"] / inst["AMT_INSTALMENT"].replace(0, np.nan)
    overdue = inst["pay_diff"] < 0          # 少付 = 逾期缺口
    spec = {"AMT_PAYMENT": ["mean"], "late": ["mean", "max"], "pay_ratio": ["mean"]}

    blocks = [
        recent_k(inst, "DAYS_INSTALMENT", 2, spec, "instlast"),
        recent_k(inst, "DAYS_INSTALMENT", 3, spec, "instlast"),
        recent_k(inst, "DAYS_INSTALMENT", 5, spec, "instlast"),
    ]
    # 期数 1-4（贷款早期的付款行为）
    for n in (1, 2, 3, 4):
        blocks.append(window_agg(inst, inst["NUM_INSTALMENT_NUMBER"] == n,
                                 {"AMT_PAYMENT": ["mean"], "late": ["max"],
                                  "pay_ratio": ["mean"]}, f"instnum{n}"))
    # 60/90/180 天窗（365 窗 v2 已有）
    for w in (60, 90, 180):
        blocks.append(window_agg(inst, inst["DAYS_INSTALMENT"] > -w,
                                 {"late": ["mean", "max"], "pay_ratio": ["mean"]},
                                 f"instw{w}"))
    # 逾期分期的聚合
    blocks.append(window_agg(inst, overdue,
                             {"pay_diff": ["sum", "min"], "late": ["max"],
                              "AMT_PAYMENT": ["mean"]}, "instod"))

    out = blocks[0]
    for b in blocks[1:]:
        out = out.merge(b, on=KEY, how="outer")
    return out


# ------------------------------------------------------------------ P1e
def p1e_pos_card(t: dict) -> pd.DataFrame:
    pos, card = t["pos"].copy(), t["card"].copy()
    card["util"] = card["AMT_BALANCE"] / card["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    blocks = []
    for k in (3, 5):
        blocks.append(recent_k(pos, "MONTHS_BALANCE", k,
                               {"SK_DPD": ["max", "mean"],
                                "CNT_INSTALMENT_FUTURE": ["mean"]}, "poslast"))
        blocks.append(recent_k(card, "MONTHS_BALANCE", k,
                               {"AMT_BALANCE": ["mean"], "util": ["mean"],
                                "SK_DPD": ["max"]}, "cardlast"))
    for w in (3, 6, 12):
        blocks.append(window_agg(pos, pos["MONTHS_BALANCE"] > -w,
                                 {"SK_DPD": ["max", "mean"]}, f"posw{w}"))
        blocks.append(window_agg(card, card["MONTHS_BALANCE"] > -w,
                                 {"util": ["mean"], "AMT_BALANCE": ["mean"]}, f"cardw{w}"))
    out = blocks[0]
    for b in blocks[1:]:
        out = out.merge(b, on=KEY, how="outer")
    return out


GROUPS = [("p1a_two_level", p1a_two_level), ("p1b_prev_slices", p1b_prev_slices),
          ("p1c_prev_lags", p1c_prev_lags), ("p1d_inst_slices", p1d_inst_slices),
          ("p1e_pos_card", p1e_pos_card)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(_root, "data"))
    ap.add_argument("--base", default=os.path.join(_root, "output", "wide_table_v3.csv"))
    ap.add_argument("--out", default=os.path.join(_root, "output"))
    args = ap.parse_args()

    block_dir = os.path.join(args.out, "p1_blocks")
    os.makedirs(block_dir, exist_ok=True)

    print("加载明细表……")
    t = load(args.data)

    results = {}
    for name, fn in GROUPS:
        t0 = time.time()
        f = fn(t)
        assert f[KEY].is_unique, f"{name}: SK_ID_CURR 不唯一"
        f.to_csv(os.path.join(block_dir, f"{name}.csv"), index=False)
        results[name] = f
        print(f"  {name}: {f.shape[1]-1} 个特征, {len(f)} 行 ({time.time()-t0:.0f}s)")

    print("加载基线宽表 v3 并合并……")
    wide = pd.read_csv(args.base)
    n_base = wide.shape[1]
    for name, _ in GROUPS:
        wide = wide.merge(results[name], on=KEY, how="left")
        assert len(wide) == EXPECTED_ROWS, f"{name} join 后行数异常: {len(wide)}"

    out_path = os.path.join(args.out, "wide_table_v4.csv")
    wide.to_csv(out_path, index=False)
    print(f"宽表 v4 完成: {wide.shape[0]} 行 x {wide.shape[1]} 列（P1 新增 "
          f"{wide.shape[1]-n_base} 个特征，v3 为 {n_base} 列）")
    print("->", out_path)


if __name__ == "__main__":
    main()
