# -*- coding: utf-8 -*-
"""
Home Credit —— 特征工程 v3（P0 批次）

来源：《01_冠军方案_特征要点提取.md》中「高收益 / 低成本」的比率、差值、分箱，
以及一个两级聚合样板（Phil #11）。只做特征，不涉及模型与集成。

运行（在 05_特征工程优化 目录下）：
    python 03_features_v3.py
默认路径：data=../data  base=../output/wide_table_v2.csv  out=../output
产出：../output/wide_table_v3.csv
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

KEY = "SK_ID_CURR"
TARGET = "TARGET"
EXPECTED_ROWS = 307511          # 主表行数；join 后必须一致，否则是有多对多膨胀

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)

# 复用父目录 01 脚本的数据加载（load）与通用聚合（agg_simple）
_spec = importlib.util.spec_from_file_location(
    "hc_base", os.path.join(_root, "01_eda_and_wide_table.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


# ---------------------------------------------------------------- P0-1 申请表
def app_features(app: pd.DataFrame) -> pd.DataFrame:
    """比率 / 差值 / 分箱（Phil #4 #7 #9 #10；Ryan 2.3 分箱）。"""
    df = app.copy()
    df["credit_annuity_ratio"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"].replace(0, np.nan)
    df["credit_goods_price_ratio"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"].replace(0, np.nan)
    df["credit_downpayment"] = df["AMT_GOODS_PRICE"] - df["AMT_CREDIT"]
    df["age_int"] = (df["DAYS_BIRTH"] / -365).astype(int)
    df["income_per_child"] = df["AMT_INCOME_TOTAL"] / (df["CNT_CHILDREN"] + 1)

    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["ext_mean"] = ext.mean(axis=1)
    df["ext_std"] = ext.std(axis=1)
    df["ext_min"] = ext.min(axis=1)
    df["ext_max"] = ext.max(axis=1)
    # EXT_SOURCE_3 十分位分箱（qcut 对重复边界自动降级，duplicates='drop' 防报错）
    df["ext3_bin"] = pd.qcut(df["EXT_SOURCE_3"], 10, labels=False, duplicates="drop")

    cols = ["credit_annuity_ratio", "credit_goods_price_ratio", "credit_downpayment",
            "age_int", "income_per_child", "ext_mean", "ext_std", "ext_min", "ext_max",
            "ext3_bin"]
    return df[[KEY] + cols]


# -------------------------------------------------------------- P0-2 征信 bureau
def bureau_features(bureau: pd.DataFrame) -> pd.DataFrame:
    """债务/额度比、DAYS_CREDIT 均值、最近活跃贷款、活跃笔数（Phil #3 #6 #8）。"""
    g = bureau.groupby(KEY)
    out = pd.DataFrame({
        "debt_credit_ratio": g["AMT_CREDIT_SUM_DEBT"].sum()
                            / g["AMT_CREDIT_SUM"].sum().replace(0, np.nan),
        "days_credit_mean": g["DAYS_CREDIT"].mean(),
    })
    active = bureau[bureau["CREDIT_ACTIVE"] == "Active"]
    ga = active.groupby(KEY)
    # DAYS_CREDIT 为负值天数，越接近 0 越新 -> 最近一笔取 max
    out["last_active_days_credit"] = ga["DAYS_CREDIT"].max()
    out["active_loan_cnt"] = ga.size()
    return out.reset_index()


# ------------------------------------------------------- P0-3 分期（两级聚合）
def inst_features(inst: pd.DataFrame, prev: pd.DataFrame) -> pd.DataFrame:
    """两级聚合样板 + 逾期统计（Phil #11；Ryan 2.5 逾期定义）。"""
    # 逾期：DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT > 0 记 1
    inst = inst.copy()
    inst["overdue"] = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"] > 0).astype(int)

    g = inst.groupby(KEY)
    out = pd.DataFrame({
        "overdue_cnt": g["overdue"].sum(),
        "overdue_rate": g["overdue"].mean(),
        "max_payment": g["AMT_PAYMENT"].max(),      # 供 annuity/max_payment 用
    })

    # 两级聚合：先按 SK_ID_PREV 求均值，再按 SK_ID_CURR 求均值
    sub = inst[inst["DAYS_INSTALMENT"] > -1000].copy()
    sub["pay_diff"] = sub["AMT_PAYMENT"] - sub["AMT_INSTALMENT"]
    lvl1 = sub.groupby("SK_ID_PREV")["pay_diff"].mean().rename("lvl1_mean").reset_index()
    lvl1 = lvl1.merge(prev[["SK_ID_PREV", KEY]].drop_duplicates(), on="SK_ID_PREV", how="left")
    lvl2 = (lvl1.groupby(KEY)["lvl1_mean"].mean()
            .rename("installment_payment_ratio_1000_mean_mean"))
    out = out.join(lvl2)
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(_root, "data"))
    ap.add_argument("--base", default=os.path.join(_root, "output", "wide_table_v2.csv"),
                    help="v2 宽表（161 列）；不存在则从原始表重建")
    ap.add_argument("--out", default=os.path.join(_root, "output"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("加载原始明细表……")
    tables = base.load(args.data)
    app = tables["app"]

    if os.path.exists(args.base):
        print("加载基线宽表:", args.base)
        wide = pd.read_csv(args.base)
    else:
        print("基线宽表不存在，由原始表重建 v1……")
        wide = base.build_wide(tables)

    # P0 特征三块
    f_app = app_features(app)

    # annuity / max_payment（Phil #12）需要 app 与 inst 两个来源，单独算
    f_inst = inst_features(tables["inst"], tables["prev"])
    annuity = app[[KEY, "AMT_ANNUITY"]].merge(
        f_inst[[KEY, "max_payment"]], on=KEY, how="left")
    annuity["annuity_to_max_installment_ratio"] = (
        annuity["AMT_ANNUITY"] / annuity["max_payment"].replace(0, np.nan))
    f_annuity = annuity[[KEY, "annuity_to_max_installment_ratio"]]
    f_inst = f_inst.drop(columns=["max_payment"])

    f_bureau = bureau_features(tables["bureau"])

    blocks = [f_app, f_bureau, f_inst, f_annuity]
    for b in blocks:
        wide = wide.merge(b, on=KEY, how="left")
        assert len(wide) == EXPECTED_ROWS, f"join 后行数异常: {len(wide)}"

    # 由内存中的块推导，缺 base 文件时也能算（C-08）
    n_base = wide.shape[1] - (
        len(f_app.columns) + len(f_bureau.columns)
        + len(f_inst.columns) + len(f_annuity.columns))
    n_new = wide.shape[1] - n_base
    out_path = os.path.join(args.out, "wide_table_v3.csv")
    wide.to_csv(out_path, index=False)
    print(f"宽表 v3 完成: {wide.shape[0]} 行 x {wide.shape[1]} 列（新增 {n_new} 个 P0 特征，基线 {n_base} 列）")
    print("->", out_path)

    # ---------------- P1 待实现（两级聚合 + 差分切片 + 滞后特征） ----------------
    # 1) installments / POS_CASH / credit_card 的 SK_ID_PREV -> SK_ID_CURR 两级聚合
    # 2) previous_application：最近 3/5 笔、倒数 2/4 笔切片聚合
    # 3) installments：最近 2/3/5 笔合计；NUM_INSTALMENT_NUMBER ∈ {1,2,3,4}
    # 4) 时间窗 60 / 90 / 180 天（365 已有）
    # 5) previous_application 每客户最近 5 笔的滞后特征
    # 详见《02_优化路线图.md》第三节


if __name__ == "__main__":
    main()
