# -*- coding: utf-8 -*-
"""消融用表：24 特征 + 两个消费金额字段（ARPU / 当月账单），用于量化金额增量。

背景：项目6 主线刻意剔除两个金额字段，为的是证明「纯行为数据」的可预测性。
但投放场景里 ARPU 在投前就能拿到，不属于泄漏——所以要不要用它，是个决策而非原则问题。
"""
import pathlib

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "train" / "train_mobile24.csv"

AMOUNT = ["用户近6个月平均消费值（元）", "用户账单当月总费用（元）"]
RAW = HERE.parents[1] / "00_数据"    # 项目/06_移动客户画像与权益投放/00_数据


def main():
    base = pd.read_csv(SRC, encoding="utf-8")
    raw = pd.read_csv(RAW / "mobile_fujian_train.csv", encoding="utf-8-sig")
    raw = raw[raw["用户年龄"] <= 90].reset_index(drop=True)
    assert len(raw) == len(base), (len(raw), len(base))
    train = pd.concat([base, raw[AMOUNT]], axis=1)
    out = HERE / "train" / "train_mobile26_amount.csv"
    train.to_csv(out, index=False, encoding="utf-8")
    print("cols", train.shape, "| amount cols", AMOUNT)
    print("corr with label:",
          {c: round(float(train[c].corr(train["label"])), 4) for c in AMOUNT})
    print("written", out)


if __name__ == "__main__":
    main()
