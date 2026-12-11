# -*- coding: utf-8 -*-
"""全局口径常量：路径、预测期、停业日、外部表清单。"""
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data"
OUT = BASE / "out"
FIG = BASE / "09_可视化" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

HORIZON = 16
N_STARTS = 45
TARGET = "sales"

# 12-25 圣诞停业：全部门店无交易，训练样本需剔除（预测期不含该日）
CLOSED_DAYS = set(__import__("pandas").to_datetime([f"{y}-12-25" for y in (2013, 2014, 2015, 2016)]))

FILES = {
    "train": "train.csv",
    "test": "test.csv",
    "stores": "stores.csv",
    "oil": "oil.csv",
    "holidays": "holidays_events.csv",
    "transactions": "transactions.csv",
    "submission": "sample_submission.csv",
}
