# -*- coding: utf-8 -*-
"""项目 12（天猫复购预测）统一路径与常量。

所有脚本只从这里取路径，避免各处硬编码。
"""
import os
from pathlib import Path

# 以本文件为基准定位仓库根：项目/12_天猫复购预测/lib/paths.py → 上溯三层
ROOT = str(Path(__file__).resolve().parents[3])
PROJ = os.path.join(ROOT, "项目", "12_天猫复购预测")
SRC = os.path.join(ROOT, "数据源", "天猫复购预测", "data_format1")

LOG_CSV = os.path.join(SRC, "user_log_format1.csv")
TRAIN_CSV = os.path.join(SRC, "train_format1.csv")
TEST_CSV = os.path.join(SRC, "test_format1.csv")
USER_CSV = os.path.join(SRC, "user_info_format1.csv")

OUT = os.path.join(PROJ, "out")
DATA = os.path.join(PROJ, "out", "data")
FIG = os.path.join(PROJ, "09_可视化", "figs")
for d in (OUT, DATA, FIG):
    os.makedirs(d, exist_ok=True)

# 行为编码（官方口径）
ACT_BROWSE, ACT_FAV, ACT_CART, ACT_BUY = 0, 1, 2, 3

# 滚动窗口：观察窗自 5 月 1 日起算，标签窗为其后一个自然月
# time_stamp 为 MMDD 编码（无年份），源数据覆盖 2015-05-11 ~ 2015-11-12（11-12 仅 46 行残行）
WINDOWS = [
    {"name": "W_08", "obs": (501, 731), "label": (801, 831)},
    {"name": "W_09", "obs": (501, 831), "label": (901, 930)},
    {"name": "W_10", "obs": (501, 930), "label": (1001, 1031)},
]
MAIN_WINDOW = "W_10"

# 双 11 大促窗（只做外推检验，不进主口径）
PROMO_LABEL = (1101, 1111)
