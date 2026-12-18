# -*- coding: utf-8 -*-
"""项目 04（O2O 优惠券核销预测）统一路径与常量。

所有脚本只从这里取路径：以本文件位置推导项目根与仓库根，不写本机绝对路径。
原始数据不入库，默认读取 仓库根/数据源/O2O_优惠券；可用环境变量 O2O_DATA_DIR 覆盖。
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJ = ROOT / "项目" / "04_O2O优惠券核销预测"
SRC = Path(os.environ.get("O2O_DATA_DIR", str(ROOT / "数据源" / "O2O_优惠券")))
RAW = SRC / "raw"

OFFLINE = RAW / "ccf_offline_stage1_train.csv"
ONLINE = RAW / "ccf_online_stage1_train.csv"
TEST = RAW / "ccf_offline_stage1_test_revised.csv"

OUT = PROJ / "out"
DATA = OUT / "data"
FIG = PROJ / "08_可视化" / "figs"
for _d in (OUT, DATA, FIG):
    _d.mkdir(parents=True, exist_ok=True)

# 样本口径：领券后 15 日内核销（0 <= Date - Date_received <= 15）
WINDOW_DAYS = 15

# 时间切分：用 1 月 1 日 ~ 5 月 20 日领券行训练，5 月 21 日 ~ 6 月 15 日验证
TRAIN_END = 20160520
VALID_START = 20160521
VALID_END = 20160615
