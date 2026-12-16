# -*- coding: utf-8 -*-
"""项目 05（车贷违约风险分层）统一路径与常量。

所有脚本只从这里取路径：以本文件位置推导项目根与仓库根，不写本机绝对路径。
原始数据不入库，默认读取 仓库根/数据源/车贷违约_天池87219；可用环境变量 CARLOAN_DATA_DIR 覆盖。
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJ = ROOT / "项目" / "05_车贷违约风险分层"
SRC = Path(os.environ.get("CARLOAN_DATA_DIR", str(ROOT / "数据源" / "车贷违约_天池87219")))
RAW_CSV = SRC / "data.csv"
FEATURE_DES = SRC / "feature_des.xlsx"

OUT = PROJ / "out"
DATA = OUT / "data"
FIG = PROJ / "09_可视化" / "figs"
for _d in (OUT, DATA, FIG):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5
TARGET = "loan_default"
