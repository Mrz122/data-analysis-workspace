# -*- coding: utf-8 -*-
"""项目 12（UCI Online Retail II 退货与同期群分析）统一路径与常量。

所有脚本从本文件取路径；原始数据不入库，可用环境变量 UCI_RETAIL2_PATH 覆盖。
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJ = ROOT / "项目" / "12_UCI线上零售退货与同期群"
SRC = Path(os.environ.get(
    "UCI_RETAIL2_PATH",
    str(ROOT / "数据源" / "_dataset_probe" / "uci_retail2" / "online_retail_II.xlsx"),
))

OUT = PROJ / "out"
DATA = OUT / "data"
FIG = PROJ / "05_可视化" / "figs"
for _d in (OUT, DATA, FIG):
    _d.mkdir(parents=True, exist_ok=True)

LINE_PARQUET = DATA / "retail_lines.parquet"
