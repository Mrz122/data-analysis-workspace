# -*- coding: utf-8 -*-
"""项目 14（江浙沪喜茶订单经营分析）统一路径与常量。

所有脚本与 Notebook 从本文件取路径；原始 CSV 不入库，可用环境变量 HEYTEA_CSV 覆盖。
"""
import os
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]         # 项目根（本文件位于 <项目>/lib/）
ROOT = PROJ.parents[1]                              # 工作区根（数据源默认位置）
SRC = Path(os.environ.get(
    "HEYTEA_CSV",
    str(ROOT / "数据源" / "江浙沪喜茶订单_天池235565" / "江浙沪喜茶订单数据集.csv"),
))

DATA = PROJ / "data"                                 # 本地数据层（不入库）
OUT = PROJ / "out"                                   # 指标结果 JSON（入库）
FIG = PROJ / "05_可视化" / "figs"
SQL = PROJ / "02_SQL口径"
DWD_PARQUET = DATA / "dwd_sales_line.parquet"
DB_PATH = DATA / "heytea_2025.sqlite"
SEED = 42

for _d in (DATA, OUT, FIG):
    _d.mkdir(parents=True, exist_ok=True)