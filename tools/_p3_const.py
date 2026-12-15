# -*- coding: utf-8 -*-
"""信贷专题（P3）共用口径：路径基准 + 评估集参数。

集中在此的原因：N_RECENT / SEED 原散落在 4 个脚本，口径一改就会静默分叉成两套评估集。
用法：tools/ 下脚本直接 `from _p3_const import ...`（以 `python tools/xxx.py` 运行时
sys.path[0] 即 tools/，无需改 sys.path）。
"""
import pathlib

PROJ = pathlib.Path(__file__).resolve().parents[1]
HC_DIR = PROJ / "项目/90_其他分析项目/算法研究/03_复现_HomeCredit"
HC_OUT = HC_DIR / "output"
P3_DOC = PROJ / "项目/03_HomeCredit信贷违约预测"
SRC_08 = P3_DOC / "08_交互可视化/_src"
SRC_09 = P3_DOC / "09_统计建模/_src"

# 评估集口径：按 DAYS_ID_PUBLISH 降序剔除最近 N 个申请，作时间外推 holdout
N_RECENT = 5000
SEED = 42
