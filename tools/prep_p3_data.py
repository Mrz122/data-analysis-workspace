# -*- coding: utf-8 -*-
"""准备信贷专题的图表数据源（从建模产出提取，不改动原始数据）"""
import csv
import pathlib
import shutil

PROJ = pathlib.Path(__file__).resolve().parents[1]  # tools/ 的上级＝项目根
SRC = PROJ / "项目/90_其他分析项目/算法研究/03_复现_HomeCredit/output"
DST = PROJ / "项目/03_HomeCredit信贷违约预测/03_交互可视化/_src"
DST.mkdir(parents=True, exist_ok=True)

# 1) 特征工程迭代链（数字全部来自 feature_batch_auc.txt / p1_batch_auc.txt /
#    optuna_lgbm.txt / p1bd_removed_result.txt，均为 OOF 五折同口径）
chain = [
    ("v1 基线",          138, 0.77156, ""),
    ("+时间窗特征",      160, 0.78024, "+0.00868"),
    ("+比率/分箱",       178, 0.78578, "+0.00555"),
    ("+两级聚合",        301, 0.78707, "+0.00129"),
    ("+精选与调参",      301, 0.78920, "+0.00213"),
    ("剔除无效块",       254, 0.78935, "+0.00015"),
]
with (DST / "iter_chain.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["stage", "dims", "oof_auc", "delta"])
    w.writerows(chain)

# 2) P1 五个特征块的单块增量（p1_batch_auc.txt）
blocks = [
    ("p1e_pos_card",      24, +0.00115),
    ("p1a_two_level",     32, +0.00008),
    ("p1c_prev_lags",     20, +0.00003),
    ("p1d_inst_slices",   37, -0.00025),
    ("p1b_prev_slices",   10, -0.00033),
]
with (DST / "p1_blocks.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["block", "features", "auc_delta"])
    w.writerows(blocks)

# 3) 直接搬用建模产出
for name, out in [
    ("profit_curve_v2.csv", "profit_curve.csv"),
    ("shap_top_features.csv", "shap_top.csv"),
    ("optuna_trials.csv", "optuna_trials.csv"),
    ("ci_bootstrap_deltas.csv", "bootstrap_deltas.csv"),
]:
    shutil.copyfile(SRC / name, DST / out)

for p in sorted(DST.iterdir()):
    print(f"{p.name:24s} {p.stat().st_size/1024:8.1f} KB")
