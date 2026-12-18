# -*- coding: utf-8 -*-
# =============================================================================
# 03 特征工程 v2：在基线宽表上追加「最近 12 期 / 12 个月」窗口聚合特征
#
# 思路：历史还款行为对违约预测最有用的是"最近表现"——全历史均值会被多年前的
# 老账稀释，所以每张子表再切一个最近窗口，算均值 / 极值 / 计数。
# 窗口定义：MONTHS_BALANCE >= -12（pos / card 月度表）
#           DAYS_INSTALMENT >= -365（分期）、DAYS_CREDIT >= -365（bureau）
#           DAYS_DECISION >= -365（prev）；DAYS_* 为负值天数，越接近 0 越近
# 产出：output/wide_table_v2.csv（138 维 + 22 窗口特征 = 160 维）
# 实测：五折 OOF 0.77156 → 0.78024（+0.00868，折内早停口径）
#
# 【审阅版说明】原件 import 01 号脚本的 load/agg_simple 并支持从原始表重建基线；
# 本审阅版全部就地展开、只演示"在基线宽表上追加窗口特征"——需先有 01 产出的
# wide_table.csv。按"读"设计，不按"跑"设计。
# =============================================================================
import os

import numpy as np
import pandas as pd

# ---------- 0. 常量与路径 ----------
KEY = "SK_ID_CURR"
SENTINEL = 365243

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "output")
WIDE_PATH = os.path.join(OUT_DIR, "wide_table.csv")

# ---------- 1. 读基线宽表 ----------
if not os.path.exists(WIDE_PATH):
    raise FileNotFoundError("未找到基线宽表，请先跑 01 流程生成 output/wide_table.csv")
wide = pd.read_csv(WIDE_PATH)
print(f"基线宽表: {wide.shape[0]:,} 行 x {wide.shape[1]} 列")

# ---------- 2. 读明细表（窗口特征要回到明细层面计算） ----------
FILES = {"bureau":    "bureau.csv",
         "bureau_bal": "bureau_balance.csv",
         "prev":  "previous_application.csv",
         "pos":   "POS_CASH_balance.csv",
         "card":  "credit_card_balance.csv",
         "inst":  "installments_payments.csv"}
t = {}
for k, fname in FILES.items():
    t[k] = pd.read_csv(os.path.join(DATA_DIR, fname))
    print(f"已读入 {k}: {t[k].shape[0]:,} 行")

# 清洗：与 00/01 同一规则，prev 的 5 个 DAYS_* 哨兵 → NaN
# （窗口掩码 DAYS_* >= -365 本身天然排除正数哨兵，这里统一口径）
prev = t["prev"]
for c in ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE",
          "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
    prev.loc[prev[c] == SENTINEL, c] = np.nan

feats = []   # 每个元素 = 一张「KEY + 窗口特征」小表，最后横向拼接

# ---------- 3. POS/现金贷：最近 12 期（DPD 均值/极值、未来分期数） ----------
sub = t["pos"][t["pos"]["MONTHS_BALANCE"] >= -12]
f = sub.groupby(KEY).agg({"SK_DPD": ["mean", "max"],
                          "CNT_INSTALMENT_FUTURE": ["mean"]})
f.columns = [f"pos_w12_{c}_{stat}" for c, stat in f.columns]
f = f.reset_index()
cnt = sub.groupby(KEY).size().rename("pos_w12_cnt").reset_index()
feats.append(f.merge(cnt, on=KEY, how="outer"))
print("pos_w12 完成")

# ---------- 4. 信用卡：最近 12 期（余额、取现、DPD） ----------
sub = t["card"][t["card"]["MONTHS_BALANCE"] >= -12]
f = sub.groupby(KEY).agg({"AMT_BALANCE": ["mean"],
                          "AMT_DRAWINGS_CURRENT": ["mean", "sum"],
                          "SK_DPD": ["max"]})
f.columns = [f"card_w12_{c}_{stat}" for c, stat in f.columns]
f = f.reset_index()
cnt = sub.groupby(KEY).size().rename("card_w12_cnt").reset_index()
feats.append(f.merge(cnt, on=KEY, how="outer"))
print("card_w12 完成")

# ---------- 5. 分期：最近一年（逾期天数、实付/应付比） ----------
inst = t["inst"].copy()
inst["late_days"] = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
inst["pay_ratio"] = inst["AMT_PAYMENT"] / inst["AMT_INSTALMENT"].replace(0, np.nan)  # 应付 0 置 NaN 防除零
sub = inst[inst["DAYS_INSTALMENT"] >= -365]
f = sub.groupby(KEY).agg({"late_days": ["mean", "max"], "pay_ratio": ["mean"]})
f.columns = [f"inst_w12_{c}_{stat}" for c, stat in f.columns]
f = f.reset_index()
cnt = sub.groupby(KEY).size().rename("inst_w12_cnt").reset_index()
feats.append(f.merge(cnt, on=KEY, how="outer"))
print("inst_w12 完成")

# ---------- 6. bureau：最近一年新增征信记录（活跃额度、逾期极值） ----------
bureau = t["bureau"].copy()
bureau["dpd"] = bureau["CREDIT_DAY_OVERDUE"]          # 历史最长逾期天数
sub = bureau[bureau["DAYS_CREDIT"] >= -365]
f = sub.groupby(KEY).agg({"AMT_CREDIT_SUM_DEBT": ["mean"],
                          "AMT_CREDIT_SUM": ["sum"],
                          "dpd": ["max"]})
f.columns = [f"bureau_w12_{c}_{stat}" for c, stat in f.columns]
f = f.reset_index()
cnt = sub.groupby(KEY).size().rename("bureau_w12_cnt").reset_index()
feats.append(f.merge(cnt, on=KEY, how="outer"))
print("bureau_w12 完成")

# ---------- 7. bureau_balance：最近 12 期（逾期状态月数） ----------
bb = t["bureau_bal"].copy()
bb["STATUS_num"] = pd.to_numeric(bb["STATUS"], errors="coerce")   # 'C'/'X' → NaN
bb["dpd_status"] = bb["STATUS_num"].fillna(0).clip(lower=0)       # C/X/0 → 0；1-5 = 逾期档位
w = bb[bb["MONTHS_BALANCE"] >= -12]
dpd = w.groupby("SK_ID_BUREAU")["dpd_status"].agg(["sum", "max"]).reset_index()
dpd.columns = ["SK_ID_BUREAU", "bb12_dpd_months", "bb12_dpd_max"]
bb_map = t["bureau"][["SK_ID_BUREAU", KEY]].drop_duplicates().merge(
    dpd, on="SK_ID_BUREAU", how="left")
feats.append(bb_map.groupby(KEY)[["bb12_dpd_months", "bb12_dpd_max"]].sum().reset_index())
print("bb12 完成")

# ---------- 8. prev：最近一年申请（拒绝率、申请金额） ----------
# 关键修正：NAME_CONTRACT_STATUS 真实取值是 'Refused'（Title Case），
# 早期误写 'REFUSED' 导致拒绝率特征恒为 0（死特征）——已修正
prev["rejected"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
sub = prev[prev["DAYS_DECISION"] >= -365]
f = sub.groupby(KEY).agg({"rejected": ["mean"], "AMT_APPLICATION": ["mean"]})
f.columns = [f"prev_w12_{c}_{stat}" for c, stat in f.columns]
f = f.reset_index()
cnt = sub.groupby(KEY).size().rename("prev_w12_cnt").reset_index()
feats.append(f.merge(cnt, on=KEY, how="outer"))
print("prev_w12 完成")

# ---------- 9. 横向拼接所有窗口特征，再左连接回宽表 ----------
win = feats[0]
for f in feats[1:]:
    win = win.merge(f, on=KEY, how="outer")     # outer：从没在窗口内出现过的申请人也要保留（全 NaN）
print(f"窗口特征: {win.shape[1] - 1} 个")

wide = wide.merge(win, on=KEY, how="left")
assert len(wide) == 307511, "join 后行数变化，检查键重复"

# ---------- 10. 落盘 ----------
out_path = os.path.join(OUT_DIR, "wide_table_v2.csv")
wide.to_csv(out_path, index=False)
print(f"宽表 v2 完成: {wide.shape[0]:,} 行 x {wide.shape[1]} 列 -> {out_path}")
