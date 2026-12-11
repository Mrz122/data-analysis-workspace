# -*- coding: utf-8 -*-
# =============================================================================
# 01 EDA + 7 表整合：读原始数据 → 清洗 → 数据摸底 → 聚合成 138 维建模宽表
#
# 宽表 = 一行一个申请人（307,511 行），把分散在 7 张表的信用历史聚成特征列。
# 产出：output/wide_table.csv（建模宽表）+ output/eda_report.txt（EDA 摘要）
#
# 【审阅版说明】原件用函数 + 命令行参数组织，并 import 00 号脚本的清洗函数；
# 本审阅版展开为直线代码、清洗规则就地内联（与 00 号脚本完全同一套规则），
# 方便逐行阅读。副本目录下没有 data 文件夹，按"读"设计，不按"跑"设计。
# =============================================================================
import os

import numpy as np
import pandas as pd

# ---------- 0. 常量与路径 ----------
TARGET = "TARGET"     # 目标列：1=违约 0=正常
KEY = "SK_ID_CURR"    # 全表关联主键：一行 = 一个申请人
SENTINEL = 365243     # 哨兵值：365243 天 ≈ 1000 年，数据方用它标记"不适用"

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "output")

# ---------- 1. 读入 7 张原始表 ----------
FILES = {"app":   "application_train.csv",     # 主表：一行 = 一个申请人
         "bureau":    "bureau.csv",            # 征信局历史贷款
         "bureau_bal": "bureau_balance.csv",   # 征信局月度状态
         "prev":  "previous_application.csv",  # 历史申请记录
         "pos":   "POS_CASH_balance.csv",      # POS/现金贷月度余额
         "card":  "credit_card_balance.csv",   # 信用卡月度余额
         "inst":  "installments_payments.csv"} # 分期还款流水

tables = {}
for k, fname in FILES.items():
    tables[k] = pd.read_csv(os.path.join(DATA_DIR, fname))
    print(f"已读入 {k}: {tables[k].shape[0]:,} 行")

# ---------- 2. 清洗（与 00 号脚本同一套规则，就地执行；R3/R4 仅登记不改数据） ----------
# R1a 主表哨兵 → NaN，并留 ANOM 标记列，把"这人无业/退休"的信息留给模型
app = tables["app"]
hit_app = int((app["DAYS_EMPLOYED"] == SENTINEL).sum())
if "DAYS_EMPLOYED_ANOM" not in app.columns:          # 防重复运行覆盖
    app["DAYS_EMPLOYED_ANOM"] = (app["DAYS_EMPLOYED"] == SENTINEL).astype(int)
app.loc[app["DAYS_EMPLOYED"] == SENTINEL, "DAYS_EMPLOYED"] = np.nan

# R1b prev 表 5 个 DAYS_* 字段哨兵 → NaN（历史申请中未发生的节点填了哨兵）
prev = tables["prev"]
n_sent = 0
for c in ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE",
          "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
    n_sent += int((prev[c] == SENTINEL).sum())
    prev.loc[prev[c] == SENTINEL, c] = np.nan
print(f"[清洗] 哨兵值→NaN 共 {hit_app + n_sent:,} 格（主表 {hit_app:,} + prev {n_sent:,}）")

# R2 占位类别 → NaN（ORGANIZATION_TYPE 的 XNA 故意保留，理由见 00 号脚本）
for c, vals in {"CODE_GENDER": ["XNA"], "NAME_FAMILY_STATUS": ["Unknown"]}.items():
    app.loc[app[c].isin(vals), c] = np.nan
print("[清洗] 占位类别 XNA / Unknown → NaN")

# ---------- 3. EDA：数据摸底（评审讲"数据理解"就靠这份） ----------
lines = [f"主表形状: {app.shape[0]:,} 行 x {app.shape[1]} 列"]
ratio = app[TARGET].value_counts(normalize=True)
lines.append(f"违约率: {ratio.get(1, 0):.2%}（类别不平衡基准）")
miss = app.isna().mean().sort_values(ascending=False)
lines.append("缺失率 Top10:\n" + miss.head(10).to_string())
bureau = tables["bureau"]
lines.append(f"bureau 表: {bureau.shape[0]:,} 行, 每用户平均 "
             f"{bureau.shape[0] / app[KEY].nunique():.1f} 条征信记录")
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "eda_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n\n".join(lines))
print("\n".join(lines))

# ---------- 4. 逐表聚合：明细 → 每申请人一行 ----------
# 通用套路：groupby(KEY).agg(统计) → 列名打上表前缀 → reset_index
# 之后全部按 KEY 左连接回主表，任何行数变化都会被 assert 拦下

# 4.1 bureau（征信局历史贷款）：历史逾期极值 / 额度统计
bureau_feat = bureau.groupby(KEY).agg(
    {"CREDIT_DAY_OVERDUE": ["max"],
     "AMT_CREDIT_SUM": ["mean", "sum"],
     "AMT_CREDIT_SUM_DEBT": ["mean"],
     "AMT_CREDIT_MAX_OVERDUE": ["max"]})
bureau_feat.columns = [f"bureau_{c}_{stat}" for c, stat in bureau_feat.columns]
bureau_feat = bureau_feat.reset_index()

# 4.2 bureau 申请笔数
bureau_cnt = bureau.groupby(KEY).size().rename("bureau_loan_cnt").reset_index()

# 4.3 bureau_balance（月度状态）：存在逾期状态(1-5)的记录数 —— 信用历史质量信号
bb = tables["bureau_bal"]
bb_dpd = (bb["STATUS"].isin(["1", "2", "3", "4", "5"])
          .groupby(bb["SK_ID_BUREAU"]).sum().rename("bb_dpd_cnt"))
bb_map = bureau[["SK_ID_BUREAU", KEY]].drop_duplicates().merge(
    bb_dpd, on="SK_ID_BUREAU", how="left")
bb_feat = bb_map.groupby(KEY)["bb_dpd_cnt"].sum().rename("bureau_dpd_total").reset_index()

# 4.4 prev（历史申请）：被拒次数 / 历史申请金额
# 关键修正：NAME_CONTRACT_STATUS 真实取值是 Title Case（Accepted/Refused/...），
# 早期版本误写为全大写 'REFUSED'，导致 prev_rejected_cnt 恒为 0（死特征）——已修正
prev_cnt = (prev.assign(rejected=(prev["NAME_CONTRACT_STATUS"] == "Refused").astype(int))
            .groupby(KEY)["rejected"].sum().rename("prev_rejected_cnt").reset_index())
prev_amt = prev.groupby(KEY).agg({"AMT_APPLICATION": ["mean", "max"]})
prev_amt.columns = [f"prev_{c}_{stat}" for c, stat in prev_amt.columns]
prev_amt = prev_amt.reset_index()

# 4.5 inst（分期流水）：逾期天数 = 实际还款日 - 应还日（负值截为 0 表示没逾期）
inst = tables["inst"].copy()
inst["late_days"] = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
inst_feat = inst.groupby(KEY).agg({"late_days": ["max", "mean"], "AMT_PAYMENT": ["sum"]})
inst_feat.columns = [f"inst_{c}_{stat}" for c, stat in inst_feat.columns]
inst_feat = inst_feat.reset_index()

# 4.6 pos / card：逾期天数与余额
pos_feat = tables["pos"].groupby(KEY).agg({"SK_DPD": ["max", "mean"]})
pos_feat.columns = [f"pos_{c}_{stat}" for c, stat in pos_feat.columns]
pos_feat = pos_feat.reset_index()

card_feat = tables["card"].groupby(KEY).agg({"SK_DPD": ["max"], "AMT_BALANCE": ["mean"]})
card_feat.columns = [f"card_{c}_{stat}" for c, stat in card_feat.columns]
card_feat = card_feat.reset_index()

# ---------- 5. 左连接成宽表：主表为主，全部按 KEY 对齐 ----------
wide = app
for feat in [bureau_feat, bureau_cnt, bb_feat, prev_cnt, prev_amt,
             inst_feat, pos_feat, card_feat]:
    wide = wide.merge(feat, on=KEY, how="left")
    assert len(wide) == len(app), "join 后行数变化，检查键重复"   # 防主键重复导致行膨胀

# ---------- 6. 落盘 ----------
out_path = os.path.join(OUT_DIR, "wide_table.csv")
wide.to_csv(out_path, index=False)
print(f"\n宽表完成: {wide.shape[0]:,} 行 x {wide.shape[1]} 列 -> {out_path}")
