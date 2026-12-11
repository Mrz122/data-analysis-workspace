# -*- coding: utf-8 -*-
# =============================================================================
# 00 数据清洗：先审计拿证据，再按证据定规则，每条规则报告命中规模
#
# 为什么单独成一个阶段：此前的"清洗"只有两件事（DAYS_EMPLOYED=365243 → NaN、
# object 转 category），明细表的哨兵值、占位类别、极端值、高缺失列从未系统查过。
# 清洗的正确姿势是：先出审计报告 → 按证据定规则 → 量化命中规模，而不是"感觉脏就洗"。
#
# 【审阅版说明】原件（..\..\算法研究\03_复现_HomeCredit\00_data_cleaning.py）
# 用函数 + 命令行参数组织；本审阅版把逻辑展开成从上到下的直线代码，方便逐行阅读，
# 两版逻辑一致。副本目录下没有 data 文件夹，本文件按"读"设计，不按"跑"设计。
# =============================================================================
import os

import numpy as np
import pandas as pd

# ---------- 0. 路径与常量 ----------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")      # 原件目录下才有 data（3.5GB 原始 CSV）
OUT_DIR = os.path.join(HERE, "output")

SENTINEL = 365243   # 哨兵值：365243 天 ≈ 1000 年，数据方用它标记"不适用"（如无业/退休）

# R1 白名单：只在这些业务时间列上做哨兵→NaN；SK_ID_* / TARGET 一律不碰
PREV_SENTINEL_COLS = ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE",
                      "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE",
                      "DAYS_TERMINATION"]
APP_SENTINEL_COLS = ["DAYS_EMPLOYED"]

# R2 占位类别 → NaN（业务上等同缺失）
PLACEHOLDER = {"CODE_GENDER": ["XNA"], "NAME_FAMILY_STATUS": ["Unknown"]}

HIGH_MISS_THRESH = 0.50   # R3 高缺失判定线

# ---------- 1. 读入 7 张原始表 ----------
FILES = {"app":   "application_train.csv",     # 主表：一行 = 一个申请人
         "bureau":    "bureau.csv",            # 征信局历史贷款
         "bureau_bal": "bureau_balance.csv",   # 征信局月度余额
         "prev":  "previous_application.csv",  # 历史申请记录
         "pos":   "POS_CASH_balance.csv",      # POS/现金贷月度余额
         "card":  "credit_card_balance.csv",   # 信用卡月度余额
         "inst":  "installments_payments.csv"} # 分期还款流水

tables = {}
for k, fname in FILES.items():
    tables[k] = pd.read_csv(os.path.join(DATA_DIR, fname))
    print(f"已读入 {k}: {tables[k].shape[0]:,} 行 x {tables[k].shape[1]} 列")

# ---------- 2. 质量审计（先看清数据脏在哪，再决定怎么洗） ----------
lines = ["# 原始数据质量审计（7 张表）", ""]

for k, df in tables.items():
    lines.append(f"== {k}: {df.shape[0]:,} 行 x {df.shape[1]} 列 ==")

    # 2.1 主键唯一性 + 完全重复行
    if "SK_ID_CURR" in df.columns:
        lines.append(f"   SK_ID_CURR 唯一值 {df.SK_ID_CURR.nunique():,}; "
                     f"完全重复行 {int(df.duplicated().sum()):,}")

    # 2.2 哨兵值扫描：只扫业务数值列（排除 SK_ID_* 和 TARGET）
    biz_cols = []
    for c in df.select_dtypes(include=[np.number]).columns:
        if not c.startswith("SK_ID_") and c != "TARGET":
            biz_cols.append(c)
    hits = []
    for c in biz_cols:
        n = int((df[c] == SENTINEL).sum())
        if n > 0:
            hits.append((c, n))
    lines.append(f"   业务字段中哨兵值 {SENTINEL}: {hits if hits else '无'}")

    # 2.3 关键陷阱：ID 列里也可能"恰好等于 365243"——那是真实用户 ID，绝不能清
    id_hits = []
    for c in df.columns:
        if c.startswith("SK_ID_") and (df[c] == SENTINEL).any():
            id_hits.append((c, int((df[c] == SENTINEL).sum())))
    if id_hits:
        lines.append(f"   ⚠ ID 列也存在该数值（真实 ID，不可清洗）: {id_hits}")

    # 2.4 缺失率分布
    hi = df.isna().mean()
    lines.append(f"   缺失率>50% 的列数 {int((hi > HIGH_MISS_THRESH).sum())}"
                 f"（最高 {hi.max():.1%}）")
    lines.append("")

# 2.5 主表专项：逻辑一致性检查（跨列相互验证，找"不可能同时成立"的取值）
app = tables["app"]
lines.append("== 主表逻辑一致性 ==")
lines.append(f"   TARGET 缺失 {int(app.TARGET.isna().sum())}, 违约率 {app.TARGET.mean():.4%}")
lines.append(f"   CNT_CHILDREN > CNT_FAM_MEMBERS: "
             f"{int((app.CNT_CHILDREN > app.CNT_FAM_MEMBERS).sum())}")
lines.append(f"   DAYS_BIRTH > 0: {int((app.DAYS_BIRTH > 0).sum())}; "
             f"年龄<18岁: {int((app.DAYS_BIRTH > -365 * 18).sum())}")
lines.append(f"   DAYS_EMPLOYED > 0 且非哨兵: "
             f"{int(((app.DAYS_EMPLOYED > 0) & (app.DAYS_EMPLOYED != SENTINEL)).sum())}")
lines.append(f"   DAYS_LAST_PHONE_CHANGE > 0: {int((app.DAYS_LAST_PHONE_CHANGE > 0).sum())}")
lines.append(f"   AMT_ANNUITY > AMT_CREDIT: {int((app.AMT_ANNUITY > app.AMT_CREDIT).sum())}")
# 授信额>商品价不是错误：授信 = 商品价 + 利息费用，属业务常态，不能当脏数据清掉
lines.append(f"   AMT_CREDIT > AMT_GOODS_PRICE: "
             f"{int((app.AMT_CREDIT > app.AMT_GOODS_PRICE).sum())} / 有值 "
             f"{int(app.AMT_GOODS_PRICE.notna().sum())}  ← 非错误：授信含息费，属业务常态")

# 2.6 占位类别扫描（XNA / Unknown / NaN）
lines.append("   非法占位类别:")
for c in ["CODE_GENDER", "NAME_FAMILY_STATUS", "NAME_INCOME_TYPE",
          "ORGANIZATION_TYPE", "NAME_EDUCATION_TYPE", "NAME_TYPE_SUITE"]:
    if c in app.columns:
        vc = app[c].value_counts(dropna=False)
        odd = {}
        for k, v in vc.items():
            if (isinstance(k, str) and k in ("XNA", "Unknown")) or pd.isna(k):
                odd[str(k)] = int(v)
        lines.append(f"     {c}: {odd}")

# 2.7 极端值登记（只记录，不做处理决策）
lines.append("   极端值（不截断，仅登记）:")
for c in ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]:
    lines.append(f"     {c}: min={app[c].min():,.0f} max={app[c].max():,.0f} "
                 f"p99.99={app[c].quantile(0.9999):,.0f}")

# 审计报告落盘
os.makedirs(OUT_DIR, exist_ok=True)
report_path = os.path.join(OUT_DIR, "data_quality_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
print(f"\n-> 审计报告已保存: {report_path}")

# ---------- 3. 清洗规则（按审计证据逐条执行，边做边报数） ----------

# R1a 主表哨兵 → NaN：DAYS_EMPLOYED=365243 即"无业/退休"
# 同时加一列 ANOM 标记（0/1），把"这人没工作"这个信息本身留给模型用
hit = int((app["DAYS_EMPLOYED"] == SENTINEL).sum())
if hit > 0:
    if "DAYS_EMPLOYED_ANOM" not in app.columns:      # 防重复运行时覆盖
        app["DAYS_EMPLOYED_ANOM"] = (app["DAYS_EMPLOYED"] == SENTINEL).astype(int)
    app.loc[app["DAYS_EMPLOYED"] == SENTINEL, "DAYS_EMPLOYED"] = np.nan
print(f"\n[R1] 主表 DAYS_EMPLOYED 哨兵→NaN: {hit:,} 格（另留 ANOM 标记列）")

# R1b prev 表 5 个 DAYS_* 字段 → NaN（历史申请的各时间节点，对未发生节点填了哨兵）
prev = tables["prev"]
total = 0
for c in PREV_SENTINEL_COLS:
    if c in prev.columns:
        n = int((prev[c] == SENTINEL).sum())
        prev.loc[prev[c] == SENTINEL, c] = np.nan
        total += n
print(f"[R1] prev 5 个 DAYS_* 哨兵→NaN: {total:,} 格（合计约 156 万格）")

# R2 占位类别 → NaN。
# 注意：ORGANIZATION_TYPE 的 XNA（55,374 行，18%）故意保留为独立类别——
# 它本身就是"无法归类"的信号，GBDT 下独立类别与 NaN 近乎等价，转 NaN 无改进
for c, vals in PLACEHOLDER.items():
    n = int(app[c].isin(vals).sum())
    app.loc[app[c].isin(vals), c] = np.nan
    print(f"[R2] {c} 占位类别{vals}→NaN: {n} 格")

# R3 高缺失列：只登记、不删除。
# 理由：LightGBM 原生处理 NaN 且缺失本身带信息；删不删必须单独跑同口径 CV 验证
hi = app.isna().mean()
hi_cols = [c for c in hi.index if hi[c] > HIGH_MISS_THRESH]
print(f"[R3] 主表 >50% 缺失列 {len(hi_cols)} 列（保留，仅登记）")

# R4 极端值：不截断。
# 理由：GBDT 按排序找分裂点，单点极值不构成危害，截断反而丢信息
n_extreme = int((app["AMT_INCOME_TOTAL"] > 1e7).sum())
print(f"[R4] AMT_INCOME_TOTAL 超过 1000 万的 {n_extreme} 行（保留，仅登记）")

print("\n清洗阶段完成。故意不洗的 4 处（防误杀）：")
print("  1) AMT_CREDIT > AMT_GOODS_PRICE（授信含息费，业务常态）")
print("  2) ORGANIZATION_TYPE='XNA'（'无法归类'本身是信号）")
print("  3) 极端值不截断（GBDT 只关心排序）")
print("  4) ID 列中恰好等于 365243 的取值（真实用户 ID）")
