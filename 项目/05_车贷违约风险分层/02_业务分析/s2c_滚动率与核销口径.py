# -*- coding: utf-8 -*-
"""S2c 滚动率与核销额口径适用性：明确数据结构支撑什么、不支撑什么。

产出 out/04_滚动率与核销口径.json
说明：不构建伪滚动率迁移矩阵；只给出静态分布与所需字段清单。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT  # noqa: E402
from data import load_raw  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
df = load_raw()
y = df["loan_default"]
base = float(y.mean())

# 静态逾期笔数分布（不是滚动率）
ov = df["total_overdue_no"].clip(upper=5)
g = df.assign(_b=ov.astype(str)).groupby("_b")["loan_default"].agg(["count", "sum", "mean"]).reset_index()
static_buckets = [{
    "total_overdue_no_clipped_5": r["_b"], "rows": int(r["count"]),
    "row_share": round(float(r["count"] / len(df)), 4),
    "positives": int(r["sum"]),
    "default_rate": round(float(r["mean"]), 4),
    "lift": round(float(r["mean"] / base), 2),
} for _, r in g.iterrows()]

# 逾期笔数 > 放款笔数 等逻辑异常检查
bad_overdue = int((df["total_overdue_no"] > df["total_account_loan_no"]).sum())
loan_zero_with_overdue = int(((df["total_account_loan_no"] == 0) & (df["total_overdue_no"] > 0)).sum())

# 可用替代口径：静态风险阶梯（按当前逾期状态与 LTV 组合）
df["ld"] = np.where(df["loan_to_asset_ratio"] > 0.82, "高LTV(>0.82)", "中低LTV(≤0.82)")
df["ov_flag"] = np.where(df["total_overdue_no"] > 0, "有逾期记录", "无逾期记录")
cross = df.groupby(["ld", "ov_flag"])["loan_default"].agg(["count", "sum", "mean"]).reset_index()
static_matrix = [{
    "ltv_group": r["ld"], "overdue_flag": r["ov_flag"],
    "rows": int(r["count"]), "positives": int(r["sum"]),
    "default_rate": round(float(r["mean"]), 4),
    "lift": round(float(r["mean"] / base), 2),
} for _, r in cross.iterrows()]

rep = {
    "rolling_rate": {
        "applicable": False,
        "definition_required": "滚动率（roll rate / 状态迁移率）需要相邻两期（如 M0→M1、M1→M2）月末账户状态（正常/逾期 1-30/31-60/61-90/90+ 天/核销），按「上期状态 × 本期状态」计算迁移矩阵",
        "why_not_possible": [
            "disbursed_date 仅一个取值 2019（unique=1），没有月份/日期粒度，无法定义观察期与表现期",
            "没有申请日、首期还款日、月末 DPD 状态、还款计划或任何多期快照字段",
            "loan_default 只有一个最终二值标签，不能拆成「上期未逾期→本期逾期」等迁移计数",
        ],
        "required_fields_if_recomputed": [
            "account_id / loan_id + 观察月（yyyymm）", "月末 DPD 或逾期账龄桶（M0/M1/M2/M3+）",
            "余额、应还、实还、核销标记（charge_off_flag）", "至少连续 2 期快照才能算 M0→M1 等滚动率",
        ],
        "conclusion": "本数据不支持真实滚动率分析；不做任何伪迁移矩阵，改用静态截面分层替代并在报告明示",
    },
    "writeoff_amount": {
        "applicable": False,
        "why": "字段说明中只有 sanction_loan（授信/批准额度）、disbursed_loan（放款额）、outstanding_loan（未结清额），没有坏账核销额/核销笔数字段",
        "note": "不能把 sanction_loan 当『核销额』；若业务口头称『核销额』指坏账核销金额，本数据无法支持，需补充 charge_off_amount/charge_off_flag",
    },
    "static_alternatives": {
        "overdue_bucket_distribution": {
            "rows": static_buckets,
            "note": "按当前累计逾期笔数分档的静态违约率阶梯，只能说明逾期历史的关联强弱；不是滚动率，也不能推断「逾期 1 次下月变成逾期 2 次」的概率",
        },
        "ltv_x_overdue_static_matrix": {
            "rows": static_matrix,
            "note": "高/中低 LTV × 是否有逾期记录 的静态交叉分层",
        },
        "overdue_logic_checks": {
            "total_overdue_no_gt_total_account_loan_no": bad_overdue,
            "loan_count_zero_but_overdue_positive": loan_zero_with_overdue,
            "note": "少量逻辑矛盾，按原值保留并在特征中显式标记；不影响总体分层方向",
        },
    },
    "runtime_seconds": round(time.time() - t0, 1),
}
save_json(rep, OUT / "04_滚动率与核销口径.json")
print("saved 04_滚动率与核销口径.json in %.1fs" % (time.time() - t0))
print("static buckets", [(b["total_overdue_no_clipped_5"], b["default_rate"], b["rows"]) for b in static_buckets])
print("ltv x overdue", [(r["ltv_group"], r["overdue_flag"], r["default_rate"], r["rows"]) for r in static_matrix])
print("logic bad", bad_overdue, loan_zero_with_overdue)
