# -*- coding: utf-8 -*-
"""特征构造与清洗口径。

数据审计关键点（详见 out/01_数据勘探.json）：
- 无任何日期时间轴：disbursed_date 恒为 2019，无法做时间切分或真实滚动率；
- credit_score / credit_history / average_age 的 0 是「无征信记录」占位值，需显式标记；
- Credit_level = -1 表示未评级，不能当数值大小使用；
- main_account_tenure / sub_account_tenure 的取值形态与字段说明（还款期数）不符；
  outstanding_disburse_ratio / disburse_to_sactioned_ratio 虽与说明公式基本一致但两位小数舍入且分母 0/1e9 有哨兵，
  active_to_inactive_act_ratio 与说明公式不一致；均不直接进入模型，改用基础字段自算；
- main + sub = total 对授信/放款/未结清/逾期/笔数/月供成立，但 total_inactive_loan_no 不成立，
  因此非活跃笔数按主+子账户自算；
- 存在少量负未结清额（409 行）与 1e9 哨兵值（1 行），做显式标记并裁剪比率。
"""
import numpy as np
import pandas as pd

ID_COLS = ["customer_id", "branch_id", "supplier_id", "employee_code_id"]
CONSTANT_COLS = ["mobileno_flag", "idcard_flag", "disbursed_date"]
SUSPECT_COLS = [
    "main_account_tenure", "sub_account_tenure",
    "outstanding_disburse_ratio", "disburse_to_sactioned_ratio",
    "active_to_inactive_act_ratio", "ltv",
]
CAT_COLS = ["area_id", "employment_type", "manufacturer_id"]

FEATURES_ASSET = [
    "disbursed_amount_log", "asset_cost_log", "ltv", "sanction_to_asset",
    "monthly_payment_log", "monthly_payment_burden",
    "total_loan_no", "main_loan_no", "has_sub_account", "active_no", "inactive_no",
    "active_share", "age", "employment_type", "Driving_flag", "passport_flag",
    "area_id", "manufacturer_id",
]
FEATURES_CREDIT = [
    "has_credit_record", "credit_score_clean", "credit_history_clean",
    "average_age_clean", "credit_level_clean", "unrated",
    "enquirie_no", "enquiry_per_loan",
    "recent_new_loan_no", "recent_new_per_loan",
]
FEATURES_BEHAVIOR = [
    "utilization", "outstanding_to_asset", "disbursed_to_sanction",
    "total_overdue_no", "has_overdue", "overdue_per_loan",
    "main_overdue_no", "sub_overdue_no",
    "recent_defaulted_no", "has_recent_default",
    "negative_outstanding",
]
OVERDUE_FIELDS = [
    "total_overdue_no", "has_overdue", "overdue_per_loan",
    "main_overdue_no", "sub_overdue_no",
    "recent_defaulted_no", "has_recent_default",
]
ABLATION = {
    "A_资产与申请": FEATURES_ASSET,
    "B_加征信历史": FEATURES_ASSET + FEATURES_CREDIT,
    "C_加额度使用": FEATURES_ASSET + FEATURES_CREDIT + [
        "utilization", "outstanding_to_asset", "disbursed_to_sanction"],
    "D_全量主模型": FEATURES_ASSET + FEATURES_CREDIT + FEATURES_BEHAVIOR,
    "E_剔除逾期历史": [c for c in FEATURES_ASSET + FEATURES_CREDIT + FEATURES_BEHAVIOR
                       if c not in OVERDUE_FIELDS],
}
MAIN_FEATURES = ABLATION["D_全量主模型"]


def _safe_ratio(num, den, upper=None):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.asarray(num, dtype="float64") / np.asarray(den, dtype="float64")
    r = np.where(np.asarray(den) > 0, r, np.nan)
    if upper is not None:
        r = np.clip(r, 0, upper)
    return r


def build_features(df):
    """原始表 → 建模宽表（含显式占位/异常标记与自算比率）。"""
    f = pd.DataFrame(index=df.index)
    f["customer_id"] = df["customer_id"].to_numpy()
    f["branch_id"] = df["branch_id"].to_numpy()
    f["supplier_id"] = df["supplier_id"].to_numpy()
    f["manufacturer_id"] = df["manufacturer_id"].to_numpy()
    f["area_id"] = df["area_id"].to_numpy()
    f["employee_code_id"] = df["employee_code_id"].to_numpy()
    f["loan_default"] = df["loan_default"].astype("int8").to_numpy()

    # --- 资产与申请 ---
    f["disbursed_amount"] = df["disbursed_amount"].astype("float64")
    f["asset_cost"] = df["asset_cost"].astype("float64")
    f["disbursed_amount_log"] = np.log1p(df["disbursed_amount"].clip(lower=0))
    f["asset_cost_log"] = np.log1p(df["asset_cost"].clip(lower=0))
    f["ltv"] = df["loan_to_asset_ratio"].astype("float64")
    f["sanction_to_asset"] = _safe_ratio(df["total_sanction_loan"], df["asset_cost"], upper=5.0)
    f["monthly_payment_log"] = np.log1p(df["total_monthly_payment"].clip(lower=0))
    f["monthly_payment_burden"] = _safe_ratio(df["total_monthly_payment"], df["total_disbursed_loan"], upper=5.0)
    f["total_loan_no"] = df["total_account_loan_no"].astype("float64")
    f["main_loan_no"] = df["main_account_loan_no"].astype("float64")
    f["has_sub_account"] = (df["sub_account_loan_no"] > 0).astype("int8")
    f["active_no"] = (df["main_account_active_loan_no"] + df["sub_account_active_loan_no"]).astype("float64")
    f["inactive_no"] = (df["main_account_inactive_loan_no"] + df["sub_account_inactive_loan_no"]).astype("float64")
    f["active_share"] = _safe_ratio(f["active_no"], f["total_loan_no"], upper=5.0)
    f["age"] = df["age"].astype("float64")
    f["employment_type"] = df["employment_type"].astype("int64")
    f["Driving_flag"] = df["Driving_flag"].astype("int8")
    f["passport_flag"] = df["passport_flag"].astype("int8")

    # --- 征信与历史（0 作为无记录占位） ---
    f["has_credit_record"] = ((df["credit_score"] > 0) | (df["credit_history"] > 0)).astype("int8")
    f["credit_score_clean"] = df["credit_score"].replace(0, np.nan).astype("float64")
    f["credit_history_clean"] = df["credit_history"].replace(0, np.nan).astype("float64")
    f["average_age_clean"] = df["average_age"].replace(0, np.nan).astype("float64")
    f["unrated"] = (df["Credit_level"] == -1).astype("int8")
    f["credit_level_clean"] = df["Credit_level"].replace(-1, np.nan).astype("float64")
    f["enquirie_no"] = df["enquirie_no"].astype("float64")
    f["enquiry_per_loan"] = _safe_ratio(df["enquirie_no"], df["total_account_loan_no"], upper=50.0)
    f["recent_new_loan_no"] = df["last_six_month_new_loan_no"].astype("float64")
    f["recent_new_per_loan"] = _safe_ratio(
        df["last_six_month_new_loan_no"], df["total_account_loan_no"], upper=50.0)
    f["recent_defaulted_no"] = df["last_six_month_defaulted_no"].astype("float64")
    f["has_recent_default"] = (df["last_six_month_defaulted_no"] > 0).astype("int8")

    # --- 额度使用与逾期结构 ---
    f["negative_outstanding"] = (df["total_outstanding_loan"] < 0).astype("int8")
    outstanding_clean = df["total_outstanding_loan"].clip(lower=0)
    f["utilization"] = _safe_ratio(outstanding_clean, df["total_disbursed_loan"], upper=5.0)
    f["outstanding_to_asset"] = _safe_ratio(outstanding_clean, df["asset_cost"], upper=5.0)
    f["disbursed_to_sanction"] = _safe_ratio(df["total_disbursed_loan"], df["total_sanction_loan"], upper=5.0)
    f["total_overdue_no"] = df["total_overdue_no"].astype("float64")
    f["has_overdue"] = (df["total_overdue_no"] > 0).astype("int8")
    f["overdue_per_loan"] = _safe_ratio(df["total_overdue_no"], df["total_account_loan_no"], upper=50.0)
    f["main_overdue_no"] = df["main_account_overdue_no"].astype("float64")
    f["sub_overdue_no"] = df["sub_account_overdue_no"].astype("float64")

    meta = {
        "rows": int(len(f)),
        "dropped_columns": {
            "customer_id": "唯一标识，不进特征",
            "branch_id / supplier_id / employee_code_id": "高基数机构/员工标识，主模型不用；仅做业务离散度审计",
            "mobileno_flag / idcard_flag": "常量列（全 1），无区分度",
            "disbursed_date": "常量列（恒为 2019），无时间轴，不做特征",
            "main_account_tenure / sub_account_tenure": "取值形态为金额且与字段说明（还款期数）不符，含 1e9 哨兵，弃用",
            "outstanding_disburse_ratio / disburse_to_sactioned_ratio": "与说明公式基本一致（两位小数舍入），但分母为 0 时多为 1.0 或哨兵、1e9 授信行异常，弃用，改用基础字段自算",
            "active_to_inactive_act_ratio": "与字段说明公式不一致（一致率约 11%），弃用，改用主+子活跃/非活跃笔数自算",
            "ltv": "与 loan_to_asset_ratio 高度同源（相差约 2.3pp，疑似含其他费用），仅保留 loan_to_asset_ratio 作为 LTV 代理",
            "total_* 汇总列（除 total_account_loan_no 等已用列外）": "与主+子账户严格可加，避免完全共线，模型用分解字段与自算比率",
        },
        "derived_features": {
            "disbursed_amount_log / asset_cost_log / monthly_payment_log": "log1p",
            "ltv": "loan_to_asset_ratio（= disbursed_amount/asset_cost，实测一致率 100%）",
            "sanction_to_asset": "total_sanction_loan / asset_cost，截断 5",
            "monthly_payment_burden": "total_monthly_payment / total_disbursed_loan，截断 5",
            "active_no / inactive_no": "主账户+子账户活跃/非活跃笔数（不用不一致的 total_inactive_loan_no）",
            "active_share": "active_no / total_account_loan_no",
            "has_credit_record": "credit_score>0 或 credit_history>0",
            "credit_score_clean / credit_history_clean / average_age_clean": "0 视为无记录置 NaN，模型按缺失处理",
            "unrated / credit_level_clean": "Credit_level==-1 置缺失并单独标记；1-13 保留为有序等级",
            "enquiry_per_loan / recent_new_per_loan / overdue_per_loan": "对应计数 / total_account_loan_no，截断",
            "utilization": "clip(total_outstanding_loan,0) / total_disbursed_loan，截断 5；负未结清单列标记",
            "outstanding_to_asset": "clip(total_outstanding_loan,0) / asset_cost，截断 5",
            "disbursed_to_sanction": "total_disbursed_loan / total_sanction_loan，截断 5",
        },
        "feature_sets": {k: v for k, v in ABLATION.items()},
        "categorical_columns": CAT_COLS,
        "leakage_notes": [
            "无日期时间轴，无法做时间外验证；5 折分层交叉验证 OOF 为唯一评估协议",
            "total_overdue_no / last_six_month_defaulted_no 与标签存在行为相关性但不完全重合（一致率约 76%-78%）；可能与目标同期观测，单独设 E 组做剔除稳健性",
            "customer_id/branch_id/supplier_id/employee_code_id 不进主模型，避免高基数过拟合与标识泄漏",
        ],
    }
    return f, meta
