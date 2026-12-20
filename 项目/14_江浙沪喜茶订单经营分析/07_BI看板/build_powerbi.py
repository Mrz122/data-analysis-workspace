# -*- coding: utf-8 -*-
"""构建项目 14 的 Power BI PBIP 工程（语义模型 + 6 页 PBIR 报表）。

依赖：
- 已安装 pbi-cli（通过环境变量 PBI_CLI_EXE 指定可执行文件，或确保 pbi 在 PATH 中）；
- 已运行 01_数据准备/s1_质量门禁与数据契约.py 等前置脚本，生成 data/dwd_sales_line.parquet、out/lists/*.csv 与 out/01–05 JSON。

产物（均可由本脚本重建）：
- 07_BI看板/PowerBI/data/*.csv                  Power BI 导入用数据表（派生物，不入库）
- 07_BI看板/PowerBI/喜茶经营分析.SemanticModel/   TMDL 语义模型（星型模型 + DAX 度量值）
- 07_BI看板/PowerBI/喜茶经营分析.Report/         PBIR 6 页报表（由 pbi-cli 创建与绑定）
- 07_BI看板/PowerBI/喜茶经营分析.pbip            Power BI 项目入口
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
LISTS = OUT / "lists"
DATA = ROOT / "data"
PBI_DIR = Path(__file__).resolve().parent / "PowerBI"
MART = PBI_DIR / "data"
NAME = "喜茶经营分析"

NS = uuid.UUID("6f0c8f4e-4a6f-5a7a-9f55-2f7c1d3a0b11")


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def deterministic_uuid(key: str) -> str:
    return str(uuid.uuid5(NS, key))


def pbi_exe() -> str:
    candidates = [
        os.environ.get("PBI_CLI_EXE", "").strip(),
        shutil.which("pbi") or "",
        shutil.which("pbi.exe") or "",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise SystemExit(
        "未找到 pbi-cli 可执行文件。请先安装 pbi-cli，并设置环境变量 PBI_CLI_EXE 指向 pbi.exe。"
    )


PBI = pbi_exe()
REPORT_DIR = PBI_DIR / f"{NAME}.Report"


def run_pbi(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [PBI, *map(str, args)]
    proc = subprocess.run(
        cmd,
        cwd=str(PBI_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        sys.stderr.write("命令失败: " + " ".join(cmd) + "\n")
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError("pbi-cli 命令失败: " + " ".join(args[:4]))
    return proc


def esc_tmdl_name(name: str) -> str:
    return "'" + name.replace("'", "''") + "'"


# ---------------------------------------------------------------------------
# 1. 生成 Power BI 导入用数据表（全部为项目既有产物的派生宽表）
# ---------------------------------------------------------------------------

def build_mart() -> dict[str, pd.DataFrame]:
    MART.mkdir(parents=True, exist_ok=True)

    dwd = pd.read_parquet(DATA / "dwd_sales_line.parquet").copy()
    dwd["sale_date"] = pd.to_datetime(dwd["sale_date"]).dt.strftime("%Y-%m-%d")

    # FactSales：96,027 行销售记录，粒度=一条销售记录
    fact = pd.DataFrame({
        "sale_date": dwd["sale_date"],
        "store_name": dwd["store_name"].astype(str),
        "product_name": dwd["product_name"].astype(str),
        "channel": dwd["channel"].astype(str),
        "qty": dwd["qty"].astype(int),
        "amount": dwd["amount"].astype(float).round(2),
        "order_key": dwd["order_key"].astype(str),
        "store_date_key": dwd["store_name"].astype(str) + "|" + dwd["sale_date"].astype(str),
        "is_multi": dwd["is_multi"].astype(int),
        "hour": dwd["hour"].astype(int),
        "hour_label": dwd["hour"].astype(int).astype(str) + "时",
        "period": dwd["period"].astype(str),
        "period_order": dwd["period"].map({"凌晨": 1, "上午": 2, "午间": 3, "下午": 4, "晚间": 5, "深夜": 6}).fillna(99).astype(int),
    })

    # DimDate：365 天；保留月份/星期排序键与日类型
    dim_date = (
        dwd.groupby("sale_date", as_index=False)
        .agg({
            "month": "first",
            "month_num": "first",
            "weekday": "first",
            "weekday_name": "first",
            "is_weekend": "first",
            "day_type": "first",
            "is_holiday": "first",
            "is_makeup": "first",
        })
        .sort_values("sale_date")
        .reset_index(drop=True)
    )
    dim_date["year"] = dim_date["sale_date"].str[:4].astype(int)
    dim_date["day_type_order"] = dim_date["day_type"].map({"普通工作日": 1, "普通周末": 2, "法定节假日": 3, "调休上班": 4}).fillna(99).astype(int)
    for c in ["month_num", "weekday", "is_weekend", "is_holiday", "is_makeup", "year"]:
        dim_date[c] = dim_date[c].astype(int)
    dim_date = dim_date[[
        "sale_date", "year", "month", "month_num", "weekday", "weekday_name",
        "is_weekend", "day_type", "day_type_order", "is_holiday", "is_makeup",
    ]]

    # DimProduct：24 个产品，合并 ABC / 象限 / 低样本标记
    prod = pd.read_csv(LISTS / "一维_产品.csv")
    dim_product = pd.DataFrame({
        "product_name": prod["product_name"].astype(str),
        "amount": prod["amount"].astype(float).round(2),
        "qty": prod["qty"].astype(int),
        "records": prod["records"].astype(int),
        "unit_price": prod["unit_price"].astype(float).round(2),
        "amount_share": prod["amount_share"].astype(float),
        "cum_amount_share": prod["cum_amount_share"].astype(float),
        "store_coverage_rate": prod["store_coverage_rate"].astype(float),
        "stores_valid": prod["stores_valid"].astype(int),
        "rank_amount": prod["rank_amount"].astype(int),
        "is_low_sample": prod["is_low_sample"].astype(int),
        "sample_label": np.where(prod["is_low_sample"].astype(bool), "低样本", "常规"),
        "abc_main": prod["abc_main"].astype(str),
        "abc_sens": prod["abc_sens"].astype(str),
        "quadrant": prod["quadrant"].astype(str),
        "coverage_quadrant": prod["coverage_quadrant"].astype(str),
    })

    # DimStore：82 家门店 = 覆盖表 + 门店效率（有效门店）+ RFM 代理 + K-Means 画像
    cov = pd.read_csv(LISTS / "门店覆盖表.csv")
    eff = pd.read_csv(LISTS / "一维_门店效率.csv")
    rfm = pd.read_csv(LISTS / "门店RFM代理分层.csv")
    cluster = pd.read_csv(LISTS / "门店画像聚类.csv")
    dim_store = cov[[
        "store_name", "province", "city", "district", "records", "qty",
        "amount", "active_days", "is_valid_store",
    ]].copy()
    dim_store = dim_store.merge(
        eff[[
            "store_name", "product_width", "avg_daily_amount",
            "channel_entropy_norm", "weekend_amount_share", "monthly_cv",
            "rank_avg_daily_amount", "quadrant",
        ]],
        on="store_name", how="left",
    )
    dim_store = dim_store.merge(
        rfm[["store_name", "r_score", "f_score", "m_score", "rfm_sum", "segment"]],
        on="store_name", how="left",
    )
    dim_store = dim_store.merge(
        cluster[["store_name", "cluster_name"]], on="store_name", how="left",
    )
    dim_store["is_valid_store"] = dim_store["is_valid_store"].astype(int)
    dim_store["sample_label"] = np.where(dim_store["is_valid_store"] == 1, "有效", "观察")
    fallback_daily = (dim_store["amount"] / dim_store["active_days"]).round(2)
    dim_store["avg_daily_amount"] = dim_store["avg_daily_amount"].fillna(fallback_daily).round(2)
    for c in ["product_width", "channel_entropy_norm", "weekend_amount_share",
              "monthly_cv", "rank_avg_daily_amount"]:
        dim_store[c] = pd.to_numeric(dim_store[c], errors="coerce").fillna(0)
    for c in ["r_score", "f_score", "m_score", "rfm_sum"]:
        dim_store[c] = pd.to_numeric(dim_store[c], errors="coerce").fillna(-1).astype(int)
    for c in ["quadrant", "segment", "cluster_name"]:
        dim_store[c] = dim_store[c].fillna("").astype(str)
    dim_store = dim_store.rename(columns={
        "records": "store_records",
        "qty": "store_qty",
        "amount": "store_amount",
        "active_days": "annual_active_days",
        "avg_daily_amount": "store_avg_daily_amount",
        "quadrant": "store_quadrant",
        "segment": "rfm_segment",
    })
    dim_store = dim_store[[
        "store_name", "province", "city", "district", "is_valid_store", "sample_label",
        "store_amount", "store_records", "store_qty", "annual_active_days",
        "store_avg_daily_amount", "product_width", "channel_entropy_norm",
        "weekend_amount_share", "monthly_cv", "rank_avg_daily_amount", "store_quadrant",
        "r_score", "f_score", "m_score", "rfm_sum", "rfm_segment", "cluster_name",
    ]]

    # DimChannel：5 个渠道 + 评分卡（熵权 / CRITIC / 等权 / Bootstrap 名次）
    ch = pd.read_csv(LISTS / "一维_渠道.csv")
    sc = pd.read_csv(LISTS / "渠道评分卡.csv")
    dim_channel = ch[[
        "channel", "amount", "records", "amount_share", "unit_price",
        "monthly_cv", "product_entropy_norm", "multi_record_share",
        "peak_period", "product_count", "store_count", "valid_store_count",
    ]].merge(sc, on="channel", how="left")
    dim_channel["channel_rank"] = dim_channel["amount"].rank(ascending=False, method="min").astype(int)
    tier_map = {"美团": "第一梯队", "饿了么": "第一梯队", "京东": "第二梯队", "堂食": "第二梯队", "小程序": "第三梯队"}
    dim_channel["tier"] = dim_channel["channel"].map(tier_map).fillna("未分档")
    dim_channel = dim_channel.rename(columns={"amount": "channel_amount", "records": "channel_records"})

    # 节假日节中窗口指数
    d3 = json.loads((OUT / "03_总览与一二级聚合.json").read_text(encoding="utf-8"))
    blocks = d3["time"]["holiday"]["blocks"]
    holiday_rows = []
    for i, b in enumerate(blocks, 1):
        mid = b["mid"]
        holiday_rows.append({
            "holiday_order": i,
            "holiday": b["name"],
            "avg_daily_amount": mid["avg_daily_amount"],
            "expected_amount": mid["expected_weekday_matched_amount"],
            "index_matched": mid["index_weekday_matched"],
            "index_unmatched": mid["index_vs_normal"],
        })
    holiday_mid = pd.DataFrame(holiday_rows)

    # 质量与对账摘要
    d1 = json.loads((OUT / "01_数据质量与数据契约.json").read_text(encoding="utf-8"))
    d2 = json.loads((OUT / "02_SQL对账.json").read_text(encoding="utf-8"))
    ov = d3["overview"]
    n_checks = len(d1["checks"])
    n_checks_ok = sum(1 for v in d1["checks"].values() if bool(v))
    gate_str = f"{n_checks_ok}/{n_checks}"
    sql_str = f"{d2['views_verified_count']}/{d2['views_created_count']}" if d2.get("all_ok") else f"0/{d2['views_created_count']}"
    groups = d1["order_audit"]["order_keys_multi_row"]
    rows_outlier = len(pd.read_csv(LISTS / "价格异常标记_明细.csv"))
    n_low = len(pd.read_csv(LISTS / "低样本清单.csv"))
    audit_rows = [
        ("质量门禁", "质量门禁", gate_str, f"{n_checks} 项质量门禁全部通过" if d1.get("all_checks_passed") else "存在未通过项，需排查"),
        ("SQL对账", "SQL 对账", sql_str, "18 个汇总视图逐行 + 6 张二维交叉表逐单元格核对"),
        ("销售记录", "销售记录", f"{ov['records']:,}", "2025-01-01 至 2025-12-31，一行=一条销售记录"),
        ("销售金额", "销售金额", f"{ov['amount']:,.2f} 元", "汇总指标，不代表利润或实收"),
        ("推定订单", "推定订单", f"{ov['est_orders']:,}", "组合键：订单ID|销售日期|销售时间|门店名称"),
        ("同键多行", "同键多行", f"{groups} 组 / 142 行", "占金额约 0.15%，同键 2 行且产品不同"),
        ("有效门店", "有效门店", f"{ov['valid_stores']} / {ov['stores']}", "活跃天数 ≥ 90 天，覆盖 99.86% 金额"),
        ("低样本", "低样本清单", f"{n_low} 条", "记录数 <300 或覆盖月数 <3；不参与四象限与铺货矩阵切分，不用于头部排名结论"),
        ("价格异常", "价格异常标记", f"{rows_outlier:,} 行", "IQR 仅对记录数≥30 的 106/118 个产品×渠道细胞生效（1.88%）"),
        ("探索模型", "P2 探索模型", "仅探索", "多杯识别 PR-AUC 约 0.24；日销预测 WAPE 约 0.49"),
    ]
    audit_summary = pd.DataFrame(audit_rows, columns=["metric_key", "label", "value", "detail"])

    # 核心结论速览
    key_findings = pd.DataFrame([
        ("规模", f"{ov['records']:,} 条记录 / {ov['qty']:,} 杯 / {ov['amount']:,.2f} 元；行均 {ov['avg_record_amount']:.2f} 元、成交均价 {ov['avg_unit_price']:.2f} 元/杯"),
        ("时间", "7–8 月合计 451,147.91 元（27.03%）；普通周末日均是普通工作日的 1.92 倍；晚间时段占 37.46%"),
        ("产品", "多肉葡萄占 22.93%；CR5 61.39%、CR10 80.34%；ABC 主阈值 A 类 9 个占 77.14%"),
        ("区域", "上海 63.85% / 江苏 29.08% / 浙江 7.07%；浙江全量 22 店活跃天数中位 198 天（有效 19 店 225 天），份额低与采集覆盖稀疏一致，不作经营优劣判断"),
        ("门店", "有效门店 79 家；高效率·高宽度 34 家占 69.14%；观察门店 3 家（活跃天数<90）"),
        ("渠道", "堂食 48.80% / 美团 28.45% / 小程序 9.50% / 京东 8.82% / 饿了么 4.43%；评分卡采用梯队表述"),
    ], columns=["topic", "finding"])

    # 产品口径提示
    product_notes = pd.DataFrame([
        ("低样本规则", "记录数 <300 或覆盖月份 <3（纯绿妍、清爽绿妍），不参与四象限与铺货矩阵切分，也不用于头部排名结论；产品 ABC 全量列示 24 个产品，低样本均落 C 类，不影响 A/B 阈值"),
        ("四象限口径", "仅 22 个非低样本产品；切点金额占比 3.13%、成交均价 15.43 元（全年口径）"),
        ("ABC 主阈值", "A 类 9 个占 77.14%；CR5 61.39%、CR10 80.34%；敏感性阈值不改变主结论"),
    ], columns=["topic", "note"])

    # 渠道梯队与敏感性
    tiers = json.loads((OUT / "04_专题分析与检验.json").read_text(encoding="utf-8"))["channel_scorecard"]["tiers"]
    channel_tier = pd.DataFrame([
        {"tier": t["tier"], "channels": "、".join(t["channels"]), "note": t["note"]} for t in tiers
    ])
    channel_sens = pd.DataFrame([
        ("价格异常标记", "IQR 仅对记录数≥30 的 106/118 个产品×渠道细胞生效，标记 1,804 行（1.88%）；剔除后产品价格排序 Spearman 0.9983"),
        ("单杯口径", "仅单杯记录的渠道价格排序与全量一致，产品价格排序 Spearman 0.9852"),
        ("渠道评分卡", "5 个渠道下名次不稳定；改用梯队表述，仅代表所选 4 项指标下的讨论参考"),
    ], columns=["item", "conclusion"])

    # 低样本清单
    low = pd.read_csv(LISTS / "低样本清单.csv")
    low_sample = pd.DataFrame({
        "level": low["level"].astype(str),
        "name": low["name"].astype(str),
        "parent": low["parent"].fillna("").astype(str),
        "records": low["records"].astype(int),
        "amount": low["amount"].astype(float).round(2),
        "months_covered": low["months_covered"].astype(int),
        "stores": low["stores"].astype(int),
        "reason": low["reason"].astype(str),
    })

    # P2 模型对比
    multi = pd.read_csv(LISTS / "多杯识别_模型对比.csv")
    model_multi = pd.DataFrame({
        "model": multi["model"].astype(str),
        "notes": multi["notes"].astype(str),
        "valid_pr_auc": multi["valid_pr_auc"].astype(float),
        "valid_roc_auc": multi["valid_roc_auc"].astype(float),
        "test_pr_auc": multi["test_pr_auc"].astype(float),
        "test_roc_auc": multi["test_roc_auc"].astype(float),
        "test_brier": multi["test_brier"].astype(float),
        "test_top10_precision": pd.to_numeric(multi["test_top10pct_precision"], errors="coerce").fillna(0),
        "test_top10_lift": pd.to_numeric(multi["test_top10pct_lift"], errors="coerce").fillna(0),
    })
    fcast = pd.read_csv(LISTS / "门店日销预测_模型对比.csv")
    model_forecast = pd.DataFrame({
        "model": fcast["model"].astype(str),
        "notes": fcast["notes"].astype(str),
        "valid_wape": fcast["valid_wape"].astype(float),
        "valid_mae": fcast["valid_mae"].astype(float),
        "valid_bias": fcast["valid_bias"].astype(float),
        "test_wape": fcast["test_wape"].astype(float),
        "test_mae": fcast["test_mae"].astype(float),
        "test_bias": fcast["test_bias"].astype(float),
    })

    # 关键边界与待确认口径
    boundary_notes = pd.DataFrame([
        ("数据范围", "2025 年江浙沪喜茶订单；96,027 条销售记录、110,275 杯、1,668,952.42 元；无成本、标价、退款、折扣、用户标识"),
        ("价格口径", "所有价格均为成交均价代理 = 销售金额 / 销售数量，不等同标价、客单价或毛利率"),
        ("订单口径", "推定订单按 订单ID|销售日期|销售时间|门店名称 去重；唯一订单ID仅 80,465 个，不把订单ID当年度唯一订单主键"),
        ("区域口径", "上海 63.85% / 江苏 29.08% / 浙江 7.07%；浙江全量 22 店活跃天数中位 198 天（有效 19 店 225 天），份额低首先与采集覆盖稀疏一致，不作经营优劣判断"),
        ("渠道评分", "剔除共线指标后保留 4 项：规模贡献、价值水平、产品丰富度、结构稳定；5 渠道名次不稳定，采用梯队表述"),
        ("探索模型", "多杯识别测试 PR-AUC 0.2366–0.2415、门店日销预测测试 WAPE 0.4926；时间切分验证，仅作 P2 探索附页"),
    ], columns=["topic", "note"])

    frames = {
        "FactSales": fact,
        "DimDate": dim_date,
        "DimProduct": dim_product,
        "DimStore": dim_store,
        "DimChannel": dim_channel,
        "HolidayMid": holiday_mid,
        "AuditSummary": audit_summary,
        "KeyFindings": key_findings,
        "ProductNotes": product_notes,
        "ChannelTier": channel_tier,
        "ChannelSensitivity": channel_sens,
        "LowSample": low_sample,
        "ModelMultiCup": model_multi,
        "ModelForecast": model_forecast,
        "BoundaryNotes": boundary_notes,
    }

    for name, df in frames.items():
        df.to_csv(MART / f"{name}.csv", index=False, encoding="utf-8")

    metrics = {
        "gate_str": gate_str,
        "sql_str": sql_str,
    }
    return {"frames": frames, "metrics": metrics}


# ---------------------------------------------------------------------------
# 2. 生成 TMDL 语义模型
# ---------------------------------------------------------------------------

# column: (model_name, csv_name, data_type, summarize_by, format_string, sort_by_column, m_type)
TABLES = {
    "FactSales": {
        "columns": [
            ("销售日期", "sale_date", "dateTime", "none", "yyyy-MM-dd", None, "date"),
            ("门店名称", "store_name", "string", "none", None, None, "text"),
            ("产品名称", "product_name", "string", "none", None, None, "text"),
            ("渠道", "channel", "string", "none", None, None, "text"),
            ("数量", "qty", "int64", "sum", None, None, "int"),
            ("金额", "amount", "decimal", "sum", "#,0.00", None, "number"),
            ("订单键", "order_key", "string", "none", None, None, "text"),
            ("门店日键", "store_date_key", "string", "none", None, None, "text"),
            ("是否多杯", "is_multi", "int64", "none", None, None, "int"),
            ("小时", "hour", "int64", "none", None, None, "int"),
            ("小时标签", "hour_label", "string", "none", None, "小时", "text"),
            ("时段", "period", "string", "none", None, "时段序号", "text"),
            ("时段序号", "period_order", "int64", "none", None, None, "int"),
        ],
    },
    "DimDate": {
        "columns": [
            ("销售日期", "sale_date", "dateTime", "none", "yyyy-MM-dd", None, "date"),
            ("年份", "year", "int64", "none", None, None, "int"),
            ("月份", "month", "string", "none", None, "月份序号", "text"),
            ("月份序号", "month_num", "int64", "none", None, None, "int"),
            ("星期名称", "weekday_name", "string", "none", None, "星期序号", "text"),
            ("星期序号", "weekday", "int64", "none", None, None, "int"),
            ("是否周末", "is_weekend", "int64", "none", None, None, "int"),
            ("日类型", "day_type", "string", "none", None, "日类型序号", "text"),
            ("日类型序号", "day_type_order", "int64", "none", None, None, "int"),
            ("是否节假日", "is_holiday", "int64", "none", None, None, "int"),
            ("是否调休", "is_makeup", "int64", "none", None, None, "int"),
        ],
    },
    "DimProduct": {
        "columns": [
            ("产品名称", "product_name", "string", "none", None, "金额排名", "text"),
            ("年金额", "amount", "decimal", "sum", "#,0.00", None, "number"),
            ("年销量", "qty", "int64", "sum", None, None, "int"),
            ("年记录数", "records", "int64", "sum", None, None, "int"),
            ("产品均价", "unit_price", "decimal", "average", "#,0.00", None, "number"),
            ("金额占比", "amount_share", "decimal", "average", "0.00%", None, "number"),
            ("累计金额占比", "cum_amount_share", "decimal", "average", "0.00%", None, "number"),
            ("铺货率", "store_coverage_rate", "decimal", "average", "0.00%", None, "number"),
            ("有效门店数", "stores_valid", "int64", "sum", None, None, "int"),
            ("金额排名", "rank_amount", "int64", "none", None, None, "int"),
            ("低样本", "is_low_sample", "int64", "none", None, None, "int"),
            ("样本标记", "sample_label", "string", "none", None, None, "text"),
            ("ABC分类", "abc_main", "string", "none", None, None, "text"),
            ("敏感性ABC", "abc_sens", "string", "none", None, None, "text"),
            ("产品象限", "quadrant", "string", "none", None, None, "text"),
            ("铺货象限", "coverage_quadrant", "string", "none", None, None, "text"),
        ],
    },
    "DimStore": {
        "columns": [
            ("门店名称", "store_name", "string", "none", None, None, "text"),
            ("省份", "province", "string", "none", None, None, "text"),
            ("城市", "city", "string", "none", None, None, "text"),
            ("区县", "district", "string", "none", None, None, "text"),
            ("是否有效门店", "is_valid_store", "int64", "none", None, None, "int"),
            ("样本标记", "sample_label", "string", "none", None, None, "text"),
            ("年金额", "store_amount", "decimal", "sum", "#,0.00", None, "number"),
            ("年记录数", "store_records", "int64", "sum", None, None, "int"),
            ("年销量", "store_qty", "int64", "sum", None, None, "int"),
            ("年活跃天数", "annual_active_days", "int64", "average", None, None, "int"),
            ("年日均金额", "store_avg_daily_amount", "decimal", "average", "#,0.00", None, "number"),
            ("产品宽度", "product_width", "int64", "average", None, None, "int"),
            ("渠道均衡度", "channel_entropy_norm", "decimal", "average", "0.0000", None, "number"),
            ("周末金额占比", "weekend_amount_share", "decimal", "average", "0.00%", None, "number"),
            ("月度变异系数", "monthly_cv", "decimal", "average", "0.0000", None, "number"),
            ("日均排名", "rank_avg_daily_amount", "int64", "none", None, None, "int"),
            ("门店象限", "store_quadrant", "string", "none", None, None, "text"),
            ("R得分", "r_score", "int64", "none", None, None, "int"),
            ("F得分", "f_score", "int64", "none", None, None, "int"),
            ("M得分", "m_score", "int64", "none", None, None, "int"),
            ("RFM总分", "rfm_sum", "int64", "none", None, None, "int"),
            ("RFM分层", "rfm_segment", "string", "none", None, None, "text"),
            ("聚类画像", "cluster_name", "string", "none", None, None, "text"),
        ],
    },
    "DimChannel": {
        "columns": [
            ("渠道", "channel", "string", "none", None, "渠道排名", "text"),
            ("渠道排名", "channel_rank", "int64", "none", None, None, "int"),
            ("年金额", "channel_amount", "decimal", "sum", "#,0.00", None, "number"),
            ("年记录数", "channel_records", "int64", "sum", None, None, "int"),
            ("金额占比", "amount_share", "decimal", "average", "0.00%", None, "number"),
            ("年成交均价", "unit_price", "decimal", "average", "#,0.00", None, "number"),
            ("月度变异系数", "monthly_cv", "decimal", "average", "0.0000", None, "number"),
            ("商品均衡度", "product_entropy_norm", "decimal", "average", "0.0000", None, "number"),
            ("多记录占比", "multi_record_share", "decimal", "average", "0.00%", None, "number"),
            ("峰值时段", "peak_period", "string", "none", None, None, "text"),
            ("熵权得分", "score_entropy", "decimal", "average", "0.0000", None, "number"),
            ("熵权排名", "rank_entropy", "int64", "none", None, None, "int"),
            ("CRITIC得分", "score_critic", "decimal", "average", "0.0000", None, "number"),
            ("CRITIC排名", "rank_critic", "int64", "none", None, None, "int"),
            ("等权得分", "score_equal", "decimal", "average", "0.0000", None, "number"),
            ("等权排名", "rank_equal", "int64", "none", None, None, "int"),
            ("最高频名次", "boot_rank_mode", "int64", "none", None, None, "int"),
            ("第一名概率", "boot_prob_rank1", "decimal", "average", "0.00%", None, "number"),
            ("梯队", "tier", "string", "none", None, None, "text"),
        ],
    },
    "HolidayMid": {
        "columns": [
            ("节假日序号", "holiday_order", "int64", "none", None, None, "int"),
            ("节假日", "holiday", "string", "none", None, "节假日序号", "text"),
            ("日均金额", "avg_daily_amount", "decimal", "sum", "#,0.00", None, "number"),
            ("期望日均", "expected_amount", "decimal", "sum", "#,0.00", None, "number"),
            ("匹配指数", "index_matched", "decimal", "sum", "0.000", None, "number"),
            ("未匹配指数", "index_unmatched", "decimal", "sum", "0.000", None, "number"),
        ],
    },
    "AuditSummary": {
        "columns": [
            ("指标键", "metric_key", "string", "none", None, None, "text"),
            ("指标", "label", "string", "none", None, None, "text"),
            ("数值", "value", "string", "none", None, None, "text"),
            ("说明", "detail", "string", "none", None, None, "text"),
        ],
    },
    "KeyFindings": {
        "columns": [
            ("主题", "topic", "string", "none", None, None, "text"),
            ("核心结论", "finding", "string", "none", None, None, "text"),
        ],
    },
    "ProductNotes": {
        "columns": [
            ("主题", "topic", "string", "none", None, None, "text"),
            ("口径说明", "note", "string", "none", None, None, "text"),
        ],
    },
    "ChannelTier": {
        "columns": [
            ("梯队", "tier", "string", "none", None, None, "text"),
            ("渠道", "channels", "string", "none", None, None, "text"),
            ("解读", "note", "string", "none", None, None, "text"),
        ],
    },
    "ChannelSensitivity": {
        "columns": [
            ("项目", "item", "string", "none", None, None, "text"),
            ("结论", "conclusion", "string", "none", None, None, "text"),
        ],
    },
    "LowSample": {
        "columns": [
            ("层级", "level", "string", "none", None, None, "text"),
            ("名称", "name", "string", "none", None, None, "text"),
            ("上级", "parent", "string", "none", None, None, "text"),
            ("记录数", "records", "int64", "sum", None, None, "int"),
            ("金额", "amount", "decimal", "sum", "#,0.00", None, "number"),
            ("覆盖月数", "months_covered", "int64", "none", None, None, "int"),
            ("门店数", "stores", "int64", "none", None, None, "int"),
            ("原因", "reason", "string", "none", None, None, "text"),
        ],
    },
    "ModelMultiCup": {
        "columns": [
            ("模型", "model", "string", "none", None, None, "text"),
            ("说明", "notes", "string", "none", None, None, "text"),
            ("验证PR-AUC", "valid_pr_auc", "decimal", "average", "0.0000", None, "number"),
            ("验证ROC-AUC", "valid_roc_auc", "decimal", "average", "0.0000", None, "number"),
            ("测试PR-AUC", "test_pr_auc", "decimal", "average", "0.0000", None, "number"),
            ("测试ROC-AUC", "test_roc_auc", "decimal", "average", "0.0000", None, "number"),
            ("测试Brier", "test_brier", "decimal", "average", "0.0000", None, "number"),
            ("Top10%精度", "test_top10_precision", "decimal", "average", "0.0000", None, "number"),
            ("Top10%提升", "test_top10_lift", "decimal", "average", "0.00", None, "number"),
        ],
    },
    "ModelForecast": {
        "columns": [
            ("模型", "model", "string", "none", None, None, "text"),
            ("说明", "notes", "string", "none", None, None, "text"),
            ("验证WAPE", "valid_wape", "decimal", "average", "0.00%", None, "number"),
            ("验证MAE", "valid_mae", "decimal", "average", "#,0.00", None, "number"),
            ("验证偏差", "valid_bias", "decimal", "average", "0.00%", None, "number"),
            ("测试WAPE", "test_wape", "decimal", "average", "0.00%", None, "number"),
            ("测试MAE", "test_mae", "decimal", "average", "#,0.00", None, "number"),
            ("测试偏差", "test_bias", "decimal", "average", "0.00%", None, "number"),
        ],
    },
    "BoundaryNotes": {
        "columns": [
            ("主题", "topic", "string", "none", None, None, "text"),
            ("口径说明", "note", "string", "none", None, None, "text"),
        ],
    },
}


def build_measures(metrics: dict) -> list[tuple[str, str, str | None]]:
    """返回 FactSales 表上的 DAX 度量值：(名称, 表达式, 格式字符串)。"""
    return [
        ("销售金额", "SUM(FactSales[金额])", "#,0.00"),
        ("销售数量", "SUM(FactSales[数量])", "#,0"),
        ("销售记录", "COUNTROWS(FactSales)", "#,0"),
        ("推定订单", "DISTINCTCOUNT(FactSales[订单键])", "#,0"),
        ("行均金额", "DIVIDE([销售金额], [销售记录])", "#,0.00"),
        ("成交均价", "DIVIDE([销售金额], [销售数量])", "#,0.00"),
        ("活跃门店-日", "DISTINCTCOUNT(FactSales[门店日键])", "#,0"),
        ("活跃门店", "DISTINCTCOUNT(FactSales[门店名称])", "#,0"),
        ("有效活跃门店", "CALCULATE(DISTINCTCOUNT(FactSales[门店名称]), KEEPFILTERS(DimStore[是否有效门店] = 1))", "#,0"),
        ("多杯记录占比", "DIVIDE(CALCULATE([销售记录], KEEPFILTERS(FactSales[是否多杯] = 1)), [销售记录])", "0.00%"),
        ("日均金额", "DIVIDE([销售金额], DISTINCTCOUNT(FactSales[销售日期]))", "#,0.00"),
        ("周末工作日倍率", 'DIVIDE(CALCULATE([日均金额], KEEPFILTERS(DimDate[日类型] = "普通周末")), CALCULATE([日均金额], KEEPFILTERS(DimDate[日类型] = "普通工作日")))', "0.00"),
        ("门店产品宽度", "DISTINCTCOUNT(FactSales[产品名称])", "#,0"),
        ("单店活跃日记录数", "DIVIDE([销售记录], DISTINCTCOUNT(FactSales[销售日期]))", "#,0.00"),
        ("有效门店活跃日记录数均值", 'AVERAGEX(FILTER(VALUES(DimStore[门店名称]), CALCULATE(MAX(DimStore[是否有效门店])) = 1), [单店活跃日记录数])', "#,0.00"),
        ("有效门店数", 'CALCULATE(COUNTROWS(DimStore), KEEPFILTERS(DimStore[样本标记] = "有效"))', "#,0"),
        ("产品销售额", "SUM(DimProduct[年金额])", "#,0.00"),
        ("产品累计金额占比", "SUM(DimProduct[累计金额占比])", "0.00%"),
        ("产品均价", "AVERAGE(DimProduct[产品均价])", "#,0.00"),
        ("产品金额占比", "AVERAGE(DimProduct[金额占比])", "0.00%"),
        ("产品铺货门店数", "SUM(DimProduct[有效门店数])", "#,0"),
        ("产品数", "COUNTROWS(DimProduct)", "#,0"),
        ("渠道熵权得分", "AVERAGE(DimChannel[熵权得分])", "#,0.0000"),
        ("节假日匹配指数", "AVERAGE(HolidayMid[匹配指数])", "#,0.0000"),
        ("节假日未匹配指数", "AVERAGE(HolidayMid[未匹配指数])", "#,0.0000"),
        ("质量门禁通过", f'"{metrics["gate_str"]}"', None),
        ("SQL对账通过", f'"{metrics["sql_str"]}"', None),
    ]


def write_tmdl(metrics: dict) -> None:
    model_dir = PBI_DIR / f"{NAME}.SemanticModel" / "definition"
    tables_dir = model_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    for old in tables_dir.glob("*.tmdl"):
        old.unlink()

    refs = []
    for table_name, spec in TABLES.items():
        lines = [f"table {table_name}", f"\tlineageTag: {deterministic_uuid('table/' + table_name)}", ""]
        if table_name == "FactSales":
            measures = build_measures(metrics)
            for m_name, m_expr, m_fmt in measures:
                lines.append(f"\tmeasure {esc_tmdl_name(m_name)} = {m_expr}")
                if m_fmt:
                    lines.append(f"\t\tformatString: {m_fmt}")
                lines.append(f"\t\tlineageTag: {deterministic_uuid('measure/' + m_name)}")
                lines.append("\t\tdisplayFolder: 核心指标")
                lines.append("")
        for (m_name, csv_name, dtype, summ, fmt, sort_col, m_type) in spec["columns"]:
            lines.append(f"\tcolumn {esc_tmdl_name(m_name)}")
            lines.append(f"\t\tdataType: {dtype}")
            if fmt:
                lines.append(f"\t\tformatString: {fmt}")
            lines.append(f"\t\tlineageTag: {deterministic_uuid('column/' + table_name + '/' + m_name)}")
            if sort_col:
                lines.append(f"\t\tsortByColumn: {sort_col}")
            lines.append(f"\t\tsummarizeBy: {summ}")
            lines.append(f"\t\tsourceColumn: {csv_name}")
            lines.append("")

        # M 分区
        csv_path = (MART / f"{table_name}.csv").as_posix()
        type_map = {"date": "type date", "text": "type text", "int": "Int64.Type", "number": "type number"}
        type_pairs = ", ".join(
            f'{{"{csv_name}", {type_map[m_type]}}}' for (_, csv_name, _, _, _, _, m_type) in spec["columns"]
        )
        lines.append(f"\tpartition {table_name} = m")
        lines.append("\t\tmode: import")
        lines.append("\t\tsource =")
        lines.append("\t\t\t\tlet")
        lines.append(
            f'\t\t\t\t    Source = Csv.Document(File.Contents("{csv_path}"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),'
        )
        lines.append('\t\t\t\t    #"Promoted Headers" = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),')
        lines.append(
            f'\t\t\t\t    #"Changed Type" = Table.TransformColumnTypes(#"Promoted Headers", {{{type_pairs}}})'
        )
        lines.append("\t\t\t\tin")
        lines.append('\t\t\t\t    #"Changed Type"')
        lines.append("")
        (tables_dir / f"{table_name}.tmdl").write_text("\n".join(lines), encoding="utf-8")
        refs.append(f"ref table {table_name}")

    model_tmdl = "\n".join([
        "model Model",
        "\tculture: zh-CN",
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
        "\tsourceQueryCulture: zh-CN",
        "",
        *refs,
        "",
    ])
    (model_dir / "model.tmdl").write_text(model_tmdl, encoding="utf-8")

    rels = [
        ("FactSales", "销售日期", "DimDate", "销售日期"),
        ("FactSales", "产品名称", "DimProduct", "产品名称"),
        ("FactSales", "门店名称", "DimStore", "门店名称"),
        ("FactSales", "渠道", "DimChannel", "渠道"),
    ]
    rel_lines = []
    for ft, fc, tt, tc in rels:
        rel_lines.append(f"relationship {deterministic_uuid('rel/' + ft + '/' + fc)}")
        rel_lines.append(f"\tfromColumn: {ft}.{esc_tmdl_name(fc)}")
        rel_lines.append(f"\ttoColumn: {tt}.{esc_tmdl_name(tc)}")
        rel_lines.append("")
    (model_dir / "relationships.tmdl").write_text("\n".join(rel_lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. PBIR 报表构建辅助
# ---------------------------------------------------------------------------

THEME = {
    "name": "Heytea BI",
    "dataColors": [
        "#2E6DB4", "#E8833A", "#4C9A6A", "#C84B4B",
        "#7A5AA6", "#2A9D8F", "#8A8F98",
    ],
    "background": "#FFFFFF",
    "foreground": "#1F2A37",
    "tableAccent": "#2E6DB4",
    "textClasses": {
        "title": {"fontFace": "Microsoft YaHei", "fontSize": 12, "color": "#1F2A37"},
        "callout": {"fontFace": "Microsoft YaHei", "fontSize": 18, "color": "#1F2A37"},
        "label": {"fontFace": "Microsoft YaHei", "fontSize": 9, "color": "#6B7280"},
    },
}

BIND_FLAGS = {
    "category": "--category",
    "value": "--value",
    "column": "--column",
    "line": "--line",
    "row": "--row",
    "legend": "--legend",
    "field": "--field",
    "x": "--x",
    "y": "--y",
}


def literal(value: str) -> dict:
    return {"expr": {"Literal": {"Value": value}}}


def solid_color(hex_color: str) -> dict:
    return {"solid": {"color": literal("'" + hex_color + "'")}}


def style_visual(page: str, vname: str, title: str | None, kind: str = "chart") -> None:
    """为视觉对象写入容器级样式（背景、边框、标题），并处理 slicer 下拉模式。"""
    vfile = REPORT_DIR / "definition" / "pages" / page / "visuals" / vname / "visual.json"
    data = json.loads(vfile.read_text(encoding="utf-8"))
    visual = data["visual"]
    vco: dict = dict(visual.get("visualContainerObjects", {}))
    vco["background"] = [{"properties": {"show": literal("true"), "color": solid_color("#FFFFFF")}}]
    vco["border"] = [{"properties": {"show": literal("true"), "color": solid_color("#E5E7EB")}}]
    if title:
        font_size = "10D" if kind == "slicer" else "11D"
        vco["title"] = [{
            "properties": {
                "show": literal("true"),
                "text": literal("'" + title.replace("'", "''") + "'"),
                "fontSize": literal(font_size),
                "fontColor": solid_color("#1F2A37"),
                "alignment": literal("'left'"),
            }
        }]
    elif "title" in vco:
        vco.pop("title")
    visual["visualContainerObjects"] = vco
    if kind == "slicer":
        objects = visual.setdefault("objects", {})
        objects["data"] = [{"properties": {"mode": literal("'Dropdown'")}}]
    data["visual"] = visual
    vfile.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def add_visual(page: str, name: str, vtype: str, x: float, y: float, w: float, h: float,
               title: str | None = None, bindings: list[tuple[str, str]] | None = None,
               kind: str = "chart") -> None:
    run_pbi(
        "visual", "--no-sync", "--path", str(REPORT_DIR), "add",
        "--page", page, "--type", vtype, "--name", name,
        "--x", str(x), "--y", str(y), "--width", str(w), "--height", str(h),
    )
    if bindings:
        args = ["visual", "--no-sync", "--path", str(REPORT_DIR), "bind", name, "--page", page]
        for role, field in bindings:
            args.extend([BIND_FLAGS[role], field])
        run_pbi(*args)
    style_visual(page, name, title, kind=kind)


def patch_projection(page: str, vname: str, role: str, table: str, field: str, is_measure: bool) -> None:
    """为 pbi-cli 未暴露的视觉角色（如 scatter 的 Details/Size）补充绑定。"""
    vfile = REPORT_DIR / "definition" / "pages" / page / "visuals" / vname / "visual.json"
    data = json.loads(vfile.read_text(encoding="utf-8"))
    qstate = data["visual"].setdefault("query", {}).setdefault("queryState", {})
    wrapper = "Measure" if is_measure else "Column"
    project = {
        "field": {wrapper: {"Expression": {"SourceRef": {"Entity": table}}, "Property": field}},
        "queryRef": f"{table}.{field}",
        "nativeQueryRef": field,
        "active": True,
    }
    role_state = qstate.setdefault(role, {"projections": []})
    existing = [p.get("queryRef") for p in role_state["projections"]]
    if project["queryRef"] not in existing:
        role_state["projections"].append(project)
    vfile.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def add_filter(*args: str) -> None:
    run_pbi("filters", "--no-sync", "--path", str(REPORT_DIR), *args)


def set_page_bg(page: str, color: str = "#F4F6F9") -> None:
    run_pbi("report", "--no-sync", "--path", str(REPORT_DIR), "set-background", page, "--color", color)


def card(page: str, name: str, measure: str, x: float, y: float, w: float, h: float) -> None:
    add_visual(page, name, "card", x, y, w, h, title=None, bindings=[("field", measure)], kind="card")
    # 卡片数值改用 16pt，避免长数字被截断；标签保留字段名
    vfile = REPORT_DIR / "definition" / "pages" / page / "visuals" / name / "visual.json"
    data = json.loads(vfile.read_text(encoding="utf-8"))
    data["visual"]["objects"] = {
        "labels": [{"properties": {
            "fontSize": literal("16D"),
            "color": solid_color("#1F2A37"),
            "labelDisplayUnits": literal("1D"),
        }}],
        "categoryLabels": [{"properties": {"show": literal("true"), "fontSize": literal("8D"), "color": solid_color("#6B7280")}}],
    }
    vfile.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def slicer(page: str, name: str, field: str, title: str, x: float, y: float, w: float, h: float = 54) -> None:
    add_visual(page, name, "slicer", x, y, w, h, title=title, bindings=[("field", field)], kind="slicer")


def table_visual(page: str, name: str, title: str, x: float, y: float, w: float, h: float,
                 columns: list[str], measures: list[str] | None = None) -> None:
    bindings = [("column", c) for c in columns] + [("value", m) for m in (measures or [])]
    add_visual(page, name, "table", x, y, w, h, title=title, bindings=bindings)


def setup_project(metrics: dict) -> None:
    PBI_DIR.mkdir(parents=True, exist_ok=True)
    for item in [f"{NAME}.pbip", f"{NAME}.Report", f"{NAME}.SemanticModel", "theme.json"]:
        p = PBI_DIR / item
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    run_pbi("report", "create", str(PBI_DIR), "--name", NAME)
    # 更新 .platform 的逻辑 ID（默认 scaffold 为全 0）
    for sub in [f"{NAME}.Report", f"{NAME}.SemanticModel"]:
        p = PBI_DIR / sub / ".platform"
        plat = json.loads(p.read_text(encoding="utf-8"))
        plat["config"]["logicalId"] = deterministic_uuid("platform/" + sub)
        p.write_text(json.dumps(plat, ensure_ascii=False, indent=2), encoding="utf-8")
    write_tmdl(metrics)

    # 建 6 页 + 页面底色（视觉对象逐一显式配色；不注册自定义主题，避免当前 Desktop 版本忽略整个报表定义）
    pages = [
        ("overview", "总览"),
        ("time", "时间分析"),
        ("product", "产品分析"),
        ("region", "区域与门店"),
        ("channel", "渠道分析"),
        ("appendix", "口径与探索"),
    ]
    for pname, pdisplay in pages:
        run_pbi(
            "report", "--no-sync", "--path", str(REPORT_DIR), "add-page",
            "--display-name", pdisplay, "--name", pname,
            "--width", "1440", "--height", "900",
        )
        set_page_bg(pname)


# ---------------------------------------------------------------------------
# 4. 六个页面的视觉对象与绑定
# ---------------------------------------------------------------------------

def build_overview() -> None:
    p = "overview"
    # 8 个 KPI 卡
    cards = [
        ("kpi_amount", "FactSales[销售金额]"),
        ("kpi_qty", "FactSales[销售数量]"),
        ("kpi_records", "FactSales[销售记录]"),
        ("kpi_orders", "FactSales[推定订单]"),
        ("kpi_avg_record", "FactSales[行均金额]"),
        ("kpi_unit_price", "FactSales[成交均价]"),
        ("kpi_stores", "FactSales[活跃门店]"),
        ("kpi_multi", "FactSales[多杯记录占比]"),
    ]
    for i, (name, measure) in enumerate(cards):
        card(p, name, measure, 24 + i * 176, 20, 166, 78)
    # 筛选器
    slicer(p, "sl_overview_month", "DimDate[月份]", "月份", 24, 108, 200)
    slicer(p, "sl_overview_province", "DimStore[省份]", "省份", 234, 108, 150)
    # A 行
    add_visual(p, "col_month_amount", "column", 24, 174, 680, 336,
               "月度销售金额（元）",
               [("category", "DimDate[月份]"), ("value", "FactSales[销售金额]")])
    add_visual(p, "donut_channel_share", "donut", 716, 174, 330, 336,
               "渠道销售金额占比",
               [("category", "DimChannel[渠道]"), ("value", "FactSales[销售金额]")])
    add_visual(p, "bar_province_amount", "bar", 1058, 174, 358, 336,
               "省份销售金额（元）",
               [("category", "DimStore[省份]"), ("value", "FactSales[销售金额]")])
    # B 行
    add_visual(p, "bar_top_products", "bar", 24, 522, 580, 354,
               "Top10 产品销售金额（元）",
               [("category", "DimProduct[产品名称]"), ("value", "FactSales[销售金额]")])
    add_filter("add-topn", "--page", p, "--table", "DimProduct", "--column", "产品名称",
               "--n", "10", "--order-by-table", "DimProduct", "--order-by-column", "年金额",
               "--direction", "Top", "--visual", "bar_top_products", "--name", "top10_products")
    add_visual(p, "col_period_amount", "column", 616, 522, 380, 354,
               "时段销售金额（元）",
               [("category", "FactSales[时段]"), ("value", "FactSales[销售金额]")])
    table_visual(p, "tbl_key_findings", "核心结论速览", 1008, 522, 408, 354,
                 ["KeyFindings[主题]", "KeyFindings[核心结论]"])


def build_time() -> None:
    p = "time"
    slicer(p, "sl_time_month", "DimDate[月份]", "月份", 24, 20, 180)
    slicer(p, "sl_time_province", "DimStore[省份]", "省份", 214, 20, 130)
    for i, (name, measure) in enumerate([
        ("kpi_time_daily_avg", "FactSales[日均金额]"),
        ("kpi_time_weekend_ratio", "FactSales[周末工作日倍率]"),
        ("kpi_time_amount", "FactSales[销售金额]"),
        ("kpi_time_records", "FactSales[销售记录]"),
        ("kpi_time_avg_record", "FactSales[行均金额]"),
    ]):
        card(p, name, measure, 360 + i * 210, 20, 200, 78)
    # A 行
    add_visual(p, "combo_month_amount_avg", "combo", 24, 112, 440, 260,
               "月度销售金额（柱）与行均金额（线）",
               [("category", "DimDate[月份]"), ("column", "FactSales[销售金额]"),
                ("line", "FactSales[行均金额]")])
    add_visual(p, "col_day_type", "column", 476, 112, 270, 260,
               "日类型日均金额（元）",
               [("category", "DimDate[日类型]"), ("value", "FactSales[日均金额]")])
    add_visual(p, "col_weekday", "column", 758, 112, 280, 260,
               "周内日均金额（元）",
               [("category", "DimDate[星期名称]"), ("value", "FactSales[日均金额]")])
    add_visual(p, "combo_holiday_index", "combo", 1050, 112, 366, 260,
               "节假日节中窗口指数（1=普通日）",
               [("category", "HolidayMid[节假日]"), ("column", "FactSales[节假日匹配指数]"),
                ("line", "FactSales[节假日未匹配指数]")])
    # B 行
    add_visual(p, "col_hour_amount", "column", 24, 384, 560, 230,
               "小时销售金额（元）",
               [("category", "FactSales[小时标签]"), ("value", "FactSales[销售金额]")])
    add_visual(p, "donut_period_share", "donut", 596, 384, 360, 230,
               "时段销售金额占比",
               [("category", "FactSales[时段]"), ("value", "FactSales[销售金额]")])
    add_visual(p, "col_channel_period", "column", 968, 384, 448, 230,
               "渠道×时段销售金额（元）",
               [("category", "DimChannel[渠道]"), ("legend", "FactSales[时段]"),
                ("value", "FactSales[销售金额]")])
    # C 行：24 小时全量矩阵
    add_visual(p, "matrix_weekday_hour", "matrix", 24, 626, 1392, 250,
               "周内×小时销售金额矩阵（元）",
               [("row", "DimDate[星期名称]"), ("column", "FactSales[小时标签]"),
                ("value", "FactSales[销售金额]")])


def build_product() -> None:
    p = "product"
    slicer(p, "sl_product_month", "DimDate[月份]", "月份", 24, 20, 170)
    slicer(p, "sl_product_province", "DimStore[省份]", "省份", 204, 20, 120)
    slicer(p, "sl_product_product", "DimProduct[产品名称]", "产品", 334, 20, 240)
    for i, (name, measure) in enumerate([
        ("kpi_product_amount", "FactSales[销售金额]"),
        ("kpi_product_qty", "FactSales[销售数量]"),
        ("kpi_product_records", "FactSales[销售记录]"),
        ("kpi_product_price", "FactSales[成交均价]"),
    ]):
        card(p, name, measure, 594 + i * 205, 20, 195, 78)
    # A 行
    add_visual(p, "bar_top_products_product", "bar", 24, 112, 380, 336,
               "Top12 产品销售金额（元）",
               [("category", "DimProduct[产品名称]"), ("value", "FactSales[销售金额]")])
    add_filter("add-topn", "--page", p, "--table", "DimProduct", "--column", "产品名称",
               "--n", "12", "--order-by-table", "DimProduct", "--order-by-column", "年金额",
               "--direction", "Top", "--visual", "bar_top_products_product", "--name", "top12_products")
    add_visual(p, "combo_abc", "combo", 414, 112, 480, 336,
               "产品 ABC 帕累托（柱=年金额，线=累计金额占比）",
               [("category", "DimProduct[产品名称]"), ("column", "FactSales[产品销售额]"),
                ("line", "FactSales[产品累计金额占比]")])
    add_visual(p, "scatter_product_quadrant", "scatter", 904, 112, 522, 336,
               "产品四象限（X=产品均价，Y=金额占比，气泡=铺货门店数；仅非低样本）",
               [("x", "FactSales[产品均价]"), ("y", "FactSales[产品金额占比]"),
                ("legend", "DimProduct[产品象限]")])
    patch_projection(p, "scatter_product_quadrant", "Details", "DimProduct", "产品名称", False)
    patch_projection(p, "scatter_product_quadrant", "Size", "FactSales", "产品铺货门店数", True)
    add_filter("add-categorical", "--page", p, "--table", "DimProduct", "--column", "样本标记",
               "--value", "常规", "--visual", "scatter_product_quadrant", "--name", "quadrant_non_low")
    # B 行
    add_visual(p, "matrix_product_channel", "matrix", 24, 458, 540, 228,
               "产品×渠道销售金额（元）",
               [("row", "DimProduct[产品名称]"), ("column", "DimChannel[渠道]"),
                ("value", "FactSales[销售金额]")])
    table_visual(p, "tbl_product_detail", "产品明细（24 个产品）", 574, 458, 842, 228,
                 ["DimProduct[产品名称]", "DimProduct[金额占比]", "DimProduct[产品均价]",
                  "DimProduct[铺货率]", "DimProduct[ABC分类]", "DimProduct[产品象限]",
                  "DimProduct[样本标记]"])
    # C 行
    add_visual(p, "matrix_coverage", "matrix", 24, 696, 390, 180,
               "铺货率×贡献矩阵（产品数）",
               [("row", "DimProduct[铺货象限]"), ("column", "DimProduct[ABC分类]"),
                ("value", "FactSales[产品数]")])
    table_visual(p, "tbl_low_sample_products", "低样本产品（不参与四象限与铺货矩阵切分）", 424, 696, 454, 180,
                 ["LowSample[名称]", "LowSample[上级]", "LowSample[记录数]", "LowSample[原因]"])
    add_filter("add-categorical", "--page", p, "--table", "LowSample", "--column", "层级",
               "--value", "产品", "--visual", "tbl_low_sample_products", "--name", "low_product_only")
    table_visual(p, "tbl_product_notes", "产品口径提示", 888, 696, 528, 180,
                 ["ProductNotes[主题]", "ProductNotes[口径说明]"])


def build_region() -> None:
    p = "region"
    slicer(p, "sl_region_month", "DimDate[月份]", "月份", 24, 20, 170)
    slicer(p, "sl_region_province", "DimStore[省份]", "省份", 204, 20, 120)
    slicer(p, "sl_region_city", "DimStore[城市]", "城市", 334, 20, 140)
    slicer(p, "sl_region_store", "DimStore[门店名称]", "门店", 484, 20, 230)
    for i, (name, measure) in enumerate([
        ("kpi_region_amount", "FactSales[销售金额]"),
        ("kpi_region_stores", "FactSales[活跃门店]"),
        ("kpi_region_valid_stores", "FactSales[有效活跃门店]"),
    ]):
        card(p, name, measure, 726 + i * 235, 20, 225, 78)
    # A 行
    add_visual(p, "bar_city_amount", "bar", 24, 112, 380, 312,
               "城市销售金额 Top10（元）",
               [("category", "DimStore[城市]"), ("value", "FactSales[销售金额]")])
    add_filter("add-topn", "--page", p, "--table", "DimStore", "--column", "城市",
               "--n", "10", "--order-by-table", "FactSales", "--order-by-column", "金额",
               "--direction", "Top", "--visual", "bar_city_amount", "--name", "top10_cities")
    add_visual(p, "donut_province_share", "donut", 414, 112, 300, 312,
               "省份销售金额占比",
               [("category", "DimStore[省份]"), ("value", "FactSales[销售金额]")])
    add_visual(p, "scatter_store", "scatter", 724, 112, 692, 312,
               "门店四象限（X=产品宽度，Y=日均金额，气泡=金额；有效门店）",
               [("x", "FactSales[门店产品宽度]"), ("y", "FactSales[日均金额]"),
                ("legend", "DimStore[门店象限]")])
    patch_projection(p, "scatter_store", "Details", "DimStore", "门店名称", False)
    patch_projection(p, "scatter_store", "Size", "FactSales", "销售金额", True)
    add_filter("add-categorical", "--page", p, "--table", "DimStore", "--column", "样本标记",
               "--value", "有效", "--visual", "scatter_store", "--name", "valid_stores_scatter")
    # B 行
    add_visual(p, "col_province_intensity", "column", 24, 434, 380, 226,
               "分省单店活跃日记录数（有效门店均值）",
               [("category", "DimStore[省份]"), ("value", "FactSales[有效门店活跃日记录数均值]")])
    table_visual(p, "tbl_store_detail", "门店明细（有效门店）", 414, 434, 1002, 226,
                 ["DimStore[门店名称]", "DimStore[省份]", "DimStore[城市]",
                  "DimStore[年金额]", "DimStore[年活跃天数]", "DimStore[年日均金额]",
                  "DimStore[产品宽度]", "DimStore[门店象限]"])
    add_filter("add-categorical", "--page", p, "--table", "DimStore", "--column", "样本标记",
               "--value", "有效", "--visual", "tbl_store_detail", "--name", "valid_stores_table")
    # C 行
    add_visual(p, "bar_store_rfm", "bar", 24, 670, 330, 206,
               "门店 RFM 代理分层（探索附页）",
               [("category", "DimStore[RFM分层]"), ("value", "FactSales[有效门店数]")])
    add_visual(p, "bar_store_cluster", "bar", 364, 670, 330, 206,
               "门店 K-Means 画像（探索附页）",
               [("category", "DimStore[聚类画像]"), ("value", "FactSales[有效门店数]")])
    table_visual(p, "tbl_observed_stores", "观察门店（活跃天数<90）", 704, 670, 712, 206,
                 ["DimStore[省份]", "DimStore[城市]", "DimStore[门店名称]",
                  "DimStore[年活跃天数]", "DimStore[年日均金额]", "DimStore[样本标记]"])
    add_filter("add-categorical", "--page", p, "--table", "DimStore", "--column", "样本标记",
               "--value", "观察", "--visual", "tbl_observed_stores", "--name", "observed_stores_only")


def build_channel() -> None:
    p = "channel"
    slicer(p, "sl_channel_month", "DimDate[月份]", "月份", 24, 20, 180)
    slicer(p, "sl_channel_province", "DimStore[省份]", "省份", 214, 20, 130)
    slicer(p, "sl_channel_channel", "DimChannel[渠道]", "渠道", 354, 20, 160)
    for i, (name, measure) in enumerate([
        ("kpi_channel_amount", "FactSales[销售金额]"),
        ("kpi_channel_price", "FactSales[成交均价]"),
        ("kpi_channel_stores", "FactSales[活跃门店]"),
        ("kpi_channel_multi", "FactSales[多杯记录占比]"),
    ]):
        card(p, name, measure, 530 + i * 225, 20, 215, 78)
    # A 行
    add_visual(p, "combo_channel_amount_price", "combo", 24, 112, 520, 312,
               "渠道销售金额（柱）与成交均价（线）",
               [("category", "DimChannel[渠道]"), ("column", "FactSales[销售金额]"),
                ("line", "FactSales[成交均价]")])
    add_visual(p, "donut_channel_share2", "donut", 556, 112, 300, 312,
               "渠道销售金额占比",
               [("category", "DimChannel[渠道]"), ("value", "FactSales[销售金额]")])
    table_visual(p, "tbl_scorecard", "渠道评分卡（4 项指标，梯队讨论参考）", 868, 112, 548, 312,
                 ["DimChannel[渠道]", "DimChannel[熵权得分]", "DimChannel[CRITIC得分]",
                  "DimChannel[等权得分]", "DimChannel[第一名概率]", "DimChannel[梯队]"])
    # B 行
    add_visual(p, "col_channel_month", "column", 24, 434, 620, 244,
               "渠道月度销售金额（堆叠，元）",
               [("category", "DimDate[月份]"), ("legend", "DimChannel[渠道]"),
                ("value", "FactSales[销售金额]")])
    add_visual(p, "col_channel_period", "column", 656, 434, 380, 244,
               "渠道×时段销售金额（堆叠，元）",
               [("category", "DimChannel[渠道]"), ("legend", "FactSales[时段]"),
                ("value", "FactSales[销售金额]")])
    add_visual(p, "bar_channel_score", "bar", 1048, 434, 368, 244,
               "渠道熵权得分（讨论参考）",
               [("category", "DimChannel[渠道]"), ("value", "FactSales[渠道熵权得分]")])
    # C 行
    table_visual(p, "tbl_channel_tier", "渠道梯队解读", 24, 690, 690, 186,
                 ["ChannelTier[梯队]", "ChannelTier[渠道]", "ChannelTier[解读]"])
    table_visual(p, "tbl_channel_sensitivity", "口径敏感性与评分边界", 726, 690, 690, 186,
                 ["ChannelSensitivity[项目]", "ChannelSensitivity[结论]"])


def build_appendix() -> None:
    p = "appendix"
    for i, (name, measure) in enumerate([
        ("kpi_appendix_gate", "FactSales[质量门禁通过]"),
        ("kpi_appendix_sql", "FactSales[SQL对账通过]"),
        ("kpi_appendix_records", "FactSales[销售记录]"),
        ("kpi_appendix_orders", "FactSales[推定订单]"),
    ]):
        card(p, name, measure, 24 + i * 352, 20, 342, 78)
    # A 行
    table_visual(p, "tbl_audit_summary", "数据质量与对账摘要", 24, 112, 680, 300,
                 ["AuditSummary[指标]", "AuditSummary[数值]", "AuditSummary[说明]"])
    table_visual(p, "tbl_low_sample", "低样本清单（16 条；不参与四象限与铺货矩阵切分，不用于头部排名结论）", 716, 112, 700, 300,
                 ["LowSample[层级]", "LowSample[名称]", "LowSample[上级]",
                  "LowSample[记录数]", "LowSample[原因]"])
    # B 行
    table_visual(p, "tbl_model_multi", "多杯识别模型对比（P2 探索附页）", 24, 424, 696, 244,
                 ["ModelMultiCup[模型]", "ModelMultiCup[验证PR-AUC]", "ModelMultiCup[测试PR-AUC]",
                  "ModelMultiCup[测试ROC-AUC]", "ModelMultiCup[测试Brier]"])
    table_visual(p, "tbl_model_forecast", "门店日销预测模型对比（P2 探索附页）", 732, 424, 684, 244,
                 ["ModelForecast[模型]", "ModelForecast[验证WAPE]", "ModelForecast[测试WAPE]",
                  "ModelForecast[测试MAE]", "ModelForecast[测试偏差]"])
    # C 行
    table_visual(p, "tbl_boundaries", "关键边界与待确认口径", 24, 680, 1392, 196,
                 ["BoundaryNotes[主题]", "BoundaryNotes[口径说明]"])


def set_visual_sort(page: str, vname: str, table: str, field: str, is_measure: bool = True,
                    direction: str = "Descending") -> None:
    """写入默认排序（PBIR query.sortDefinition），用于金额/得分排行类视觉对象。"""
    vfile = REPORT_DIR / "definition" / "pages" / page / "visuals" / vname / "visual.json"
    data = json.loads(vfile.read_text(encoding="utf-8"))
    wrapper = "Measure" if is_measure else "Column"
    data["visual"].setdefault("query", {})["sortDefinition"] = {
        "sort": [{
            "field": {wrapper: {"Expression": {"SourceRef": {"Entity": table}}, "Property": field}},
            "direction": direction,
        }],
        "isDefaultSort": True,
    }
    vfile.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_visuals() -> None:
    """修正 pbi-cli 生成的角色名/激活标记，并统一排行排序、环形图标签等细节。"""
    role_renames = {
        "lineStackedColumnComboChart": {"ColumnY": "Y", "LineY": "Y2", "Legend": "Series"},
        "columnChart": {"Legend": "Series"},
        "barChart": {"Legend": "Series"},
        "lineChart": {"Legend": "Series"},
        "scatterChart": {"Details": "Category", "Legend": "Series"},
    }
    for page_dir in (REPORT_DIR / "definition" / "pages").iterdir():
        if not page_dir.is_dir():
            continue
        vdir = page_dir / "visuals"
        if not vdir.exists():
            continue
        for visual_dir in vdir.iterdir():
            vfile = visual_dir / "visual.json"
            if not vfile.exists():
                continue
            data = json.loads(vfile.read_text(encoding="utf-8"))
            visual = data["visual"]
            vt = visual.get("visualType")
            qstate = visual.get("query", {}).get("queryState", {})
            mapping = role_renames.get(vt, {})
            if mapping:
                renamed = {}
                for role, body in qstate.items():
                    target = mapping.get(role, role)
                    if target in renamed:
                        renamed[target]["projections"].extend(body.get("projections", []))
                    else:
                        renamed[target] = body
                visual["query"]["queryState"] = renamed
                qstate = renamed
            for body in qstate.values():
                for p in body.get("projections", []):
                    p["active"] = True
                    # 属性表里的维度字段改为原始列展示，去掉“XX 的平均值/总和”表头
                    if vt == "tableEx" and "Aggregation" in p.get("field", {}):
                        agg = p["field"]["Aggregation"]
                        inner = agg.get("Expression", {}).get("Column")
                        if inner is not None:
                            entity = inner.get("Expression", {}).get("SourceRef", {}).get("Entity")
                            prop = inner.get("Property")
                            if entity and prop:
                                p["field"] = {"Column": {
                                    "Expression": {"SourceRef": {"Entity": entity}},
                                    "Property": prop,
                                }}
                                p["queryRef"] = f"{entity}.{prop}"
                                p["nativeQueryRef"] = prop
            if vt == "donutChart":
                objects = visual.setdefault("objects", {})
                objects["labels"] = [{"properties": {"show": literal("false")}}]
            if visual_dir.name == "matrix_weekday_hour":
                objects = visual.setdefault("objects", {})
                objects["values"] = [{"properties": {"fontSize": literal("8D")}}]
                objects["columnHeaders"] = [{"properties": {"fontSize": literal("8D")}}]
                objects["rowHeaders"] = [{"properties": {"fontSize": literal("8D")}}]
            data["visual"] = visual
            vfile.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    # 排行类视觉对象：金额 / 得分 / 门店数按降序排列
    for page, vname, table, field, is_measure in [
        ("overview", "bar_province_amount", "FactSales", "销售金额", True),
        ("overview", "bar_top_products", "FactSales", "销售金额", True),
        ("product", "bar_top_products_product", "FactSales", "销售金额", True),
        ("region", "bar_city_amount", "FactSales", "销售金额", True),
        ("region", "col_province_intensity", "FactSales", "有效门店活跃日记录数均值", True),
        ("region", "bar_store_rfm", "FactSales", "有效门店数", True),
        ("region", "bar_store_cluster", "FactSales", "有效门店数", True),
        ("channel", "bar_channel_score", "FactSales", "渠道熵权得分", True),
    ]:
        set_visual_sort(page, vname, table, field, is_measure=is_measure)


def try_gradients() -> None:
    """为两个矩阵叠加背景渐变色（失败不阻断构建）。"""
    targets = [
        ("matrix_weekday_hour", "time", "FactSales.销售金额", "FactSales", "金额"),
        ("matrix_product_channel", "product", "FactSales.销售金额", "FactSales", "金额"),
        ("matrix_coverage", "product", "FactSales.产品数", "DimProduct", "product_name"),
    ]
    for vname, page, field, table, column in targets:
        run_pbi(
            "format", "--report-path", str(REPORT_DIR), "background-gradient", vname,
            "--page", page, "--input-table", table, "--input-column", column,
            "--field", field, "--min-color", "#FFFFFF", "--max-color", "#9CC3E6",
            check=False,
        )


def main() -> None:
    print("[1/4] 生成 Power BI 数据表 ...")
    built = build_mart()
    metrics = built["metrics"]

    print("[2/4] 初始化 PBIP 工程、TMDL 语义模型与 6 个页面 ...")
    setup_project(metrics)

    print("[3/4] 构建 6 页视觉对象与字段绑定 ...")
    build_overview()
    build_time()
    build_product()
    build_region()
    build_channel()
    build_appendix()
    normalize_visuals()

    print("[4/4] 校验 PBIR 结构 ...")
    res = run_pbi("--json", "report", "--path", str(REPORT_DIR), "validate", "--full")
    print(res.stdout.strip())
    print("完成：", PBI_DIR / f"{NAME}.pbip")


if __name__ == "__main__":
    main()