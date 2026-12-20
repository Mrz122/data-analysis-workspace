# -*- coding: utf-8 -*-
"""构建 07_BI看板/喜茶经营看板.html（本地单页 ECharts 看板，数据全部来自预聚合表）。

用法：python build_dashboard.py
输出：喜茶经营看板.html（依赖同目录 assets/echarts.min.js）
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import DWD_PARQUET, OUT  # noqa: E402
from util import load_json  # noqa: E402

LISTS = OUT / "lists"
agg = load_json(OUT / "03_总览与一二级聚合.json")
adv = load_json(OUT / "04_专题分析与检验.json")
mdl = load_json(OUT / "05_探索建模.json")
qual = load_json(OUT / "01_数据质量与数据契约.json")
sqlqa = load_json(OUT / "02_SQL对账.json")
dwd = pd.read_parquet(DWD_PARQUET)
dwd["sale_date"] = dwd["sale_date"].astype(str)

months = [f"2025-{i:02d}" for i in range(1, 13)]
provinces = [p["province"] for p in agg["region"]["provinces"]]
channels = [c["channel"] for c in agg["channel"]["list"]]
products = [p["product_name"] for p in agg["product"]["list"]]
cities = [c["city"] for c in agg["region"]["cities"]]

m_i = {m: i for i, m in enumerate(months)}
p_i = {p: i for i, p in enumerate(provinces)}
c_i = {c: i for i, c in enumerate(channels)}
pr_i = {p: i for i, p in enumerate(products)}
ci_i = {c: i for i, c in enumerate(cities)}

# ---------- 汇总立方 1：月份 × 省 ----------
g = dwd.groupby(["month", "province"])
c_mp = []
for (mo, pv), sub in g:
    c_mp.append([m_i[mo], p_i[pv], int(len(sub)), int(sub["qty"].sum()), round(float(sub["amount"].sum()), 2),
                 int(sub["order_key"].nunique()), int(sub["is_multi"].sum()),
                 int(sub.drop_duplicates(["store_name", "sale_date"]).shape[0]), int(sub["store_name"].nunique())])

# ---------- 立方 2：月份 × 渠道 × 省 ----------
c_mcp = []
for (mo, ch, pv), sub in dwd.groupby(["month", "channel", "province"]):
    c_mcp.append([m_i[mo], c_i[ch], p_i[pv], int(len(sub)), int(sub["qty"].sum()),
                  round(float(sub["amount"].sum()), 2), int(sub["is_multi"].sum())])

# ---------- 立方 3：产品 × 月份 × 省 ----------
c_pmp = []
for (pr, mo, pv), sub in dwd.groupby(["product_name", "month", "province"]):
    c_pmp.append([pr_i[pr], m_i[mo], p_i[pv], int(len(sub)), int(sub["qty"].sum()), round(float(sub["amount"].sum()), 2)])

# ---------- 立方 4：周内 × 小时 × 月份 × 省 ----------
c_whmp = []
for (wd, hr, mo, pv), sub in dwd.groupby(["weekday", "hour", "month", "province"]):
    c_whmp.append([int(wd), int(hr), m_i[mo], p_i[pv], int(len(sub)), round(float(sub["amount"].sum()), 2)])

# ---------- 日历天数：月份 × 周内 ----------
dim_date = pd.read_parquet(DWD_PARQUET.parent / "dim_date.parquet")
dim_date["month_num"] = pd.to_datetime(dim_date["sale_date"]).dt.month
days_mw = [[int(((dim_date["month_num"] == m) & (dim_date["weekday"] == w)).sum()) for w in range(1, 8)] for m in range(1, 13)]
days_yw = [int((dim_date["weekday"] == w).sum()) for w in range(1, 8)]

# ---------- 城市 × 月 ----------
c_city_month = []
for (ct, mo), sub in dwd.groupby(["city", "month"]):
    c_city_month.append([ci_i[ct], m_i[mo], int(len(sub)), int(sub["qty"].sum()), round(float(sub["amount"].sum()), 2)])

# ---------- 门店 × 月 ----------
stores_all = dwd.groupby("store_name").agg(
    province=("province", "first"), city=("city", "first"), district=("district", "first"),
    records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
    active_days=("sale_date", "nunique"), product_width=("product_name", "nunique"),
    active_from=("sale_date", "min"), active_to=("sale_date", "max")).reset_index()
stores_all["amount"] = stores_all["amount"].round(2)
stores_all["is_valid"] = stores_all["active_days"] >= 90
stores_all["avg_daily_amount"] = (stores_all["amount"] / stores_all["active_days"]).round(2)
stores_all["avg_daily_records"] = (stores_all["records"] / stores_all["active_days"]).round(2)
stores_all["unit_price"] = (stores_all["amount"] / stores_all["qty"]).round(2)
stores_all = stores_all.sort_values("amount", ascending=False).reset_index(drop=True)
st_i = {s: i for i, s in enumerate(stores_all["store_name"])}
c_store_month = []
for (s, mo), sub in dwd.groupby(["store_name", "month"]):
    c_store_month.append([st_i[s], m_i[mo], int(len(sub)), int(sub["qty"].sum()),
                          round(float(sub["amount"].sum()), 2), int(sub["sale_date"].nunique())])

rfm_csv = pd.read_csv(LISTS / "门店RFM代理分层.csv", encoding="utf-8-sig").set_index("store_name")
clu_csv = pd.read_csv(LISTS / "门店画像聚类.csv", encoding="utf-8-sig").set_index("store_name")
eff_csv = pd.read_csv(LISTS / "一维_门店效率.csv", encoding="utf-8-sig").set_index("store_name")

store_rows = []
for _, s in stores_all.iterrows():
    nm = s["store_name"]
    row = {
        "name": nm, "province": s["province"], "city": s["city"], "district": s["district"],
        "records": int(s["records"]), "qty": int(s["qty"]), "amount": round(float(s["amount"]), 2),
        "active_days": int(s["active_days"]), "avg_daily_amount": round(float(s["avg_daily_amount"]), 2),
        "avg_daily_records": round(float(s["avg_daily_records"]), 2), "unit_price": round(float(s["unit_price"]), 2),
        "product_width": int(s["product_width"]), "is_valid": bool(s["is_valid"]),
        "cluster_name": clu_csv.loc[nm, "cluster_name"] if nm in clu_csv.index else "低样本（不参与聚类）",
        "quadrant": eff_csv.loc[nm, "quadrant"] if nm in eff_csv.index else "低样本（不参与门店效率）",
        "r_score": int(rfm_csv.loc[nm, "r_score"]) if nm in rfm_csv.index else None,
        "f_score": int(rfm_csv.loc[nm, "f_score"]) if nm in rfm_csv.index else None,
        "m_score": int(rfm_csv.loc[nm, "m_score"]) if nm in rfm_csv.index else None,
        "rfm_sum": int(rfm_csv.loc[nm, "rfm_sum"]) if nm in rfm_csv.index else None,
    }
    store_rows.append(row)

# ---------- 产品静态 ----------
product_rows = []
for p in agg["product"]["list"]:
    product_rows.append({
        "name": p["product_name"], "records": p["records"], "qty": p["qty"], "amount": p["amount"],
        "amount_share": p["amount_share"], "qty_share": p["qty_share"], "unit_price": p["unit_price"],
        "stores_valid": p["stores_valid"], "store_coverage_rate": p["store_coverage_rate"],
        "abc_main": p["abc_main"], "abc_sens": p["abc_sens"], "quadrant": p["quadrant"],
        "coverage_quadrant": p["coverage_quadrant"], "is_low_sample": bool(p["is_low_sample"]),
        "cities_count": p["cities_count"], "rank_qty": p["rank_qty"],
    })

pc_csv = pd.read_csv(LISTS / "二维_产品x渠道.csv", encoding="utf-8-sig")
product_channel = [[pr_i[r["product_name"]], c_i[r["channel"]], int(r["records"]), int(r["qty"]),
                    round(float(r["amount"]), 2), round(float(r["unit_price"]), 2), round(float(r["share_in_product"]), 4)]
                   for _, r in pc_csv.iterrows()]

ch_period_csv = pd.read_csv(LISTS / "二维_渠道x时段_金额.csv", encoding="utf-8-sig")
periods = ["凌晨", "上午", "午间", "下午", "晚间", "深夜"]
channel_period = []
for _, r in ch_period_csv.iterrows():
    tot = sum(float(r[pp]) for pp in periods)
    for pp in periods:
        channel_period.append([c_i[r["channel"]], periods.index(pp), round(float(r[pp]), 2),
                               round(float(r[pp]) / tot, 4) if tot else 0])

scorecard = adv["channel_scorecard"]
sc_rows = []
for row in scorecard["scorecard_rows"]:
    ch = row["channel"]
    sc_rows.append({
        "channel": ch, "score_entropy": row["score_entropy"], "rank_entropy": row["rank_entropy"],
        "score_critic": row["score_critic"], "rank_critic": row["rank_critic"],
        "score_equal": row["score_equal"], "rank_equal": row["rank_equal"],
        "boot_rank_mode": row["boot_rank_mode"], "boot_prob_rank1": row["boot_prob_rank1"],
        "rank_distribution": scorecard["bootstrap"]["per_channel"][ch]["rank_distribution"],
        "score_ci95": scorecard["bootstrap"]["per_channel"][ch]["score_ci95"],
    })

# ---------- 城市列表 ----------
city_rows = [[c["province"], c["city"], int(c["records"]), int(c["qty"]), round(float(c["amount"]), 2),
              int(c["stores"]), round(float(c["amount_share"]), 4), bool(c["is_low_sample"])] for c in agg["region"]["cities"]]

# ---------- 模型 ----------
cls_rows = [{
    "model": m["model"], "valid_pr_auc": m["valid"]["pr_auc"], "valid_roc_auc": m["valid"]["roc_auc"],
    "test_pr_auc": m["test"]["pr_auc"], "test_roc_auc": m["test"]["roc_auc"], "test_brier": m["test"]["brier"],
    "test_top10pct_lift": m["test"]["top10pct_lift"],
} for m in mdl["classification"]["models"]]
fc_rows = [{
    "model": m["model"], "valid_wape": m["valid"]["wape"], "test_wape": m["test"]["wape"],
    "test_mae": m["test"]["mae"], "test_bias": m["test"]["bias"],
} for m in mdl["forecasting"]["models"]]

# ---------- 口径/质量摘要 ----------
qual_summary = {
    "checks_total": len(qual["checks"]), "checks_passed": int(sum(bool(v) for v in qual["checks"].values())),
    "all_checks_passed": qual["all_checks_passed"],
    "order_audit": {k: qual["order_audit"][k] for k in ["unique_order_ids", "order_ids_with_multi_rows", "order_ids_cross_date",
                                                        "order_ids_cross_store", "order_ids_cross_channel", "order_keys", "order_keys_multi_row"]},
    "multi_key_detail": qual["order_audit"]["multi_key_detail"],
    "coverage": {k: qual["coverage"][k] for k in ["stores", "valid_stores", "active_store_days", "store_active_days_min",
                                                   "store_active_days_max", "store_active_days_median", "stores_active_lt90"]},
    "low_sample": qual["low_sample"]["records"],
    "price_structure": qual["price_structure"],
    "sql_all_ok": sqlqa["all_ok"], "sql_views": sqlqa["views_verified_count"],
    "sql_views_created": sqlqa["views_created_count"], "sql_views_verified": sqlqa["views_verified_count"],
    "sql_cell_level_views": sqlqa["cell_level_view_count"], "sql_scope": sqlqa["reconciliation_scope"],
}

# ---------- 敏感性（单杯/多杯） ----------
sens = adv["sensitivity"]
single_ch = [{"channel": row["channel"], "all_price": row["all_price"], "single_price": row["single_price"],
              "multi_record_share": row["multi_record_share"]} for row in sens["single_cup_price"]["channel_compare"]]

payload = {
    "meta": {
        "title": "江浙沪喜茶订单经营分析看板（2025）",
        "source": "江浙沪喜茶订单数据集（天池 235565）；本地分析，仅展示汇总指标",
        "rows": int(len(dwd)), "generated_from": "out/01–05 + lists/*.csv",
    },
    "months": months, "provinces": provinces, "channels": channels, "products": products, "cities": cities, "periods": periods,
    "c_mp": c_mp, "c_mcp": c_mcp, "c_pmp": c_pmp, "c_whmp": c_whmp,
    "days_mw": days_mw, "days_yw": days_yw,
    "c_city_month": c_city_month, "c_store_month": c_store_month,
    "stores": store_rows, "cities": city_rows, "product_rows": product_rows, "product_channel": product_channel,
    "channel_period": channel_period, "scorecard": {"rows": sc_rows, "tiers": scorecard.get("tiers", []),
                                                     "interpretation": scorecard.get("interpretation", ""),
                                                     "weights_entropy": scorecard["weights"]["entropy"],
                                                     "weights_critic": scorecard["weights"]["critic"],
                                                     "normalized": scorecard["normalized_values"],
                                                     "indicators": [x["name"] for x in scorecard["candidate_indicators"]],
                                                     "used": scorecard["collinearity"]["indicators_used"],
                                                     "dropped": scorecard["collinearity"]["dropped"]},
    "scorecard_raw": agg["channel"]["list"],
    "holiday": agg["time"]["holiday"],
    "day_type": agg["time"]["day_type"], "day_type_summary": agg["time"]["day_type_summary"],
    "product_quadrant": agg["product"]["quadrant"],
    "coverage_matrix": {"cut_x": agg["product"]["coverage_matrix"]["cut_x"], "cut_y": agg["product"]["coverage_matrix"]["cut_y"],
                        "cut_note": agg["product"]["coverage_matrix"]["cut_note"], "sample": agg["product"]["coverage_matrix"]["sample"]},
    "qty_band": agg["quantity_price_structure"]["qty_band"],
    "price_band": agg["quantity_price_structure"]["price_band"],
    "sensitivity": {"single_channel": single_ch, "outlier_records": sens["price_outlier"]["flagged_records"],
                    "outlier_share": sens["price_outlier"]["flagged_record_share"],
                    "outlier_amount_share": sens["price_outlier"]["flagged_amount_share"],
                    "outlier_eligible_cells": sens["price_outlier"]["eligible_cells"],
                    "outlier_total_cells": sens["price_outlier"]["total_cells"],
                    "outlier_min_cell_records": sens["price_outlier"]["min_cell_records"],
                    "outlier_excluded_small_flags": sens["price_outlier"]["excluded_small_cell_flags"],
                    "outlier_cells": sens["price_outlier"]["flagged_cells"],
                    "outlier_rule": sens["price_outlier"]["rule"],
                    "multi_price": sens["single_cup_price"]["multi_unit_price"],
                    "single_price": sens["single_cup_price"]["single_unit_price"],
                    "single_record_share": sens["single_cup_price"]["single_record_share"]},
    "cls_models": cls_rows, "fc_models": fc_rows,
    "cls_best": mdl["classification"]["best_by_valid_pr_auc"],
    "cls_test_best": mdl["classification"].get("test_best_pr_auc"),
    "cls_caveat": mdl["classification"].get("selection_caveat"),
    "fc_caveats": mdl["forecasting"].get("caveats", []),
    "fc_best": mdl["forecasting"]["best_by_valid_wape"],
    "cls_gain": mdl["classification"]["gain_vs_baseline_test"],
    "fc_gain": mdl["forecasting"]["gain_vs_baseline_test"],
    "fc_gain_best_naive": mdl["forecasting"]["gain_vs_best_naive_test"],
    "quality": qual_summary,
    "store_rfm": {"segments": adv["store_rfm_proxy"]["segments"], "recency_note": adv["store_rfm_proxy"]["recency_note"],
                  "appendix_note": adv["store_rfm_proxy"].get("appendix_note", "")},
    "store_kmeans": {"best_k": adv["store_kmeans"]["best_k"] if "best_k" in adv["store_kmeans"] else adv["store_kmeans"]["k_selection"]["best_k"],
                     "candidates": adv["store_kmeans"]["k_selection"]["candidates"],
                     "clusters": adv["store_kmeans"]["clusters"], "ari": adv["store_kmeans"]["bootstrap_ari"],
                     "appendix_note": adv["store_kmeans"].get("appendix_note", "")},
}

data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
tpl = (HERE / "template.html").read_text(encoding="utf-8")
html = tpl.replace("__DASHBOARD_DATA__", data_json)
out_path = HERE / "喜茶经营看板.html"
out_path.write_text(html, encoding="utf-8")
print("saved", out_path, "bytes", out_path.stat().st_size)
print("payload bytes", len(data_json), "cubes", {k: len(payload[k]) for k in ["c_mp", "c_mcp", "c_pmp", "c_whmp", "c_city_month", "c_store_month"]})