# -*- coding: utf-8 -*-
"""S2 SQL 口径对账：执行 02_聚合口径.sql 生成 24 个视图，并逐视图与 Pandas 结果核对。

对账范围：
- 24 个视图全部执行断言（行数与逐列比对）；
- 其中 6 张二维交叉表（v_month_channel、v_weekday_hour、v_product_channel、v_store_channel、
  v_store_product、v_product_region）按「单元格」逐格核对，而不是只核对总计。

配套文件：
- 02_聚合口径.sql：SQLite 聚合视图（本脚本执行）；
- 03_MySQL存储过程.sql：MySQL 存储过程，已在本机 MySQL 5.7.36 的 heytea_2025 库独立执行验证。

输出：out/02_SQL对账.json
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))

from paths import DB_PATH, DWD_PARQUET, OUT, SQL  # noqa: E402
from util import save_json  # noqa: E402

dwd = pd.read_parquet(DWD_PARQUET)
dim_date = pd.read_parquet(DWD_PARQUET.parent / "dim_date.parquet")
dwd["is_weekend_int"] = dwd["is_weekend"].astype(int)
N = len(dwd)
TOTAL_AMT = round(float(dwd["amount"].sum()), 2)
TOTAL_QTY = int(dwd["qty"].sum())

con = sqlite3.connect(DB_PATH)
sql_script = (SQL / "02_聚合口径.sql").read_text(encoding="utf-8")
con.executescript(sql_script)


def q(sql):
    return pd.read_sql_query(sql, con)


issues = []

CROSS_VIEWS = {
    "v_month_channel", "v_weekday_hour", "v_product_channel",
    "v_store_channel", "v_store_product", "v_product_region",
}


def compare_view(name, sql_df, pd_df, keys, str_cols=(), tol_map=None, tol=0.011):
    """逐行逐列核对 SQL 视图与 Pandas 结果。键列统一转字符串后做全外连接。"""
    s, p = sql_df.copy(), pd_df.copy()
    for k in keys:
        s[k] = s[k].astype(str)
        p[k] = p[k].astype(str)
    val_cols = [c for c in p.columns if c not in keys]
    unmatched = 0
    missing_cols = [c for c in val_cols if c not in s.columns]
    problems = []
    cells = 0
    maxdiff = 0.0
    dup_s = int(s.duplicated(keys).sum())
    dup_p = int(p.duplicated(keys).sum())
    if len(s) != len(p):
        problems.append({"column": "__rows__", "sql_rows": int(len(s)), "pd_rows": int(len(p))})
    if dup_s or dup_p or missing_cols:
        problems.append({"column": "__structure__", "duplicate_keys_sql": dup_s, "duplicate_keys_pd": dup_p, "missing_cols": missing_cols})
    m = s.merge(p, on=keys, how="outer", suffixes=("__sql", "__pd"), indicator=True)
    unmatched = int((m["_merge"] != "both").sum())
    if unmatched:
        bad = m.loc[m["_merge"] != "both", keys].head(5).astype(str).to_dict("records")
        problems.append({"column": "__keys__", "unmatched": unmatched, "examples": bad})
    both = m[m["_merge"] == "both"]
    for col in val_cols:
        if col not in s.columns:
            continue
        a = both[f"{col}__sql"]
        b = both[f"{col}__pd"]
        if col in str_cols:
            bad = a.astype(str) != b.astype(str)
            nm = int(bad.sum())
            cells += int(len(both))
            if nm:
                ex = both.loc[bad, keys + [f"{col}__sql", f"{col}__pd"]].head(3).astype(str).to_dict("records")
                problems.append({"column": col, "mismatches": nm, "examples": ex})
        else:
            av = pd.to_numeric(a, errors="coerce")
            bv = pd.to_numeric(b, errors="coerce")
            is_int = pd.api.types.is_integer_dtype(p[col])
            diff = (av - bv).abs()
            md = float(diff.max()) if len(diff) else 0.0
            if np.isnan(md):
                md = 0.0
            maxdiff = max(maxdiff, md)
            if is_int:
                allowed = 0.0
            elif tol_map and col in tol_map:
                allowed = tol_map[col]
            elif "share" in col or col == "monthly_cv":
                allowed = 0.00011
            else:
                allowed = tol
            nm = int((diff > allowed + 1e-12).sum())
            cells += int(len(both))
            if nm:
                ex = both.loc[diff > allowed + 1e-12, keys + [f"{col}__sql", f"{col}__pd"]].head(3).astype(str).to_dict("records")
                problems.append({"column": col, "mismatches": nm, "max_abs_diff": round(md, 6), "allowed": allowed, "examples": ex})
    ok = len(problems) == 0
    info = {
        "ok": bool(ok), "rows": int(len(p)), "cells_checked": int(cells),
        "max_abs_diff": round(maxdiff, 6), "cell_level": bool(name in CROSS_VIEWS),
    }
    if problems:
        info["problems"] = problems
        issues.append({"check": name, "problems": problems})
    return info


views = {}
dwd["_valid_store"] = dwd["store_name"].where(dwd["is_valid_store"])

# ---------- 1 v_overview_kpi ----------
k = q("SELECT * FROM v_overview_kpi").iloc[0].to_dict()
p = {
    "records": len(dwd), "qty": int(dwd["qty"].sum()), "amount": round(float(dwd["amount"].sum()), 2),
    "stores": dwd["store_name"].nunique(), "products": dwd["product_name"].nunique(),
    "channels": dwd["channel"].nunique(), "provinces": dwd["province"].nunique(),
    "cities": dwd["city"].nunique(), "districts": dwd["district"].nunique(),
    "days": dwd["sale_date"].nunique(), "est_orders": dwd["order_key"].nunique(),
    "active_store_days": dwd.groupby(["store_name", "sale_date"]).ngroups,
    "avg_record_amount": round(dwd["amount"].sum() / len(dwd), 2),
    "avg_unit_price": round(dwd["amount"].sum() / dwd["qty"].sum(), 2),
    "avg_est_order_amount": round(dwd["amount"].sum() / dwd["order_key"].nunique(), 2),
    "avg_amount_per_store_active_day": round(dwd["amount"].sum() / dwd.groupby(["store_name", "sale_date"]).ngroups, 2),
    "avg_records_per_store_active_day": round(len(dwd) / dwd.groupby(["store_name", "sale_date"]).ngroups, 2),
    "multi_record_share": round(float(dwd["is_multi"].mean()), 4),
    "multi_qty_share": round(float(dwd.loc[dwd["is_multi"], "qty"].sum() / dwd["qty"].sum()), 4),
    "same_key_multi_row_share": round(float(dwd["is_key_multi"].mean()), 6),
}
ov_rows = []
for col, val in p.items():
    sv = k[col]
    allowed = 0.0002 if ("share" in col) else (0.011 if isinstance(val, float) or isinstance(sv, float) else 0)
    ok = abs(float(sv) - float(val)) <= allowed + 1e-12
    ov_rows.append({"check": f"overview.{col}", "sql": sv, "pandas": val, "ok": bool(ok)})
    if not ok:
        issues.append({"check": f"overview.{col}", "sql": str(sv), "pandas": str(val)})
views["v_overview_kpi"] = {"ok": all(x["ok"] for x in ov_rows), "rows": 1, "cells_checked": len(ov_rows),
                           "max_abs_diff": round(max(abs(float(x["sql"]) - float(x["pandas"])) for x in ov_rows), 6), "cell_level": False}

# ---------- 2 v_monthly ----------
m_pd = (dwd.groupby("month").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
                                  active_stores=("store_name", "nunique")).reset_index())
m_pd["amount"] = m_pd["amount"].round(2)
m_pd["active_store_days"] = m_pd["month"].map(dwd.drop_duplicates(["month", "store_name", "sale_date"]).groupby("month").size())
m_pd["valid_active_store_days"] = m_pd["month"].map(
    dwd[dwd["is_valid_store"]].drop_duplicates(["month", "store_name", "sale_date"]).groupby("month").size()).fillna(0).astype(int)
m_pd["qty_share"] = (m_pd["qty"] / TOTAL_QTY).round(4)
m_sql = q("SELECT month, records, qty, amount, qty_share, active_stores, active_store_days, valid_active_store_days FROM v_monthly")
views["v_monthly"] = compare_view("v_monthly", m_sql, m_pd, ["month"])

# ---------- 3 v_weekday（含 active_store_days 修正） ----------
wd_pd = dwd.groupby(["weekday", "weekday_name", "is_weekend_int"]).agg(
    records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
wd_pd = wd_pd.rename(columns={"is_weekend_int": "is_weekend"})
wd_pd["amount"] = wd_pd["amount"].round(2)
wd_pd["active_store_days"] = wd_pd["weekday"].map(
    dwd.drop_duplicates(["weekday", "store_name", "sale_date"]).groupby("weekday").size()).astype(int)
wd_pd["amount_share"] = (wd_pd["amount"] / TOTAL_AMT).round(4)
wd_pd["avg_record_amount"] = (wd_pd["amount"] / wd_pd["records"]).round(2)
wd_sql = q("SELECT weekday, weekday_name, is_weekend, records, qty, amount, active_store_days, amount_share, avg_record_amount FROM v_weekday")
views["v_weekday"] = compare_view("v_weekday", wd_sql, wd_pd, ["weekday"], str_cols=["weekday_name"])

# ---------- 4 v_hour ----------
h_pd = dwd.groupby("hour").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
h_pd["amount"] = h_pd["amount"].round(2)
h_pd["amount_share"] = (h_pd["amount"] / TOTAL_AMT).round(4)
views["v_hour"] = compare_view("v_hour", q("SELECT hour, records, qty, amount, amount_share FROM v_hour"), h_pd, ["hour"])

# ---------- 5 v_period ----------
pe_pd = dwd.groupby("period").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
pe_pd["amount"] = pe_pd["amount"].round(2)
pe_pd["amount_share"] = (pe_pd["amount"] / TOTAL_AMT).round(4)
pe_pd["avg_record_amount"] = (pe_pd["amount"] / pe_pd["records"]).round(2)
pe_pd["unit_price"] = (pe_pd["amount"] / pe_pd["qty"]).round(2)
views["v_period"] = compare_view("v_period", q("SELECT period, records, qty, amount, amount_share, avg_record_amount, unit_price FROM v_period"), pe_pd, ["period"])

# ---------- 6 v_day_type ----------
dt_pd = dwd.groupby("day_type").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
dt_pd["amount"] = dt_pd["amount"].round(2)
dt_pd["days"] = dt_pd["day_type"].map(dim_date.groupby("day_type").size())
dt_pd["avg_daily_amount"] = (dt_pd["amount"] / dt_pd["days"]).round(2)
dt_pd["avg_record_amount"] = (dt_pd["amount"] / dt_pd["records"]).round(2)
views["v_day_type"] = compare_view("v_day_type", q("SELECT day_type, records, qty, amount, days, avg_daily_amount, avg_record_amount FROM v_day_type"), dt_pd, ["day_type"])

# ---------- 7 v_month_channel（二维，逐单元格） ----------
mc_pd = dwd.groupby(["month", "channel"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
mc_pd["amount"] = mc_pd["amount"].round(2)
mc_pd["share_in_month"] = (mc_pd["amount"] / mc_pd["month"].map(mc_pd.groupby("month")["amount"].sum())).round(4)
mc_pd["share_of_channel"] = (mc_pd["amount"] / mc_pd["channel"].map(mc_pd.groupby("channel")["amount"].sum())).round(4)
views["v_month_channel"] = compare_view("v_month_channel", q("SELECT * FROM v_month_channel"), mc_pd, ["month", "channel"])

# ---------- 8 v_weekday_hour（二维，逐单元格） ----------
wh_pd = dwd.groupby(["weekday", "weekday_name", "is_weekend_int", "hour", "period"]).agg(
    records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index().rename(columns={"is_weekend_int": "is_weekend"})
wh_pd["amount"] = wh_pd["amount"].round(2)
views["v_weekday_hour"] = compare_view("v_weekday_hour", q("SELECT * FROM v_weekday_hour"), wh_pd,
                                       ["weekday", "hour"], str_cols=["weekday_name", "period"])

# ---------- 9 v_product_abc ----------
abc_pd = dwd.groupby("product_name").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
                                         stores_count=("store_name", "nunique"), cities_count=("city", "nunique"),
                                         months_covered=("month", "nunique")).reset_index()
abc_pd = abc_pd.sort_values(["amount", "product_name"], ascending=[False, True]).reset_index(drop=True)
abc_pd["amount"] = abc_pd["amount"].round(2)
abc_pd["rank_amount"] = np.arange(1, len(abc_pd) + 1)
abc_pd["rank_qty"] = abc_pd["qty"].rank(ascending=False, method="min").astype(int)
abc_pd["unit_price"] = (abc_pd["amount"] / abc_pd["qty"]).round(2)
abc_pd["amount_share"] = (abc_pd["amount"] / TOTAL_AMT).round(4)
abc_pd["qty_share"] = (abc_pd["qty"] / TOTAL_QTY).round(4)
abc_pd["cum_amount_share"] = (abc_pd["amount"].cumsum() / TOTAL_AMT).round(4)
abc_pd["abc_main"] = np.where(abc_pd["cum_amount_share"] <= 0.80 + 1e-9, "A", np.where(abc_pd["cum_amount_share"] <= 0.95 + 1e-9, "B", "C"))
abc_pd["abc_sens"] = np.where(abc_pd["cum_amount_share"] <= 0.70 + 1e-9, "A", np.where(abc_pd["cum_amount_share"] <= 0.90 + 1e-9, "B", "C"))
abc_sql = q("SELECT product_name, records, qty, amount, stores_count, cities_count, months_covered, rank_amount, rank_qty, unit_price, cum_amount_share, abc_main, abc_sens, amount_share, qty_share FROM v_product_abc")
views["v_product_abc"] = compare_view(
    "v_product_abc", abc_sql, abc_pd, ["product_name"],
    str_cols=["abc_main", "abc_sens"], tol_map={"cum_amount_share": 0.0006, "amount_share": 0.00011, "qty_share": 0.00011},
)

# ---------- 10 v_product_channel（二维，逐单元格） ----------
pc_pd = dwd.groupby(["product_name", "channel"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
pc_pd["amount"] = pc_pd["amount"].round(2)
pc_pd["unit_price"] = (pc_pd["amount"] / pc_pd["qty"]).round(2)
pc_pd["share_in_product"] = (pc_pd["amount"] / pc_pd["product_name"].map(pc_pd.groupby("product_name")["amount"].sum())).round(4)
views["v_product_channel"] = compare_view("v_product_channel", q("SELECT * FROM v_product_channel"), pc_pd, ["product_name", "channel"])

# ---------- 11 v_product_region（二维，逐单元格） ----------
pr_pd = dwd.groupby(["product_name", "province"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
pr_pd["amount"] = pr_pd["amount"].round(2)
pr_pd["share_in_product"] = (pr_pd["amount"] / pr_pd["product_name"].map(pr_pd.groupby("product_name")["amount"].sum())).round(4)
views["v_product_region"] = compare_view("v_product_region", q("SELECT * FROM v_product_region"), pr_pd, ["product_name", "province"])

# ---------- 12 v_qty_band ----------
qb_pd = dwd.groupby("qty").agg(records=("qty", "size"), qty_sum=("qty", "sum"), amount=("amount", "sum")).reset_index().rename(columns={"qty": "qty_value", "qty_sum": "qty"})
qb_pd["amount"] = qb_pd["amount"].round(2)
qb_pd["avg_record_amount"] = (qb_pd["amount"] / qb_pd["records"]).round(2)
qb_pd["unit_price"] = (qb_pd["amount"] / qb_pd["qty"]).round(2)
qb_pd["record_share"] = (qb_pd["records"] / N).round(4)
qb_pd["qty_share"] = (qb_pd["qty"] / TOTAL_QTY).round(4)
qb_pd["amount_share"] = (qb_pd["amount"] / TOTAL_AMT).round(4)
views["v_qty_band"] = compare_view("v_qty_band", q("SELECT * FROM v_qty_band"), qb_pd, ["qty_value"])

# ---------- 13 v_price_band ----------
pb_pd = dwd.groupby("price_band").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
pb_pd["amount"] = pb_pd["amount"].round(2)
pb_pd["record_share"] = (pb_pd["records"] / N).round(4)
views["v_price_band"] = compare_view("v_price_band", q("SELECT * FROM v_price_band"), pb_pd, ["price_band"], str_cols=["price_band"])

# ---------- 14 v_region ----------
rg_pd = dwd.groupby(["province", "city", "district"]).agg(
    records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
    stores=("store_name", "nunique"), valid_stores=("_valid_store", "nunique"),
    days=("sale_date", "nunique")).reset_index()
rg_pd["amount"] = rg_pd["amount"].round(2)
rg_pd["share_in_province"] = (rg_pd["amount"] / rg_pd["province"].map(rg_pd.groupby("province")["amount"].sum())).round(4)
rg_pd["share_total"] = (rg_pd["amount"] / TOTAL_AMT).round(4)
views["v_region"] = compare_view("v_region", q("SELECT * FROM v_region"), rg_pd, ["province", "city", "district"])

# ---------- 15 v_province ----------
pv_pd = dwd.groupby("province").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
                                    cities=("city", "nunique"), stores=("store_name", "nunique")).reset_index()
pv_pd["amount"] = pv_pd["amount"].round(2)
pv_pd["amount_share"] = (pv_pd["amount"] / TOTAL_AMT).round(4)
pv_pd["avg_record_amount"] = (pv_pd["amount"] / pv_pd["records"]).round(2)
pv_pd["unit_price"] = (pv_pd["amount"] / pv_pd["qty"]).round(2)
views["v_province"] = compare_view("v_province", q("SELECT * FROM v_province"), pv_pd, ["province"])

# ---------- 16 v_city ----------
ct_pd = dwd.groupby(["province", "city"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
                                              stores=("store_name", "nunique")).reset_index()
ct_pd["amount"] = ct_pd["amount"].round(2)
ct_pd["amount_share"] = (ct_pd["amount"] / TOTAL_AMT).round(4)
ct_pd["avg_record_amount"] = (ct_pd["amount"] / ct_pd["records"]).round(2)
ct_pd["unit_price"] = (ct_pd["amount"] / ct_pd["qty"]).round(2)
views["v_city"] = compare_view("v_city", q("SELECT * FROM v_city"), ct_pd, ["province", "city"])

# ---------- 17 v_store_efficiency ----------
v = dwd[dwd["is_valid_store"]]
se_pd = v.groupby("store_name").agg(
    province=("province", "first"), city=("city", "first"), district=("district", "first"),
    records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
    active_days=("sale_date", "nunique"), product_width=("product_name", "nunique"),
    channel_count=("channel", "nunique")).reset_index()
se_pd["amount"] = se_pd["amount"].round(2)
se_pd["avg_daily_amount"] = (se_pd["amount"] / se_pd["active_days"]).round(2)
se_pd["avg_daily_records"] = (se_pd["records"] / se_pd["active_days"]).round(2)
se_pd["avg_record_amount"] = (se_pd["amount"] / se_pd["records"]).round(2)
se_pd["unit_price"] = (se_pd["amount"] / se_pd["qty"]).round(2)
se_pd["avg_calendar_daily_amount"] = (se_pd["amount"] / 365).round(2)
se_pd["rank_avg_daily_amount"] = se_pd["avg_daily_amount"].rank(ascending=False, method="min").astype(int)
se_pd["rank_amount"] = se_pd["amount"].rank(ascending=False, method="min").astype(int)
views["v_store_efficiency"] = compare_view(
    "v_store_efficiency", q("SELECT * FROM v_store_efficiency"), se_pd, ["store_name"],
    str_cols=["province", "city", "district"],
)

# ---------- 18 v_store_rfm_proxy ----------
rfm_pd = v.groupby("store_name").agg(
    recency_days=("sale_date", lambda s: (pd.Timestamp("2025-12-31") - pd.to_datetime(s.max())).days),
    frequency_days=("sale_date", "nunique"), monetary=("amount", "sum")).reset_index()
rfm_pd["monetary"] = rfm_pd["monetary"].round(2)
n_rfm = len(rfm_pd)
rfm_pd["r_score"] = 5 - np.floor((rfm_pd["recency_days"].rank(method="min", ascending=True) - 1) * 5.0 / n_rfm).astype(int)
rfm_pd["f_score"] = np.ceil(rfm_pd["frequency_days"].rank(method="min", ascending=True) * 5.0 / n_rfm).astype(int)
rfm_pd["m_score"] = np.ceil(rfm_pd["monetary"].rank(method="min", ascending=True) * 5.0 / n_rfm).astype(int)
rfm_sql = q("SELECT store_name, recency_days, frequency_days, monetary, r_score, f_score, m_score FROM v_store_rfm_proxy")
views["v_store_rfm_proxy"] = compare_view("v_store_rfm_proxy", rfm_sql, rfm_pd, ["store_name"])
r1 = rfm_sql.set_index("store_name").sort_index()
r2 = rfm_pd.set_index("store_name").sort_index()
rfm_match = int(sum((r1[f"{c}_score"] == r2[f"{c}_score"]).sum() for c in ["r", "f", "m"]))

# ---------- 19 v_store_channel（二维，逐单元格） ----------
sc_pd = dwd.groupby(["store_name", "channel"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
sc_pd["amount"] = sc_pd["amount"].round(2)
sc_pd["share_in_store"] = (sc_pd["amount"] / sc_pd["store_name"].map(sc_pd.groupby("store_name")["amount"].sum())).round(4)
views["v_store_channel"] = compare_view("v_store_channel", q("SELECT * FROM v_store_channel"), sc_pd, ["store_name", "channel"])

# ---------- 20 v_store_product（二维，逐单元格） ----------
sp_pd = dwd.groupby(["store_name", "product_name"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
sp_pd["amount"] = sp_pd["amount"].round(2)
views["v_store_product"] = compare_view("v_store_product", q("SELECT * FROM v_store_product"), sp_pd, ["store_name", "product_name"])

# ---------- 21 v_channel_summary ----------
ch_pd = dwd.groupby("channel").agg(
    records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
    product_count=("product_name", "nunique"), store_count=("store_name", "nunique"),
    city_count=("city", "nunique"), months_covered=("month", "nunique")).reset_index()
ch_pd["amount"] = ch_pd["amount"].round(2)
ch_pd["amount_share"] = (ch_pd["amount"] / TOTAL_AMT).round(4)
ch_pd["qty_share"] = (ch_pd["qty"] / TOTAL_QTY).round(4)
ch_pd["avg_record_amount"] = (ch_pd["amount"] / ch_pd["records"]).round(2)
ch_pd["unit_price"] = (ch_pd["amount"] / ch_pd["qty"]).round(2)
views["v_channel_summary"] = compare_view("v_channel_summary", q("SELECT * FROM v_channel_summary"), ch_pd, ["channel"])

# ---------- 22 v_channel_monthly_cv ----------
cm_pd = dwd.groupby(["channel", "month"])["amount"].sum().reset_index()
cv_pd = cm_pd.groupby("channel")["amount"].agg(mean_month_amount="mean", sd_month_amount=lambda s: s.std(ddof=0)).reset_index()
cv_pd["mean_month_amount"] = cv_pd["mean_month_amount"].round(2)
cv_pd["sd_month_amount"] = cv_pd["sd_month_amount"].round(2)
cv_pd["monthly_cv"] = (cv_pd["sd_month_amount"] / cv_pd["mean_month_amount"]).round(4)
views["v_channel_monthly_cv"] = compare_view("v_channel_monthly_cv", q("SELECT * FROM v_channel_monthly_cv"), cv_pd, ["channel"])

# ---------- 23 v_channel_period ----------
cp_pd = dwd.groupby(["channel", "period"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
cp_pd["amount"] = cp_pd["amount"].round(2)
cp_pd["share_in_channel"] = (cp_pd["amount"] / cp_pd["channel"].map(cp_pd.groupby("channel")["amount"].sum())).round(4)
views["v_channel_period"] = compare_view("v_channel_period", q("SELECT * FROM v_channel_period"), cp_pd, ["channel", "period"])

# ---------- 24 v_channel_weekday ----------
cw_pd = dwd.groupby(["channel", "is_weekend_int"]).agg(records=("qty", "size"), amount=("amount", "sum")).reset_index().rename(columns={"is_weekend_int": "is_weekend"})
cw_pd["amount"] = cw_pd["amount"].round(2)
cw_pd["share_in_channel"] = (cw_pd["amount"] / cw_pd["channel"].map(cw_pd.groupby("channel")["amount"].sum())).round(4)
views["v_channel_weekday"] = compare_view("v_channel_weekday", q("SELECT * FROM v_channel_weekday"), cw_pd, ["channel", "is_weekend"])

# ---------- 汇总 ----------
created_views = sorted(r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='view'").fetchall())
verified_views = sorted(views.keys())
views_all_ok = all(v["ok"] for v in views.values())
cross_views = {k: {"ok": views[k]["ok"], "rows": views[k]["rows"], "cells_checked": views[k]["cells_checked"],
                    "max_abs_diff": views[k]["max_abs_diff"]} for k in sorted(CROSS_VIEWS)}
result = {
    "sql_file": "02_SQL口径/02_聚合口径.sql",
    "views_created": created_views,
    "views_verified": verified_views,
    "views_created_count": len(created_views),
    "views_verified_count": len(verified_views),
    "views_all_ok": bool(views_all_ok),
    "reconciliation_scope": (
        "24 个视图全部执行断言：18 个一维/汇总视图逐行核对全部输出列（或核心列），"
        "6 张二维交叉表（月份×渠道、周内×小时、产品×渠道、门店×渠道、门店×产品、产品×区域）按单元格逐格核对。"
    ),
    "views": views,
    "cross_tables": cross_views,
    "overview": ov_rows,
    "store_rfm_proxy": {"ok": views["v_store_rfm_proxy"]["ok"], "stores": n_rfm,
                        "score_cells_matched": rfm_match, "score_cells_total": n_rfm * 3},
    "cell_level_view_count": len(CROSS_VIEWS),
    "all_ok": len(issues) == 0 and len(created_views) == len(verified_views),
    "issues": issues,
}
save_json(result, OUT / "02_SQL对账.json")
con.close()

print("views created", len(created_views), "verified", len(verified_views), "all_ok", result["all_ok"])
for name, v in views.items():
    if not v["ok"]:
        print("FAIL", name, v.get("problems"))
print("RFM", result["store_rfm_proxy"])