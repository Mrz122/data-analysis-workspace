# -*- coding: utf-8 -*-
"""S3 总览指标、一维聚合、二维聚合与集中度。

输出：
  out/03_总览与一二级聚合.json
  out/lists/一维_*.csv、二维_*.csv、00_总览KPI.csv
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))

from contract import (  # noqa: E402
    ABC_MAIN, ABC_SENS, HOLIDAY_BLOCKS, PERIOD_ORDER, PRICE_BAND_ORDER, QTY_ORDER,
    VALID_STORE_MIN_DAYS, WEEKDAY_ORDER, holiday_map, holiday_window,
)
from paths import DWD_PARQUET, OUT  # noqa: E402
from util import hhi, norm_entropy, save_json  # noqa: E402

LISTS = OUT / "lists"
LISTS.mkdir(parents=True, exist_ok=True)

dwd = pd.read_parquet(DWD_PARQUET)
dwd["sale_date"] = dwd["sale_date"].astype(str)
dim_date = pd.read_parquet(DWD_PARQUET.parent / "dim_date.parquet")
dim_date["sale_date"] = dim_date["sale_date"].astype(str)
dim_store = pd.read_parquet(DWD_PARQUET.parent / "dim_store.parquet")

TOTAL_AMT = float(dwd["amount"].sum())
TOTAL_QTY = int(dwd["qty"].sum())
N = len(dwd)
VALID = dwd[dwd["is_valid_store"]]
VALID_STORES = int(VALID["store_name"].nunique())


def r(x, n=2):
    return None if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else round(float(x), n)


def conc(shares_dict, topks=(1, 3, 5, 10)):
    s = pd.Series(shares_dict).sort_values(ascending=False)
    out = {f"cr{k}": r(s.head(k).sum() / s.sum(), 4) for k in topks}
    out["hhi"] = r(hhi((s / s.sum()).tolist()), 1)
    out["norm_entropy"] = r(norm_entropy((s / s.sum()).tolist()), 4)
    out["n_groups"] = int(len(s))
    out["top3_names"] = list(s.head(3).index)
    return out


def agg_core(g):
    return pd.Series({
        "records": int(len(g)),
        "qty": int(g["qty"].sum()),
        "amount": r(g["amount"].sum(), 2),
    })


# ============ 1 总览 ============
overview = {
    "records": N,
    "qty": TOTAL_QTY,
    "amount": r(TOTAL_AMT, 2),
    "stores": int(dwd["store_name"].nunique()),
    "valid_stores": int(VALID["store_name"].nunique()),
    "products": int(dwd["product_name"].nunique()),
    "channels": int(dwd["channel"].nunique()),
    "provinces": int(dwd["province"].nunique()),
    "cities": int(dwd["city"].nunique()),
    "districts": int(dwd["district"].nunique()),
    "days": int(dwd["sale_date"].nunique()),
    "months": int(dwd["month"].nunique()),
    "unique_order_ids": int(dwd["order_id"].nunique()),
    "est_orders": int(dwd["order_key"].nunique()),
    "active_store_days": int(dwd.groupby(["store_name", "sale_date"]).ngroups),
    "avg_record_amount": r(TOTAL_AMT / N, 2),
    "avg_unit_price": r(TOTAL_AMT / TOTAL_QTY, 2),
    "avg_est_order_amount": r(TOTAL_AMT / dwd["order_key"].nunique(), 2),
    "avg_amount_per_store_active_day": r(TOTAL_AMT / dwd.groupby(["store_name", "sale_date"]).ngroups, 2),
    "avg_records_per_store_active_day": r(N / dwd.groupby(["store_name", "sale_date"]).ngroups, 2),
    "avg_store_calendar_daily_amount": r(TOTAL_AMT / (82 * 365), 2),
    "avg_store_active_daily_amount": r((dim_store["amount"] / dim_store["active_days"]).mean(), 2),
    "monthly_avg_amount": r(TOTAL_AMT / 12, 2),
    "multi_records": int(dwd["is_multi"].sum()),
    "multi_record_share": r(dwd["is_multi"].mean(), 4),
    "multi_qty_share": r(dwd.loc[dwd["is_multi"], "qty"].sum() / TOTAL_QTY, 4),
    "same_key_multi_row_share": r(dwd["is_key_multi"].mean(), 6),
    "avg_daily_amount": r(TOTAL_AMT / 365, 2),
    "avg_daily_records": r(N / 365, 2),
    "valid_store_amount_share": r(VALID["amount"].sum() / TOTAL_AMT, 6),
}
kpi_df = pd.Series(overview).reset_index()
kpi_df.columns = ["metric_key", "metric_value"]
kpi_df.to_csv(LISTS / "00_总览KPI.csv", index=False, encoding="utf-8-sig")

# 集中度
prod_amt = dwd.groupby("product_name")["amount"].sum()
chan_amt = dwd.groupby("channel")["amount"].sum()
store_amt = dwd.groupby("store_name")["amount"].sum()
city_amt = dwd.groupby("city")["amount"].sum()
prov_amt = dwd.groupby("province")["amount"].sum()
month_amt = dwd.groupby("month")["amount"].sum()
month_cv = float(month_amt.std(ddof=0) / month_amt.mean())
concentration = {
    "product": conc(prod_amt.to_dict()),
    "channel": conc(chan_amt.to_dict()),
    "store_all": conc(store_amt.to_dict(), topks=(1, 3, 5, 10)),
    "store_valid": conc(VALID.groupby("store_name")["amount"].sum().to_dict(), topks=(1, 3, 5, 10)),
    "city": conc(city_amt.to_dict()),
    "province": conc(prov_amt.to_dict()),
    "monthly": {
        "mean": r(month_amt.mean(), 2), "std_pop": r(month_amt.std(ddof=0), 2),
        "cv_pop": r(month_cv, 4), "max_month": str(month_amt.idxmax()), "max_amount": r(month_amt.max(), 2),
        "min_month": str(month_amt.idxmin()), "min_amount": r(month_amt.min(), 2),
        "max_min_ratio": r(month_amt.max() / month_amt.min(), 2),
    },
    "store_top10_share": r(store_amt.sort_values(ascending=False).head(10).sum() / TOTAL_AMT, 4),
}

# ============ 2 时间维度 ============
# 月度
m = dwd.groupby("month").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
                             active_stores=("store_name", "nunique")).reset_index()
m["active_store_days"] = dwd.drop_duplicates(["month", "store_name", "sale_date"]).groupby("month").size().values
m["valid_active_store_days"] = (VALID.drop_duplicates(["month", "store_name", "sale_date"]).groupby("month").size().values)
m["amount"] = m["amount"].round(2)
m["amount_share"] = (m["amount"] / TOTAL_AMT).round(4)
m["qty_share"] = (m["qty"] / TOTAL_QTY).round(4)
m["avg_amount_per_store_active_day"] = (m["amount"] / m["active_store_days"]).round(2)
m["avg_records_per_store_active_day"] = (m["records"] / m["active_store_days"]).round(2)
m["avg_record_amount"] = (m["amount"] / m["records"]).round(2)
m["unit_price"] = (m["amount"] / m["qty"]).round(2)
m["mom_rate"] = (m["amount"].pct_change()).round(4)
m["mom_amount_diff"] = m["amount"].diff().round(2)
m["seasonal_index"] = (m["amount"] / (TOTAL_AMT / 12)).round(4)
m["rank_amount"] = m["amount"].rank(ascending=False, method="min").astype(int)
m.to_csv(LISTS / "一维_月度.csv", index=False, encoding="utf-8-sig")
monthly = m.to_dict("records")

# 周内（自然日日均）
wd_days = dim_date.groupby("weekday_name").size().to_dict()
wd = dwd.groupby(["weekday", "weekday_name", "is_weekend"]).agg(
    records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index().sort_values("weekday")
# 活跃门店-日：按 周内 × 门店 × 自然日 去重计数（不是记录数）
wd_asd = dwd.drop_duplicates(["weekday", "store_name", "sale_date"]).groupby("weekday").size().to_dict()
wd["active_store_days"] = wd["weekday"].map(wd_asd).astype(int)
wd["amount"] = wd["amount"].round(2)
wd["days_in_year"] = wd["weekday_name"].map(wd_days)
wd["amount_share"] = (wd["amount"] / TOTAL_AMT).round(4)
wd["avg_daily_amount"] = (wd["amount"] / wd["days_in_year"]).round(2)
wd["avg_amount_per_store_active_day"] = (wd["amount"] / wd["active_store_days"]).round(2)
wd["avg_records_per_store_active_day"] = (wd["records"] / wd["active_store_days"]).round(2)
wd["avg_record_amount"] = (wd["amount"] / wd["records"]).round(2)
wd["unit_price"] = (wd["amount"] / wd["qty"]).round(2)
wd.to_csv(LISTS / "一维_周内.csv", index=False, encoding="utf-8-sig")
weekday_list = wd.to_dict("records")

wk = dwd.groupby("is_weekend").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
wk_days = dim_date.groupby("is_weekend").size().reset_index(name="days")
wk = wk.merge(wk_days, on="is_weekend")
wk["amount"] = wk["amount"].round(2)
wk["avg_daily_amount"] = (wk["amount"] / wk["days"]).round(2)
wk["avg_daily_records"] = (wk["records"] / wk["days"]).round(2)
wk["avg_record_amount"] = (wk["amount"] / wk["records"]).round(2)
wk["unit_price"] = (wk["amount"] / wk["qty"]).round(2)
wk["amount_share"] = (wk["amount"] / TOTAL_AMT).round(4)
wk["record_share"] = (wk["records"] / N).round(4)
# 注意：is_weekend 仅表示周六/周日；False 组包含法定节假日与调休上班，不能称为纯工作日。
wk["label"] = np.where(wk["is_weekend"], "周六/周日", "周一至周五（含节假日）")
wk = wk[["label", "is_weekend", "days", "records", "qty", "amount", "amount_share", "record_share",
         "avg_daily_amount", "avg_daily_records", "avg_record_amount", "unit_price"]].to_dict("records")
iso_wd = pd.DataFrame(wk).set_index("is_weekend")
natural_weekend_ratio = float(iso_wd.loc[True, "avg_daily_amount"] / iso_wd.loc[False, "avg_daily_amount"])

# 小时
hr = dwd.groupby("hour").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reindex(range(24), fill_value=0).reset_index()
hr["amount"] = hr["amount"].round(2)
hr["amount_share"] = (hr["amount"] / TOTAL_AMT).round(4)
hr["record_share"] = (hr["records"] / N).round(4)
hr = hr.to_dict("records")

# 时段
pd_df = dwd.groupby("period").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reindex(PERIOD_ORDER).reset_index()
pd_df["amount"] = pd_df["amount"].round(2)
pd_df["amount_share"] = (pd_df["amount"] / TOTAL_AMT).round(4)
pd_df["record_share"] = (pd_df["records"] / N).round(4)
pd_df["avg_record_amount"] = (pd_df["amount"] / pd_df["records"]).round(2)
pd_df["unit_price"] = (pd_df["amount"] / pd_df["qty"]).round(2)
pd_df["avg_daily_amount"] = (pd_df["amount"] / 365).round(2)
pd_df.to_csv(LISTS / "一维_时段.csv", index=False, encoding="utf-8-sig")
period_list = pd_df.to_dict("records")

# 日类型（主口径）：普通工作日 / 普通周末 / 法定节假日 / 调休上班
dtp = dwd.groupby("day_type").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
dtp["days"] = dtp["day_type"].map(dim_date.groupby("day_type").size().to_dict())
dtp["amount"] = dtp["amount"].round(2)
dtp["avg_daily_amount"] = (dtp["amount"] / dtp["days"]).round(2)
dtp["avg_daily_records"] = (dtp["records"] / dtp["days"]).round(2)
dtp["avg_record_amount"] = (dtp["amount"] / dtp["records"]).round(2)
dtp["amount_share"] = (dtp["amount"] / TOTAL_AMT).round(4)
dtp["record_share"] = (dtp["records"] / N).round(4)
dtp["unit_price"] = (dtp["amount"] / dtp["qty"]).round(2)
dtp["active_store_days"] = dtp["day_type"].map(
    dwd.drop_duplicates(["day_type", "store_name", "sale_date"]).groupby("day_type").size().to_dict()).astype(int)
dtp["avg_amount_per_store_active_day"] = (dtp["amount"] / dtp["active_store_days"]).round(2)
_dt_idx = dtp.set_index("day_type")
_ord_wd_avg = float(_dt_idx.loc["普通工作日", "avg_daily_amount"]) if "普通工作日" in _dt_idx.index else float("nan")
_pure_weekend_avg = float(_dt_idx.loc["普通周末", "avg_daily_amount"]) if "普通周末" in _dt_idx.index else float("nan")
dtp["avg_daily_vs_ordinary_weekday"] = (dtp["avg_daily_amount"] / _ord_wd_avg).round(4)
dtp.to_csv(LISTS / "一维_日类型.csv", index=False, encoding="utf-8-sig")
day_type_list = dtp.to_dict("records")
day_type_summary = {
    "primary_definition": "按 day_type 划分：法定节假日优先于调休上班，调休上班优先于普通周末，其余为普通工作日。",
    "natural_weekend_ratio_vs_mon_fri": r(natural_weekend_ratio, 4),
    "ordinary_weekend_ratio_vs_ordinary_weekday": r(_pure_weekend_avg / _ord_wd_avg, 4),
    "label_note": "is_weekend=True 仅为周六/周日（104 天，含法定节假日）；False 为周一至周五（261 天，含法定节假日与调休上班），不称纯工作日。",
}

# 高峰时段金额占比（按主口径 day_type：普通工作日 / 普通周末）
peak_share_by_day_type = {}
for _dt_name in ("普通工作日", "普通周末"):
    _sub = dwd[dwd["day_type"] == _dt_name]
    _tot = float(_sub["amount"].sum())
    peak_share_by_day_type[_dt_name] = {
        "amount": r(_tot, 2),
        "17_19_amount_share": r(_sub.loc[_sub["hour"].between(17, 19), "amount"].sum() / _tot, 4),
        "15_20_amount_share": r(_sub.loc[_sub["hour"].between(15, 20), "amount"].sum() / _tot, 4),
    }

# 节假日窗口（节前 3 日 / 节中 / 节后 3 日），仅取 2025 年内日期
# 基线：同星期匹配——用普通日（普通工作日 + 普通周末，剔除法定节假日与调休上班）中相同星期几的日均金额作为期望值
cal = dim_date.copy()
daily = dwd.groupby("sale_date")["amount"].sum().reset_index()
cal["amount"] = cal["sale_date"].map(daily.set_index("sale_date")["amount"]).fillna(0.0).astype(float)
daily_map = cal.set_index("sale_date")["amount"].to_dict()
normal = cal[cal["day_type"].isin(["普通工作日", "普通周末"])].copy()
normal_day_avg = float(normal["amount"].mean())
normal_wd_base = normal.groupby("weekday")["amount"].mean().to_dict()
normal_wd_names = normal.groupby("weekday")["weekday_name"].first().to_dict()
normal_wd_counts = normal.groupby("weekday").size().to_dict()
hol = cal[cal["day_type"] == "法定节假日"].copy()
hol["expected"] = hol["weekday"].map(normal_wd_base)
hol_actual_avg = float(hol["amount"].mean())
hol_expected_avg = float(hol["expected"].mean())
non_holiday_avg = float(cal.loc[cal["day_type"] != "法定节假日", "amount"].mean())
holiday_blocks_out = []
for blk in HOLIDAY_BLOCKS:
    w = holiday_window(blk)
    rec = {"name": w["name"]}
    for key in ["pre", "mid", "post"]:
        ds = [str(d) for d in w[key] if d.year == 2025]
        vals = [daily_map[d] for d in ds]
        exp = [float(normal_wd_base[int(cal.loc[cal["sale_date"] == d, "weekday"].iloc[0])]) for d in ds]
        rec[key] = {
            "days": len(ds), "dates": ds,
            "avg_daily_amount": r(np.mean(vals), 2) if vals else None,
            "expected_weekday_matched_amount": r(np.mean(exp), 2) if exp else None,
            "index_vs_normal": r(np.mean(vals) / normal_day_avg, 4) if vals else None,
            "index_weekday_matched": r(np.mean(vals) / np.mean(exp), 4) if vals else None,
        }
    holiday_blocks_out.append(rec)
holiday_summary = {
    "baseline_method": "主指数为同星期匹配：按每日 weekday 匹配普通日（普通工作日+普通周末）同星期日均销售金额作为期望值；另保留未匹配的普通日整体均值指数用于对照。",
    "normal_day_avg_amount": r(normal_day_avg, 2),
    "normal_day_days": int(len(normal)),
    "normal_weekday_counts": {normal_wd_names[k]: int(v) for k, v in normal_wd_counts.items()},
    "normal_day_avg_by_weekday": {normal_wd_names[k]: r(v, 2) for k, v in normal_wd_base.items()},
    "non_holiday_day_avg_amount": r(non_holiday_avg, 2),
    "holiday_days": int(len(hol)),
    "holiday_avg_amount": r(hol_actual_avg, 2),
    "holiday_expected_avg_weekday_matched": r(hol_expected_avg, 2),
    "holiday_index_weekday_matched": r(hol_actual_avg / hol_expected_avg, 4),
    "holiday_index_vs_normal": r(hol_actual_avg / normal_day_avg, 4),
    "holiday_weekend_days": int((hol["weekday"] >= 6).sum()),
    "holiday_weekday_counts": {normal_wd_names[k]: int(v) for k, v in hol.groupby("weekday").size().items()},
    "blocks": holiday_blocks_out,
}

# ============ 3 产品维度 ============
prod = dwd.groupby("product_name").agg(
    records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
    stores_all=("store_name", "nunique"), cities_count=("city", "nunique"),
    months_covered=("month", "nunique")).reset_index()
pv = VALID.groupby("product_name")["store_name"].nunique()
prod["stores_valid"] = prod["product_name"].map(pv).fillna(0).astype(int)
prod["amount"] = prod["amount"].round(2)
prod["amount_share"] = (prod["amount"] / TOTAL_AMT).round(4)
prod["qty_share"] = (prod["qty"] / TOTAL_QTY).round(4)
prod["avg_record_amount"] = (prod["amount"] / prod["records"]).round(2)
prod["unit_price"] = (prod["amount"] / prod["qty"]).round(2)
prod["store_coverage_rate"] = (prod["stores_valid"] / VALID_STORES).round(4)
prod["is_low_sample"] = (prod["records"] < 300) | (prod["months_covered"] < 3)
prod = prod.sort_values(["amount", "product_name"], ascending=[False, True]).reset_index(drop=True)
prod["rank_amount"] = np.arange(1, len(prod) + 1)
prod["rank_qty"] = prod["qty"].rank(ascending=False, method="min").astype(int)
prod["cum_amount_share"] = (prod["amount"].cumsum() / TOTAL_AMT).round(4)
prod["cum_qty_share"] = (prod["qty"].cumsum() / TOTAL_QTY).round(4)


def abc_class(cum, hi_a, hi_b):
    return np.where(cum <= hi_a + 1e-12, "A", np.where(cum <= hi_b + 1e-12, "B", "C"))


prod["abc_main"] = abc_class(prod["cum_amount_share"], *ABC_MAIN)
prod["abc_sens"] = abc_class(prod["cum_amount_share"], *ABC_SENS)
prod["abc_main_by_qty"] = abc_class(prod["cum_qty_share"], *ABC_MAIN)


def abc_summary(df, col):
    out = []
    for cls in ["A", "B", "C"]:
        g = df[df[col] == cls]
        out.append({
            "class": cls, "products": int(len(g)), "product_names": list(g["product_name"]),
            "records": int(g["records"].sum()), "qty": int(g["qty"].sum()),
            "amount": r(g["amount"].sum(), 2),
            "amount_share": r(g["amount"].sum() / TOTAL_AMT, 4),
            "qty_share": r(g["qty"].sum() / TOTAL_QTY, 4),
            "unit_price": r(g["amount"].sum() / g["qty"].sum(), 2) if len(g) else None,
        })
    return out


abc_out = {
    "thresholds_main": {"A": "累计金额份额 ≤ 80%", "B": "80% < 累计 ≤ 95%", "C": "> 95%"},
    "thresholds_sens": {"A": "累计金额份额 ≤ 70%", "B": "70% < 累计 ≤ 90%", "C": "> 90%"},
    "main": abc_summary(prod, "abc_main"),
    "sens": abc_summary(prod, "abc_sens"),
    "by_qty": abc_summary(prod, "abc_main_by_qty"),
    "class_changes_sens": prod.loc[prod["abc_main"] != prod["abc_sens"], ["product_name", "abc_main", "abc_sens"]].to_dict("records"),
    "class_changes_qty_vs_amt": prod.loc[prod["abc_main"] != prod["abc_main_by_qty"], ["product_name", "abc_main", "abc_main_by_qty"]].rename(
        columns={"abc_main": "abc_by_amount", "abc_main_by_qty": "abc_by_qty"}).to_dict("records"),
}
# 产品四象限：仅纳入非低样本产品（记录数 ≥300 且覆盖月份 ≥3）；X=金额占比, Y=成交均价代理, 气泡=铺货门店数
# 低样本产品（纯绿妍、清爽绿妍）不参与四象限与铺货矩阵切分，统一标为「低样本·不参与」；产品 ABC 仍全量列示
prod["quadrant"] = "低样本·不参与"
prod["coverage_quadrant"] = "低样本·不参与"
prod_main = prod[~prod["is_low_sample"]].copy()
prod_main["amount_share"] = prod_main["amount_share"].astype(float)
prod_main["unit_price"] = prod_main["unit_price"].astype(float)
prod_main["store_coverage_rate"] = prod_main["store_coverage_rate"].astype(float)
qx = float(prod_main["amount_share"].median())
qy = float(prod_main["unit_price"].median())
prod_main["quadrant"] = np.select(
    [(prod_main["amount_share"] >= qx) & (prod_main["unit_price"] >= qy),
     (prod_main["amount_share"] >= qx) & (prod_main["unit_price"] < qy),
     (prod_main["amount_share"] < qx) & (prod_main["unit_price"] >= qy),
     (prod_main["amount_share"] < qx) & (prod_main["unit_price"] < qy)],
    ["高贡献·高均价", "高贡献·低均价", "低贡献·高均价", "低贡献·低均价"], default=""
)
prod.loc[prod_main.index, "quadrant"] = prod_main["quadrant"]
quad_product = []
for q in ["高贡献·高均价", "高贡献·低均价", "低贡献·高均价", "低贡献·低均价"]:
    g = prod_main[prod_main["quadrant"] == q]
    quad_product.append({
        "quadrant": q, "n": int(len(g)), "amount": r(g["amount"].sum(), 2),
        "amount_share": r(g["amount"].sum() / TOTAL_AMT, 4),
        "products": g.sort_values("amount", ascending=False)[["product_name", "amount_share", "unit_price", "stores_valid", "amount"]].to_dict("records"),
    })
product_quadrant = {
    "x": "产品销售金额占比（分母为全量金额）", "y": "成交均价代理（销售金额/销售数量）", "size": "铺货门店数（有效门店）",
    "cut_x": r(qx, 4), "cut_y": r(qy, 2),
    "sample": "22 个非低样本产品（记录数 ≥300 且覆盖月份 ≥3）",
    "excluded_low_sample_products": prod.loc[prod["is_low_sample"], "product_name"].tolist(),
    "covered_amount_share": r(prod_main["amount"].sum() / TOTAL_AMT, 4),
    "cut_rule": "22 个非低样本产品未加权中位数（≥切点归高）；低样本产品不参与切分",
    "quadrants": quad_product,
}

# 铺货率 × 贡献 辅助矩阵（仅非低样本产品；按中位数分组，低于中位不代表绝对低铺货）
cx = float(prod_main["store_coverage_rate"].median())
cy = float(prod_main["amount_share"].median())
cov_labels = ["铺货率≥中位·贡献≥中位", "铺货率≥中位·贡献<中位", "铺货率<中位·贡献≥中位", "铺货率<中位·贡献<中位"]
prod_main["coverage_quadrant"] = np.select(
    [(prod_main["store_coverage_rate"] >= cx) & (prod_main["amount_share"] >= cy),
     (prod_main["store_coverage_rate"] >= cx) & (prod_main["amount_share"] < cy),
     (prod_main["store_coverage_rate"] < cx) & (prod_main["amount_share"] >= cy),
     (prod_main["store_coverage_rate"] < cx) & (prod_main["amount_share"] < cy)],
    cov_labels, default=""
)
prod.loc[prod_main.index, "coverage_quadrant"] = prod_main["coverage_quadrant"]
coverage_matrix = {
    "sample": "22 个非低样本产品；低样本产品（纯绿妍、清爽绿妍）不参与",
    "x": "铺货率（有效门店数 / 79）", "y": "销售金额占比",
    "cut_x": r(cx, 4), "cut_y": r(cy, 4),
    "cut_coverage_stores": float(prod_main["stores_valid"].median()),
    "cut_note": f"中位铺货率 {cx:.4f}（约 {int(round(cx * VALID_STORES))}/79 家）；分组仅为相对中位位置，低于中位不等于绝对低铺货。",
    "groups": [{"group": g, "n": int((prod_main["coverage_quadrant"] == g).sum()),
                "products": prod_main.loc[prod_main["coverage_quadrant"] == g].sort_values("amount", ascending=False)["product_name"].tolist(),
                "details": prod_main.loc[prod_main["coverage_quadrant"] == g].sort_values("amount", ascending=False)[
                    ["product_name", "stores_valid", "store_coverage_rate", "amount_share", "amount"]].to_dict("records")}
               for g in cov_labels],
}
prod.to_csv(LISTS / "一维_产品.csv", index=False, encoding="utf-8-sig")

# 金额 vs 销量口径交叉验证（P1）
top10_amt = prod.nsmallest(10, "rank_amount")["product_name"].tolist()
top10_qty = prod.nsmallest(10, "rank_qty")["product_name"].tolist()
cross_amt_qty = {
    "top10_by_amount": top10_amt,
    "top10_by_qty": top10_qty,
    "in_amount_top10_not_qty": [p for p in top10_amt if p not in top10_qty],
    "in_qty_top10_not_amount": [p for p in top10_qty if p not in top10_amt],
    "spearman_rank": r(prod["amount"].rank(ascending=False).corr(prod["qty"].rank(ascending=False), method="spearman"), 4),
}

# ============ 4 区域维度 ============
prov = dwd.groupby("province").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
                                   cities=("city", "nunique"), stores=("store_name", "nunique")).reset_index()
prov["amount"] = prov["amount"].round(2)
prov["amount_share"] = (prov["amount"] / TOTAL_AMT).round(4)
prov["qty_share"] = (prov["qty"] / TOTAL_QTY).round(4)
prov["avg_record_amount"] = (prov["amount"] / prov["records"]).round(2)
prov["unit_price"] = (prov["amount"] / prov["qty"]).round(2)
prov["active_store_days"] = prov["province"].map(dwd.drop_duplicates(["province", "store_name", "sale_date"]).groupby("province").size().to_dict())
prov["avg_amount_per_store_active_day"] = (prov["amount"] / prov["active_store_days"]).round(2)
# 分省单店活跃日记录强度：单店记录数 / 单店活跃天数；分别给全量门店与有效门店（均值、中位）
st_prov = (dwd.groupby(["province", "store_name"])
           .agg(records=("qty", "size"), active_days=("sale_date", "nunique"), is_valid=("is_valid_store", "first"))
           .reset_index())
st_prov["records_per_active_day"] = st_prov["records"] / st_prov["active_days"]
st_prov_v = st_prov[st_prov["is_valid"].astype(bool)]
prov["valid_active_store_days"] = prov["province"].map(
    st_prov_v.groupby("province")["active_days"].sum().to_dict()).fillna(0).astype(int)
prov["valid_stores"] = prov["province"].map(st_prov_v.groupby("province").size().to_dict()).fillna(0).astype(int)
prov["avg_records_per_store_active_day_agg_all"] = (prov["records"] / prov["active_store_days"]).round(2)
prov["valid_records"] = prov["province"].map(st_prov_v.groupby("province")["records"].sum().to_dict()).fillna(0).astype(int)
prov["avg_records_per_store_active_day_agg_valid"] = (prov["valid_records"] / prov["valid_active_store_days"]).round(2)
prov["store_level_records_per_active_day_all_mean"] = prov["province"].map(
    st_prov.groupby("province")["records_per_active_day"].mean().round(2)).astype(float)
prov["store_level_records_per_active_day_all_median"] = prov["province"].map(
    st_prov.groupby("province")["records_per_active_day"].median().round(2)).astype(float)
prov["store_level_records_per_active_day_valid_mean"] = prov["province"].map(
    st_prov_v.groupby("province")["records_per_active_day"].mean().round(2)).astype(float)
prov["store_level_records_per_active_day_valid_median"] = prov["province"].map(
    st_prov_v.groupby("province")["records_per_active_day"].median().round(2)).astype(float)
prov["active_days_median_all"] = prov["province"].map(st_prov.groupby("province")["active_days"].median()).astype(float)
prov["active_days_median_valid"] = prov["province"].map(st_prov_v.groupby("province")["active_days"].median()).astype(float)
prov = prov.sort_values("amount", ascending=False)
prov.to_csv(LISTS / "一维_省级.csv", index=False, encoding="utf-8-sig")

low_names = set()
low_csv = LISTS / "低样本清单.csv"
if low_csv.exists():
    low_df = pd.read_csv(low_csv, encoding="utf-8-sig")
    low_names = set(low_df["name"].astype(str))

city = dwd.groupby(["province", "city"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
                                              stores=("store_name", "nunique")).reset_index()
city["valid_stores"] = city["city"].map(VALID.groupby("city")["store_name"].nunique()).fillna(0).astype(int)
city["amount"] = city["amount"].round(2)
city["amount_share"] = (city["amount"] / TOTAL_AMT).round(4)
city["qty_share"] = (city["qty"] / TOTAL_QTY).round(4)
city["avg_record_amount"] = (city["amount"] / city["records"]).round(2)
city["unit_price"] = (city["amount"] / city["qty"]).round(2)
city["active_store_days"] = city["city"].map(dwd.drop_duplicates(["city", "store_name", "sale_date"]).groupby("city").size().to_dict())
city["avg_amount_per_store_active_day"] = (city["amount"] / city["active_store_days"]).round(2)
city["is_low_sample"] = city["city"].isin(low_names)
city = city.sort_values("amount", ascending=False).reset_index(drop=True)
city["rank_amount"] = np.arange(1, len(city) + 1)
city.to_csv(LISTS / "一维_城市.csv", index=False, encoding="utf-8-sig")

dist = dwd.groupby(["province", "city", "district"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
                                                         stores=("store_name", "nunique")).reset_index()
dist["amount"] = dist["amount"].round(2)
dist["amount_share"] = (dist["amount"] / TOTAL_AMT).round(4)
dist["active_store_days"] = dist["district"].map(dwd.drop_duplicates(["district", "store_name", "sale_date"]).groupby("district").size().to_dict())
dist["avg_amount_per_store_active_day"] = (dist["amount"] / dist["active_store_days"]).round(2)
dist["is_low_sample"] = dist["district"].isin(low_names)
dist = dist.sort_values("amount", ascending=False).reset_index(drop=True)
dist.to_csv(LISTS / "一维_区县.csv", index=False, encoding="utf-8-sig")

region = {
    "provinces": prov.to_dict("records"),
    "province_store_intensity_note": "分省单店活跃日记录数 = 单店销售记录数 / 单店活跃天数；同时输出全量门店与有效门店（活跃 ≥90 天）的均值、中位数及汇总口径，主报告引用有效门店均值与中位数。",
    "cities": city.to_dict("records"),
    "city_concentration": conc(city.set_index("city")["amount"].to_dict()),
    "districts_top10": dist.head(10).to_dict("records"),
    "districts_low_sample": dist.loc[dist["is_low_sample"], ["province", "city", "district", "records", "qty", "amount"]].to_dict("records"),
    "district_concentration": conc(dist.set_index("district")["amount"].to_dict()),
    "low_sample_cities": city.loc[city["is_low_sample"], ["province", "city", "records", "amount"]].to_dict("records"),
}

# ============ 5 门店维度（有效门店主样本 79 家） ============
st = VALID.groupby(["store_name", "province", "city", "district"]).agg(
    records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum"),
    active_days=("sale_date", "nunique"), product_width=("product_name", "nunique"),
    channel_count=("channel", "nunique")).reset_index()
st["amount"] = st["amount"].round(2)
st["avg_daily_amount"] = (st["amount"] / st["active_days"]).round(2)
st["avg_daily_records"] = (st["records"] / st["active_days"]).round(2)
st["avg_record_amount"] = (st["amount"] / st["records"]).round(2)
st["unit_price"] = (st["amount"] / st["qty"]).round(2)
st["avg_calendar_daily_amount"] = (st["amount"] / 365).round(2)
st["amount_share"] = (st["amount"] / TOTAL_AMT).round(4)
st["valid_store_amount_share"] = (st["amount"] / VALID["amount"].sum()).round(4)
# 渠道熵、周末占比、月度变异系数
ch_cnt = VALID.groupby(["store_name", "channel"]).size().unstack(fill_value=0)
ch_share = ch_cnt.div(ch_cnt.sum(axis=1), axis=0)
st["channel_entropy_norm"] = st["store_name"].map(((-(ch_share * np.log(ch_share.where(ch_share > 0))) .sum(axis=1)) / np.log(5)).round(4))
wk_amt = VALID[VALID["is_weekend"]].groupby("store_name")["amount"].sum()
st["weekend_amount_share"] = (st["store_name"].map(wk_amt).fillna(0) / st["amount"]).round(4)
mm = VALID.groupby(["store_name", "month"])["amount"].sum().unstack(fill_value=0).reindex(columns=[f"2025-{i:02d}" for i in range(1, 13)], fill_value=0)
st["monthly_cv"] = st["store_name"].map((mm.std(axis=1, ddof=0) / mm.mean(axis=1)).round(4)).astype(float)
st["months_covered"] = st["store_name"].map(VALID.groupby("store_name")["month"].nunique())
st = st.sort_values("avg_daily_amount", ascending=False).reset_index(drop=True)
st["rank_avg_daily_amount"] = np.arange(1, len(st) + 1)

sx = float(st["avg_daily_amount"].median())
sy = float(st["product_width"].median())
st["quadrant"] = np.select(
    [(st["avg_daily_amount"] >= sx) & (st["product_width"] >= sy),
     (st["avg_daily_amount"] >= sx) & (st["product_width"] < sy),
     (st["avg_daily_amount"] < sx) & (st["product_width"] >= sy),
     (st["avg_daily_amount"] < sx) & (st["product_width"] < sy)],
    ["高效率·高宽度", "高效率·低宽度", "低效率·高宽度", "低效率·低宽度"], default=""
)
store_quad = []
for q in ["高效率·高宽度", "高效率·低宽度", "低效率·高宽度", "低效率·低宽度"]:
    g = st[st["quadrant"] == q]
    store_quad.append({
        "quadrant": q, "n": int(len(g)), "amount_share": r(g["amount"].sum() / VALID["amount"].sum(), 4),
        "avg_daily_amount_median": r(g["avg_daily_amount"].median(), 2) if len(g) else None,
        "product_width_median": r(g["product_width"].median(), 1) if len(g) else None,
        "stores": g["store_name"].tolist(),
    })
store_out = {
    "sample": "有效门店（活跃天数 ≥ 90 天）",
    "n": int(len(st)),
    "cut_avg_daily_amount": r(sx, 2),
    "cut_product_width": r(sy, 1),
    "cut_rule": "有效门店中位数（≥切点归高）",
    "quadrants": store_quad,
    "top10_avg_daily_amount": st.head(10)[["store_name", "province", "city", "amount", "active_days", "avg_daily_amount", "avg_daily_records", "unit_price", "product_width", "quadrant"]].to_dict("records"),
    "bottom5_avg_daily_amount": st.tail(5)[["store_name", "province", "city", "amount", "active_days", "avg_daily_amount", "product_width", "quadrant"]].to_dict("records"),
    "top10_amount": st.sort_values("amount", ascending=False).head(10)[["store_name", "province", "city", "amount", "amount_share", "active_days", "avg_daily_amount"]].to_dict("records"),
    "summary": {
        "avg_daily_amount_min": r(st["avg_daily_amount"].min(), 2), "avg_daily_amount_median": r(st["avg_daily_amount"].median(), 2),
        "avg_daily_amount_max": r(st["avg_daily_amount"].max(), 2),
        "product_width_min": int(st["product_width"].min()), "product_width_median": r(st["product_width"].median(), 1),
        "product_width_max": int(st["product_width"].max()),
        "active_days_min": int(st["active_days"].min()), "active_days_median": r(st["active_days"].median(), 1),
        "top1_avg_daily_amount_over_median": r(st["avg_daily_amount"].max() / st["avg_daily_amount"].median(), 2),
        "stores_full_year": int((st["active_days"] == 365).sum()),
        "stores_ge300d": int((st["active_days"] >= 300).sum()),
    },
    "invalid_stores": dim_store.loc[~dim_store["is_valid_store"], ["store_name", "province", "city", "district", "records", "amount", "active_days"]].sort_values("active_days").to_dict("records"),
}
st.to_csv(LISTS / "一维_门店效率.csv", index=False, encoding="utf-8-sig")

# ============ 6 渠道维度 ============
ch = dwd.groupby("channel").agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
ch["amount"] = ch["amount"].round(2)
ch["amount_share"] = (ch["amount"] / TOTAL_AMT).round(4)
ch["qty_share"] = (ch["qty"] / TOTAL_QTY).round(4)
ch["avg_record_amount"] = (ch["amount"] / ch["records"]).round(2)
ch["unit_price"] = (ch["amount"] / ch["qty"]).round(2)
ch["product_count"] = ch["channel"].map(dwd.groupby("channel")["product_name"].nunique())
ch["store_count"] = ch["channel"].map(dwd.groupby("channel")["store_name"].nunique())
ch["valid_store_count"] = ch["channel"].map(VALID.groupby("channel")["store_name"].nunique())
ch["city_count"] = ch["channel"].map(dwd.groupby("channel")["city"].nunique())
ch["province_count"] = ch["channel"].map(dwd.groupby("channel")["province"].nunique())
ch["months_covered"] = ch["channel"].map(dwd.groupby("channel")["month"].nunique())
# 归一化产品熵：H / ln(24)（24 为全量产品数，便于跨渠道比较）
def _entropy_share(s, k):
    p = s / s.sum()
    return float(-(p * np.log(p)).sum() / np.log(k))

prod_ch = dwd.groupby(["channel", "product_name"])["amount"].sum().unstack(fill_value=0)
ch["product_entropy_raw"] = ch["channel"].map((-(prod_ch.div(prod_ch.sum(axis=1), axis=0) * np.log(prod_ch.div(prod_ch.sum(axis=1), axis=0).where(prod_ch > 0))).sum(axis=1)).round(4))
ch["product_entropy_norm"] = ch["channel"].map((-(prod_ch.div(prod_ch.sum(axis=1), axis=0) * np.log(prod_ch.div(prod_ch.sum(axis=1), axis=0).where(prod_ch > 0))).sum(axis=1) / np.log(24)).round(4))
ch["multi_record_share"] = ch["channel"].map(dwd.groupby("channel")["is_multi"].mean().round(4))
mm_ch = dwd.groupby(["channel", "month"])["amount"].sum().unstack(fill_value=0)
ch["monthly_cv"] = ch["channel"].map((mm_ch.std(axis=1, ddof=0) / mm_ch.mean(axis=1)).round(4))
ch["weekend_amount_share"] = ch["channel"].map((dwd[dwd["is_weekend"]].groupby("channel")["amount"].sum() / dwd.groupby("channel")["amount"].sum()).round(4))
# 峰值时段
perp = dwd.groupby(["channel", "period"])["amount"].sum().unstack(fill_value=0)[PERIOD_ORDER]
ch["peak_period"] = perp.idxmax(axis=1).values
ch["peak_period_share"] = (perp.max(axis=1) / perp.sum(axis=1)).round(4).values
ch["active_store_days"] = ch["channel"].map(dwd.drop_duplicates(["channel", "store_name", "sale_date"]).groupby("channel").size().to_dict())
ch["avg_amount_per_store_active_day"] = (ch["amount"] / ch["active_store_days"]).round(2)
ch = ch.sort_values("amount", ascending=False).reset_index(drop=True)
ch.to_csv(LISTS / "一维_渠道.csv", index=False, encoding="utf-8-sig")

# 渠道 × 时段 / 周末
ch_period_tbl = dwd.pivot_table(index="channel", columns="period", values="amount", aggfunc="sum", fill_value=0).reindex(columns=PERIOD_ORDER).round(2)
ch_period_share = (ch_period_tbl.div(ch_period_tbl.sum(axis=1), axis=0)).round(4)
ch_period_tbl.reset_index().to_csv(LISTS / "二维_渠道x时段_金额.csv", index=False, encoding="utf-8-sig")
ch_period_share.reset_index().to_csv(LISTS / "二维_渠道x时段_占比.csv", index=False, encoding="utf-8-sig")

channel_out = {
    "list": ch.to_dict("records"),
    "period_amount": ch_period_tbl.reset_index().to_dict("records"),
    "period_share": ch_period_share.reset_index().to_dict("records"),
    "concentration": conc(chan_amt.to_dict()),
}

# ============ 7 数量与价带结构 ============
qb = dwd.groupby("qty").agg(records=("qty", "size"), qty_sum=("qty", "sum"), amount=("amount", "sum")).reindex([1, 2, 3, 4]).rename_axis("qty_value").reset_index()
qb["records"] = qb["records"].fillna(0).astype(int)
qb["qty"] = qb["qty_sum"].fillna(0).astype(int)
qb = qb.drop(columns=["qty_sum"])
qb["amount"] = qb["amount"].fillna(0).round(2)
qb["record_share"] = (qb["records"] / N).round(4)
qb["qty_share"] = (qb["qty"] / TOTAL_QTY).round(4)
qb["amount_share"] = (qb["amount"] / TOTAL_AMT).round(4)
qb["avg_record_amount"] = (qb["amount"] / qb["records"]).round(2)
qb["unit_price"] = (qb["amount"] / qb["qty"]).round(2)
qb.to_csv(LISTS / "一维_数量档.csv", index=False, encoding="utf-8-sig")

pb = dwd.groupby("price_band", observed=False).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reindex(PRICE_BAND_ORDER).reset_index()
pb["amount"] = pb["amount"].round(2)
pb["record_share"] = (pb["records"] / N).round(4)
pb["amount_share"] = (pb["amount"] / TOTAL_AMT).round(4)
pb["unit_price"] = (pb["amount"] / pb["qty"]).round(2)
pb.to_csv(LISTS / "一维_价带.csv", index=False, encoding="utf-8-sig")

# ============ 8 二维聚合表 ============
# 月份 × 渠道
mc = dwd.pivot_table(index="month", columns="channel", values="amount", aggfunc="sum", fill_value=0).round(2)
mc_share = (mc.div(mc.sum(axis=1), axis=0)).round(4)
mc_long = dwd.groupby(["month", "channel"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
mc_long["amount"] = mc_long["amount"].round(2)
mc_long["share_in_month"] = (mc_long["amount"] / mc_long["month"].map(mc.sum(axis=1))).round(4)
mc_long["share_of_channel"] = (mc_long["amount"] / mc_long["channel"].map(mc.sum(axis=0))).round(4)
mc_long.to_csv(LISTS / "二维_月份x渠道.csv", index=False, encoding="utf-8-sig")
mc_share.reset_index().to_csv(LISTS / "二维_月份x渠道_占比.csv", index=False, encoding="utf-8-sig")

# 周内 × 小时
wh = dwd.pivot_table(index="weekday_name", columns="hour", values="amount", aggfunc="sum", fill_value=0).reindex(WEEKDAY_ORDER).round(2)
wh_long = dwd.groupby(["weekday", "weekday_name", "hour", "period", "is_weekend"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
wh_long["amount"] = wh_long["amount"].round(2)
wh_long.sort_values(["weekday", "hour"]).to_csv(LISTS / "二维_周内x小时.csv", index=False, encoding="utf-8-sig")

# 门店 × 产品
sp = dwd.groupby(["store_name", "product_name"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
sp["amount"] = sp["amount"].round(2)
sp.to_csv(LISTS / "二维_门店x产品.csv", index=False, encoding="utf-8-sig")

# 门店 × 渠道
sc = dwd.groupby(["store_name", "channel"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
sc["share_in_store"] = (sc["amount"] / sc["store_name"].map(sc.groupby("store_name")["amount"].sum())).round(4)
sc["amount"] = sc["amount"].round(2)
sc.to_csv(LISTS / "二维_门店x渠道.csv", index=False, encoding="utf-8-sig")

# 产品 × 渠道
pc = dwd.groupby(["product_name", "channel"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
pc["amount"] = pc["amount"].round(2)
pc["unit_price"] = (pc["amount"] / pc["qty"]).round(2)
pc["share_in_product"] = (pc["amount"] / pc["product_name"].map(pc.groupby("product_name")["amount"].sum())).round(4)
pc["share_in_channel"] = (pc["amount"] / pc["channel"].map(pc.groupby("channel")["amount"].sum())).round(4)
pc.to_csv(LISTS / "二维_产品x渠道.csv", index=False, encoding="utf-8-sig")

# 产品 × 区域（省）
pr = dwd.groupby(["product_name", "province"]).agg(records=("qty", "size"), qty=("qty", "sum"), amount=("amount", "sum")).reset_index()
pr["amount"] = pr["amount"].round(2)
pr["share_in_product"] = (pr["amount"] / pr["product_name"].map(pr.groupby("product_name")["amount"].sum())).round(4)
pr["share_in_province"] = (pr["amount"] / pr["province"].map(pr.groupby("province")["amount"].sum())).round(4)
pr.to_csv(LISTS / "二维_产品x区域.csv", index=False, encoding="utf-8-sig")

cross_out = {
    "month_channel": {"pivot_amount": mc.reset_index().to_dict("records"), "shape": list(mc.shape)},
    "weekday_hour": {"shape": list(wh.shape), "peak_cell": {"weekday": wh.max(axis=1).idxmax(), "hour": int(wh.max(axis=0).idxmax()),
                                                              "amount": r(wh.values.max(), 2)},
                     "top10_cells": wh.stack().reset_index(name="amount").sort_values("amount", ascending=False).head(10).to_dict("records")},
    "product_channel": {"groups": int(len(pc)), "pivot_share_in_product": True},
    "product_region": {"groups": int(len(pr))},
    "store_product": {"groups": int(len(sp)), "stores": int(sp["store_name"].nunique()), "products": int(sp["product_name"].nunique()),
                      "valid_store_groups": int(sp[sp["store_name"].isin(st["store_name"])].shape[0])},
    "store_channel": {"groups": int(len(sc))},
}

result = {
    "overview": overview,
    "concentration": concentration,
    "time": {
        "monthly": monthly,
        "weekday": weekday_list,
        "weekend_vs_weekday": wk,
        "hour": hr,
        "period": period_list,
        "day_type": day_type_list,
        "day_type_summary": day_type_summary,
        "peak_share_by_day_type": peak_share_by_day_type,
        "holiday": holiday_summary,
    },
    "product": {
        "list": prod.to_dict("records"),
        "abc": abc_out,
        "quadrant": product_quadrant,
        "coverage_matrix": coverage_matrix,
        "cross_amount_qty": cross_amt_qty,
        "low_sample_products": prod.loc[prod["is_low_sample"], ["product_name", "records", "qty", "amount", "months_covered"]].to_dict("records"),
    },
    "region": region,
    "store": store_out,
    "channel": channel_out,
    "quantity_price_structure": {"qty_band": qb.to_dict("records"), "price_band": pb.to_dict("records")},
    "cross": cross_out,
}
save_json(result, OUT / "03_总览与一二级聚合.json")

# 控制台摘要
print("overview", {k: overview[k] for k in ["records", "qty", "amount", "avg_record_amount", "avg_unit_price", "avg_est_order_amount",
                                            "avg_amount_per_store_active_day", "multi_record_share", "multi_qty_share"]})
print("concentration", concentration["product"], concentration["channel"], concentration["store_valid"])
print("monthly", [(x["month"], x["amount"], x["amount_share"], x["mom_rate"], x["seasonal_index"]) for x in monthly])
print("weekend", wk)
print("period", [(x["period"], x["amount"], x["amount_share"]) for x in period_list])
print("holiday", holiday_summary["normal_day_avg_amount"], holiday_summary["holiday_avg_amount"], holiday_summary["holiday_index_vs_normal"])
for b in holiday_blocks_out:
    print(b["name"], "pre", b["pre"]["avg_daily_amount"], "mid", b["mid"]["avg_daily_amount"], "post", b["post"]["avg_daily_amount"], "idx", b["pre"]["index_vs_normal"], b["mid"]["index_vs_normal"], b["post"]["index_vs_normal"])
print("abc main", [(a["class"], a["products"], a["amount_share"]) for a in abc_out["main"]])
print("abc sens", [(a["class"], a["products"], a["amount_share"]) for a in abc_out["sens"]])
print("abc changes sens", abc_out["class_changes_sens"])
print("abc qty changes", len(abc_out["class_changes_qty_vs_amt"]))
print("product quad", product_quadrant["cut_x"], product_quadrant["cut_y"], [(q["quadrant"], q["n"], q["amount_share"]) for q in quad_product])
print("coverage matrix", coverage_matrix["cut_x"], coverage_matrix["cut_y"], [(g["group"], g["n"]) for g in coverage_matrix["groups"]])
print("top products", prod[["product_name", "records", "qty", "amount", "amount_share", "unit_price", "stores_valid", "store_coverage_rate", "abc_main"]].head(12).to_string())
print("low sample products", prod.loc[prod["is_low_sample"], ["product_name", "records", "amount"]].to_dict("records"))
print("province", prov[["province", "records", "amount", "amount_share", "stores", "unit_price"]].to_dict("records"))
print("city top", city[["city", "province", "records", "amount", "amount_share", "stores", "is_low_sample"]].head(10).to_string())
print("store summary", store_out["summary"], "quad", [(q["quadrant"], q["n"], q["amount_share"]) for q in store_quad])
print("store top10", [(s["store_name"], s["avg_daily_amount"], s["product_width"], s["active_days"]) for s in store_out["top10_avg_daily_amount"]])
print("channel", ch[["channel", "records", "qty", "amount", "amount_share", "avg_record_amount", "unit_price", "product_count", "product_entropy_norm", "valid_store_count", "city_count", "monthly_cv", "weekend_amount_share", "peak_period", "multi_record_share"]].to_string())
print("channel concentration", channel_out["concentration"])
print("qty band", qb[["qty", "records", "record_share", "qty_share", "amount_share", "unit_price"]].to_string())
print("price band", pb[["price_band", "records", "record_share", "unit_price"]].to_string())
print("weekday-hour peak", cross_out["weekday_hour"]["peak_cell"], cross_out["weekday_hour"]["top10_cells"][:3])
print("amount vs qty", cross_amt_qty["spearman_rank"], cross_amt_qty["in_amount_top10_not_qty"], cross_amt_qty["in_qty_top10_not_amount"])