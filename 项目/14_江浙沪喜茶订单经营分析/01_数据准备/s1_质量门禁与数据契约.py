# -*- coding: utf-8 -*-
"""S1 数据质量门禁与数据契约：读原始 CSV → 校验 → 生成 DWD、维度表与异常清单。

输出：
  out/01_数据质量与数据契约.json
  out/lists/订单同键多行清单.csv、门店覆盖表.csv、低样本清单.csv
  data/dwd_sales_line.parquet、dim_*.parquet、heytea_2025.sqlite（均不入库）
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))

from clean import build_dwd, load_raw, to_sqlite  # noqa: E402
from contract import (  # noqa: E402
    EXPECTED, LOW_SAMPLE_MONTHS, LOW_SAMPLE_RECORDS, RAW_COLS, VALID_STORE_MIN_DAYS,
)
from paths import DATA, DB_PATH, DWD_PARQUET, OUT, SRC  # noqa: E402
from util import save_json  # noqa: E402

LISTS = OUT / "lists"
LISTS.mkdir(parents=True, exist_ok=True)

# ---------- 读取与文件级检查 ----------
raw = load_raw()
raw_bytes = Path(SRC).read_bytes()
sha256 = hashlib.sha256(raw_bytes).hexdigest().upper()

col_stripped = [c.strip() for c in raw.columns]
missing_cells = int((raw == "").sum().sum())
trim_cells = int(sum((raw[c] != raw[c].str.strip()).sum() for c in raw.columns))
try:
    dup_groups = int(raw[raw.duplicated(keep=False)].drop_duplicates().shape[0])
except Exception:
    dup_groups = 0

file_check = {
    "rows": int(len(raw)),
    "cols": int(raw.shape[1]),
    "col_names": list(raw.columns),
    "cols_match_contract": list(raw.columns) == RAW_COLS,
    "missing_cells": missing_cells,
    "empty_string_cells": missing_cells,
    "full_row_duplicates": dup_groups,
    "whitespace_trimmed_cells": trim_cells,
}

# ---------- DWD 构造 ----------
dwd, dim_store, dim_product, dim_date = build_dwd(raw)

# ---------- 日期与时间 ----------
date_parse_failures = int(pd.to_datetime(raw["日期"], format="%Y%m%d", errors="coerce").isna().sum())
time_parse_failures = int(pd.to_datetime(raw["销售时间"], format="%Y/%m/%d %H:%M", errors="coerce").isna().sum())
dt = pd.to_datetime(dwd["sale_date"])
st = pd.to_datetime(dwd["sale_time"])
date_time = {
    "date_parse_failures": date_parse_failures,
    "time_parse_failures": time_parse_failures,
    "date_min": dwd["sale_date"].min(),
    "date_max": dwd["sale_date"].max(),
    "days_covered": int(dt.dt.normalize().nunique()),
    "date_time_mismatch": int((dt.dt.normalize() != st.dt.normalize()).sum()),
    "out_of_2025": int(((dt.dt.year != 2025) | (st.dt.year != 2025)).sum()),
    "sale_time_before_date": int((st < dt).sum()),
}

# ---------- 数值 ----------
qty_raw = raw["销售数量"].astype(str).str.strip()
amt_raw = raw["销售金额"].astype(str).str.strip()
numeric = {
    "qty_min": int(dwd["qty"].min()),
    "qty_max": int(dwd["qty"].max()),
    "qty_positive_int": bool((dwd["qty"] > 0).all()),
    "qty_band_counts": dwd["qty"].value_counts().sort_index().to_dict(),
    "amount_min": float(dwd["amount"].min()),
    "amount_max": float(dwd["amount"].max()),
    "amount_positive": bool((dwd["amount"] > 0).all()),
    "amount_le_0": int((dwd["amount"] <= 0).sum()),
    "unit_price_min": float(dwd["unit_price"].min()),
    "unit_price_max": float(dwd["unit_price"].max()),
}

# ---------- 层级一致性 ----------
hs = raw.assign(_s=raw["门店名称"].str.strip(), _p=raw["省"].str.strip(),
                _c=raw["市"].str.strip(), _d=raw["区县"].str.strip())
store_multi_hier = int((hs.groupby("_s")[["_p", "_c", "_d"]].nunique().max(axis=1) > 1).sum())
city_multi_prov = int((hs.groupby("_c")["_p"].nunique() > 1).sum())
district_multi_city = int((hs.groupby("_d")["_c"].nunique() > 1).sum())
hierarchy = {
    "store_multi_hierarchy": store_multi_hier,
    "store_unique_hierarchy_ok": store_multi_hier == 0,
    "city_in_multi_province": city_multi_prov,
    "district_in_multi_city": district_multi_city,
}

# ---------- 订单ID审计 ----------
oid_rows = raw.groupby("订单ID").size()
oid_multi_row = int((oid_rows > 1).sum())
oid_cross_date = int((hs.assign(_date=raw["日期"].str.strip()).groupby("订单ID")["_date"].nunique() > 1).sum())
oid_cross_store = int((hs.groupby("订单ID")["_s"].nunique() > 1).sum())
oid_cross_time = int((hs.assign(_t=raw["销售时间"].str.strip()).groupby("订单ID")["_t"].nunique() > 1).sum())
oid_cross_channel = int((hs.assign(_ch=raw["销售渠道"].str.strip()).groupby("订单ID")["_ch"].nunique() > 1).sum())

key_g = dwd.groupby("order_key")
key_sizes = key_g.size()
multi_keys = key_sizes[key_sizes >= 2].index
m = dwd[dwd["order_key"].isin(multi_keys)].copy()
grp_info = (m.groupby("order_key")
            .agg(store_cnt=("store_name", "nunique"), date_cnt=("sale_date", "nunique"),
                 time_cnt=("sale_time", "nunique"), channel_cnt=("channel", "nunique"),
                 product_cnt=("product_name", "nunique"), qty=("qty", "sum"), amount=("amount", "sum"))
            .reset_index())
multi_summary = {
    "groups": int(len(grp_info)),
    "rows": int(len(m)),
    "size_distribution": key_sizes[key_sizes >= 2].value_counts().sort_index().to_dict(),
    "groups_diff_product": int((grp_info["product_cnt"] > 1).sum()),
    "groups_diff_channel": int((grp_info["channel_cnt"] > 1).sum()),
    "groups_multi_store": int((grp_info["store_cnt"] > 1).sum()),
    "groups_multi_date": int((grp_info["date_cnt"] > 1).sum()),
    "groups_multi_time": int((grp_info["time_cnt"] > 1).sum()),
    "amount_share": round(float(m["amount"].sum() / dwd["amount"].sum()), 6),
    "qty_share": round(float(m["qty"].sum() / dwd["qty"].sum()), 6),
    "amount_total": round(float(m["amount"].sum()), 2),
    "qty_total": int(m["qty"].sum()),
}
m2 = m.merge(grp_info[["order_key", "product_cnt", "channel_cnt"]], on="order_key", how="left")
m2 = m2.sort_values(["order_key", "product_name"])
m2[["order_key", "order_id", "sale_date", "sale_time", "store_name", "province", "city", "district",
    "channel", "product_name", "qty", "amount", "unit_price", "product_cnt", "channel_cnt"]].to_csv(
    LISTS / "订单同键多行清单.csv", index=False, encoding="utf-8-sig")

order_audit = {
    "unique_order_ids": int(raw["订单ID"].nunique()),
    "order_ids_with_multi_rows": oid_multi_row,
    "order_ids_cross_date": oid_cross_date,
    "order_ids_cross_store": oid_cross_store,
    "order_ids_cross_time": oid_cross_time,
    "order_ids_cross_channel": oid_cross_channel,
    "order_key_definition": "订单ID + 日期 + 销售时间 + 门店名称",
    "order_keys": int(key_sizes.size),
    "order_keys_multi_row": int((key_sizes >= 2).sum()),
    "multi_key_detail": multi_summary,
    "max_rows_per_order_id": int(oid_rows.max()),
    "max_rows_per_order_key": int(key_sizes.max()),
}

# ---------- 覆盖度审计 ----------
store_days = dwd.groupby("store_name")["sale_date"].nunique()
coverage = {
    "days": int(dt.dt.normalize().nunique()),
    "provinces": int(dwd["province"].nunique()),
    "cities": int(dwd["city"].nunique()),
    "districts": int(dwd["district"].nunique()),
    "stores": int(dwd["store_name"].nunique()),
    "products": int(dwd["product_name"].nunique()),
    "channels": int(dwd["channel"].nunique()),
    "store_active_days_min": int(store_days.min()),
    "store_active_days_max": int(store_days.max()),
    "store_active_days_median": float(store_days.median()),
    "stores_active_lt30": int((store_days < 30).sum()),
    "stores_active_lt90": int((store_days < VALID_STORE_MIN_DAYS).sum()),
    "valid_stores": int((store_days >= VALID_STORE_MIN_DAYS).sum()),
    "valid_store_record_share": round(float(dwd.loc[dwd["is_valid_store"], "amount"].size / len(dwd)), 6),
    "invalid_store_list": [
        {"store_name": k, "active_days": int(v),
         "records": int(dim_store.loc[dim_store["store_name"] == k, "records"].iloc[0]),
         "amount": round(float(dim_store.loc[dim_store["store_name"] == k, "amount"].iloc[0]), 2)}
        for k, v in store_days[store_days < VALID_STORE_MIN_DAYS].sort_values().items()
    ],
    "active_store_days": int(dwd.groupby(["store_name", "sale_date"]).ngroups),
    "months": int(dwd["month"].nunique()),
}

# 低样本清单：门店 <90 天；城市/区县/产品 记录数 <300 或 覆盖月份 <3
low_rows = []


def _low(level, name, parent, g):
    recs = int(len(g))
    months = int(g["month"].nunique())
    reasons = []
    if recs < LOW_SAMPLE_RECORDS:
        reasons.append(f"记录数{recs}<{LOW_SAMPLE_RECORDS}")
    if months < LOW_SAMPLE_MONTHS:
        reasons.append(f"覆盖月份{months}<{LOW_SAMPLE_MONTHS}")
    if reasons:
        low_rows.append({
            "level": level, "name": name, "parent": parent, "records": recs,
            "qty": int(g["qty"].sum()), "amount": round(float(g["amount"].sum()), 2),
            "months_covered": months, "stores": int(g["store_name"].nunique()),
            "reason": "；".join(reasons),
        })


for name, g in dwd.groupby("city"):
    _low("城市", name, g["province"].iloc[0], g)
for name, g in dwd.groupby("district"):
    _low("区县", name, f"{g['province'].iloc[0]}-{g['city'].iloc[0]}", g)
for name, g in dwd.groupby("product_name"):
    _low("产品", name, "—", g)
for name, g in dwd.groupby("store_name"):
    days = g["sale_date"].nunique()
    if days < VALID_STORE_MIN_DAYS:
        low_rows.append({
            "level": "门店", "name": name, "parent": f"{g['province'].iloc[0]}-{g['city'].iloc[0]}-{g['district'].iloc[0]}",
            "records": int(len(g)), "qty": int(g["qty"].sum()), "amount": round(float(g["amount"].sum()), 2),
            "months_covered": int(g["month"].nunique()), "stores": 1,
            "reason": f"活跃天数{days}<{VALID_STORE_MIN_DAYS}",
        })
low_df = pd.DataFrame(low_rows)
low_df.to_csv(LISTS / "低样本清单.csv", index=False, encoding="utf-8-sig")

# 门店覆盖表
cov = dim_store.sort_values(["amount"], ascending=False).copy()
cov["rank_amount"] = cov["amount"].rank(ascending=False, method="min").astype(int)
cov.to_csv(LISTS / "门店覆盖表.csv", index=False, encoding="utf-8-sig")

# ---------- 价格结构 ----------
q_edges = dwd["unit_price"].quantile([0.25, 0.5, 0.75]).round(4).to_dict()
price_structure = {
    "unit_price_min": float(dwd["unit_price"].min()),
    "unit_price_max": float(dwd["unit_price"].max()),
    "unit_price_mean": round(float(dwd["amount"].sum() / dwd["qty"].sum()), 4),
    "unit_price_median": round(float(dwd["unit_price"].median()), 4),
    "quartile_edges": {str(k): float(v) for k, v in q_edges.items()},
    "price_band_counts": dwd["price_band"].value_counts().reindex(["<10元", "10–14.99元", "15–19.99元", "≥20元"]).to_dict(),
    "price_lt10_records": int((dwd["unit_price"] < 10).sum()),
    "price_ge20_records": int((dwd["unit_price"] >= 20).sum()),
    "multi_qty_counts": dwd["qty"].value_counts().sort_index().to_dict(),
}

# ---------- 对账 ----------
recon = {
    "rows": {"actual": int(len(dwd)), "expected": EXPECTED["rows"], "ok": int(len(dwd)) == EXPECTED["rows"]},
    "qty": {"actual": int(dwd["qty"].sum()), "expected": EXPECTED["qty"], "ok": int(dwd["qty"].sum()) == EXPECTED["qty"]},
    "amount": {"actual": round(float(dwd["amount"].sum()), 2), "expected": EXPECTED["amt"],
               "ok": abs(round(float(dwd["amount"].sum()), 2) - EXPECTED["amt"]) < 1e-6},
    "order_keys": {"actual": int(key_sizes.size), "expected": EXPECTED["order_keys"], "ok": int(key_sizes.size) == EXPECTED["order_keys"]},
    "multi_key_groups": {"actual": int((key_sizes >= 2).sum()), "expected": EXPECTED["order_key_multi_groups"],
                         "ok": int((key_sizes >= 2).sum()) == EXPECTED["order_key_multi_groups"]},
}
checks = {
    "rows_eq_96027": len(dwd) == EXPECTED["rows"],
    "qty_eq_110275": int(dwd["qty"].sum()) == EXPECTED["qty"],
    "amount_eq_expected": abs(float(dwd["amount"].sum()) - EXPECTED["amt"]) < 1e-6,
    "cols_eq_11": raw.shape[1] == EXPECTED["cols"],
    "no_missing": missing_cells == 0,
    "no_dup_rows": dup_groups == 0,
    "date_time_consistent": date_time["date_time_mismatch"] == 0,
    "qty_positive_int": numeric["qty_positive_int"],
    "amount_positive": numeric["amount_positive"],
    "store_unique_hierarchy": hierarchy["store_unique_hierarchy_ok"],
    "stores_82": coverage["stores"] == EXPECTED["stores"],
    "products_24": coverage["products"] == EXPECTED["products"],
    "channels_5": coverage["channels"] == EXPECTED["channels"],
    "days_365": coverage["days"] == EXPECTED["days"],
    "valid_stores_79": coverage["valid_stores"] == EXPECTED["valid_stores"],
}
all_pass = all(bool(v) for v in checks.values())

quality = {
    "source": {
        "file_name": Path(SRC).name,
        "sha256": sha256,
        "bytes": len(raw_bytes),
        "encoding": "utf-8-sig",
        "note": "原始 CSV 不入库；仅本地读取，公开仅展示汇总指标",
    },
    "file_check": file_check,
    "date_time": date_time,
    "numeric": numeric,
    "hierarchy": hierarchy,
    "order_audit": order_audit,
    "coverage": coverage,
    "low_sample": {"records": low_df.to_dict("records") if len(low_df) else []},
    "price_structure": price_structure,
    "reconciliation": recon,
    "checks": checks,
    "all_checks_passed": all_pass,
    "status": "PASS" if all_pass else "FAIL",
}

save_json(quality, OUT / "01_数据质量与数据契约.json")

# ---------- 持久化 DWD 与维度 ----------
dwd.to_parquet(DWD_PARQUET, index=False)
dim_store.to_parquet(DATA / "dim_store.parquet", index=False)
dim_product.to_parquet(DATA / "dim_product.parquet", index=False)
dim_date.to_parquet(DATA / "dim_date.parquet", index=False)
to_sqlite(dwd, dim_store, dim_product, dim_date, DB_PATH)

print("rows", len(dwd), "qty", int(dwd["qty"].sum()), "amount", round(float(dwd["amount"].sum()), 2))
print("order_ids", order_audit["unique_order_ids"], "order_keys", order_audit["order_keys"],
      "multi_groups", order_audit["order_keys_multi_row"], "cross_date", oid_cross_date)
print("stores", coverage["stores"], "valid", coverage["valid_stores"], "active_store_days", coverage["active_store_days"])
print("checks", checks)
print("STATUS", quality["status"])
print("low_sample", len(low_df), "multi_groups", multi_summary)
print("quartiles", price_structure["quartile_edges"])
print("multi detail", multi_summary)