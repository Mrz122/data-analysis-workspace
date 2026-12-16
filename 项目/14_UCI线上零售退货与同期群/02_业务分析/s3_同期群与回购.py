# -*- coding: utf-8 -*-
"""S3 同期群留存与回购：月/季度同期群、右删失处理、复购间隔与收入集中度。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT  # noqa: E402
from util import save_json, pct, wilson_ci  # noqa: E402
from data import load_source, prepare  # noqa: E402

df = prepare(load_source())

# 客户级商品购买口径：Quantity>0、Price>0、StockCode 数字开头、Customer ID 非空
sp = df[df["is_positive_sale"] & df["is_merch"] & df["Customer ID"].notna()].copy()
sp["Customer ID"] = sp["Customer ID"].astype(int)
sp["month"] = sp["InvoiceDate"].dt.to_period("M").astype(str)
sp["month_dt"] = pd.to_datetime(sp["month"] + "-01")

scope = {
    "rows": int(len(sp)),
    "amount": float(sp["amount"].sum()),
    "customers": int(sp["Customer ID"].nunique()),
    "positive_sale_rows_all_identified": int(df.loc[df["is_positive_sale"] & df["Customer ID"].notna(), "Invoice"].size),
    "identified_customers_no_positive_merch": int(df.loc[df["Customer ID"].notna(), "Customer ID"].nunique() - sp["Customer ID"].nunique()),
    "definition": "同期群与复购使用商品口径（Quantity>0, Price>0, StockCode 数字开头, Customer ID 非空）；游客行与只买非商品调整行的发票不进入客户级留存。",
}

# 月度同期群：剔除 2011-12 不完整月（仅到 12-09）
monthly_cutoff = sp[sp["month_dt"] <= pd.Timestamp("2011-11-01")].copy()
cm = monthly_cutoff.groupby(["Customer ID", "month_dt"]).size().reset_index(name="n")
first_m = cm.groupby("Customer ID")["month_dt"].min().rename("first_month")
cm = cm.merge(first_m, on="Customer ID")
cm["k"] = (cm["month_dt"].dt.year - cm["first_month"].dt.year) * 12 + (cm["month_dt"].dt.month - cm["first_month"].dt.month)
size_m = cm.groupby("first_month")["Customer ID"].nunique()
ret_cnt = cm.groupby(["first_month", "k"])["Customer ID"].nunique().unstack(fill_value=0)
last_month = cm["month_dt"].max()


def month_shift(d, k):
    return d + pd.DateOffset(months=k)


def weighted_exact(cm_df, size, k, max_period, period_col="first_month", k_col="k"):
    cols = ["cohorts", "eligible_customers", "retained_customers", "weighted_rate", "unweighted_avg"]
    if period_col == "first_month":
        elig = [d for d in size.index if month_shift(d, k) <= max_period]
    else:
        elig = list(size.index)
    if not elig:
        return None
    sub = cm_df[(cm_df[k_col] == k) & (cm_df[period_col].isin(elig))]
    num = sub.groupby(period_col)["Customer ID"].nunique().reindex(elig).fillna(0)
    den = size.loc[elig]
    return {
        "k": k,
        "cohorts": len(elig),
        "eligible_customers": int(den.sum()),
        "retained_customers": int(num.sum()),
        "weighted_rate": float(num.sum() / den.sum()),
        "unweighted_avg": float((num / den).mean()),
        "ci95_wilson": wilson_ci(int(num.sum()), int(den.sum())),
    }


monthly_exact = [weighted_exact(cm, size_m, k, last_month) for k in [1, 2, 3, 6, 12]]
# k 超过最大可得月数的单元格不输出

monthly_cumulative = []
for k in [1, 3, 6, 12]:
    elig = [d for d in size_m.index if month_shift(d, k) <= last_month]
    sub = cm[(cm["k"] >= 1) & (cm["k"] <= k) & (cm["first_month"].isin(elig))]
    num = sub.groupby("first_month")["Customer ID"].nunique().reindex(elig).fillna(0)
    den = size_m.loc[elig]
    monthly_cumulative.append({
        "within_months": k,
        "cohorts": len(elig),
        "eligible_customers": int(den.sum()),
        "retained_customers": int(num.sum()),
        "weighted_rate": float(num.sum() / den.sum()),
        "unweighted_avg": float((num / den).mean()),
        "ci95_wilson": wilson_ci(int(num.sum()), int(den.sum())),
    })

# 月度矩阵（只到 M+12，限制 JSON 体积；未观察/右删失为 null）
max_display_k = 12
monthly_matrix = []
for cohort in sorted(size_m.index):
    row = {"cohort": cohort.strftime("%Y-%m"), "size": int(size_m.loc[cohort]), "values": []}
    for k in range(max_display_k + 1):
        target = month_shift(cohort, k)
        if target > last_month:
            row["values"].append(None)
        else:
            v = int(ret_cnt.loc[cohort, k]) if (cohort in ret_cnt.index and k in ret_cnt.columns) else 0
            row["values"].append(float(v / size_m.loc[cohort]))
    monthly_matrix.append(row)

# 季度同期群：剔除 2011Q4 不完整季度（12 月只到 9 日）之前只有 2009Q4–2011Q3
qc = sp[sp["InvoiceDate"] < pd.Timestamp("2011-10-01")].copy()
qc["q"] = qc["InvoiceDate"].dt.to_period("Q").astype(str)
cq = qc.groupby(["Customer ID", "q"]).size().reset_index(name="n")
first_q = cq.groupby("Customer ID")["q"].min().rename("first_q")
cq = cq.merge(first_q, on="Customer ID")


def qnum(s):
    return s.str[:4].astype(int) * 4 + s.str[-1].astype(int)


cq["qk"] = qnum(cq["q"]) - qnum(cq["first_q"])
qsize = cq.groupby("first_q")["Customer ID"].nunique()
qret = cq.groupby(["first_q", "qk"])["Customer ID"].nunique().unstack(fill_value=0)
max_q = cq["q"].max()
max_q_num = int(max_q[:4]) * 4 + int(max_q[-1])
quarterly_exact = []
for k in [1, 2, 3, 4]:
    elig = [q for q in qsize.index if int(q[:4]) * 4 + int(q[-1]) + k <= max_q_num]
    if not elig:
        continue
    num = qret[k].reindex(elig).fillna(0) if k in qret.columns else pd.Series(0, index=elig)
    den = qsize.loc[elig]
    quarterly_exact.append({
        "q_plus": k,
        "cohorts": len(elig),
        "eligible_customers": int(den.sum()),
        "retained_customers": int(num.sum()),
        "weighted_rate": float(num.sum() / den.sum()),
        "unweighted_avg": float((num / den).mean()),
        "ci95_wilson": wilson_ci(int(num.sum()), int(den.sum())),
    })
quarterly_cumulative = []
for k in [1, 2, 3, 4]:
    elig = [q for q in qsize.index if int(q[:4]) * 4 + int(q[-1]) + k <= max_q_num]
    if not elig:
        continue
    sub = cq[(cq["qk"] >= 1) & (cq["qk"] <= k) & (cq["first_q"].isin(elig))]
    num = sub.groupby("first_q")["Customer ID"].nunique().reindex(elig).fillna(0)
    den = qsize.loc[elig]
    quarterly_cumulative.append({
        "within_quarters": k,
        "cohorts": len(elig),
        "eligible_customers": int(den.sum()),
        "retained_customers": int(num.sum()),
        "weighted_rate": float(num.sum() / den.sum()),
        "unweighted_avg": float((num / den).mean()),
        "ci95_wilson": wilson_ci(int(num.sum()), int(den.sum())),
    })
first_m_all = sp.groupby("Customer ID")["month"].min()
first_q_all = sp.assign(q_all=sp["InvoiceDate"].dt.to_period("Q").astype(str)).groupby("Customer ID")["q_all"].min()
excluded_m = first_m_all.eq("2011-12")
excluded_q = first_q_all.eq("2011Q4")
scope["cohort_reconciliation"] = {
    "customers_total": int(sp["Customer ID"].nunique()),
    "monthly_included_customers": int(size_m.sum()),
    "monthly_excluded_2011_12_first_purchase": int(excluded_m.sum()),
    "quarterly_included_customers": int(qsize.sum()),
    "quarterly_excluded_2011Q4_first_purchase": int(excluded_q.sum()),
    "quarterly_excluded_2011Q4_first_purchase_by_month": {str(k): int(v) for k, v in first_m_all[excluded_q].value_counts().sort_index().items()},
    "note": "同期群分母合计小于 5,852 是因剔除不完整首购期：月队列剔除 2011-12 首购客户；季度队列剔除 2011Q4 首购客户（含 2011-10/11/12），不是客户丢失。",
}
quarterly_matrix = []
for cohort in sorted(qsize.index):
    qc_num = int(cohort[:4]) * 4 + int(cohort[-1])
    row = {"cohort": cohort, "size": int(qsize.loc[cohort]), "values": []}
    for k in range(0, max_q_num - qc_num + 1):
        v = int(qret.loc[cohort, k]) if (cohort in qret.index and k in qret.columns) else 0
        row["values"].append(float(v / qsize.loc[cohort]))
    quarterly_matrix.append(row)

# 复购与间隔
inv = sp.groupby(["Customer ID", "Invoice"]).agg(first_dt=("InvoiceDate", "min"), amount=("amount", "sum")).reset_index()
stats = inv.groupby("Customer ID").agg(orders=("Invoice", "size"), first_dt=("first_dt", "min"), last_dt=("first_dt", "max"), amount=("amount", "sum"))
orders = stats["orders"]
inv = inv.sort_values(["Customer ID", "first_dt"])
inv["day"] = inv["first_dt"].dt.normalize()
inv["gap_days"] = inv.groupby("Customer ID")["first_dt"].diff().dt.days
inv["prev_dt"] = inv.groupby("Customer ID")["first_dt"].shift()
gaps = inv["gap_days"].dropna()
gap_df = inv[inv["gap_days"].notna()].copy()
same_cal_series = gap_df["first_dt"].dt.normalize().eq(gap_df["prev_dt"].dt.normalize())
cust_days = inv.groupby("Customer ID")["day"].nunique()
same_day_group = inv.groupby(["Customer ID", "day"]).size()
same_day_multi_mask = same_day_group > 1
same_day_multi_customers = int(same_day_multi_mask.groupby(level=0).any().sum())
same_day_multi_customer_days = int(same_day_multi_mask.sum())
cust_amt = stats["amount"].sort_values(ascending=False)

buckets = [
    ("1", int((orders == 1).sum()), float((orders == 1).mean())),
    ("2-4", int(((orders >= 2) & (orders <= 4)).sum()), float(((orders >= 2) & (orders <= 4)).mean())),
    ("5-9", int(((orders >= 5) & (orders <= 9)).sum()), float(((orders >= 5) & (orders <= 9)).mean())),
    ("10+", int((orders >= 10).sum()), float((orders >= 10).mean())),
]

out = {
    "scope": scope,
    "monthly_cohorts": {
        "window": {"start": str(size_m.index.min().strftime("%Y-%m")), "end": str(size_m.index.max().strftime("%Y-%m")), "complete_months": int(len(size_m)), "included_customers": int(size_m.sum()), "excluded_partial_month": "2011-12（仅到 12-09，不纳入同期群分母与 M+k 观察窗）", "excluded_2011_12_first_purchase_customers": int(excluded_m.sum())},
        "cohort_sizes": [{"cohort": d.strftime("%Y-%m"), "size": int(v)} for d, v in size_m.items()],
        "exact_retention": monthly_exact,
        "cumulative_within": monthly_cumulative,
        "matrix_definition": "行=首购月同期群，列=M+0..M+12；值为当月有商品正向购买的同群客户占比；null 表示该月尚未到或已超出完整观察窗（右删失）；只展示到 M+12，聚合指标另含 M+1/M+2/M+3/M+6/M+12。",
        "matrix_columns": [f"M+{k}" for k in range(max_display_k + 1)],
        "matrix": monthly_matrix,
    },
    "quarterly_cohorts": {
        "window": {"start": str(sorted(qsize.index)[0]), "end": str(sorted(qsize.index)[-1]), "complete_quarters": int(len(qsize)), "included_customers": int(qsize.sum()), "excluded_partial_quarter": "2011Q4（12 月仅到 09 日）", "excluded_2011Q4_first_purchase_customers": int(excluded_q.sum())},
        "cohort_sizes": [{"cohort": q, "size": int(v)} for q, v in qsize.items()],
        "exact_retention": quarterly_exact,
        "cumulative_within": quarterly_cumulative,
        "matrix_columns": [f"Q+{k}" for k in range(0, max_q_num - min(int(q[:4]) * 4 + int(q[-1]) for q in qsize.index) + 1)],
        "matrix": quarterly_matrix,
    },
    "repeat_purchase": {
        "definition": "同一 Customer ID 的去重 Invoice 数；Invoice 为订单/发票粒度，不等于商品订单行；同一天多张发票按多张发票计。",
        "customers": int(len(orders)),
        "orders_mean": float(orders.mean()),
        "orders_median": float(orders.median()),
        "orders_p90": float(orders.quantile(0.9)),
        "orders_p95": float(orders.quantile(0.95)),
        "orders_p99": float(orders.quantile(0.99)),
        "orders_max": int(orders.max()),
        "repeat_rate_ge2": float((orders >= 2).mean()),
        "repeat_rate_ge2_ci95_wilson": wilson_ci(int((orders >= 2).sum()), int(len(orders))),
        "repeat_customers_ge2": int((orders >= 2).sum()),
        "same_day_sensitivity": {
            "definition": "将同一客户同一自然日的多张发票合并为 1 个购买日后重复计算复购率。",
            "same_day_multi_invoice_customers": same_day_multi_customers,
            "same_day_multi_invoice_customer_days": same_day_multi_customer_days,
            "repeat_customers_ge2_collapsed": int((cust_days >= 2).sum()),
            "repeat_rate_ge2_collapsed": float((cust_days >= 2).mean()),
            "delta_vs_invoice_level": float((orders >= 2).mean() - (cust_days >= 2).mean()),
        },
        "frequency_buckets": [{"orders_bucket": b, "customers": n, "share": s} for b, n, s in buckets],
        "total_orders": int(len(inv)),
    },
    "inter_order_gap": {
        "definition": "同一客户按时间排序的相邻去重发票首笔时间差，向下取整到天；不足 24 小时（同日或跨日不足 24 小时）记为 0 天；另报同自然日间隔占比。",
        "n_gaps": int(len(gaps)),
        "n_zero_day_gaps": int((gaps == 0).sum()),
        "share_zero_day": float((gaps == 0).mean()),
        "n_same_calendar_day_gaps": int(same_cal_series.sum()),
        "share_same_calendar_day": float(same_cal_series.mean()),
        "mean_days": float(gaps.mean()),
        "p25_days": float(gaps.quantile(0.25)),
        "median_days": float(gaps.median()),
        "p75_days": float(gaps.quantile(0.75)),
        "max_days": float(gaps.max()),
        "share_within_30d": float((gaps <= 30).mean()),
        "share_within_60d": float((gaps <= 60).mean()),
    },
    "revenue_concentration": {
        "total_amount": float(cust_amt.sum()),
        "top1pct_customers_amount": float(cust_amt.head(int(np.ceil(len(cust_amt) * 0.01))).sum()),
        "top1pct_share": float(cust_amt.head(int(np.ceil(len(cust_amt) * 0.01))).sum() / cust_amt.sum()),
        "top10pct_customers_amount": float(cust_amt.head(int(np.ceil(len(cust_amt) * 0.1))).sum()),
        "top10pct_share": float(cust_amt.head(int(np.ceil(len(cust_amt) * 0.1))).sum() / cust_amt.sum()),
    },
    "boundaries": [
        "同期群按“数据集内首次有正向商品购买”定义，不是平台真实拉新时间；2009-12 首月存在左删失（可能已是老客户），不能当作纯新客队列。",
        "月度留存是“某个自然月内是否有购买”的精确月留存，不是登录/活跃留存；批发客户下单有 2–3 个月周期，单月留存约 22%–25%、但 3/6/12 个月累计回购 45.85%/60.47%/74.12%，二者不可混用。",
        "2011-12 为不完整月、2011Q4 为不完整季度，已从同期群观察窗剔除；M+12 等指标仅覆盖有完整观察窗的早期队列，受队列结构影响（不构成单一生存曲线）。",
        "季度精确留存 Q+3 38.42% 低于 Q+4 43.58% 不是留存改善趋势：Q+4 仅覆盖 4 个早期队列，与 Q+3 的 5 个队列构成不同，跨 k 不能当作单一留存曲线解读。",
        "复购率按发票粒度计算（同日拆票算多张）；合并同一自然日后复购率 71.41%，与发票口径 72.35% 相差 0.94 个百分点，主口径与敏感性均需同时报告。",
        "本报告给出的 Wilson 95% CI 仅适用于客户/发票等二项计数比例，采用个人级二项近似，未处理同期群异质性与客户聚类，不代表因果显著性；金额加权比率（如退货金额率、国家/价格带退货率）不套用该区间。",
        "无 Customer ID 的 22.77% 交易行无法进入客户级留存/复购分析；本结果只代表有 ID 的客户。",
        "数据是英国礼品批发商的 B2B 交易，无获客成本、毛利、渠道、页面行为；不能做 CAC/LTV 财务口径或因果判断。",
    ],
}
save_json(out, OUT / "03_同期群与回购.json")
print("saved out/03_同期群与回购.json")
print("scope", scope["customers"], round(scope["amount"], 2))
print("M+1", round(monthly_exact[0]["weighted_rate"], 4), "M+3 cum", round(monthly_cumulative[1]["weighted_rate"], 4), "M+12 cum", round(monthly_cumulative[3]["weighted_rate"], 4), "repeat", round(out["repeat_purchase"]["repeat_rate_ge2"], 4))
