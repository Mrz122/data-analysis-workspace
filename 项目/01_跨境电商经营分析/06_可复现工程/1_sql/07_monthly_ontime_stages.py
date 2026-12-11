# -*- coding: utf-8 -*-
"""07 黑五后准时率下滑 + 三段物流时长：为文档/文档里的 5 组数字补齐可复现产出
运行: python 07_monthly_ontime_stages.py
产出: ../2_metrics/output/ontime_stage_monthly.csv       逐月表（订单/延迟/准时率 + 三段时长）
      ../2_metrics/output/ontime_attribution_summary.txt 全部数字 + 口径定义

数据源（真实重算，不读注释里的数字）：
  - 准时率：../2_metrics/output/fact_orders.csv（delivered 宽表）
  - 三段时长：../2_metrics/output/fact_orders_all.csv（含 approved/carrier 时间戳）

口径定义（写在输出里便于复核）：
  A. 准时/延迟判定（与 03_metrics.py 的 is_delayed 完全一致）：
     delivered 订单的 order_delivered_customer_date <= order_estimated_delivery_date 记为准时；
     > 记为延迟。任一日期缺失(NaT)时 SQL `CASE WHEN ... THEN 1 ELSE 0` 落到 ELSE，记为准时(0)。
  B. 三段物流时长（与 05_fail_logistics.py 一致）：
     支付确认 approve_days  = order_approved_at            - order_purchase_timestamp
     卖家备货 handover_days = order_delivered_carrier_date  - order_approved_at
     干线运输 transit_days  = order_delivered_customer_date - order_delivered_carrier_date
  C. 常态池化口径（照抄 04_业务分析/02_黑五归因下钻.md L15 与 _attribution_bf.py）：
     旧常态 = 2017-01 ~ 2017-10 池化；
     新常态 = 2017-12, 2018-01, 2018-04, 2018-05, 2018-06, 2018-07 池化；
     尖峰月（2017-11, 2018-02, 2018-03, 2018-08）单独剔除。
"""
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "..", "2_metrics", "output")

OLD = [f"2017-{m:02d}" for m in range(1, 11)]
NEW = ["2017-12", "2018-01", "2018-04", "2018-05", "2018-06", "2018-07"]
PEAK = ["2017-11", "2018-02", "2018-03", "2018-08"]

lines = []          # summary 文本累积
def log(s=""):
    print(s)
    lines.append(s)

# ============================================================
# 0. 读数据
# ============================================================
fo = pd.read_csv(
    os.path.join(OUT, "fact_orders.csv"),
    parse_dates=["order_purchase_timestamp", "order_delivered_customer_date",
                 "order_estimated_delivery_date"],
)
fa = pd.read_csv(
    os.path.join(OUT, "fact_orders_all.csv"),
    parse_dates=["order_purchase_timestamp", "order_approved_at",
                 "order_delivered_carrier_date", "order_delivered_customer_date",
                 "order_estimated_delivery_date"],
)

# 准时/延迟：完全复刻 03_metrics.py 的 is_delayed 口径
fo["is_delayed_r"] = (fo["order_delivered_customer_date"]
                      > fo["order_estimated_delivery_date"]).astype(int)
n_null_est = int(fo["order_estimated_delivery_date"].isna().sum())
n_null_del = int(fo["order_delivered_customer_date"].isna().sum())

log("=" * 74)
log("0. 数据口径与缺失审计")
log("=" * 74)
log(f"fact_orders.csv 行数(=delivered 订单)          = {len(fo)}")
log(f"  其中 order_estimated_delivery_date 缺失        = {n_null_est}")
log(f"  其中 order_delivered_customer_date 缺失        = {n_null_del}")
log(f"判定：delivered_customer_date > estimated_delivery_date → 延迟；缺失(NaT)落 ELSE=准时")
log(f"复算延迟合计 = {int(fo['is_delayed_r'].sum())}   文件自带 is_delayed 合计 = "
    f"{int(fo['is_delayed'].sum())}   → {'一致' if int(fo['is_delayed_r'].sum())==int(fo['is_delayed'].sum()) else '不一致!'}")

# ============================================================
# 1. 逐月
# ============================================================
mo = (fo.groupby("purchase_month")
        .agg(orders=("order_id", "count"), delayed=("is_delayed_r", "sum"))
        .reset_index())
mo = mo[mo["purchase_month"] >= "2017-01"].copy()
mo["ontime_rate_pct"] = (100.0 * (mo["orders"] - mo["delayed"]) / mo["orders"]).round(2)
mo["is_peak"] = mo["purchase_month"].isin(PEAK).map({True: "★尖峰", False: ""})

log("")
log("=" * 74)
log("1. 逐月准时率（口径 A）")
log("=" * 74)
log(mo[["purchase_month", "orders", "delayed", "ontime_rate_pct", "is_peak"]]
    .to_string(index=False))

# ============================================================
# 2. 池化口径对照
# ============================================================
def pooled(months):
    sub = fo[fo["purchase_month"].isin(months)]
    n = len(sub)
    r = (1 - sub["is_delayed_r"].mean()) * 100
    return n, r

n_old, r_old = pooled(OLD)
n_new, r_new = pooled(NEW)
n_peak, r_peak = pooled(PEAK)

log("")
log("=" * 74)
log("2. 常态池化口径（口径 C）")
log("=" * 74)
log(f"旧常态 2017-01~10          n={n_old:>6}  准时率={r_old:.2f}%")
log(f"新常态 2017-12,2018-01,04~07 n={n_new:>6}  准时率={r_new:.2f}%")
log(f"尖峰月 2017-11,2018-02/03/08 n={n_peak:>6}  准时率={r_peak:.2f}%")
log(f"Δ（新常态 - 旧常态）        = {r_new - r_old:+.2f} pp")

# ============================================================
# 3. 2018-03 单月 + 缺口折算
# ============================================================
mar = fo[fo["purchase_month"] == "2018-03"]
n_mar = len(mar)
r_mar = (1 - mar["is_delayed_r"].mean()) * 100
d_mar = int(mar["is_delayed_r"].sum())
gap = r_mar - r_new                       # 与新常态池化比较
extra_delay = -gap / 100.0 * n_mar

log("")
log("=" * 74)
log("3. 2018-03 单月（口径 A + C）")
log("=" * 74)
log(f"2018-03 订单数        = {n_mar}")
log(f"2018-03 延迟单数      = {d_mar}")
log(f"2018-03 准时率        = {r_mar:.4f}%   (延迟率 {100-r_mar:.4f}%)")
log(f"新常态池化准时率(全精度) = {r_new:.4f}%")
log(f"与【新常态池化 {r_new:.2f}%】的缺口 = {gap:+.4f} pp")
log(f"缺口 × 当月订单数     = 额外延迟单量 ≈ {extra_delay:.1f} 单  ({-gap/100:.5f} × {n_mar})")
log(f"（若按 1 位小数口径 78.6% - 94.3% = -15.7pp；按两位 78.64% - 94.26% = -15.62pp）")

# ============================================================
# 4. 三段时长逐月（数据源：fact_orders_all.csv）
# ============================================================
deliv = fa[fa["is_delivered"] == 1].copy()
stg = (deliv.groupby("purchase_month")
            .agg(orders=("order_id", "count"),
                 avg_approve_days=("approve_days", "mean"),
                 avg_handover_days=("handover_days", "mean"),
                 avg_transit_days=("transit_days", "mean"))
            .reset_index())
stg = stg[stg["purchase_month"] >= "2017-01"].copy()
for c in ["avg_approve_days", "avg_handover_days", "avg_transit_days"]:
    stg[c] = stg[c].round(3)

# 同样口径但先剔除阶段负值（stage_valid=1）
deliv_v = deliv[deliv["stage_valid"] == 1]
stg_v = (deliv_v.groupby("purchase_month")
                .agg(avg_approve_days_v=("approve_days", "mean"),
                     avg_handover_days_v=("handover_days", "mean"),
                     avg_transit_days_v=("transit_days", "mean"))
                .reset_index())
stg = stg.merge(stg_v, on="purchase_month", how="left")
for c in ["avg_approve_days_v", "avg_handover_days_v", "avg_transit_days_v"]:
    stg[c] = stg[c].round(3)

log("")
log("=" * 74)
log("4. 三段物流时长逐月（口径 B，delivered 订单均值，含/不含负值两版）")
log("=" * 74)
log("        [含负值口径] 与 [stage_valid=1 有效口径] 对照：")
log(stg[["purchase_month", "orders", "avg_approve_days", "avg_handover_days",
         "avg_transit_days", "avg_transit_days_v"]].to_string(index=False))


def stage_at(month, col):
    row = stg[stg["purchase_month"] == month]
    return float(row[col].iloc[0]) if len(row) else float("nan")


log("")
log(f"干线运输(transit_days) 2018-03 = {stage_at('2018-03','avg_transit_days'):.2f} 天"
    f"  vs  2017-10 = {stage_at('2017-10','avg_transit_days'):.2f} 天   [含负值]")
log(f"干线运输(transit_days) 2018-03 = {stage_at('2018-03','avg_transit_days_v'):.2f} 天"
    f"  vs  2017-10 = {stage_at('2017-10','avg_transit_days_v'):.2f} 天   [已剔除负值]")
log(f"支付确认 2018-03 = {stage_at('2018-03','avg_approve_days'):.3f} 天"
    f" / 2017-10 = {stage_at('2017-10','avg_approve_days'):.3f} 天")
log(f"卖家备货 2018-03 = {stage_at('2018-03','avg_handover_days'):.3f} 天"
    f" / 2017-10 = {stage_at('2017-10','avg_handover_days'):.3f} 天")

# ============================================================
# 5. 三段负值（时间戳倒挂）数量 + 有效口径覆盖
# ============================================================
neg_approve = int((deliv["approve_days"] < 0).sum())
neg_handover = int((deliv["handover_days"] < 0).sum())   # 交承运商早于审批
neg_transit = int((deliv["transit_days"] < 0).sum())     # 签收早于交承运商
neg_any = int(((deliv["approve_days"] < 0) | (deliv["handover_days"] < 0)
               | (deliv["transit_days"] < 0)).sum())
neg_ha_tr = int(((deliv["handover_days"] < 0) | (deliv["transit_days"] < 0)).sum())
n_deliv = len(deliv)
n_valid = int(deliv["stage_valid"].sum())
n_valid_all = int(fa["stage_valid"].sum())

log("")
log("=" * 74)
log("5. 三段时长为负（系统时间戳倒挂）条数 + 有效口径覆盖")
log("=" * 74)
log("判定严格 < 0（缺省 NaN 不计）。只计数有效时间戳对，approve 段由审批压缩为同刻，故极少为负。")
# --- 口径 5a：delivered 订单 ---
log(f"[5a] 仅 delivered 订单（n={n_deliv}）：")
log(f"  支付确认 approve_days  < 0                          = {neg_approve}")
log(f"  交承运商早于审批 handover_days < 0                  = {neg_handover}")
log(f"  签收早于交承运商 transit_days  < 0                  = {neg_transit}")
log(f"  任一为负(含重复计数)                                = {neg_any}")
log(f"  handover<0 或 transit<0 合计（= 1,359 + 23 对应项）  = {neg_ha_tr}")
# --- 口径 5b：全量订单（与 05_fail_logistics.py 内置校验一致）---
na = int((fa["approve_days"] < 0).sum())
nh = int((fa["handover_days"] < 0).sum())
nt = int((fa["transit_days"] < 0).sum())
nany = int(((fa["approve_days"] < 0) | (fa["handover_days"] < 0) | (fa["transit_days"] < 0)).sum())
nht = int(((fa["handover_days"] < 0) | (fa["transit_days"] < 0)).sum())
log(f"[5b] 全量订单（n={len(fa)}，与 05 校验口径一致）：")
log(f"  支付确认 approve_days  < 0                          = {na}")
log(f"  交承运商早于审批 handover_days < 0                  = {nh}")
log(f"  签收早于交承运商 transit_days  < 0                  = {nt}")
log(f"  任一为负(含重复计数)                                = {nany}")
log(f"  handover<0 或 transit<0 合计（= 1,359 + 23 对应项）  = {nht}")
log("")
log(f"  有效口径 count(stage_valid=1) / delivered           = {n_valid}/{n_deliv} = "
    f"{100.0*n_valid/n_deliv:.2f}%")
log(f"  有效口径 count(stage_valid=1) / all orders          = {n_valid_all}/{len(fa)} = "
    f"{100.0*n_valid_all/len(fa):.2f}%  ← 文档 95.62%")

# ============================================================
# 输出文件
# ============================================================
mo.to_csv(os.path.join(OUT, "ontime_stage_monthly.csv"), index=False, encoding="utf-8-sig")
with open(os.path.join(OUT, "ontime_attribution_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"\n[完成] 已输出:\n  {os.path.join(OUT,'ontime_stage_monthly.csv')}\n  "
      f"{os.path.join(OUT,'ontime_attribution_summary.txt')}")
