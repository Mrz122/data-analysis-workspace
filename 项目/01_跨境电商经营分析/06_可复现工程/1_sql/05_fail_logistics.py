# -*- coding: utf-8 -*-
"""05 交易失败与物流三段：为 P0-A / P0-B 分析产出 BI 数据源
运行: python 05_fail_logistics.py
产出: ../2_metrics/output/fact_orders_all.csv     全量订单宽表（99,441 单，含状态/时间戳/三段时长/观察窗口标记）
      ../2_metrics/output/fail_by_category.csv    失败率/无货率按品类（Python 基准）
      ../2_metrics/output/logistics_stage_monthly.csv  三段时长月度基准
      ../2_metrics/output/fail_summary.csv        状态分布与失败概览（Python 基准）
内置校验: 状态分布合计==orders行数；delivered==96,478；is_failed==1,234；is_in_transit==1,729；GMV对齐
"""
import os, sqlite3
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "olist.db")
OUT = os.path.join(BASE, "..", "2_metrics", "output")
os.makedirs(OUT, exist_ok=True)

# 观察窗口回退天数（沿用右删失口径：配送时长 p95 = 29 天）
P95_DAYS = 29

SQL_ALL = """
WITH item_sum AS (
  SELECT order_id, SUM(price) AS price_sum, SUM(freight_value) AS freight_sum, COUNT(*) AS item_cnt
  FROM order_items GROUP BY order_id
),
pay_main AS (
  SELECT order_id, MAX(payment_type) AS payment_type
  FROM order_payments GROUP BY order_id
),
main_cat AS (
  SELECT order_id, category_en FROM (
    SELECT oi.order_id,
           ct.product_category_name_english AS category_en,
           ROW_NUMBER() OVER (PARTITION BY oi.order_id
                              ORDER BY oi.price DESC, oi.order_item_id ASC) AS rn
    FROM order_items oi
    LEFT JOIN products p ON p.product_id = oi.product_id
    LEFT JOIN category_translation ct ON ct.product_category_name = p.product_category_name
  ) WHERE rn = 1
),
ship_limit AS (
  SELECT order_id, MIN(shipping_limit_date) AS shipping_limit_date
  FROM order_items GROUP BY order_id
)
SELECT
  o.order_id, c.customer_state, mc.category_en, pm.payment_type,
  o.order_status,
  strftime('%Y-%m', o.order_purchase_timestamp) AS purchase_month,
  DATE(o.order_purchase_timestamp)              AS purchase_date,
  o.order_purchase_timestamp, o.order_approved_at,
  o.order_delivered_carrier_date, o.order_delivered_customer_date,
  o.order_estimated_delivery_date, sl.shipping_limit_date,
  i.price_sum, i.freight_sum, i.price_sum + i.freight_sum AS order_gmv, i.item_cnt,
  CAST(JULIANDAY(o.order_approved_at)             - JULIANDAY(o.order_purchase_timestamp)      AS REAL) AS approve_days,
  CAST(JULIANDAY(o.order_delivered_carrier_date)  - JULIANDAY(o.order_approved_at)             AS REAL) AS handover_days,
  CAST(JULIANDAY(o.order_delivered_customer_date) - JULIANDAY(o.order_delivered_carrier_date)  AS REAL) AS transit_days,
  CASE WHEN o.order_status IN ('canceled','unavailable') THEN 1 ELSE 0 END AS is_failed,
  CASE WHEN o.order_status = 'canceled'    THEN 'canceled'
       WHEN o.order_status = 'unavailable' THEN 'unavailable' ELSE '' END AS fail_type,
  CASE WHEN o.order_status IN ('shipped','invoiced','processing','created','approved')
       THEN 1 ELSE 0 END AS is_in_transit,
  CASE WHEN o.order_status = 'delivered' THEN 1 ELSE 0 END AS is_delivered
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id
LEFT JOIN item_sum  i  ON i.order_id  = o.order_id
LEFT JOIN pay_main  pm ON pm.order_id = o.order_id
LEFT JOIN main_cat  mc ON mc.order_id = o.order_id
LEFT JOIN ship_limit sl ON sl.order_id = o.order_id
"""


def main():
    conn = sqlite3.connect(DB)
    df = pd.read_sql_query(SQL_ALL, conn)

    # ---- 观察窗口：距 ETL 截止不足 p95(29天) 的订单尚未走完生命周期，不计入失败率 ----
    cutoff = pd.to_datetime(df["order_purchase_timestamp"]).max()
    df["purchase_dt"] = pd.to_datetime(df["order_purchase_timestamp"])
    df["is_observable"] = (df["purchase_dt"] <= cutoff - pd.Timedelta(days=P95_DAYS)).astype(int)
    df.drop(columns=["purchase_dt"], inplace=True)

    # ---- 卖家按期发货：实际交承运商日期 <= 承诺发货期限 ----
    carrier = pd.to_datetime(df["order_delivered_carrier_date"], errors="coerce")
    limit = pd.to_datetime(df["shipping_limit_date"], errors="coerce")
    has_both = carrier.notna() & limit.notna()
    df["ship_on_time"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[has_both, "ship_on_time"] = (carrier[has_both] <= limit[has_both]).astype(int)

    # ---- 三段时长有效性：Olist 存在系统时间戳倒挂（1,359 条交承运商早于审批），趋势分析统一过滤 ----
    df["stage_valid"] = ((df["approve_days"].fillna(-1) >= 0) &
                         (df["handover_days"].fillna(-1) >= 0) &
                         (df["transit_days"].fillna(-1) >= 0)).astype(int)

    df.to_csv(os.path.join(OUT, "fact_orders_all.csv"), index=False, encoding="utf-8-sig")

    # ---- Python 基准 1：状态分布 / 失败概览 ----
    obs = df[df["is_observable"] == 1]
    dist = df["order_status"].value_counts().rename_axis("order_status").reset_index(name="orders")
    total = len(df)
    summary = pd.DataFrame([
        ("全量订单", total),
        ("已妥投 delivered", int(df["is_delivered"].sum())),
        ("失败 canceled+unavailable", int(df["is_failed"].sum())),
        ("  其中 canceled", int((df["order_status"] == "canceled").sum())),
        ("  其中 unavailable", int((df["order_status"] == "unavailable").sum())),
        ("在途未完成 shipped+...", int(df["is_in_transit"].sum())),
        ("观察窗口内(距截止>=29天)", len(obs)),
        ("全量失败率%", round(100.0 * df["is_failed"].sum() / total, 3)),
        ("滞留单(在途)占比%", round(100.0 * df["is_in_transit"].sum() / total, 3)),
        ("滞留单年龄中位数(天)", int((cutoff - pd.to_datetime(
            df.loc[df["is_in_transit"] == 1, "order_purchase_timestamp"])).dt.days.median())),
        ("ETL 截止(最晚下单)", str(cutoff)),
    ], columns=["指标", "值"])
    summary.to_csv(os.path.join(OUT, "fail_summary.csv"), index=False, encoding="utf-8-sig")

    # ---- Python 基准 2：失败率 / 无货率按品类（窗口内口径）----
    cat = (obs.groupby("category_en")
              .agg(orders_cnt=("order_id", "count"),
                   failed_cnt=("is_failed", "sum"),
                   unavailable_cnt=("order_status", lambda s: (s == "unavailable").sum()))
              .reset_index())
    cat["fail_rate_pct"] = (100.0 * cat["failed_cnt"] / cat["orders_cnt"]).round(3)
    cat["unavailable_rate_pct"] = (100.0 * cat["unavailable_cnt"] / cat["orders_cnt"]).round(3)
    cat = cat[cat["orders_cnt"] >= 100].sort_values("unavailable_rate_pct", ascending=False)
    cat.to_csv(os.path.join(OUT, "fail_by_category.csv"), index=False, encoding="utf-8-sig")

    # ---- Python 基准 3：三段时长月度（窗口内，堆叠趋势基准）----
    stage = (obs.groupby("purchase_month")
                .agg(orders_cnt=("order_id", "count"),
                     avg_approve_days=("approve_days", "mean"),
                     avg_handover_days=("handover_days", "mean"),
                     avg_transit_days=("transit_days", "mean"))
                .reset_index())
    for col in ["avg_approve_days", "avg_handover_days", "avg_transit_days"]:
        stage[col] = stage[col].round(3)
    stage.to_csv(os.path.join(OUT, "logistics_stage_monthly.csv"), index=False, encoding="utf-8-sig")

    # ---- 内置校验（多角度交叉验证）----
    print("[校验1] 状态分布合计 =", int(dist["orders"].sum()), " vs orders 行数 =", total,
          "->", "一致" if dist["orders"].sum() == total else "不一致!")
    print("[校验2] delivered =", int(df["is_delivered"].sum()), "->",
          "一致" if int(df["is_delivered"].sum()) == 96478 else "不一致!")
    print("[校验3] is_failed =", int(df["is_failed"].sum()), "->",
          "一致" if int(df["is_failed"].sum()) == 1234 else "不一致!")
    print("[校验4] is_in_transit =", int(df["is_in_transit"].sum()), "->",
          "一致" if int(df["is_in_transit"].sum()) == 1729 else "不一致!")
    gmv = round(df.loc[df["is_delivered"] == 1, "order_gmv"].sum(), 2)
    print("[校验5] delivered 宽表 GMV =", gmv, " vs 基准 15,419,773.75 ->",
          "一致" if abs(gmv - 15419773.75) < 1 else "不一致!")
    neg_detail = {"approve_days<0": int((df["approve_days"] < 0).sum()),
                  "handover_days<0": int((df["handover_days"] < 0).sum()),
                  "transit_days<0": int((df["transit_days"] < 0).sum())}
    print("[校验6] 负时长分阶段 =", neg_detail,
          "(合计含重复计数:", int(((df["approve_days"] < 0) | (df["handover_days"] < 0) | (df["transit_days"] < 0)).sum()), ")")
    miss = df.loc[df["is_delivered"] == 1, ["approve_days", "handover_days", "transit_days"]].isna().sum().to_dict()
    print("[校验7] delivered 中三段时长缺失条数 =", miss)
    fa = df[df["is_failed"] == 1]
    print("[校验8] 失败单 category_en 缺失 = %d/%d (%.1f%%) -> 无货率按品类可能无法归因"
          % (fa["category_en"].isna().sum(), len(fa), 100.0 * fa["category_en"].isna().sum() / len(fa)))
    for st in ["canceled", "unavailable"]:
        sub = df[df["order_status"] == st]
        print("         %-12s 有商品行(category_en非空) = %d/%d (%.1f%%)"
              % (st, sub["category_en"].notna().sum(), len(sub),
                 100.0 * sub["category_en"].notna().sum() / max(len(sub), 1)))
    it = df[df["is_in_transit"] == 1].copy()
    if len(it):
        it["age_days"] = (cutoff - pd.to_datetime(it["order_purchase_timestamp"])).dt.days
        print("[校验9] 在途单 %d 单，订单年龄(距ETL截止天数): min=%d 中位=%d max=%d；其中<29天的仅 %d 单"
              % (len(it), int(it["age_days"].min()), int(it["age_days"].median()),
                 int(it["age_days"].max()), int((it["age_days"] < P95_DAYS).sum())))
        print("         在途单月度分布(前6) =\n", it["purchase_month"].value_counts().head(6).to_string())
    print("\n[状态分布]\n", dist.to_string(index=False))
    print("\n[失败概览]\n", summary.to_string(index=False))
    print("\n[无货率 Top5 品类（订单数>=100）]\n", cat.head(5).to_string(index=False))
    print("\n[三段时长 月度前3/后3行]\n", stage.head(3).to_string(index=False), "\n...\n",
          stage.tail(3).to_string(index=False))
    conn.close()
    print("\n[完成] BI 数据源已输出至:", OUT)


if __name__ == "__main__":
    main()