# -*- coding: utf-8 -*-
"""
09_small_base_yoy.py · 小基数品类与平台整体的同比倍数落盘

口径（与 01_category_score.py / 03_summary.py 一致）：
  - 订单状态：delivered
  - 前期：2017-01-01 ~ 2017-09-01（2017 年 1–8 月）
  - 后期：2018-01-01 ~ 2018-09-01（2018 年 1–8 月）
  - GMV = order_items.price + freight_value；单量 = 去重订单数
  - 数据源：../1_sql/olist.db

输出：out/09_小基数品类同比.csv
"""
import os
import sqlite3

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "..", "1_sql", "olist.db")
OUT = os.path.join(HERE, "out", "09_小基数品类同比.csv")

PRE_START, PRE_END = "2017-01-01", "2017-09-01"
CUR_START, CUR_END = "2018-01-01", "2018-09-01"
CAT = "construcao_ferramentas_construcao"

CALIBER = ("delivered 订单；前期 2017-01~08、后期 2018-01~08；"
           "GMV=price+freight_value；单量=去重订单数；数据源 1_sql/olist.db")


def period_agg(con, start, end, category=None):
    sql = """
    SELECT COUNT(DISTINCT o.order_id) AS orders,
           ROUND(SUM(i.price + i.freight_value), 2) AS gmv
    FROM orders o JOIN order_items i ON o.order_id = i.order_id
    WHERE o.order_status = 'delivered'
      AND o.order_purchase_timestamp >= ? AND o.order_purchase_timestamp < ?
    """
    params = [start, end]
    if category is not None:
        sql += (" AND i.product_id IN (SELECT product_id FROM products "
                "WHERE product_category_name = ?)")
        params.append(category)
    r = pd.read_sql(sql, con, params=params).iloc[0]
    return int(r["orders"]), float(r["gmv"])


def yoy_row(con, label, category=None):
    pre_n, pre_gmv = period_agg(con, PRE_START, PRE_END, category)
    cur_n, cur_gmv = period_agg(con, CUR_START, CUR_END, category)
    return {
        "品类": label,
        "前期区间": "2017-01~08",
        "后期区间": "2018-01~08",
        "前期单量": pre_n,
        "后期单量": cur_n,
        "单量同比倍数": round(cur_n / pre_n, 4) if pre_n else None,
        "前期GMV(BRL)": pre_gmv,
        "后期GMV(BRL)": cur_gmv,
        "GMV同比倍数": round(cur_gmv / pre_gmv, 4) if pre_gmv else None,
        "口径说明": CALIBER,
    }


def main():
    con = sqlite3.connect(DB)
    rows = [yoy_row(con, "平台整体"), yoy_row(con, CAT, category=CAT)]
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    # 全期对账：目标品类全期单量/GMV 应与 01_品类打分卡.csv 一致
    q = """
    SELECT COUNT(DISTINCT o.order_id) AS orders,
           ROUND(SUM(i.price + i.freight_value), 2) AS gmv
    FROM orders o JOIN order_items i ON o.order_id = i.order_id
    JOIN products p ON i.product_id = p.product_id
    WHERE o.order_status='delivered' AND p.product_category_name=?
      AND o.order_purchase_timestamp>='2017-01-01'
    """
    chk = pd.read_sql(q, con, params=[CAT]).iloc[0]
    print("对账：%s 全期 orders=%d gmv=%.2f" % (CAT, int(chk["orders"]), chk["gmv"]))
    con.close()
    print("\n已写出：", os.path.relpath(OUT, HERE))


if __name__ == "__main__":
    main()
