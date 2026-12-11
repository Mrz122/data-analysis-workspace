# -*- coding: utf-8 -*-
"""08 黑五后准时率：旧常态 vs 新常态 两独立比例 z 检验（可复现产出）
运行: python 08_ontime_z_test.py
数据源: ../2_metrics/output/fact_orders.csv（delivered 宽表，不读注释/文档里的数字）
产出:   ../2_metrics/output/ontime_z_test.txt

口径（与 07_monthly_ontime_stages.py 完全一致）：
  准时/延迟：delivered_customer_date <= estimated_delivery_date 记准时，
             > 记延迟；任一日期缺失(NaT)时落 ELSE=准时。
  旧常态 = 2017-01 ~ 2017-10 池化
  新常态 = 2017-12, 2018-01, 2018-04, 2018-05, 2018-06, 2018-07 池化
  两独立比例 z 检验（合并比例 p̂）：
    z = (p1 - p2) / sqrt( p̂ (1 - p̂) (1/n1 + 1/n2) ),  p̂ = (x1+x2)/(n1+n2)
    双侧 p = 2 * (1 - Φ(|z|))
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import norm

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "..", "2_metrics", "output")

OLD = [f"2017-{m:02d}" for m in range(1, 11)]
NEW = ["2017-12", "2018-01", "2018-04", "2018-05", "2018-06", "2018-07"]

fo = pd.read_csv(
    os.path.join(OUT, "fact_orders.csv"),
    parse_dates=["order_delivered_customer_date", "order_estimated_delivery_date"],
)
fo["is_delayed_r"] = (fo["order_delivered_customer_date"]
                      > fo["order_estimated_delivery_date"]).astype(int)


def pooled(months):
    sub = fo[fo["purchase_month"].isin(months)]
    n = len(sub)
    ontime = int((sub["is_delayed_r"] == 0).sum())
    return n, ontime


n1, x1 = pooled(OLD)
n2, x2 = pooled(NEW)
p1 = x1 / n1
p2 = x2 / n2
p_pool = (x1 + x2) / (n1 + n2)
se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
z = (p1 - p2) / se
p_value = 2 * (1 - norm.cdf(abs(z)))
delta_pp = (p2 - p1) * 100

lines = []
def log(s=""):
    print(s)
    lines.append(s)

log("=" * 78)
log("08 黑五后准时率：旧常态 vs 新常态 两独立比例 z 检验")
log("数据源: fact_orders.csv (delivered 宽表)")
log("=" * 78)
log(f"fact_orders.csv 行数 = {len(fo)}")
log(f"旧常态 2017-01~10 n1 = {n1:>6}  准时 x1 = {x1:>6}  准时率 p1 = {p1:.6f} ({p1*100:.4f}%)")
log(f"新常态 2017-12,2018-01,04~07 n2 = {n2:>6}  准时 x2 = {x2:>6}  准时率 p2 = {p2:.6f} ({p2*100:.4f}%)")
log(f"合并比例 p̂ = ({x1}+{x2})/({n1}+{n2}) = {p_pool:.6f}")
log(f"Δ (新常态 - 旧常态) = {delta_pp:+.4f} pp")
log(f"标准误 SE = sqrt(p̂(1-p̂)(1/n1+1/n2)) = {se:.8f}")
log(f"z = (p1-p2)/SE = {z:.4f}")
log(f"双侧 p = 2*(1-Φ(|z|)) = {p_value:.4e}")
log("-" * 78)
log(f"文档/文档写的目标: z=7.38, p=1.6e-13  ->  "
    f"{'一致' if (abs(z-7.38) < 0.02 and abs(np.log10(p_value)-np.log10(1.6e-13)) < 0.2) else '不一致'}")

with open(os.path.join(OUT, "ontime_z_test.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"\n[完成] 已输出: {os.path.join(OUT, 'ontime_z_test.txt')}")
