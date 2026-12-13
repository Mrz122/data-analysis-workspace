# -*- coding: utf-8 -*-
"""S6 营销策略测算：分群动作 + 单位经济性（参数化）

核心口径：每 1,000 次触达
- 增量毛利 = 增量复购人数 × 客单价 × 毛利率
- 券成本 = 1,000 × 核销率 × 券面
- 盈亏平衡核销率 = 增量毛利 ÷ (1,000 × 券面)
"""
import os, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
RAW = os.path.join(os.path.dirname(PROJ), "01_跨境电商经营分析",
                   "06_可复现工程", "data", "raw")
DATA = os.path.join(PROJ, "data")
OUT = os.path.join(PROJ, "out")

J4 = json.load(open(os.path.join(OUT, "04_CLV.json"), encoding="utf-8"))
cf = pd.read_parquet(os.path.join(DATA, "customers_rfm.parquet"))
cl = pd.read_parquet(os.path.join(DATA, "customers_clv.parquet"))

AOV = float(cf["aov"].median())
GROSS = 0.30
BASE_P6 = J4["split"]["repeat_6m_rate"]
UNIT_GROSS = AOV * GROSS

def be_redeem(lift_abs, coupon):
    """盈亏平衡核销率"""
    return (lift_abs * UNIT_GROSS) / coupon

one_high = cf[(cf["frequency"] == 1) & (cf["monetary"] >= cf["monetary"].quantile(0.5))]
multi = cf[cf["frequency"] >= 2]
low = cf[(cf["monetary"] < cf["monetary"].quantile(0.5)) & (cf["frequency"] == 1)]

# B 的基准复购率取时间切分四格中「多单客户」的加权实测值，与四格口径一致
q = {(r["freq"], r["aov"]): r for r in J4["grid"]}
m_lo, m_hi = q[("多单", "低客单")], q[("多单", "高客单")]
baseB = (m_lo["customers"] * m_lo["repeat_6m"] + m_hi["customers"] * m_hi["repeat_6m"]) / (
    m_lo["customers"] + m_hi["customers"])

seg_rows = [
    {"id": "A", "name": "高客单单次客户", "n": int(len(one_high)),
     "base_rate": round(BASE_P6, 4), "aov_median": round(float(one_high["aov"].median()), 2)},
    {"id": "B", "name": "多单客户", "n": int(len(multi)),
     "base_rate": round(float(baseB), 4), "aov_median": round(float(multi["aov"].median()), 2)},
    {"id": "C", "name": "低客单单次客户", "n": int(len(low)),
     "base_rate": round(BASE_P6, 4), "aov_median": round(float(low["aov"].median()), 2)},
]

# 券方案：不同券面 × 假设提升，给出盈亏平衡核销率
coupon_grid = []
for cid, coupon in [("A", 20), ("A", 10), ("B", 8), ("C", 12)]:
    for lift in [0.005, 0.01, 0.02]:
        coupon_grid.append({"seg": cid, "coupon": coupon, "assumed_lift": lift,
                            "inc_persons_per_1k": round(lift * 1000, 1),
                            "inc_gross_per_1k": round(lift * 1000 * UNIT_GROSS, 1),
                            "breakeven_redeem": round(float(be_redeem(lift, coupon)), 4)})

# 零成本方案：站内推荐位/站内信/品类扩展，成本记 0，只算增量毛利
zero = []
for lift in [0.003, 0.005, 0.01]:
    zero.append({"channel": "站内推荐位 + 品类扩展（无券）", "assumed_lift": lift,
                 "inc_persons_per_1k": round(lift * 1000, 1),
                 "inc_gross_per_1k": round(lift * 1000 * UNIT_GROSS, 1),
                 "cost_per_1k": 0.0,
                 "net_per_1k": round(lift * 1000 * UNIT_GROSS, 1)})

# 免邮方案：成本随成交产生，按每单 15 雷亚尔、触达 1000 次、增量成交 lift 计算
ship = []
for lift in [0.005, 0.01]:
    inc = lift * 1000
    ship.append({"channel": "满额免邮", "assumed_lift": lift, "inc_orders_per_1k": round(inc, 1),
                 "inc_gross_per_1k": round(inc * UNIT_GROSS, 1),
                 "ship_cost_per_1k": round(inc * 15, 1),
                 "net_per_1k": round(inc * UNIT_GROSS - inc * 15, 1)})

out = {
    "aov_median": round(AOV, 2), "gross_margin": GROSS,
    "unit_gross_per_person": round(UNIT_GROSS, 2),
    "base_repeat_6m": BASE_P6,
    "segments": seg_rows,
    "coupon_grid": coupon_grid,
    "zero_cost": zero,
    "free_shipping": ship,
    "verdict": "以 20 元券拉二购：盈亏平衡核销率仅 0.8%~1.6%，远低于 20%~35% 的常见核销区间，"
                "单位经济性不成立；10 元券在 +2pp 提升假设下上限 6.3%，仍不可行。"
                "可行方向是零成本触达（推荐位、站内信、品类扩展）与低面额免邮门槛。",
    "rules": [
        "所有响应率为假设上限，须以 A/B 实测替换；未实测前不得对外声称增量",
        "毛利 30%、券面、核销率均为参数，可按财务口径替换后重算",
        "同一客户只进入一个策略组，避免重复触达",
    ],
}
json.dump(out, open(os.path.join(OUT, "05_策略.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1)[:2800])
