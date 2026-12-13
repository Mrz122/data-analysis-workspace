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
DATA = os.path.join(PROJ, "data")
OUT = os.path.join(PROJ, "out")

J4 = json.load(open(os.path.join(OUT, "04_CLV.json"), encoding="utf-8"))
cf = pd.read_parquet(os.path.join(DATA, "customers_rfm.parquet"))
cl = pd.read_parquet(os.path.join(DATA, "customers_clv.parquet"))

AOV = float(cf["aov"].median())
GROSS = 0.30
BASE_P6 = J4["split"]["repeat_6m_rate"]
UNIT_GROSS = AOV * GROSS
GMV_ALL = float(cf["monetary"].sum())
N_ALL = int(len(cf))

def be_redeem(lift_abs, coupon, aov=None):
    """盈亏平衡核销率：用该群实际客单，而非全样本中位"""
    return (lift_abs * (aov or AOV) * GROSS) / coupon

one_high = cf[(cf["frequency"] == 1) & (cf["monetary"] >= cf["monetary"].quantile(0.5))]
multi = cf[cf["frequency"] >= 2]
low = cf[(cf["monetary"] < cf["monetary"].quantile(0.5)) & (cf["frequency"] == 1)]

# B 的基准复购率取时间切分四格中「多单客户」的加权实测值，与四格口径一致
q = {(r["freq"], r["aov"]): r for r in J4["grid"]}
m_lo, m_hi = q[("多单", "低客单")], q[("多单", "高客单")]
baseB = (m_lo["customers"] * m_lo["repeat_6m"] + m_hi["customers"] * m_hi["repeat_6m"]) / (
    m_lo["customers"] + m_hi["customers"])
# A / C 同样取四格中对应格子的实测复购率，不再回落到全样本均值
baseA = q[("单次", "高客单")]["repeat_6m"]
baseC = q[("单次", "低客单")]["repeat_6m"]

seg_rows = [
    {"id": "A", "name": "高客单单次客户", "n": int(len(one_high)),
     "base_rate": round(float(baseA), 4), "aov_median": round(float(one_high["aov"].median()), 2)},
    {"id": "B", "name": "多单客户", "n": int(len(multi)),
     "base_rate": round(float(baseB), 4), "aov_median": round(float(multi["aov"].median()), 2)},
    {"id": "C", "name": "低客单单次客户", "n": int(len(low)),
     "base_rate": round(float(baseC), 4), "aov_median": round(float(low["aov"].median()), 2)},
]

# 券方案：不同券面 × 假设提升，给出盈亏平衡核销率（按各群实际客单）
AOV_OF = {"A": float(one_high["aov"].median()),
          "B": float(multi["aov"].median()),
          "C": float(low["aov"].median())}
coupon_grid = []
for cid, coupon in [("A", 20), ("A", 10), ("B", 8), ("C", 12)]:
    for lift in [0.005, 0.01, 0.02]:
        aov_g = AOV_OF[cid]
        coupon_grid.append({"seg": cid, "coupon": coupon, "assumed_lift": lift,
                            "aov_used": round(aov_g, 2),
                            "inc_persons_per_1k": round(lift * 1000, 1),
                            "inc_gross_per_1k": round(lift * 1000 * aov_g * GROSS, 1),
                            "breakeven_redeem": round(float(be_redeem(lift, coupon, aov_g)), 4)})

# 零成本方案：站内推荐位/站内信/品类扩展，成本记 0，只算增量毛利
zero = []
for lift in [0.003, 0.005, 0.01]:
    inc_all = lift * N_ALL * UNIT_GROSS
    zero.append({"channel": "站内推荐位 + 品类扩展（无券）", "assumed_lift": lift,
                 "inc_persons_per_1k": round(lift * 1000, 1),
                 "inc_gross_per_1k": round(lift * 1000 * UNIT_GROSS, 1),
                 "cost_per_1k": 0.0,
                 "net_per_1k": round(lift * 1000 * UNIT_GROSS, 1),
                 "annual_inc_gross_all": round(inc_all, 0),
                 "share_of_gross_profit": round(inc_all / (GMV_ALL * GROSS), 4)})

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
    "verdict": "以 20 元券拉二购：盈亏平衡核销率 1.3%~5.4%（按 A 群客单 178.57 计），"
                "低于 20%~35% 的常见核销区间，单位经济性不成立；10 元券在 +2pp 提升假设下上限 10.7%，仍低于常规核销水平。"
                "零成本触达不亏，但全量年化增量毛利仅占全盘毛利 0.2%~0.7%，属量级有限的补充手段，不宜作为主策略。",
    "attribution_note": "盈亏平衡核销率已按各群实际客单计算：A 群 178.57、B 群 109.97、C 群 62.78，不再套用全样本中位 105.44；"
                        "A/C 的基准复购率取四格实测（1.09% / 1.08%），B 取多单加权实测（4.16%）。",
    "rules": [
        "所有响应率为假设上限，须以 A/B 实测替换；未实测前不得对外声称增量",
        "毛利 30%、券面、核销率均为参数，可按财务口径替换后重算",
        "同一客户只进入一个策略组，避免重复触达",
    ],
}
json.dump(out, open(os.path.join(OUT, "05_策略.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1)[:2800])
