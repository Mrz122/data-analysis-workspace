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
vip = cf[cf["frequency"] >= 3]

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
    "vip": {"threshold": 3, "customers": int(len(vip)),
            "aov_median": round(float(vip["aov"].median()), 2),
            "unit_gross": round(float(vip["aov"].median()) * GROSS, 2)},
    "verdict": None,
    "attribution_note": None,
    "rules": [
        "所有响应率为假设上限，须以 A/B 实测替换；未实测前不得对外声称增量",
        "毛利 30%、券面、核销率均为参数，可按财务口径替换后重算",
        "同一客户只进入一个策略组，避免重复触达",
    ],
}

# 结论文字由测算结果生成，避免手写数字与 JSON 漂移
g20 = [c["breakeven_redeem"] for c in coupon_grid if c["seg"] == "A" and c["coupon"] == 20]
g10 = max(c["breakeven_redeem"] for c in coupon_grid if c["seg"] == "A" and c["coupon"] == 10)
allbe = [c["breakeven_redeem"] for c in coupon_grid]
share_lo = min(z["share_of_gross_profit"] for z in zero)
share_hi = max(z["share_of_gross_profit"] for z in zero)
out["verdict"] = (
    f"以 20 元券促进二次购买：发放口径盈亏平衡核销率 {min(g20):.1%}~{max(g20):.1%}（按 A 群客单 {AOV_OF['A']:.2f} 计），"
    "核销率低于该值即净收益为正、高于该值才转亏，判断须以实际核销率对照，不用行业单一区间代替；"
    f"10 元券在 +{max(c['assumed_lift'] for c in coupon_grid)*100:.0f}pp 提升假设下上限为 {g10:.1%}。"
    f"券方案整体区间 {min(allbe):.2%}~{max(allbe):.2%}（按群实际客单与假设提升计）。"
    f"零成本触达净收益非负，但全量年化增量毛利仅占全盘毛利 {share_lo:.1%}~{share_hi:.1%}，"
    "属量级有限的补充手段，不宜作为主策略。"
)
out["attribution_note"] = (
    f"盈亏平衡核销率已按各群实际客单计算：A 群 {AOV_OF['A']:.2f}、B 群 {AOV_OF['B']:.2f}、C 群 {AOV_OF['C']:.2f}，"
    f"不再套用全样本中位 {AOV:.2f}；"
    f"A/C 的基准复购率取四格实测（{baseA:.2%} / {baseC:.2%}），B 取多单加权实测（{baseB:.2%}）。"
)
json.dump(out, open(os.path.join(OUT, "05_策略.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1)[:2800])
