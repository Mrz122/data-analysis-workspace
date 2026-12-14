# -*- coding: utf-8 -*-
"""S6b 策略侧对照：历史 uplift 代理值 + 基线核销成本泄漏下的盈亏平衡，产物 out/08_策略对照.json

## uplift 代理值

数据中没有触达标记、没有 A/B 对照，无法直接估计因果 uplift。代理构造（均取自
2018-03 ~ 08 观察窗的 6 个月实测复购率）：

- A 群（单次·高客单）：代理 = 多单·高客单复购率 − 单次·高客单复购率；
- C 群（单次·低客单）：代理 = 多单·低客单复购率 − 单次·低客单复购率；
- B 群（多单）：代理 = 多单整体复购率 − 单次整体复购率。

局限：多单客户是自我筛选结果，人群间差距混入选择偏差，代理不是因果增量；
仅作为无实测前的量级参照，上线前须以 A/B 实测替换。敏感性带取代理值的 ±50%。

## 基线核销成本泄漏

旧公式隐含「每张核销券都对应一笔增量订单」。实际基线客户本来也会成交、仍会核销券，
这部分券成本不产生增量毛利，构成泄漏项。每 1,000 次触达：

- 增量毛利 GP = 1000 × lift × AOV × 毛利率；
- 增量订单核销券 = 1000 × lift；基线泄漏核销券 = 1000 × α × p_base；
  α 为基线复购者的核销倾向，基准取 1.0（最保守），敏感性取 0.5；
- 券成本 C = 券面 × 1000 × (lift + α × p_base)；
- 净收益 = GP − C；
- 发放口径盈亏平衡核销率 r* = lift × AOV × 毛利率 / 券面。券成本随核销率线性变化，
  而增量毛利只由 lift 决定，故 α 只改变「给定核销率下的净收益」，不改变盈亏分界；
- 泄漏调整后可承受券面比 = r* / (1 + α × p_base / lift)：这是成本乘子下的比值，
  量纲不是核销率，仅作对照，不得与行业核销率直接比较；
- 盈亏平衡券面 c* = lift × AOV × 毛利率 / (lift + α × p_base)。
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
DATA = PROJ / "data"
OUT = PROJ / "out"

GROSS = 0.30
# 基线复购者核销倾向：基准最保守（全部核销），敏感性减半
ALPHA_MAIN = 1.0
ALPHA_SENS = 0.5

cf = pd.read_parquet(DATA / "customers_rfm.parquet")
cl = pd.read_parquet(DATA / "customers_clv6m.parquet")

# 训练期四格实测复购率（与 07_CLV敏感性.json grid 同口径）
grid = cl.groupby(["freq_band", "aov_band"]).agg(
    n=("customer_unique_id", "size"), rep=("repeat_6m", "mean"))


def grid_rep(freq, band):
    return float(grid.loc[(freq, band), "rep"])


rep_s_lo, rep_s_hi = grid_rep("单次", "低客单"), grid_rep("单次", "高客单")
rep_m_lo, rep_m_hi = grid_rep("多单", "低客单"), grid_rep("多单", "高客单")
m_n_lo, m_n_hi = int(grid.loc[("多单", "低客单"), "n"]), int(grid.loc[("多单", "高客单"), "n"])
rep_m_all = (m_n_lo * rep_m_lo + m_n_hi * rep_m_hi) / (m_n_lo + m_n_hi)
s_n_lo = int(grid.loc[("单次", "低客单"), "n"])
s_n_hi = int(grid.loc[("单次", "高客单"), "n"])
rep_s_all = (s_n_lo * rep_s_lo + s_n_hi * rep_s_hi) / (s_n_lo + s_n_hi)

med_mon = cf["monetary"].median()
one_high = cf[(cf["frequency"] == 1) & (cf["monetary"] >= med_mon)]
multi = cf[cf["frequency"] >= 2]
low = cf[(cf["monetary"] < med_mon) & (cf["frequency"] == 1)]

segments = [
    {"id": "A", "name": "高客单单次客户", "n": int(len(one_high)),
     "base_rate": round(rep_s_hi, 4), "aov_median": round(float(one_high["aov"].median()), 2),
     "proxy": round(rep_m_hi - rep_s_hi, 4),
     "proxy_basis": f"多单·高客单 {rep_m_hi:.4f} − 单次·高客单 {rep_s_hi:.4f}"},
    {"id": "B", "name": "多单客户", "n": int(len(multi)),
     "base_rate": round(rep_m_all, 4), "aov_median": round(float(multi["aov"].median()), 2),
     "proxy": round(rep_m_all - rep_s_all, 4),
     "proxy_basis": f"多单整体 {rep_m_all:.4f} − 单次整体 {rep_s_all:.4f}"},
    {"id": "C", "name": "低客单单次客户", "n": int(len(low)),
     "base_rate": round(rep_s_lo, 4), "aov_median": round(float(low["aov"].median()), 2),
     "proxy": round(rep_m_lo - rep_s_lo, 4),
     "proxy_basis": f"多单·低客单 {rep_m_lo:.4f} − 单次·低客单 {rep_s_lo:.4f}"},
]

COUPONS = [("A", 20), ("A", 10), ("B", 8), ("C", 12)]
LEVELS = [("lo", 0.5), ("mid", 1.0), ("hi", 1.5)]


def be_row(seg, coupon, level, factor, alpha):
    lift = seg["proxy"] * factor
    aov = seg["aov_median"]
    p = seg["base_rate"]
    gp = 1000 * lift * aov * GROSS
    leak_red = 1000 * alpha * p
    inc_red = 1000 * lift
    cost = coupon * (inc_red + leak_red)
    net = gp - cost
    r_old = (lift * aov * GROSS) / coupon if coupon > 0 else 0.0
    denom = coupon * (1 + alpha * p / lift) if lift > 0 else float("nan")
    r_new = (lift * aov * GROSS) / denom if lift > 0 else float("nan")
    c_star = gp / (inc_red + leak_red) if (inc_red + leak_red) > 0 else float("nan")
    return {"seg": seg["id"], "coupon": coupon, "proxy_level": level,
            "lift": round(lift, 4), "alpha": alpha,
            "base_rate": round(p, 4), "aov_used": round(aov, 2),
            "inc_gross_per_1k": round(gp, 1),
            "leakage_redemptions_per_1k": round(leak_red, 1),
            "cost_per_1k": round(cost, 1), "net_per_1k": round(net, 1),
            "breakeven_redeem_issue": round(float(r_old), 4),
            "leakage_face_ratio": round(float(r_new), 4),
            "breakeven_coupon_face": round(float(c_star), 2)}


rows, rows_sens = [], []
for seg in segments:
    seg_coupons = [coupon for cid, coupon in COUPONS if cid == seg["id"]]
    for coupon in seg_coupons:
        for level, factor in LEVELS:
            rows.append(be_row(seg, coupon, level, factor, ALPHA_MAIN))
            rows_sens.append(be_row(seg, coupon, level, factor, ALPHA_SENS))

# 归档旧网格（05_策略.json 不覆盖，仅引用其旧口径 BE 值）
old5 = json.load(open(OUT / "05_策略.json", encoding="utf-8"))
old_grid = old5["coupon_grid"]

# 结论：发放口径盈亏平衡核销率 + 核销率扫描（券成本随核销率线性变化，α 不改分界）
mid_rows = [r for r in rows if r["proxy_level"] == "mid"]
be_range = (min(r["breakeven_redeem_issue"] for r in mid_rows),
            max(r["breakeven_redeem_issue"] for r in mid_rows))
worst = min(mid_rows, key=lambda x: x["breakeven_redeem_issue"])
best = max(mid_rows, key=lambda x: x["breakeven_redeem_issue"])

# 核销率扫描：给定发放口径核销率，算各券档每千次触达净收益
SWEEP_RATES = [0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
sweep = []
for rate in SWEEP_RATES:
    cells = []
    for seg in segments:
        for cid, coupon in COUPONS:
            if cid != seg["id"]:
                continue
            lift = seg["proxy"]
            gp = 1000 * lift * seg["aov_median"] * GROSS
            cells.append({"seg": seg["id"], "coupon": coupon,
                          "net_per_1k": round(gp - 1000 * coupon * rate, 1)})
    sweep.append({"redeem_rate_issue": rate, "cells": cells})

pos_at_5 = sum(1 for c in sweep[2]["cells"] if c["net_per_1k"] > 0)
pos_at_10 = sum(1 for c in sweep[4]["cells"] if c["net_per_1k"] > 0)

verdict = (
    f"代理中位水平下，各券档发放口径盈亏平衡核销率 {be_range[0]:.2%}~{be_range[1]:.2%}："
    + "、".join(f"{r['seg']} 群 {r['coupon']} 元券 {r['breakeven_redeem_issue']:.2%}" for r in mid_rows)
    + f"。核销率低于该值即每千次触达净收益为正；最脆弱的 {worst['seg']} 群 {worst['coupon']} 元券超过 "
    f"{worst['breakeven_redeem_issue']:.2%} 即转负，最宽裕的 {best['seg']} 群 {best['coupon']} 元券需 "
    f"{best['breakeven_redeem_issue']:.2%} 才打平。"
    f"按 5% 核销率测算 {pos_at_5}/{len(mid_rows)} 档为正、按 10% 测算 {pos_at_10}/{len(mid_rows)} 档为正，"
    "即券方案能否成立取决于实际核销率，不存在统一的「可行／不可行」结论。"
    "外部对照须标口径：发放口径常见 1%~15%（7% 为中位水位），20%~35% 属用户主动领取或会员兑换口径，"
    "与直接发券不同分母，不可直接比较。具体边界仍须以 A/B 实测 uplift 替换代理值后重算。"
)

out = {
    "gross_margin": GROSS,
    "uplift_proxy": {
        "method": "人群复购率差：已表现出重复购买行为的多单客户 vs 单次客户，按客单档配对相减",
        "segments": segments,
        "band": "代理值 ×0.5 / ×1.0 / ×1.5 为 ±50% 敏感性带",
        "limitations": [
            "数据无触达标记与 A/B 对照，代理不是因果增量；",
            "多单客户为自我筛选结果，人群差距混入选择偏差，方向上偏乐观；",
            "代理仅作无实测前的量级参照，上线前须以对照实验实测 uplift 替换；",
            "基准复购率与代理值均来自 2018-03 ~ 08 同一观察窗，属样本内估计。",
        ],
    },
    "leakage_model": {
        "alpha_main": ALPHA_MAIN, "alpha_sensitivity": ALPHA_SENS,
        "formulas": [
            "GP = 1000 × lift × AOV × 毛利率",
            "券成本 = 券面 × 1000 × (lift + α × p_base)",
            "净收益 = GP − 券成本",
            "发放口径 BE 核销率 r* = lift × AOV × 毛利率 / 券面（α 不改分界）",
            "泄漏调整后可承受券面比 = r* / (1 + α × p_base / lift)，量纲非核销率",
            "BE 券面 c* = GP / [1000 × (lift + α × p_base)]",
        ],
    },
    "coupon_grid_main": rows,
    "redemption_sweep": sweep,
    "external_reference": {
        "issue_basis": "发放口径（每张券对全部触达人群发放）常见 1%~15%，7% 为中位水位",
        "claim_basis": "20%~35% 属用户主动领取或会员兑换口径，与直接发券分母不同",
        "note": "外部区间只作量级参照，判断以本项目的发放口径核销率扫描为准",
    },
    "coupon_grid_alpha05": rows_sens,
    "archived_old_grid": old_grid,
    "verdict": verdict,
    "rules": [
        "所有 uplift 为历史代理值，须以 A/B 实测替换；未实测前不得对外声称增量",
        "毛利 30%、券面、核销率、α 均为参数，可按财务口径替换后重算",
        "同一客户只进入一个策略组，避免重复触达",
    ],
}

json.dump(out, open(OUT / "08_策略对照.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(json.dumps({"uplift_proxy": out["uplift_proxy"]["segments"],
                  "verdict": verdict,
                  "mid_rows": mid_rows}, ensure_ascii=False, indent=1))
