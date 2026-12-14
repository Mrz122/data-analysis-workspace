# -*- coding: utf-8 -*-
"""S7 效果评估设计：A/B 样本量、最小可检测提升（MDE）与决策规则，产出 out/09_评估设计.json

只读 out/08_策略对照.json（分群规模、基准复购率、uplift 代理值、盈亏平衡核销率），不依赖原始数据。
用于回答「上线前要投多少人、跑多久才能判断券方案是否成立」，替代无对照的前后对比归因。
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
OUT = PROJ / "out"

Z_ALPHA = 1.959963984540054   # 双侧 alpha = 0.05
Z_BETA = 0.8416212335729143   # power = 0.80
ALPHA = 0.05
POWER = 0.80
ALLOCATION = "1:1"

J8 = json.load(open(OUT / "08_策略对照.json", encoding="utf-8"))
MIDS = [r for r in J8["coupon_grid_main"] if r["proxy_level"] == "mid"]


def n_per_arm(p1, p2):
    """两独立比例检验（双侧）每臂样本量；p2 > p1。"""
    pbar = (p1 + p2) / 2
    num = Z_ALPHA * math.sqrt(2 * pbar * (1 - pbar)) + Z_BETA * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return num ** 2 / (p2 - p1) ** 2


def mde_pp(p, n_arm):
    """给定每臂样本量，二分求 80% power 下可检测的最小绝对提升（百分点）。"""
    lo, hi = 1e-6, min(0.5, 1.0 - p - 1e-9)
    for _ in range(80):
        mid = (lo + hi) / 2
        if n_per_arm(p, p + mid) <= n_arm:
            hi = mid
        else:
            lo = mid
    return round(hi * 100, 2)


segments_out = []
for seg in J8["uplift_proxy"]["segments"]:
    sid, n, p, aov, proxy = seg["id"], seg["n"], seg["base_rate"], seg["aov_median"], seg["proxy"]
    coupons = sorted({r["coupon"] for r in MIDS if r["seg"] == sid})
    be = {str(r["coupon"]): r["breakeven_redeem_issue"] for r in MIDS if r["seg"] == sid}

    lifts = [("0.5pp", 0.005), ("1.0pp", 0.010), ("2.0pp", 0.020),
             (f"proxy {proxy * 100:.2f}pp", round(proxy, 4))]
    tests = []
    for label, lift in lifts:
        if p + lift >= 1:
            continue
        need = math.ceil(n_per_arm(p, p + lift))
        total = 2 * need
        tests.append({
            "lift_label": label,
            "lift": round(lift, 4),
            "n_per_arm": need,
            "total_customers": total,
            "share_of_segment": round(total / n, 4),
            "feasible_without_leftover": total <= n,
        })

    segments_out.append({
        "seg": sid, "name": seg["name"], "n": n,
        "base_rate": p, "aov_median": aov, "uplift_proxy": proxy,
        "coupons": coupons,
        "breakeven_redeem_issue": be,
        "mde_pp_at_full_segment": mde_pp(p, n // 2),
        "tests": tests,
    })

out = {
    "design": {
        "type": "随机对照（RCT）：按 customer_unique_id 随机 1:1 分为处理组与对照组",
        "control": "同群随机 holdout：除不发券外，其余触达（站内信/推荐位）与处理组一致",
        "primary_metric": "6 个月复购率（与 CLV_6m 口径同窗，处理组与对照组的绝对差 = uplift）",
        "secondary_metrics": ["6 个月复购订单数", "复购客单价", "每千次触达净收益（GP − 券成本）"],
        "guardrails": ["券核销率超过盈亏平衡值即停", "退款/取消率、差评率不劣化", "同一客户只进入一个策略组"],
        "readout_window_months": 6,
        "interim_look": "第 3 个月只做一次中期查看，不以中期结果提前终止（避免 peeking 放大假阳性）",
    },
    "stats": {
        "alpha": ALPHA, "power": POWER, "allocation": ALLOCATION,
        "z_alpha_two_sided": round(Z_ALPHA, 3), "z_beta": round(Z_BETA, 3),
        "formula": "n_per_arm = (z_alpha * sqrt(2*pbar*(1-pbar)) + z_beta * sqrt(p1*(1-p1)+p2*(1-p2)))^2 / (p2-p1)^2",
        "mde_method": "给定每臂样本量二分求解 n_per_arm(p, p+delta) <= n_arm 的最小 delta，按 80% power",
    },
    "segments": segments_out,
    "decision_rules": [
        "放量条件：6 个月复购率差 uplift_hat 的 95% CI 下界 > 0，且 uplift_hat * AOV * 毛利率 > 券面 * 实测核销率（等价于实测核销率 < 实测 uplift 对应的盈亏平衡核销率）",
        "停损条件：观测核销率 > 按实测 uplift 重算的盈亏平衡核销率；或 6 个月后 CI 上界 <= 0（无增量）",
        "弃权条件：样本量不足（见 tests 中 feasible_without_leftover=false 的档）不得下结论，不得用短期指标代替 6 个月复购率",
        "不采用前后对比：无对照组的前后对比会把大促/季节/自然增长计入策略效果（见 01_结果分析 第九节）",
    ],
    "notes": [
        "样本量按双侧 alpha=0.05、power=0.80、1:1 分组、两独立比例 z 检验近似公式计算；小样本档（B 群）需以实际方差复核",
        "base_rate 为训练窗实测 6 个月复购率（out/08_策略对照.json），uplift 为多单与单次客户复购率差的历史代理，非因果增量",
        "代理 uplift 含选择偏差、方向偏乐观；实测后须用本设计的 uplift_hat 替换代理值，重算盈亏平衡核销率",
        "券方案若要上线，先投 tests 中 feasible 且 share_of_segment 最小的可测档，例如 A 群 1pp 档需要两臂合计 4,912 人（每组 2,456 人，合计占 A 群 11.1%）",
        "B 群（2,787 人）在 80% power 下最小可检测提升约 2.39pp，1pp / 2pp 档均跑不出来；只能测 proxy 档（3.07pp，需 1,788 人，占 64.2%），否则改用更长观察窗或不做 B 群实验",
    ],
    "formula_inputs": "out/08_策略对照.json: uplift_proxy.segments + coupon_grid_main(mid)",
}

json.dump(out, open(OUT / "09_评估设计.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({"segments": [{"seg": s["seg"], "n": s["n"], "mde_pp_at_full_segment": s["mde_pp_at_full_segment"],
                                "tests": s["tests"]} for s in segments_out]},
                 ensure_ascii=False, indent=1))
