# -*- coding: utf-8 -*-
"""S3c 阈值暴力搜索：能否通过调阈值让八群占比接近参考口径（重要保持 28.02%、一般保持+一般挽留 24.26%）

先说清维度：RFM 八群的标签只由三个切点决定——R 的一刀（是否 ≤ r）、F 的一刀（是否 ≥2 单）、M 的一刀（是否 ≥ m）。
R 的第二刀（365 天）与 F 的第二刀（3 单）、M 的第二刀只影响 1~3 分的打分数值，不改变群归属。
因此搜索空间是 r 与 m 的二维网格，F 恒取 ≥2。

输出 out/07_阈值搜索.json 与两张对照图。
"""
import os, json, itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
DATA = os.path.join(PROJ, "data")
OUT = os.path.join(PROJ, "out")
FIGS = os.path.join(PROJ, "07_可视化", "figs")

cf = pd.read_parquet(os.path.join(DATA, "customers_rfm.parquet"))
r = cf["recency_days"].to_numpy(float)
f = cf["frequency"].to_numpy(float)
m = cf["monetary"].to_numpy(float)
N = len(cf)

TARGET_KEEP, TARGET_RISK = 0.2802, 0.2426
CUR_KEEP = 1126 / N
CUR_RISK = (444 + 36815) / N
F_HI = f >= 2

r_opts = [30, 45, 60, 90, 120, 150, 180, 210, 240, 270]
q_opts = [0.1, 0.15, 0.2, 0.25, 1/3, 0.4, 0.45, 0.5, 0.55, 0.6, 2/3, 0.7, 0.75, 0.8]

rows = []
for r_hi, q in itertools.product(r_opts, q_opts):
    m_hi = float(np.quantile(m, q))
    near = r <= r_hi
    keep = float((~near & F_HI & (m >= m_hi)).mean())
    risk = float((~near & (m < m_hi)).mean())
    if keep < 0.001 or risk < 0.001:
        continue
    rows.append({"r_hi": r_hi, "m_hi_q": round(q, 3), "m_hi": round(m_hi, 2),
                 "近期客户占比": round(float(near.mean()), 4),
                 "重要保持": round(keep, 4), "一般保持+一般挽留": round(risk, 4),
                 "偏差": round(abs(keep - TARGET_KEEP) + abs(risk - TARGET_RISK), 4)})

res = pd.DataFrame(rows).sort_values("偏差").reset_index(drop=True)
best = res.iloc[0].to_dict()

# 上限一：绝对上限（R 与 M 都不再区分人群）
abs_cap = float(F_HI.mean())
# 上限二：保留 R 基本区分度（近期档至少覆盖 30% 客户）
floor = res[res["近期客户占比"] >= 0.30]
cap_r = {"important_keep_max": float(floor["重要保持"].max()),
         "config": floor.loc[floor["重要保持"].idxmax(), ["r_hi", "m_hi", "m_hi_q"]].to_dict()}
best_floor = floor.sort_values("偏差").iloc[0].to_dict()

m1_3 = float(np.quantile(m, 1/3))
diag = {
    "① 全样本": {"客户数": N, "占比": 1.0},
    "② F>=2（有过复购）": {"客户数": int(F_HI.sum()), "占比": round(float(F_HI.mean()), 4)},
    "③ 且超过 180 天未购买": {"客户数": int((F_HI & (r > 180)).sum()),
                            "占比": round(float((F_HI & (r > 180)).mean()), 4)},
    "④ 且金额>={:.2f}（1/3 分位）".format(m1_3): {"客户数": int((F_HI & (r > 180) & (m >= m1_3)).sum()),
                                            "占比": round(float((F_HI & (r > 180) & (m >= m1_3)).mean()), 4)},
    "⑤ 且金额>=151.50（主口径 2/3 分位）": {"客户数": int((F_HI & (r > 180) & (m >= 151.50)).sum()),
                                      "占比": round(float((F_HI & (r > 180) & (m >= 151.50)).mean()), 4)},
}
multi = cf[cf["frequency"] >= 2]
diag["多单客户 R 分布"] = {"中位": round(float(multi["recency_days"].median()), 1),
                        "R<=180 天占比": round(float((multi["recency_days"] <= 180).mean()), 4),
                        "R>180 天占比": round(float((multi["recency_days"] > 180).mean()), 4)}

# 放宽语义：重要保持 = R 低 且 M 高（不看 F）
rows_b = []
for r_hi in r_opts:
    for q in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75]:
        m_hi = float(np.quantile(m, q))
        keep = float(((r > r_hi) & (m >= m_hi)).mean())
        rows_b.append({"r_hi": r_hi, "m_hi_q": q, "m_hi": round(m_hi, 2),
                       "重要保持(放宽)": round(keep, 4),
                       "偏差": round(abs(keep - TARGET_KEEP), 4)})
resb = pd.DataFrame(rows_b).sort_values("偏差").reset_index(drop=True)
best_b = resb.iloc[0].to_dict()

out = {
    "dimensions": "八群标签只由 R 一刀、F 一刀、M 一刀决定；R 与 F 的第二刀只影响 1~3 分打分，不进入群标签",
    "targets": {"重要保持": TARGET_KEEP, "一般保持+一般挽留": TARGET_RISK},
    "current": {"重要保持": round(CUR_KEEP, 4), "一般保持+一般挽留": round(CUR_RISK, 4)},
    "grid": {"r_hi": r_opts, "m_hi_quantiles": q_opts, "n_effective": int(len(res))},
    "standard_semantics": {
        "best": {k: float(v) if isinstance(v, (np.floating, np.integer)) else v for k, v in best.items()},
        "upper_bound_absolute": {"value": round(abs_cap, 4),
                                 "explain": "重要保持要求 F>=2，全样本 F>=2 占比即绝对上限"},
        "upper_bound_keep_recency": {"value": round(cap_r["important_keep_max"], 4), "config": cap_r["config"]},
        "best_with_recency_kept": {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                                   for k, v in best_floor.items()},
        "collapse_diagnosis": diag,
        "top10": res.head(10).to_dict("records"),
    },
    "relaxed_semantics": {
        "definition": "重要保持 = R > r_hi 且 M >= 分位阈值（去掉 F>=2）",
        "best": {k: float(v) if isinstance(v, (np.floating, np.integer)) else v for k, v in best_b.items()},
        "top5": resb.head(5).to_dict("records"),
    },
    "verdict": (
        f"三个切点穷举 {len(res)} 组，重要保持的绝对上限是 F>=2 的 {abs_cap:.2%}；"
        f"若要求 R 仍能区分人群（近期档至少覆盖 30%），上限降到 {cap_r['important_keep_max']:.2%}；"
        f"双目标最接近的解为 {best['重要保持']:.2%}。"
        f"只有放弃 F>=2（改成「久未购买的高额客户」）才能把数字凑到 {best_b['重要保持(放宽)']:.2%}，"
        f"但语义由「高价值且忠诚」反转为「高价值但流失」。"
    ),
}
json.dump(out, open(os.path.join(OUT, "07_阈值搜索.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

# ---------- 图 15 ----------
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.scatter(res["重要保持"] * 100, res["一般保持+一般挽留"] * 100, s=22,
           c="#9FB6D4", alpha=0.75, label=f"三切点穷举 {len(res)} 组解")
ax.scatter([CUR_KEEP * 100], [CUR_RISK * 100], s=130, marker="X", c="#2E5C9A",
           label=f"当前主口径（{CUR_KEEP:.2%}, {CUR_RISK:.2%}）")
ax.scatter([TARGET_KEEP * 100], [TARGET_RISK * 100], s=170, marker="*", c="#C44E52",
           label="参考口径（28.02%, 24.26%）")
ax.axvline(abs_cap * 100, color="#C44E52", ls="--", lw=1)
ax.text(abs_cap * 100 + 0.5, 66, f"F>=2 占比 {abs_cap:.1%}\n（重要保持的绝对上限）",
        fontsize=8, color="#C44E52")
ax.set_xlabel("重要保持占比 (%)"); ax.set_ylabel("一般保持 + 一般挽留占比 (%)")
ax.set_title("三切点穷举：横轴到不了 3%，目标点在可达域之外")
ax.legend(frameon=False, fontsize=8, loc="upper right")
plt.tight_layout(); plt.savefig(os.path.join(FIGS, "15_阈值搜索空间.png"), dpi=150)
plt.close()

# ---------- 图 16 漏斗 ----------
labels = ["全样本", "有过复购\n(F>=2)", "且超 180 天\n未购买", "且金额>=\n1/3 分位", "且金额>=\n2/3 分位\n(主口径)"]
counts = [N, int(F_HI.sum()), int((F_HI & (r > 180)).sum()),
          int((F_HI & (r > 180) & (m >= m1_3)).sum()),
          int((F_HI & (r > 180) & (m >= 151.50)).sum())]
need = int(round(TARGET_KEEP * N))

fig, ax = plt.subplots(figsize=(8.4, 3.9))
ax.barh(range(len(counts)), counts, color=["#B7C7DC"] * 4 + ["#2E5C9A"], height=0.62)
ax.axvline(need, color="#C44E52", ls="--", lw=1.4)
ax.text(need * 1.05, 2.9, f"目标 28.02% 需 {need:,} 人\n现有路径仅 {counts[-1]:,} 人，差 {need/counts[-1]:.1f} 倍",
        fontsize=8.5, color="#C44E52", va="center")
for i, c in enumerate(counts):
    ax.text(c * 1.06, i, f"{c:,}（{c/N:.2%}）", va="center", fontsize=8.5,
            color="#1F3A5F" if i < 4 else "#2E5C9A", fontweight="bold" if i == 4 else "normal")
ax.set_yticks(range(len(counts))); ax.set_yticklabels(labels, fontsize=8.5)
ax.invert_yaxis()
ax.set_xscale("log"); ax.set_xlim(500, N * 4.5)
ax.set_xlabel("客户数（对数轴）")
ax.set_title("「重要保持」的人群漏斗：每加一个条件，规模塌缩一个量级")
ax.grid(axis="x", ls=":", alpha=0.5)
plt.tight_layout(); plt.savefig(os.path.join(FIGS, "16_人群塌缩漏斗.png"), dpi=150)
plt.close()

print(json.dumps({"n": len(res), "best": out["standard_semantics"]["best"],
                  "cap_abs": abs_cap, "cap_keep": cap_r["important_keep_max"],
                  "best_relax": best_b["重要保持(放宽)"]}, ensure_ascii=False, indent=1))
