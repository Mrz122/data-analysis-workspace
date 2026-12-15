# -*- coding: utf-8 -*-
"""四象限靶心：人群规模 × 转化率差距，替代 KMeans 作为落地层

横轴：该人群会话规模（对数轴）
纵轴：该人群转化率（虚线为全站 2.40%）
参考线：规模 10,000 会话 / 转化 2.404%

四象限：
  Ⅰ 规模大 × 转化低  → 优先靶心（先做产品易用性/落地页）
  Ⅱ 规模大 × 转化高  → 维持与提效（保住基本盘）
  Ⅲ 规模小 × 转化低  → 观察，暂不单独投
  Ⅳ 规模小 × 转化高  → 小流量试点，验证后复制

输出：
  02_Python分析/output/quadrant_targets.csv    人群清单与优先级
  02_Python分析/output/quadrant_targets.md     结论稿
  02_Python分析/09_四象限靶心.png              四象限图 + 潜在增量排序

运行：python 07_quadrant_targets.py
依赖：pandas / numpy / matplotlib
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(os.path.join(HERE, "用户行为分析.csv"))
d = df[df["age"] <= 100].copy()
d["conv"] = d["confirmation_page"]
OVERALL = d["conv"].mean()
N_ALL = len(d)

SIZE_LINE = 10000

d["age_group"] = pd.cut(d["age"], bins=[0, 20, 25, 30, 35, 200],
                        labels=["17-20", "21-25", "26-30", "31-35", "36+"]).astype(str)

rows = []


def add(dim, name, mask):
    part = d[mask]
    if len(part) == 0:
        return
    rows.append(dict(维度=dim, 人群=name, 会话数=len(part), 转化数=int(part.conv.sum()),
                     转化率=round(part.conv.mean() * 100, 4)))


for g in ["17-20", "21-25", "26-30", "31-35", "36+"]:
    add("年龄段", g, d.age_group == g)

for dev in ["mobile", "desktop"]:
    for sx in ["Male", "Female"]:
        add("设备×性别", f"{dev}+{'男' if sx == 'Male' else '女'}",
            (d.device == dev) & (d.sex == sx))

for src in ["Direct", "Ads", "Seo"]:
    for nu, lab in [(0, "老客"), (1, "新客")]:
        add("来源×新老客", f"{src}·{lab}", (d.source == src) & (d.new_user == nu))

q = pd.DataFrame(rows)
q["差距pp"] = ((q["转化率"] / 100 - OVERALL) * 100).round(4)
q["相对倍数"] = ((q["转化率"] / 100) / OVERALL).round(4)
# 若把该人群拉到全站平均，可新增的转化会话数（上限估计，用于排序，不等于可达成）
q["潜在增量单"] = (q["会话数"] * (OVERALL - q["转化率"] / 100)).round(1)
q.loc[q["潜在增量单"] < 0, "潜在增量单"] = 0.0

q["规模档"] = np.where(q["会话数"] >= SIZE_LINE, "大", "小")
q["转化档"] = np.where(q["转化率"] / 100 >= OVERALL, "高", "低")
quad_map = {("大", "低"): "Ⅰ 优先靶心", ("大", "高"): "Ⅱ 维持提效",
            ("小", "低"): "Ⅲ 观察暂不投", ("小", "高"): "Ⅳ 试点复制"}
q["象限"] = [quad_map[(a, b)] for a, b in zip(q["规模档"], q["转化档"])]
q = q.sort_values("潜在增量单", ascending=False).reset_index(drop=True)

q.to_csv(os.path.join(OUT, "quadrant_targets.csv"), index=False, encoding="utf-8-sig")

# ---------- 高浏览未转化的两个干预入口 ----------
heavy = d[d["total_pages_visited"] >= 15]
h_total = len(heavy)
h_unconv = int((heavy.conv == 0).sum())
h_no_pay = int(((heavy.conv == 0) & (heavy.payment_page == 0)).sum())
h_pay_unconv = int(((heavy.conv == 0) & (heavy.payment_page == 1)).sum())
pay_reach = d[d["payment_page"] == 1]
pay_done = int(pay_reach.conv.sum())
pay_rate = pay_done / len(pay_reach)
pay_unconv_all = len(pay_reach) - pay_done
prod_to_pay_loss = 1 - d["payment_page"].sum() / d["product_page"].sum()

# ---------- 图 ----------
fig = plt.figure(figsize=(15.5, 6.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1])
ax = fig.add_subplot(gs[0, 0])

style = {"年龄段": ("o", "#f2a93b"), "设备×性别": ("s", "#4c78a8"), "来源×新老客": ("^", "#54a24b")}
for dim, (mk, cl) in style.items():
    sub = q[q["维度"] == dim]
    ax.scatter(sub["会话数"], sub["转化率"], s=90, marker=mk, color=cl,
               edgecolor="white", linewidth=0.8, label=dim, zorder=3)

ax.axvline(SIZE_LINE, color="#888888", linestyle="--", linewidth=1)
ax.axhline(OVERALL * 100, color="#888888", linestyle="--", linewidth=1)
ax.set_xscale("log")
ax.set_xlim(1800, 80000)
ax.set_ylim(0, 5.0)
ax.set_xlabel("人群会话规模（对数轴）")
ax.set_ylabel("该人群转化率（%）")

offsets = {
    "36+": (10, -18, "left"), "31-35": (8, 8, "left"), "26-30": (-14, 10, "right"),
    "21-25": (-12, 10, "right"), "17-20": (10, 6, "left"),
    "mobile+男": (-10, -20, "right"), "mobile+女": (-10, 10, "right"),
    "desktop+男": (-10, -20, "right"), "desktop+女": (10, 8, "left"),
    "Direct·老客": (-10, 12, "right"), "Direct·新客": (10, 6, "left"),
    "Ads·新客": (10, 8, "left"), "Ads·老客": (-10, -16, "right"),
    "Seo·新客": (10, 6, "left"), "Seo·老客": (-12, 8, "right"),
}
for _, r in q.iterrows():
    dx, dy, ha = offsets.get(r["人群"], (10, 10, "left"))
    ax.annotate(r["人群"], (r["会话数"], r["转化率"]), textcoords="offset points",
                xytext=(dx, dy), fontsize=9, color="#333333", ha=ha)

# 象限标注
ax.text(1900, 4.85, "Ⅲ 规模小 × 转化低\n观察，暂不单独投", fontsize=9, color="#777777", va="top")
ax.text(1900, 0.30, "Ⅳ 规模小 × 转化高\n试点后复制", fontsize=9, color="#777777")
ax.text(68000, 4.85, "Ⅰ 规模大 × 转化低\n优先靶心", fontsize=10, color="#c44e52",
        ha="right", va="top", fontweight="bold")
ax.text(68000, 0.30, "Ⅱ 规模大 × 转化高\n维持与提效", fontsize=10, color="#2f5d8a", ha="right")
ax.set_title(f"四象限靶心：规模 × 转化率（全站 {OVERALL * 100:.4f}%，n={N_ALL:,}）", fontsize=12, pad=26)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=9,
          frameon=False)
ax.grid(alpha=0.2)

# 右：潜在增量排序
ax2 = fig.add_subplot(gs[0, 1])
top = q.head(8).iloc[::-1]
colors = ["#c44e52" if v == "Ⅰ 优先靶心" else
          ("#2f5d8a" if v == "Ⅱ 维持提效" else "#999999") for v in top["象限"]]
ax2.barh(top["人群"], top["潜在增量单"], color=colors, height=0.62)
for y, (v, n) in enumerate(zip(top["潜在增量单"], top["会话数"])):
    ax2.text(v + 4, y, f"{v:.0f} 单（n={n:,}）", va="center", fontsize=9)
ax2.set_xlabel("若拉到全站平均可新增的转化会话数（上限估计）")
ax2.set_title("优先靶心排序：按潜在增量", fontsize=12)
ax2.set_xlim(0, max(top["潜在增量单"]) * 1.42)
ax2.grid(axis="x", alpha=0.2)

plt.tight_layout()
FIG = os.path.join(HERE, "09_四象限靶心.png")
plt.savefig(FIG, dpi=150, bbox_inches="tight")
plt.close()

# ---------- 结论稿 ----------
q1 = q[q["象限"] == "Ⅰ 优先靶心"]
q2 = q[q["象限"] == "Ⅱ 维持提效"]
q3 = q[q["象限"] == "Ⅲ 观察暂不投"]
q4 = q[q["象限"] == "Ⅳ 试点复制"]


def tbl(frame, cols=("人群", "会话数", "转化率", "差距pp", "潜在增量单")):
    head = "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n"
    body = ""
    for _, r in frame.iterrows():
        body += "| " + " | ".join(str(r[c]) for c in cols) + " |\n"
    return head + body


md = f"""# 四象限靶心：把「分群」从聚类结果变成可执行名单

> 数据：`用户行为分析.csv`，剔除 age>100 后 {N_ALL:,} 行会话；全站转化率 {OVERALL * 100:.4f}%。
> 复算：`python 02_Python分析/07_quadrant_targets.py`；清单：`output/quadrant_targets.csv`。
> 坐标：横轴人群会话规模（对数轴，参考线 10,000 会话），纵轴该人群转化率（参考线全站 {OVERALL * 100:.4f}%）。

## 一、四象限判定规则

| 象限 | 判定 | 动作 |
|---|---|---|
| Ⅰ 规模大 × 转化低 | 会话 ≥ 10,000 且转化率 < 全站 | **优先靶心**：先做商品页/落地页易用性 |
| Ⅱ 规模大 × 转化高 | 会话 ≥ 10,000 且转化率 ≥ 全站 | 维持与提效，保住基本盘 |
| Ⅲ 规模小 × 转化低 | 会话 < 10,000 且转化率 < 全站 | 观察，暂不单独投预算 |
| Ⅳ 规模小 × 转化高 | 会话 < 10,000 且转化率 ≥ 全站 | 小流量试点，验证后复制 |

## 二、优先靶心（Ⅰ 象限，按潜在增量排序）

{tbl(q1)}
> 潜在增量 = 会话数 ×（全站转化率 − 该人群转化率），是"拉到平均"的上限估计，不等于可达成增量。

## 三、维持与提效（Ⅱ 象限）

{tbl(q2)}

## 四、低优先（Ⅲ / Ⅳ 象限）

Ⅲ 象限（规模小 × 转化低）：

{tbl(q3)}

Ⅳ 象限（规模小 × 转化高）：{'本数据没有落在该象限的人群——规模低于 10,000 的切分（Ads·老客、Direct·新客、Seo·老客）转化率全部低于全站；若把设备×OS 维度纳入，desktop+mac（8,541 条、3.83%）是唯一接近该象限的候选，但样本量不足以单独投放。' if len(q4) == 0 else '见下表。'}
{tbl(q4) if len(q4) else ''}

## 五、两个干预入口：规模差 13 倍，不能混着做

按「高浏览（≥15 页）但未转化」拆开看：

| 入口 | 人群 | 规模 | 对应动作 |
|---|---|---|---|
| A 商品页/落地页 | 高浏览且**未到达支付页** | **{h_no_pay:,} 条**（占高浏览未转化 {h_no_pay / h_unconv * 100:.1f}%） | 商品页信息完整性、加购与结算引导、落地页一致性 |
| B 支付流程 | 高浏览且**到达支付页但未确认** | **{h_pay_unconv:,} 条**（{h_pay_unconv / h_unconv * 100:.1f}%） | 运费透明、支付方式补齐、表单步骤精简 |

- 高浏览未转化共 {h_unconv:,} 条（占高浏览 {h_total:,} 条的 {h_unconv / h_total * 100:.2f}%，该群转化率 {heavy.conv.mean() * 100:.2f}%）；
- 全站到达支付页未确认共 **{pay_unconv_all:,} 条**（支付页完成率 {pay_rate * 100:.2f}%），其中高浏览人群只占 {h_pay_unconv:,} 条；
- 商品页→支付页单环节流失 **{prod_to_pay_loss * 100:.2f}%**，与 A 入口同源；B 入口的量级在全站而非高浏览群里。

结论：**A 入口是主战场（{h_no_pay:,} 条），B 入口在高浏览群里只有 {h_pay_unconv:,} 条，但放到全站有 {pay_unconv_all:,} 条**——两个入口的样本口径不同，预算与预期不能混算。

## 六、与 KMeans 的关系（为什么换掉落地层）

KMeans 四类给出的是"行为相似的会话簇"，簇边界由算法决定、不可解释为投放名单；四象限用两个业务可直接读的轴（规模、转化率）切分，每一格都对应一个动作，且阈值（10,000 会话 / 全站 2.40%）可随预算调整。
聚类结果保留在 `03_用户聚类.png` 作为探索性参考，不再承担落地层职责。

## 七、边界

1. 人群维度均为**进站即知**字段（年龄、设备、性别、来源、新老客），可用于实时分流；浏览页数只有会话结束才知道，只能做事后归因（A 入口的定位依赖这一事后字段）。
2. 单群样本量 < 1,000 的切分（如 Seo·老客的细分交叉）不再下钻，避免小数定律。
3. 本节所有差异均为观察口径，投放前需小流量 AB 验证（见 `04_结论与建议/04_AB实验方案_支付页转化.md`）。
"""

with open(os.path.join(OUT, "quadrant_targets.md"), "w", encoding="utf-8") as f:
    f.write(md)

print(md)
print(f"[OK] 已写入 {FIG}")