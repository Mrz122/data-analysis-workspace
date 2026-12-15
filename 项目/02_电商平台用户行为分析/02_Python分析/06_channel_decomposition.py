# -*- coding: utf-8 -*-
"""渠道差异分解：Direct vs Ads 的 1.84 倍里，多少来自人群结构、多少来自同人群内的转化率差

方法：
  · Kitagawa 对称分解（推荐）：Δ = Σ (w_D,s − w_A,s)·(p_D,s + p_A,s)/2  ← 结构效应
                                  + Σ (w_D,s + w_A,s)/2·(p_D,s − p_A,s)  ← 段内效应
  · Oaxaca 双向对照：分别以 Ads、Direct 为基准，检验分解对参照组是否敏感
    （本数据在新客段出现方向反转，Oaxaca 结果会随基准大幅摆动，这本身就是结论）

输出：
  02_Python分析/output/channel_decomposition.csv   分段与分解明细
  02_Python分析/output/channel_decomposition.md    结论稿（含口径与复算方式）
  02_Python分析/08_渠道差异分解.png                 瀑布图 + 分段贡献图

运行：python 06_channel_decomposition.py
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

sub = d[d["source"].isin(["Direct", "Ads"])].copy()


def rate_table(frame, by):
    g = (frame.groupby(by)
              .agg(sessions=("conv", "size"), converted=("conv", "sum"))
              .reset_index())
    g["conv_rate"] = g["converted"] / g["sessions"]
    return g


# ---------- 1. 总体 ----------
tab = rate_table(sub, "source")
rD = float(tab.loc[tab.source == "Direct", "conv_rate"].iloc[0])
rA = float(tab.loc[tab.source == "Ads", "conv_rate"].iloc[0])
nD = int(tab.loc[tab.source == "Direct", "sessions"].iloc[0])
nA = int(tab.loc[tab.source == "Ads", "sessions"].iloc[0])
gap = rD - rA

# ---------- 2. 分段（新老客） ----------
seg = rate_table(sub, ["new_user", "source"])
w, p, n = {}, {}, {}
for src in ["Direct", "Ads"]:
    part = sub[sub.source == src]
    for s in [0, 1]:
        cell = part[part.new_user == s]
        w[(src, s)] = len(cell) / len(part)
        p[(src, s)] = cell["conv"].mean()
        n[(src, s)] = len(cell)


# ---------- 3. Kitagawa ----------
def kitagawa(wD, wA, pD, pA, segs):
    struct = sum((wD[s] - wA[s]) * (pD[s] + pA[s]) / 2 for s in segs)
    rate = sum((wD[s] + wA[s]) / 2 * (pD[s] - pA[s]) for s in segs)
    return struct, rate


struct2, rate2 = None, None
wD2 = {s: w[("Direct", s)] for s in [0, 1]}
wA2 = {s: w[("Ads", s)] for s in [0, 1]}
pD2 = {s: p[("Direct", s)] for s in [0, 1]}
pA2 = {s: p[("Ads", s)] for s in [0, 1]}

struct, rate_part = kitagawa(wD2, wA2, pD2, pA2, [0, 1])
assert abs((struct + rate_part) - gap) < 1e-12

# ---------- 4. 反事实 ----------
# 若 Direct 的人群结构与 Ads 相同，其转化率会是多少
cf_struct_swap = sum(wA2[s] * pD2[s] for s in [0, 1])
# 若 Direct 各人群转化率与 Ads 相同（保留自身结构）
cf_rate_swap = sum(wD2[s] * pA2[s] for s in [0, 1])

# ---------- 5. Oaxaca 双向 ----------
oax_ads = (sum((wD2[s] - wA2[s]) * pA2[s] for s in [0, 1]),
           sum(wD2[s] * (pD2[s] - pA2[s]) for s in [0, 1]))
oax_dir = (sum((wD2[s] - wA2[s]) * pD2[s] for s in [0, 1]),
           sum(wA2[s] * (pD2[s] - pA2[s]) for s in [0, 1]))

# ---------- 6. 稳健性：新老客 × 年龄段 ----------
sub["age_group"] = pd.cut(sub["age"], bins=[0, 20, 25, 30, 35, 200],
                          labels=["17-20", "21-25", "26-30", "31-35", "36+"])
cells = [(u, a) for u in [0, 1] for a in ["17-20", "21-25", "26-30", "31-35", "36+"]]
wD3, wA3, pD3, pA3 = {}, {}, {}, {}
for src, ww, pp in (("Direct", wD3, pD3), ("Ads", wA3, pA3)):
    part = sub[sub.source == src]
    for c in cells:
        cell = part[(part.new_user == c[0]) & (part.age_group == c[1])]
        ww[c] = len(cell) / len(part)
        pp[c] = cell["conv"].mean() if len(cell) else 0.0
struct3, rate3 = kitagawa(wD3, wA3, pD3, pA3, cells)

# ---------- 7. 落盘 CSV ----------
rows = []
for src in ["Direct", "Ads"]:
    for s in [0, 1]:
        rows.append(dict(来源=src, 人群="新客" if s == 1 else "老客",
                         会话数=n[(src, s)], 转化数=int(sub[(sub.source == src) & (sub.new_user == s)]["conv"].sum()),
                         转化率=round(p[(src, s)] * 100, 4),
                         渠道内占比=round(w[(src, s)] * 100, 4)))
seg_df = pd.DataFrame(rows)

comp = pd.DataFrame([
    ("总差值（pp）", round(gap * 100, 4)),
    ("结构效应（pp）", round(struct * 100, 4)),
    ("段内效应（pp）", round(rate_part * 100, 4)),
    ("结构效应占比（%）", round(struct / gap * 100, 2)),
    ("段内效应占比（%）", round(rate_part / gap * 100, 2)),
    ("老客段结构贡献（pp）", round((wD2[0] - wA2[0]) * (pD2[0] + pA2[0]) / 2 * 100, 4)),
    ("老客段段内贡献（pp）", round((wD2[0] + wA2[0]) / 2 * (pD2[0] - pA2[0]) * 100, 4)),
    ("新客段结构贡献（pp）", round((wD2[1] - wA2[1]) * (pD2[1] + pA2[1]) / 2 * 100, 4)),
    ("新客段段内贡献（pp）", round((wD2[1] + wA2[1]) / 2 * (pD2[1] - pA2[1]) * 100, 4)),
    ("反事实：Direct 用 Ads 结构（%）", round(cf_struct_swap * 100, 4)),
    ("反事实：Direct 用 Ads 段内率（%）", round(cf_rate_swap * 100, 4)),
    ("Oaxaca 以 Ads 为基准·结构（pp）", round(oax_ads[0] * 100, 4)),
    ("Oaxaca 以 Ads 为基准·段内（pp）", round(oax_ads[1] * 100, 4)),
    ("Oaxaca 以 Direct 为基准·结构（pp）", round(oax_dir[0] * 100, 4)),
    ("Oaxaca 以 Direct 为基准·段内（pp）", round(oax_dir[1] * 100, 4)),
    ("稳健性（新老客×年龄 10 段）·结构（pp）", round(struct3 * 100, 4)),
    ("稳健性（新老客×年龄 10 段）·段内（pp）", round(rate3 * 100, 4)),
    ("稳健性·结构占比（%）", round(struct3 / gap * 100, 2)),
], columns=["指标", "值"])
comp.to_csv(os.path.join(OUT, "channel_decomposition.csv"), index=False, encoding="utf-8-sig")
seg_df.to_csv(os.path.join(OUT, "channel_decomposition_segments.csv"), index=False, encoding="utf-8-sig")

# ---------- 8. 图 ----------
fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})

ax = axes[0]
labels = ["Ads 实际", "+ 结构效应", "+ 段内效应", "Direct 实际"]
vals = [rA * 100, struct * 100, rate_part * 100, rD * 100]
bottom, colors = 0.0, ["#8c8c8c", "#f2a93b", "#4c78a8", "#2f5d8a"]
for i, (lab, v) in enumerate(zip(labels, vals)):
    if i in (1, 2):
        ax.bar(i, v, bottom=bottom, color=colors[i], width=0.6)
        ax.text(i, bottom + v / 2, f"{v:+.4f}pp", ha="center", va="center",
                color="white", fontsize=10, fontweight="bold")
        bottom += v
    else:
        ax.bar(i, v, color=colors[i], width=0.6)
        ax.text(i, v + 0.04, f"{v:.4f}%", ha="center", va="bottom", fontsize=10)
        bottom = v
ax.set_xticks(range(4))
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("会话转化率（%）")
ax.set_title("Direct 与 Ads 的 1.84 倍如何构成（Kitagawa 对称分解）", fontsize=12)
ax.set_ylim(0, rD * 100 + 0.45)
ax.grid(axis="y", alpha=0.25)
# 瀑布连接线
steps = [rA * 100, rA * 100 + struct * 100, rD * 100]
for i, y in enumerate(steps):
    ax.plot([i + 0.3, i + 1 - 0.3 + 0.0], [y, y], color="#999999",
            linewidth=0.9, linestyle="--", zorder=0)

ax = axes[1]
names = ["老客段\n结构", "老客段\n段内", "新客段\n结构", "新客段\n段内"]
contrib = [
    (wD2[0] - wA2[0]) * (pD2[0] + pA2[0]) / 2 * 100,
    (wD2[0] + wA2[0]) / 2 * (pD2[0] - pA2[0]) * 100,
    (wD2[1] - wA2[1]) * (pD2[1] + pA2[1]) / 2 * 100,
    (wD2[1] + wA2[1]) / 2 * (pD2[1] - pA2[1]) * 100,
]
cols = ["#f2a93b" if v >= 0 else "#c44e52" for v in contrib]
bars = ax.bar(names, contrib, color=cols, width=0.6)
for b, v in zip(bars, contrib):
    if v >= 0:
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:+.4f}pp",
                ha="center", va="bottom", fontsize=10)
    else:
        ax.text(b.get_x() + b.get_width() / 2, -0.03, f"{v:+.4f}pp",
                ha="center", va="top", fontsize=10)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylim(min(contrib) * 1.45, max(contrib) * 1.22)
ax.set_ylabel("对总差值的贡献（pp）")
ax.set_title("分段贡献：老客结构贡献最大，新客段为负", fontsize=12)
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
FIG = os.path.join(HERE, "08_渠道差异分解.png")
plt.savefig(FIG, dpi=150, bbox_inches="tight")
plt.close()

# ---------- 9. 结论稿 ----------
md = f"""# 渠道差异分解：Direct 3.03% vs Ads 1.65%（1.84 倍）拆成结构效应与段内效应

> 数据：`用户行为分析.csv`，剔除 age>100 后 99,998 行会话；本表仅取 source ∈ {{Direct, Ads}} 共 {nD + nA:,} 行。
> 复算：`python 02_Python分析/06_channel_decomposition.py`（pandas/numpy/matplotlib）。
> 明细：`output/channel_decomposition.csv`、`output/channel_decomposition_segments.csv`。

## 一、总体

| 渠道 | 会话数 | 转化数 | 转化率 |
|---|---|---|---|
| Direct | {nD:,} | {int(rD * nD):,} | {rD * 100:.4f}% |
| Ads | {nA:,} | {int(rA * nA):,} | {rA * 100:.4f}% |
| 差值 | | | **{gap * 100:+.4f}pp（{rD / rA:.4f} 倍）** |

## 二、分段（新老客）

| 渠道 | 人群 | 会话数 | 转化率 | 渠道内占比 |
|---|---|---|---|---|
| Direct | 老客 | {n[('Direct', 0)]:,} | {p[('Direct', 0)] * 100:.4f}% | {wD2[0] * 100:.2f}% |
| Direct | 新客 | {n[('Direct', 1)]:,} | {p[('Direct', 1)] * 100:.4f}% | {wD2[1] * 100:.2f}% |
| Ads | 老客 | {n[('Ads', 0)]:,} | {p[('Ads', 0)] * 100:.4f}% | {wA2[0] * 100:.2f}% |
| Ads | 新客 | {n[('Ads', 1)]:,} | {p[('Ads', 1)] * 100:.4f}% | {wA2[1] * 100:.2f}% |

## 三、Kitagawa 对称分解（主结论）

总差 {gap * 100:.4f}pp 拆为：

- **结构效应 {struct * 100:.4f}pp，占 {struct / gap * 100:.1f}%**：Direct 里老客占 {wD2[0] * 100:.2f}%、Ads 里只占 {wA2[0] * 100:.2f}%，老客本身转化率更高，这部分与渠道无关；
- **段内效应 {rate_part * 100:.4f}pp，占 {rate_part / gap * 100:.1f}%**：同一人群内 Direct 仍然更高（老客段 {pD2[0] * 100:.4f}% vs {pA2[0] * 100:.4f}%），但新客段反向（{pD2[1] * 100:.4f}% vs {pA2[1] * 100:.4f}%）。

一句话：**1.84 倍里约 {struct / gap * 100:.0f}% 是人群结构、约 {rate_part / gap * 100:.0f}% 是同人群内的转化率差，且后者的方向在新老客之间反转。**

## 四、反事实校验（两个方向，结论比单一分解更重要）

| 反事实 | 转化率 | 与 Ads（{rA * 100:.4f}%）比 | 读法 |
|---|---|---|---|
| 保留 Direct 段内率、把结构换成 Ads 的 | {cf_struct_swap * 100:.4f}% | {(cf_struct_swap - rA) * 100:+.4f}pp | 人群一旦以新客为主，Direct 的段内率反而更差（新客段 {pD2[1] * 100:.4f}%） |
| 保留 Direct 结构、把段内率换成 Ads 的 | {cf_rate_swap * 100:.4f}% | {(cf_rate_swap - rA) * 100:+.4f}pp | 只剩"老客多"也拿不到 3.03%，必须叠加老客段的高转化率 |

两个反事实都落在 Ads 的 {rA * 100:.4f}% 附近，离 Direct 实际的 {rD * 100:.4f}% 很远。这说明 Direct 的高转化是**「老客结构 × 老客段高转化」乘性叠加**的结果，缺任一项就回落到 Ads 水平——不能用"渠道更好"或"只是人不同"任一单向说法解释。

## 五、Oaxaca 双向对照（方法稳健性）

| 参照组 | 结构效应 | 段内效应 |
|---|---|---|
| 以 Ads 为基准（结构按 Ads 率折算） | {oax_ads[0] * 100:+.4f}pp | {oax_ads[1] * 100:+.4f}pp |
| 以 Direct 为基准（结构按 Direct 率折算） | {oax_dir[0] * 100:+.4f}pp | {oax_dir[1] * 100:+.4f}pp |

两向结果差异极大（结构项从 {oax_ads[0] * 100:+.4f}pp 摆动到 {oax_dir[0] * 100:+.4f}pp），原因是新客段出现**方向反转**，交互项吸收了大部分差异。故对外只报 Kitagawa 对称分解（不依赖参照组），Oaxaca 仅作敏感性说明——两个方向的摆幅本身，就是"渠道差异不能直接当因果"的证据。

## 六、稳健性（换分组粒度）

把人群从 2 段（新老客）细化到 10 段（新老客 × 年龄段）后：结构效应 {struct3 * 100:.4f}pp（{struct3 / gap * 100:.1f}%）、段内效应 {rate3 * 100:.4f}pp，与 2 段结论同向同量级。

## 七、业务含义与边界

1. Direct 的 3.03% 不能直接读成"Direct 这个渠道更好"：约 {struct / gap * 100:.0f}% 的差距来自它承接的老客更多，剩余部分虽在老客段为正，但新客段反向。
2. 预算不能按整体倍数一刀切：老客召回走 Direct 在观察口径下有效率（老客段 {pD2[0] * 100:.4f}% vs Ads {pA2[0] * 100:.4f}%），新客拉新在 Direct 反而更差（{pD2[1] * 100:.4f}% vs {pA2[1] * 100:.4f}%）；两者都需 AB 验证增量，不能直接当因果。
3. 本数据无实验分组、无用户 ID、无时间戳，**只能做结构分解，不能做因果识别**；要确认渠道本身的增量，必须上小流量 AB（见 `04_结论与建议/04_AB实验方案_支付页转化.md`）。
"""

with open(os.path.join(OUT, "channel_decomposition.md"), "w", encoding="utf-8") as f:
    f.write(md)

print(md)
print(f"[OK] 已写入 {os.path.join(OUT, 'channel_decomposition.md')} 与 {FIG}")