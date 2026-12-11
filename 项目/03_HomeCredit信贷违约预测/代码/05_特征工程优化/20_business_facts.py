# -*- coding: utf-8 -*-
# =============================================================================
# 20 业务事实核查：把文档/评审要引用的"业务常识类数字"固化为可复跑产出
#
# 【为什么需要这个脚本】文档项目3 引用了两条业务事实（无业/退休人群违约率、就业年限与违约率
#   的关系），最初是临时脚本算的、脚本已删 → "数字出处"立不住。本脚本把口径固化：
#     ① 读原始 application_train.csv（不是清洗后的宽表，避免与清洗口径混叠）
#     ② 哨兵组 DAYS_EMPLOYED==365243 的规模与违约率（"无业/退休"人群；平均年龄为旁证）
#     ③ 该组内部按外部征信三分位分层，看是否"整体安全"（避免一刀切结论）
#     ④ 就业年限四分位（剔除哨兵组）与违约率的关系
#   产出：output/shap_business_facts.txt（本脚本为唯一生成者）
#
# 【分档必须按数值边界排序】pandas 的 qcut 区间标签是字符串，groupby 后按字符串排序会把
#   "最短/最长"档取错（首版就这样算出 0.91× 的错误结论）。故本脚本用 quantile 求边界、
#   再用 searchsorted 打成 0..n-1 的**数值档号**，排序与取端点都按档号来。
# 运行（用 Python 3.12）：<py312> 20_business_facts.py
# =============================================================================
import os

import numpy as np
import pandas as pd

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
RAW = os.path.join(_root, "data", "application_train.csv")
OUT = os.path.join(_root, "output")

# 只读需要的列，避免 158MB 全表解码
COLS = ["SK_ID_CURR", "TARGET", "DAYS_EMPLOYED", "DAYS_BIRTH",
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
df = pd.read_csv(RAW, usecols=COLS)
y = df["TARGET"].to_numpy()
sent = (df["DAYS_EMPLOYED"] == 365243).to_numpy()      # 哨兵：无业 / 退休
age = (-df["DAYS_BIRTH"] / 365.25).to_numpy()
lines = []


def emit(s=""):
    print(s, flush=True)
    lines.append(s)


# 按数值边界分档：返回 (档号 0..n-1, 边界数组)。边界用 np.nanquantile，档号用 searchsorted。
def band_by_quantile(values, n):
    edges = np.unique(np.nanquantile(values, np.linspace(0, 1, n + 1)))
    idx = np.clip(np.searchsorted(edges, values, side="left") - 1, 0, len(edges) - 2)
    return idx, edges


emit("# 业务事实核查（原始表自算，出处：application_train.csv）")
emit(f"数据：{RAW}")
emit(f"总 {len(df):,} 行，整体违约率 {y.mean():.4%}")
emit("=" * 76)

# ---------- 一、无业/退休哨兵组 vs 其余 ----------
emit("## 一、无业/退休哨兵组（DAYS_EMPLOYED==365243）")
emit(f"规模 {int(sent.sum()):,} 人（占 {sent.mean():.2%}），平均年龄 {age[sent].mean():.1f} 岁")
emit(f"违约率 {y[sent].mean():.4%}")
emit(f"其余 {int((~sent).sum()):,} 人，违约率 {y[~sent].mean():.4%}，平均年龄 {age[~sent].mean():.1f} 岁")
emit(f"倍数：其余 / 哨兵 = {y[~sent].mean() / y[sent].mean():.2f}×")
emit("")
emit("结论：『无业＝高风险』不成立——该群体违约率低于其余人群，多为退休养老金领取者。")

# ---------- 二、组内分层：整体安全 ≠ 整体放行 ----------
emit("")
emit("## 二、哨兵组内部按外部征信三分位（是否会「整体安全」）")
ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1).to_numpy()
sent_ext_low = np.nan
for name, mask in (("哨兵组", sent), ("其余组", ~sent)):
    ok = mask & ~np.isnan(ext)
    bid, edges = band_by_quantile(ext[ok], 3)
    emit(f"{name}（档号按征信由低到高）：")
    for b in range(len(edges) - 1):
        m = bid == b
        if m.sum() == 0:
            continue
        emit(f"  征信第 {b + 1} 档 [{edges[b]:.4f}, {edges[b + 1]:.4f}]："
             f"违约率 {y[ok][m].mean():.4%}（n={int(m.sum()):,}）")
        if name == "哨兵组" and b == 0:
            sent_ext_low = y[ok][m].mean()
emit(f"全表基准违约率 {y.mean():.4%}；哨兵组最低征信档 {sent_ext_low:.4%} "
     f"→ {'高于' if sent_ext_low > y.mean() else '低于'}基准，"
     f"{'组内必须再分层，不能整体放行' if sent_ext_low > y.mean() else '但仍应分层处理'}")

# ---------- 三、就业年限四分位（剔除哨兵组） ----------
emit("")
emit("## 三、就业年限四分位与违约率（剔除哨兵组；DAYS_EMPLOYED 为负值天数，越接近 0 越近期入职）")
ok = (~sent) & df["DAYS_EMPLOYED"].notna()
de = df.loc[ok, "DAYS_EMPLOYED"].to_numpy()
bid, edges = band_by_quantile(de, 4)
emit("档号 0 = 入职最早（工龄最长）→ 档号 3 = 入职最近（工龄最短）：")
means = []
for b in range(len(edges) - 1):
    m = bid == b
    means.append(y[ok][m].mean())
    emit(f"  第 {b + 1} 档 工龄 {(-edges[b + 1]) / 365.25:.1f} ~ {(-edges[b]) / 365.25:.1f} 年："
         f"违约率 {y[ok][m].mean():.4%}（n={int(m.sum()):,}）")
emit(f"工龄最短四分位 / 最长四分位 = {means[-1]:.4%} / {means[0]:.4%}"
     f"（{means[-1] / means[0]:.2f}×）")
emit("")
emit("结论：就业年限越短违约率越高，可作为授信额度 / 期限的调节依据。")
# ---------- 四、决策量化：一刀切拒"无业" vs 组内按征信分层 ----------
emit("")
emit("## 四、决策量化：同一批人，三种策略各自的后果")
emit(f"全表基准违约率 {y.mean():.4%}——『随机拒同量』是判断规则有无选人能力的参照线：")
emit("效率若低于基准，说明这条规则比随机拒还差。")
sent_band = np.full(len(df), -1)
sent_band[sent & ~np.isnan(ext)] = band_by_quantile(ext[sent & ~np.isnan(ext)], 3)[0]
r_sent, sent_hit = y[sent].mean(), int(y[sent].sum())
rules = [("A 一刀切拒「无业」（现状粗暴规则）", sent),
         ("C 只拒该组征信最低档", (sent_band >= 0) & (sent_band == 0)),
         ("D 拒该组征信低+中两档", (sent_band >= 0) & (sent_band <= 1))]
# 决定性对照：不看就业状态，直接对**全体**按外部征信最低三分位拒绝（模型本身就在用这个维度）
ok_all = ~np.isnan(ext)
bid_all, edges_all = band_by_quantile(ext[ok_all], 3)
glob_mask = np.zeros(len(df), dtype=bool)
glob_mask[np.where(ok_all)[0][bid_all == 0]] = True
emit("")
emit("| 策略 | 拒绝申请数 | 拦截违约数 | 每 1000 次拒绝拦截违约 | 错杀履约客户 | 拦截该组违约占比 |")
emit("|---|---|---|---|---|---|")
n_rej = int(sent.sum())
emit(f"| （参照）随机拒同量 | {n_rej:,} | {n_rej * y.mean():,.0f} | {y.mean() * 1000:.1f} | "
     f"{n_rej * (1 - y.mean()):,.0f} | — |")
for name, m in rules:
    n_r, hit = int(m.sum()), int(y[m].sum())
    emit(f"| {name} | {n_r:,} | {hit:,} | {hit / n_r * 1000:.1f} | {n_r - hit:,} | {hit / sent_hit:.1%} |")
gb_rej, gb_hit = int(glob_mask.sum()), int(y[glob_mask].sum())
emit(f"| **B 不看就业状态、全体按征信最低三分位拒** | {gb_rej:,} | {gb_hit:,} | "
     f"**{gb_hit / gb_rej * 1000:.1f}** | {gb_rej - gb_hit:,} | —（不针对该组） |")
c_rej, c_hit = int((sent_band == 0).sum()), int(y[sent_band == 0].sum())
emit("")
emit(f"结论：①『一刀切拒无业』每 1000 次拒绝只拦 {r_sent * 1000:.1f} 例违约，**低于随机拒的 "
     f"{y.mean() * 1000:.1f}** → 该规则选人能力为负（{r_sent / y.mean():.2f}×），"
     f"还错杀 {n_rej - sent_hit:,} 名履约客户；")
emit(f"②『只拒该组征信最低档』每 1000 次拒绝拦 {c_hit / c_rej * 1000:.1f} 例"
     f"（{c_hit / c_rej / y.mean():.2f}× 基准），用 {c_rej:,} 人接住该组 {c_hit / sent_hit:.1%} 的违约；")
emit(f"③ 决定性对照 B：**完全不看就业状态**、直接对全体按征信最低三分位拒绝，"
     f"每 1000 次拒绝拦 **{gb_hit / gb_rej * 1000:.1f}** 例"
     f"（{gb_hit / gb_rej / y.mean():.2f}× 基准）——效率高于策略 C 的 {c_hit / c_rej * 1000:.1f}，"
     f"且覆盖面是全表 {gb_rej / len(df):.1%} 而非口径内。")
emit(f"④ 把该组征信中档也拒掉（策略 D）效率回落到 {y[sent_band <= 1].mean() * 1000:.1f}/千次，"
     f"**再次低于基准** → 『分层』要分到位，否则不如随机。")

# ---------- 五、年龄混杂检验：低风险来自"就业状态"还是"年龄"？ ----------
emit("")
emit("## 五、年龄混杂检验：无业组的低风险，是就业状态带来的，还是年龄带来的？")
emit("（哨兵组平均 59.7 岁 vs 其余 40.4 岁 → 年龄是最可能的混杂变量，必须在年龄档内部再比）")
emit("")
emit("| 年龄档 | 哨兵组 n | 哨兵组违约率 | 其余组 n | 其余组违约率 | 哨兵/其余 |")
emit("|---|---|---|---|---|---|")
for lo, hi, lab in [(-np.inf, 30, "<30 岁"), (30, 45, "30~45 岁"),
                    (45, 55, "45~55 岁"), (55, np.inf, "55 岁以上")]:
    mk = (age > lo) & (age <= hi)
    ms, mo = sent & mk, (~sent) & mk
    ns, no = int(ms.sum()), int(mo.sum())
    cells_s = f"{y[ms].mean():.4%}" if ns >= 100 else f"样本不足(n={ns})"
    cells_o = f"{y[mo].mean():.4%}" if no >= 100 else f"样本不足(n={no})"
    ratio = (f"{y[ms].mean() / y[mo].mean():.2f}×" if ns >= 100 and no >= 100 else "—")
    emit(f"| {lab} | {ns:,} | {cells_s} | {no:,} | {cells_o} | {ratio} |")
emit("")
emit("（n<100 的格子不解读——样本太少时比例无意义。）")
emit("")
emit("红线：本节全部为历史数据的模型信号（排序口径），不是因果关系，也不构成授信政策承诺。")

with open(os.path.join(OUT, "shap_business_facts.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"\n已写入 -> {os.path.join(OUT, 'shap_business_facts.txt')}")
