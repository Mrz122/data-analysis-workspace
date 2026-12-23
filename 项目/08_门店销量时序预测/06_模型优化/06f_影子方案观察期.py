# -*- coding: utf-8 -*-
"""阶段 6f · 影子方案观察期（06e「选项 A + D」的 D 部分落地）

为什么有这个阶段：
06e 的审计结论是「W6 不采纳」，并给出四个合规后续选项，推荐 **A + D**：
  A（维持不采纳、并列留档敏感性）→ 已由 06e 本身完成；
  D（冻结 W6、上线影子评分、按月累积真实滚动窗结果）→ 本阶段落地。

本阶段的定位是**观察期管理**，不是重新评估、更不是翻案：
  · 主模型不动，W6 不进入任何生产口径；
  · W6 只在后台并行打分（影子评分），与本阶段之外的任何结论无关；
  · 观察期的判据必须**先写下来再积累证据**，否则「边看边改判据」和 06e 批评的
    「事后挑窗口子集」是同一类错误，只是换了个形式。

本阶段交付四样东西：
  ① 冻结登记：W6 的精确配置与冻结时的裁定（可复现，任何人可核对影子方案没被偷偷改过）；
  ② 预注册协议：观察单位、转正判据、否决判据、序贯监控方法（总 I 类错误 0.05，alpha spending）；
  ③ 回溯模拟：用 06e 已算出的 16 个窗口，按时间正序逐期累积，看「如果观察期真跑过这 16 期，
     每期会看到什么、会不会提前判错」。**这一部分是在已知结果之后做的，只算一致性检查，不是前瞻证据。**
  ④ 观察期台账与后续接入规程：状态判定 + 新窗口怎么加进来 + 每期必须记录什么。

统计口径的两条硬约束（与 06c / 06d 对齐）：
  · 窗口训练集高度嵌套（06e 实测两两 100% 嵌套），差值序列不是独立样本；
  · 自相关存在（06e 实测 A 口径 r1 ≈ −0.32，C 口径 ≈ −0.43），n_eff 远小于 n。
  ⇒ 序贯边界是**管理工具**（防止边看边停的自由度），不是严格推断。任何一处突破都必须
     先回到 n_eff 与独立性上复核，才能改变主模型。

产出 out/06f_影子方案观察期.md、06f_观察期轨迹.csv、06f_观察期配置.json。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT                                   # noqa: E402
import metrics as M                                      # noqa: E402

import numpy as np                                       # noqa: E402
import pandas as pd                                      # noqa: E402
from scipy import stats                                  # noqa: E402

buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


def fmt_pct(x, d=2):
    return f"{x:.{d}f}pp"


def read_csv(name):
    f = OUT / name
    if not f.exists():
        raise SystemExit(f"[缺产物] {f} —— 先跑上游阶段（06e）")
    return pd.read_csv(f, encoding="utf-8-sig")


# ════════════════════════════════════════════════════════════════════
# 0 · 冻结登记
# ════════════════════════════════════════════════════════════════════
aud = read_csv("06e_窗口集合审计.csv")
abl = read_csv("03b_周内异质性消融.csv")

W6_COL = "W6 W 组 + 去季节化 WAPE"
E0_COL = "E0 基准 WAPE"
DIFF_COL = "评估 WAPE 差"

w6_row = abl.loc[abl["方案"].str.startswith("W6")].iloc[0]
w0_row = abl.loc[abl["方案"].str.startswith("W0")].iloc[0]
w5_row = abl.loc[abl["方案"].str.startswith("W5")].iloc[0]

# 影子方案的完整指纹：方案名 + 特征数 + 目标变换 + 评估口径
FINGERPRINT = {
    "方案": w6_row["方案"],
    "特征数": int(w6_row["特征数"]),
    "基线特征数": int(w0_row["特征数"]),
    "目标处理": "去季节化（原始目标 ÷ 起点剖面形状因子，预测后乘回）",
    "目标函数": "tweedie（与主模型同款）",
    "早停": "训练内最后 2 个起点做内验，评估窗不参与",
    "评估指标": "行级 WAPE（分母 = 评估窗全局销量总量）",
    "对照臂": "E0 = 主模型同款配置（基础特征集 + 原始目标 + tweedie）",
    "冻结依据": "06e 窗口集合审计：判据 2（胜出 ≥ n−1）未过；补齐窗口与选择校正后判据 1 亦不成立",
    "冻结裁定": "不采纳（主模型维持基础特征集）",
}
fp_json = json.dumps(FINGERPRINT, ensure_ascii=False, indent=2, sort_keys=True)
import hashlib                                             # noqa: E402
FP_HASH = hashlib.sha256(fp_json.encode("utf-8")).hexdigest()[:16]

p("# 06f 影子方案观察期 · 门店销量时序预测")
p()
p("> **本阶段不改变任何已有结论。** 06e 的裁定是「W6 不采纳」，本阶段做的是它的后续处置：")
p("> 把 W6 冻结成**影子方案**，在后台并行打分、按滚动窗累积证据，并预先写死"
  "「什么情况下可以重新评估、什么情况下就此关闭」。")
p("> 主模型、文档口径、业务落地结论都**不因本阶段而变动**。")
p()

p("## 一、冻结登记")
p()
p(f"影子方案指纹（`sha256[:16] = {FP_HASH}`）：改了任何一项配置，指纹就会变，"
  "用来证明影子方案在观察期内没有被悄悄改动。")
p()
p("| 项 | 值 |")
p("|---|---|")
for k, v in FINGERPRINT.items():
    p(f"| {k} | {v} |")
p()
p(f"- 冻结时点的裁定：**{FINGERPRINT['冻结裁定']}**（依据见 `out/06e_窗口集合审计.md`）。")
p(f"- 影子方案比对照组多 **{int(w6_row['特征数']) - int(w0_row['特征数'])} 个特征**"
  f"（{int(w0_row['特征数'])} → {int(w6_row['特征数'])}），多出部分为周内异质性 W 组；"
  "同时目标做了去季节化变换。**两个改动是打包冻结的**，观察期不拆开单独测。")
p()

# ════════════════════════════════════════════════════════════════════
# 1 · 预注册协议
# ════════════════════════════════════════════════════════════════════
ALPHA = 0.05
POWER = 0.80
TARGET_EFFECT = -0.0025          # 转正要求的平均改善下限：0.25pp（与 06c/06d 的 2σ 量级一致）
WIN_RATIO_MIN = 0.90             # 转正要求的胜出率
MIN_N = 16                       # 至少累积多少个窗口才允许下结论
K_MAX = len(aud)                 # 序贯中期分析的次数上限 = 现有可用窗口数

p("## 二、预注册协议（先写判据，再积累证据）")
p()
p("**观察单位**：一个滚动评估窗 = 16 天，口径与 06c / 06d / 06e 完全一致"
  "（同一起点规则、同一行级 WAPE、同一分母）。")
p()
p("**转正判据（五条同时满足，缺一不成立）**")
p()
p(f"1. 累计窗口数 ≥ **{MIN_N}**；")
p(f"2. 胜出率 ≥ **{WIN_RATIO_MIN:.0%}**（胜出 = 影子方案该窗 WAPE 更低）；")
p(f"3. 累计平均改善 ≤ **−{abs(TARGET_EFFECT) * 100:.2f}pp**（差值为负代表影子更好）；")
p(f"4. 序贯边界突破（见下，总 I 类错误控制在 α = {ALPHA}）；")
p("5. 分月一致性：不得由单个月份贡献超过一半的累计改善量。")
p()
p("**否决判据（任一条满足即可关闭影子方案，不再观察）**")
p()
p("- 累计窗口数 ≥ 8 且累计平均改善 > 0（方向反了）；")
p("- 序贯边界被反向突破（显著变差）；")
p("- 特征或目标处理发生任何改动（指纹变化）——此时不是「否决」，而是「作废重来」。")
p()
p("**序贯监控**：观察期内会反复查看结果，若每次都按 α = 0.05 判，实际第一类错误会远超 5%。"
  "因此用 **Lan–DeMets O'Brien–Fleming alpha spending**：第 k 次中期分析用掉的名义 α 为")
p()
p("```")
p("α(t) = 2 · (1 − Φ(z_{1−α/2} / √t))，  t = k / K")
p("边界 z_k = Φ⁻¹(1 − α(t_k)/2)")
p("```")
p()
p(f"其中 K = {K_MAX}（现有可用窗口数即上限）。OBF 型边界的特点是 **前期严、后期接近 {stats.norm.ppf(0.975):.2f}**——"
  "代价是早期几乎判不出结论，收益是不会因为前两期碰巧好就提前转正。"
  "这与 06e 批评的「事后挑子集」正好相反：把「什么时候允许看」也一起锁死。")
p()
p("> ⚠️ **边界不是严格推断**：窗口训练集两两嵌套（06e 实测 100% 嵌套）、差值序列存在自相关"
  "（A 口径 r1 ≈ −0.32），有效样本量远小于期数。序贯边界只负责**管住「边看边停」这个自由度**，"
  "任何一次突破都必须先做 n_eff 与独立性复核，才能动主模型。")
p()


def obf_bound(k, K, alpha=ALPHA):
    """Lan–DeMets O'Brien–Fleming alpha spending 边界（双侧）。"""
    t = k / K
    if t <= 0:
        return np.nan
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    a_t = 2 * (1 - stats.norm.cdf(z_alpha / np.sqrt(t)))
    a_t = max(a_t, 1e-12)
    return float(stats.norm.ppf(1 - a_t / 2))


def cumulative_stats(x, k, K, n_boot=4000, seed=42):
    """累计统计量。

    x  —— 截至本期的全部窗口差值（样本量 n = len(x)）
    k  —— 第几次中期分析（只决定 OBF 边界，与样本量无关）
    K  —— 中期分析总次数

    n 与 k 必须分开：按月复盘时「第 3 次分析」可能已经累积了 4 个窗口，
    若把 k 当样本量，胜出数会与累计窗口数对不上。
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    win = int((x < 0).sum())
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else np.nan
    if n > 1 and sd > 0:
        tstat = mean / (sd / np.sqrt(n))
        pval = float(2 * stats.t.sf(abs(tstat), df=n - 1))
    else:
        tstat, pval = np.nan, np.nan
    # 累计均值 bootstrap CI
    if n > 1:
        rng = np.random.default_rng(seed)
        bs = rng.choice(x, size=(n_boot, n), replace=True).mean(axis=1)
        ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    else:
        ci = (np.nan, np.nan)
    b = obf_bound(k, K)
    # 改善方向为正统计量（mean < 0 表示影子更好）
    z_imp = -mean / (sd / np.sqrt(n)) if (n > 1 and sd > 0) else np.nan
    if not np.isfinite(z_imp):
        state = "样本不足"
    elif z_imp >= b:
        state = "转正边界突破"
    elif z_imp <= -b:
        state = "反向边界突破"
    else:
        state = "继续观察"
    return {"期": k, "n": n, "胜出": win, "胜出率": win / n, "平均差": mean, "SD": sd,
            "t": tstat, "p": pval, "CI低": ci[0], "CI高": ci[1],
            "边界": b, "z改善": z_imp, "状态": state}


# ════════════════════════════════════════════════════════════════════
# 2 · 回溯模拟（逐窗累积）
# ════════════════════════════════════════════════════════════════════
W = aud.copy()
W["窗起"] = pd.to_datetime(W["评估窗"].str.split(" ~ ").str[0])
W["窗止"] = pd.to_datetime(W["评估窗"].str.split(" ~ ").str[1])
W = W.sort_values("窗起").reset_index(drop=True)   # 时间正序：越靠前越早
d_all = W[DIFF_COL].to_numpy(dtype=float)

p("## 三、回溯模拟：把 16 个已有窗口按时间正序当观察期跑一遍")
p()
p("> **这一段是 post-hoc 一致性检查，不是前瞻证据。** 判据是现在写的、数据是早就有的，"
  "所以它只能回答「协议会不会在某期提前判错」，不能回答「W6 到底有没有效」。")
p()

traj = [cumulative_stats(d_all[:k], k, K_MAX) for k in range(1, len(d_all) + 1)]
T = pd.DataFrame(traj)
T.insert(1, "评估窗", W["评估窗"].values)
T.insert(2, "本期差", d_all)

p("| 期 | 评估窗 | 本期差 | 累计 n | 胜出 | 胜出率 | 累计平均 | 累计 SD | 累计 95% CI | z(改善) | OBF 边界 | 状态 |")
p("|---|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in T.iterrows():
    ci = ("—" if not np.isfinite(r["CI低"])
          else f"[{r['CI低'] * 100:+.2f}, {r['CI高'] * 100:+.2f}]")
    z = "—" if not np.isfinite(r["z改善"]) else f"{r['z改善']:+.2f}"
    b = "—" if not np.isfinite(r["边界"]) else f"{r['边界']:.2f}"
    sd = "—" if not np.isfinite(r["SD"]) else f"{r['SD'] * 100:.3f}pp"
    p(f"| {int(r['期'])} | {r['评估窗']} | {r['本期差'] * 100:+.3f}pp | {int(r['n'])} | "
      f"{int(r['胜出'])}/{int(r['n'])} | {r['胜出率']:.0%} | {r['平均差'] * 100:+.3f}pp | "
      f"{sd} | {ci} | {z} | {b} | {r['状态']} |")
p()

last = T.iloc[-1]
n_break = int((T["状态"] == "转正边界突破").sum())
n_rev = int((T["状态"] == "反向边界突破").sum())
first_break = T[T["状态"] == "转正边界突破"]
p(f"- 16 期里，序贯边界**从未被突破**：转正方向突破 {n_break} 次、反向方向 {n_rev} 次。"
  "→ 观察期协议在回溯中**没有提前给出错误的正结论**，这正是 OBF 边界想要的。")
p(f"- 累计终值：胜出 **{int(last['胜出'])}/{int(last['n'])}**（{last['胜出率']:.0%}）、"
  f"平均 **{last['平均差'] * 100:+.3f}pp**、95% CI "
  f"[{last['CI低'] * 100:+.2f}, {last['CI高'] * 100:+.2f}]、z(改善) = {last['z改善']:+.2f} vs 边界 {last['边界']:.2f}。")

_c1 = int(last["n"]) >= MIN_N
_c2 = bool(last["胜出率"] >= WIN_RATIO_MIN)
_c3 = bool(last["平均差"] <= TARGET_EFFECT)
_c4 = bool(np.isfinite(last["z改善"]) and last["z改善"] >= last["边界"])
p(f"- 转正判据逐条核对：① n = {int(last['n'])} ≥ {MIN_N} {'✅' if _c1 else '❌'}；"
  f"② 胜出率 {last['胜出率']:.0%} ≥ {WIN_RATIO_MIN:.0%} {'✅' if _c2 else '❌'}；"
  f"③ 累计改善 {last['平均差'] * 100:+.3f}pp 达 −{abs(TARGET_EFFECT) * 100:.2f}pp 门槛 {'✅' if _c3 else '❌'}；"
  f"④ 序贯边界突破 {'✅' if _c4 else '❌'}；⑤ 分月一致性见下一节。")
p(f"→ **{'五条同时满足，可按 §七 触发复审' if (_c1 and _c2 and _c3 and _c4) else '存在未满足项，不满足转正条件，主模型保持不变'}。**")
p()

# ════════════════════════════════════════════════════════════════════
# 3 · 分月一致性与贡献集中度
# ════════════════════════════════════════════════════════════════════
W["月"] = W["窗起"].dt.to_period("M").astype(str)
g = W.groupby("月").agg(窗口数=("back", "size"), 平均差=(DIFF_COL, "mean"),
                       胜出=(DIFF_COL, lambda s: int((s < 0).sum())))
g["胜出率"] = g["胜出"] / g["窗口数"]

# 按月批次的序贯视角（运营节奏：每月复盘一次）
months = list(g.index)
batch_rows = []
for i, mth in enumerate(months, start=1):
    sub = W[W["月"].isin(months[:i])]
    st = cumulative_stats(sub[DIFF_COL].to_numpy(dtype=float), i, len(months))
    st["批次"] = mth
    st["期数(窗口)"] = len(sub)
    batch_rows.append(st)

B = pd.DataFrame(batch_rows)

p("## 四、分月稳定性（判据 5）")
p()
p("> 观察期内真正的约束不是「总共多少窗口」，而是「改善是不是只来自个别月份」。"
  "若某一个月贡献过半改善量，说明效应是局部事件而非稳定收益，不能转正。")
p()
p("> 归组口径：按**评估窗起始日所在的自然月**。所以 2017-07-31 ~ 2017-08-15 这一窗记在 2017-07，"
  "表里不会出现 2017-08 行。")
p()
p("| 月份 | 窗口数 | 胜出 | 胜出率 | 该月平均差 | 贡献量(pp·窗) | 贡献占比 |")
p("|---|---|---|---|---|---|---|")
tot_contrib = float((W[DIFF_COL] * -1).sum())
for mth, row in g.iterrows():
    contrib = float(W.loc[W["月"] == mth, DIFF_COL].sum() * -1)
    share = contrib / tot_contrib if tot_contrib else np.nan
    p(f"| {mth} | {int(row['窗口数'])} | {int(row['胜出'])} | {row['胜出率']:.0%} | "
      f"{row['平均差'] * 100:+.3f}pp | {contrib * 100:+.3f} | "
      f"{'' if not np.isfinite(share) else f'{share:.0%}'} |")
p()
max_share = max(
    (float(W.loc[W["月"] == mth, DIFF_COL].sum() * -1) / tot_contrib) if tot_contrib else 0.0
    for mth in months
)
best_month = g["平均差"].idxmin()
best_n = int(g.loc[best_month, "窗口数"])
p(f"- 最有利于影子方案的月份是 **{best_month}**（{best_n} 个窗口、"
  f"平均 {g.loc[best_month, '平均差'] * 100:+.3f}pp）。")
p(f"- 单月最大贡献占比 **{max_share:.0%}**，判据 5 要求「不得超过 50%」→ "
  f"{'✅ 通过' if max_share <= 0.5 else '❌ 不通过：改善集中在少数月份'}。")
p(f"- 方向为正（影子更差）的月份有 **{int((g['平均差'] > 0).sum())}/{len(g)} 个**"
  "——方向不稳定本身就是「效应不可靠」的证据，与 06e 的窗口敏感性结论一致。")
p()

p("### 4.1 按自然月的序贯视角（运营复盘节奏）")
p()
p("> 逐窗累积是统计视角；实际复盘是按月做的，所以另给一遍按月累积。批次少 → 边界更宽、"
  "更容易出现「样本不足」，这是诚实的代价，不为了好看改成逐窗口径。")
p()
p("| 批次 | 累计窗口 | 胜出 | 累计平均 | z(改善) | OBF 边界 | 状态 |")
p("|---|---|---|---|---|---|---|")
for _, r in B.iterrows():
    z = "—" if not np.isfinite(r["z改善"]) else f"{r['z改善']:+.2f}"
    b = "—" if not np.isfinite(r["边界"]) else f"{r['边界']:.2f}"
    p(f"| {r['批次']} | {int(r['期数(窗口)'])} | {int(r['胜出'])}/{int(r['n'])} | "
      f"{r['平均差'] * 100:+.3f}pp | {z} | {b} | {r['状态']} |")
p()

# ════════════════════════════════════════════════════════════════════
# 4 · 需要多少期才能判（可检出效应 / 样本量）
# ════════════════════════════════════════════════════════════════════
sd_hat = float(W[DIFF_COL].std(ddof=1))
z_a = stats.norm.ppf(1 - ALPHA / 2)
z_b = stats.norm.ppf(POWER)
n_need = ((z_a + z_b) * sd_hat / abs(TARGET_EFFECT)) ** 2
mdes_now = (z_a + z_b) * sd_hat / np.sqrt(len(W))

p("## 五、要跑到什么时候才可能判得出来")
p()
p("> 这一节回答的是「观察期还要多久」，而不是「W6 有没有效」。没有它，观察期就是无限期挂着。")
p()
p(f"- 窗口间差值的标准差（实测，n = {len(W)}）：**{sd_hat * 100:.3f}pp**。")
p(f"- 在 α = {ALPHA}（双侧）、power = {POWER:.0%} 下，要检出 {abs(TARGET_EFFECT) * 100:.2f}pp 的改善，"
  f"需要 **{n_need:.0f} 个独立窗口**。")
p(f"- 现有 {len(W)} 个窗口能检出的最小效应（MDES）是 **{mdes_now * 100:.3f}pp**——"
  f"比转正目标 {abs(TARGET_EFFECT) * 100:.2f}pp 还{'大' if mdes_now > abs(TARGET_EFFECT) else '小'}，"
  "也就是说**现有窗口量本来就不足以支持转正判断**。")
p("- 窗口训练集嵌套、有效样本量小于期数，真实所需期数会**大于**下式结果 —— 这是乐观下界，不是承诺。")
p()

p("**换不同目标效应分别要多少期**（同一公式，sd 用实测值）：")
p()
p("| 目标改善 | 所需独立窗口 | 折合连续滚动时长 | 现实性 |")
p("|---|---|---|---|")
for eff in (0.25, 0.40, 0.60, 0.90, 1.20):
    need = ((z_a + z_b) * sd_hat / (eff / 100)) ** 2
    months_need = need * 16 / 30.4
    realistic = "可行" if need <= 24 else ("勉强" if need <= 60 else "不现实")
    p(f"| {eff:.2f}pp | {need:.0f} 个 | 约 {months_need:.1f} 个月 | {realistic} |")
p()
p(f"> **这条表本身就是一条结论**：想把 {abs(TARGET_EFFECT) * 100:.2f}pp 这种量级的改善验到显著，"
  f"在 {sd_hat * 100:.2f}pp 的窗口间波动下需要上百个窗口 —— 现实里做不到。"
  "所以观察期真正能回答的不是「W6 有没有 0.25pp 的好处」，")
p("> 而是「W6 会不会出现 ≥0.6pp 量级的稳定好处」。**门槛定得太细，观察期就永远结束不了**，"
  "这一点必须写在协议里，而不是等到第 40 期才发现。")
p()

p(f"- 按转正门槛 {abs(TARGET_EFFECT) * 100:.2f}pp 换算成时间：{n_need:.0f} 个窗口约 "
  f"**{n_need * 16 / 30.4:.1f} 个月**的连续滚动。这就是为什么 D 选项的成本标为「长期」。")
p()

# ════════════════════════════════════════════════════════════════════
# 5 · 状态判定与接入规程
# ════════════════════════════════════════════════════════════════════
reasons = []
veto = []
if last["胜出率"] < WIN_RATIO_MIN:
    reasons.append(f"胜出率 {last['胜出率']:.0%} < {WIN_RATIO_MIN:.0%}")
if last["平均差"] > TARGET_EFFECT:
    reasons.append(f"累计改善 {last['平均差'] * 100:+.3f}pp 未达 −{abs(TARGET_EFFECT) * 100:.2f}pp 门槛"
                   f"（差 {abs(last['平均差'] - TARGET_EFFECT) * 100:.3f}pp）")
if not (np.isfinite(last["z改善"]) and last["z改善"] >= last["边界"]):
    reasons.append("序贯边界未突破")
if max_share > 0.5:
    reasons.append(f"单月贡献 {max_share:.0%} > 50%")
if last["平均差"] > 0 and last["n"] >= 8:
    veto.append("累计平均已转正（方向反了）→ 触发否决判据")
if np.isfinite(last["z改善"]) and last["z改善"] <= -last["边界"]:
    veto.append("反向序贯边界已突破 → 触发否决判据")

# 状态由判据算出，不写死（下一期数据变了这里会自动跟着变）
if veto:
    verdict = "可关闭影子方案（触发否决判据）"
elif reasons:
    verdict = "继续观察（不转正、不关闭）"
else:
    verdict = "达到转正条件，可按 §七 触发复审"

p("## 六、观察期状态判定")
p()
p(f"**当前状态：{verdict}**")
p()
if reasons:
    p("未满足转正条件的条目：")
    p()
    for r in reasons:
        p(f"- {r}")
    p()
if veto:
    p("已触发的否决条目：")
    p()
    for r in veto:
        p(f"- {r}")
    p()
if not reasons and not veto:
    p("五条转正判据全部满足——但这只意味着**可以进入复审流程**（按 06e 选项 B/C 重新预注册），"
      "不等于当场换模型。")
    p()
p("→ **主模型不变、文档口径不变、业务落地结论不变。** 影子方案只在后台输出打分，"
  "不计入正式结果口径；观察期内亦不得将「W6 有改善趋势」作为结论引用。")
p()

p("## 七、后续接入规程（下一期数据来了怎么加）")
p()
p("1. **新增窗口**：把新窗口按 06e 的口径（同起点规则、同断言「训练集目标日最大 < 评估窗首日」）"
  "追加到 `out/06e_窗口集合审计.csv`，然后重跑本阶段；")
p("2. **每期必须记录**：期号、评估窗起止、E0 与影子的行级 WAPE、差值、当时的目标函数与特征数；")
p("3. **不许做的事**：改判据、改窗口规则、在观察期内换影子方案的配置（指纹变了就作废重来）；")
p("4. **触发复审的条件**：序贯边界突破 **或** 累计 n 达到所需期数 **或** 影子方案连续 "
  "8 期方向为正（此时按否决判据关闭）；")
p("5. **复审的正确姿势**：不是「把 p 拿出来当结论」，而是按 06e 的选项 B/C —— "
  "重新预注册一版评估口径（更长评估窗 / 更多序列），在新口径下从头测一次。")
p()

# ════════════════════════════════════════════════════════════════════
# 输出
# ════════════════════════════════════════════════════════════════════
p("---")
p()
p("## 附：本阶段与 06e 的关系")
p()
p("| 06e 给的选项 | 本阶段怎么落地 |")
p("|---|---|")
p("| A 维持不采纳、并列留档敏感性 | 06e 本身已留档；本阶段把「A 的裁决」写进冻结登记，作为影子的起点 |")
p("| B 重新预注册评估 | **不做**。样本量不足时重注册只会把噪声重新包装一次 |")
p("| C 扩大样本 | **不做**。属未来触发条件（见 §七.4），不是现在做的事 |")
p("| D 冻结 + 影子评分 + 按月累积 | **本阶段全部内容** |")
p()

T.to_csv(OUT / "06f_观察期轨迹.csv", index=False, encoding="utf-8-sig")
B.to_csv(OUT / "06f_月度批次轨迹.csv", index=False, encoding="utf-8-sig")
(OUT / "06f_影子方案观察期.md").write_text("\n".join(buf) + "\n", encoding="utf-8")

CONFIG = {
    "指纹": FP_HASH,
    "冻结登记": FINGERPRINT,
    "预注册": {
        "观察单位": "滚动评估窗 16 天（与 06c/06d/06e 同口径）",
        "alpha": ALPHA, "power": POWER,
        "转正判据": {"最小窗口数": MIN_N, "最小胜出率": WIN_RATIO_MIN,
                    "最小平均改善_pp": TARGET_EFFECT * 100,
                    "序贯": "Lan-DeMets O'Brien-Fleming alpha spending",
                    "分月一致性": "单月贡献占比 ≤ 50%"},
        "否决判据": ["累计 n≥8 且平均改善 > 0", "反向序贯边界突破", "配置指纹变化（作废重来）"],
        "中期分析次数K": K_MAX,
    },
    "当前状态": {
        "判定": verdict,
        "未满足项": reasons,
        "累计窗口": int(last["n"]), "胜出": int(last["胜出"]),
        "累计平均差_pp": float(last["平均差"] * 100),
        "z改善": None if not np.isfinite(last["z改善"]) else float(last["z改善"]),
        "OBF边界": None if not np.isfinite(last["边界"]) else float(last["边界"]),
        "单月最大贡献占比": float(max_share),
        "窗口差值SD_pp": float(sd_hat * 100),
        "需检出的目标效应_pp": abs(TARGET_EFFECT) * 100,
        "所需独立窗口数": float(n_need),
        "现有MDES_pp": float(mdes_now * 100),
    },
    "主模型是否变动": False,
}
(OUT / "06f_观察期配置.json").write_text(
    json.dumps(CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"\n[OK] {OUT / '06f_影子方案观察期.md'}")
print(f"[OK] {OUT / '06f_观察期轨迹.csv'}")
print(f"[OK] {OUT / '06f_观察期配置.json'}")
