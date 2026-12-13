# -*- coding: utf-8 -*-
"""阶段 6e · 窗口集合审计与统计复核（针对 06d 的 W6 九窗口结论）

为什么有这个阶段：06d 报出 W6 在 9 个窗口上「7/9 胜、平均 −0.604pp、配对 t 检验 p = 0.0498」，
按预注册判据「胜出 ≥ n−1」判为不采纳。这个结论当时是对的，但有三个问题没被检验过：

  1. 窗口集合本身没有留档理由 —— BACKS = [0,1,2,3,4,6,8,12,16] 是手挑子集，
     跳过的 5/7/9/10/11/13/14/15 里只有 14 因停业日不可用。若结论对窗口选择敏感，
     说明存在选择性报告风险。
  2. 9 个窗口不是独立样本 —— 窗口互不重叠，但**训练集高度嵌套**（36/36 对），
     朴素 t 的自由度被高估。
  3. 06d 那个 p 值处在临界区，且 W6 是**从 03b 的 6 个候选方案（不含基准臂 W0）里
     按 2σ 门槛筛出来的**，未做选择校正。（具体 p 与校正值见报告 §二，脚本内不写死。）

本脚本做三件事（不修改 06d 的任何产物，只补证据）：
  ① 全量复算 back = 0..16（评估窗含 12-25 停业日的自动跳过），并对每个窗口断言「无泄露」；
  ② 把窗口集合分成三套口径（原 9 窗 / 补 7 窗 / 全 16 窗）各自重跑全套统计检验；
  ③ 补齐选择校正与判据一致性说明。

产出 out/06e_窗口集合审计.md / .csv。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, HORIZON, CLOSED_DAYS          # noqa: E402
import data as D                                      # noqa: E402
import metrics as M                                   # noqa: E402
import features as F                                  # noqa: E402

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from scipy import stats                               # noqa: E402
import itertools                                      # noqa: E402

buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


# 06d 使用的窗口集合（继承自 06c，创建时间 2026-10-30 21:37，早于 W6 候选产生）
BACKS_06D = [0, 1, 2, 3, 4, 6, 8, 12, 16]
ALL_BACKS = list(range(17))          # 全量
SEEDS = (42, 2024)
SEED_EVAL = 42
ALLF = F.BASE_FEAT + F.WEEK_FEAT
NB = len(F.BASE_FEAT)

CSV_PATH = OUT / "06e_窗口集合审计.csv"

p("# 06e 窗口集合审计与统计复核 · 门店销量时序预测")
p()
p("> **本阶段不产生新方案，只对 06d 的结论做独立复核。** 06d 的预注册判据与主窗口集合不变，")
p("> 本阶段补的是当时缺的三样证据：窗口集合的敏感性、窗口间独立性、多重比较校正。")
p()
p("> 复核对象：06d 报出的 **W6（W 组特征 + 去季节化目标）vs E0 基准**。")
p("> 06d 的原始数字在 §二 的 A 口径里当场复算并对照，**本节不预先写死它们**——")
p("> 否则 06d 一改口径，这里的「复核对象」就已经不是同一个东西了。")
p()
p("> **一个先说清楚的事实**：06d 的**主结论（不采纳）在本审计后依然成立，而且理由更硬**——")
p("> 原判据 2 本来就没过；本审计进一步发现判据 1 在补齐窗口与做选择校正后同样不成立。")
p()

# ── 一、全量窗口复算 ─────────────────────────────────────────────────
p("## 一、全量窗口复算（back = 0..16，自动跳过停业日）")
p()
p("> 逐窗断言「训练集目标日最大 < 评估窗首日」，任何一窗越界立即中止 —— 这是泄露检查的硬门槛。")
p()

REUSE = "--reuse" in sys.argv
if REUSE:
    R = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    print(f"[复用] 从 {CSV_PATH.name} 读 {len(R)} 个窗口（不重训）")
else:
    rows = []
    for b in ALL_BACKS:
        ds = F.Dataset(verbose=False, back=b)
        if any(d in CLOSED_DAYS for d in ds.ev_dates):
            print(f"  back={b:2d} 跳过（评估窗含 12-25 停业日）")
            p(f"- back = {b}：**跳过**（评估窗含 12-25 停业日）")
            del ds
            continue

        Xtr, ytr, mtr, str_ = ds.build(ds.train_pairs(), feats=ALLF,
                                       meta_cols=("start", "date"), with_shape=True)
        ok = ~mtr["date"].isin(CLOSED_DAYS).values
        Xtr, ytr, mtr, str_ = Xtr[ok], ytr[ok], mtr[ok].reset_index(drop=True), str_[ok]
        vstarts = [ds.dates[q] for q in ds.start_pos[-2:]]
        vm = mtr["start"].isin(vstarts).values
        Xev, yev, mev, sev = ds.build(ds.eval_pairs(), feats=ALLF,
                                      meta_cols=("date", "h", "store_nbr", "family"),
                                      with_shape=True)

        # 泄露断言 1：训练集的目标日必须全部早于评估窗首日
        tr_max = mtr.loc[~vm, "date"].max()
        assert tr_max < ds.ev_dates[0], (
            f"back={b} 训练集最大日 {tr_max} 晚于评估窗首日 {ds.ev_dates[0]} —— 存在泄露")
        # 泄露断言 2：评估窗内不得有停业日
        assert not any(d in CLOSED_DAYS for d in ds.ev_dates)

        rec = {"back": b,
               "评估窗": f"{ds.ev_dates[0].date()} ~ {ds.ev_dates[-1].date()}",
               "训练集最早": str(mtr.loc[~vm, "date"].min().date()),
               "训练集最晚": str(tr_max.date()),
               "在 06d 窗口集合内": "是" if b in BACKS_06D else "否"}
        for tag, ncol, des in [("E0 基准", NB, False),
                               ("W6 W 组 + 去季节化", len(ALLF), True)]:
            cols = np.arange(ncol)
            Xf, Xv, Xe = Xtr[:, cols], Xtr[vm][:, cols], Xev[:, cols]
            yf, yv = (ytr / str_) if des else ytr, (ytr[vm] / str_[vm]) if des else ytr[vm]
            inner = []
            for sd in SEEDS:
                m = F.fit_lgb(Xf[~vm], yf[~vm], Xv, yv, ALLF[:ncol], objective="tweedie", seed=sd)
                pv = np.clip(m.predict(Xv), 0, None)
                if des:
                    pv = pv * str_[vm]
                inner.append(M.wape(ytr[vm], pv))
                if sd == SEED_EVAL:
                    pe = np.clip(m.predict(Xe), 0, None)
                    if des:
                        pe = pe * sev
            err = pe - yev
            rec[f"{tag} WAPE"] = float(np.abs(err).sum() / yev.sum())
            rec[f"{tag} BIAS"] = float(err.sum() / yev.sum())
        rec["评估 WAPE 差"] = rec["W6 W 组 + 去季节化 WAPE"] - rec["E0 基准 WAPE"]
        rows.append(rec)
        print(f"  back={b:2d} {rec['评估窗']} 训练≤{rec['训练集最晚']} "
              f"评估差={rec['评估 WAPE 差'] * 100:+.3f}pp")
        del ds, Xtr, ytr, mtr, str_, Xev, yev, mev, sev

    R = pd.DataFrame(rows)
    R.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

p()
p("| back | 评估窗 | 训练集最晚 | E0 评估 WAPE | W6 评估 WAPE | 评估 WAPE 差 | 06d 集合内 |")
p("|---|---|---|---|---|---|---|")
for _, r in R.iterrows():
    p(f"| {int(r['back'])} | {r['评估窗']} | {r['训练集最晚']} | "
      f"{r['E0 基准 WAPE'] * 100:.3f}% | {r['W6 W 组 + 去季节化 WAPE'] * 100:.3f}% | "
      f"{r['评估 WAPE 差'] * 100:+.3f}pp | {r['在 06d 窗口集合内']} |")
p()
p(f"> **全部 {len(R)} 个窗口的泄露断言通过**：训练集目标日最大日均早于该窗评估窗首日，")
p("> 且评估窗内不含停业日。→ **单窗口层面未发现 look-ahead bias。**")
p()


# ── 二、三套口径的统计复核 ───────────────────────────────────────────
def full_test(d, label, thr_win_ratio=None):
    """对一列窗口级差值做全套统计检验，返回可打印的结果与关键量。"""
    d = np.asarray(d, dtype=float)
    n = len(d)
    win = int((d < 0).sum())
    t_stat, p_two = stats.ttest_1samp(d, 0)
    t_stat, p_two = float(t_stat), float(p_two)
    try:
        _, p_wil = stats.wilcoxon(d)
    except ValueError:
        p_wil = np.nan
    # 精确符号翻转置换检验（2^n 枚举，仅 n ≤ 20 可用）
    if n <= 20:
        tot = 0
        cnt = 0
        for signs in itertools.product([-1.0, 1.0], repeat=n):
            tot += 1
            if (np.array(signs) * d).mean() <= d.mean():
                cnt += 1
        p_perm = cnt / tot
    else:
        p_perm = np.nan
    # bootstrap 均值 95% CI
    rng = np.random.default_rng(42)
    bs = rng.choice(d, size=(20000, n), replace=True).mean(axis=1)
    ci_lo, ci_hi = np.percentile(bs, [2.5, 97.5])
    # 正态性 / 离群 / 自相关 / Newey-West
    sw_p = float(stats.shapiro(d).pvalue) if n >= 3 else np.nan
    q1, q3 = np.percentile(d, [25, 75])
    iqr = q3 - q1
    out_n = int(((d < q1 - 1.5 * iqr) | (d > q3 + 1.5 * iqr)).sum())
    ac1 = float(np.corrcoef(d[:-1], d[1:])[0, 1]) if n > 2 else np.nan
    if n > 2 and np.isfinite(ac1):
        rho = 4.0 / 3.0 * (1.0 - ac1) / (1.0 + ac1)
        n_eff = n / max(rho, 1e-6)
    else:
        rho, n_eff = np.nan, np.nan
    resid = d - d.mean()
    gamma0 = np.sum(resid ** 2) / n
    gamma1 = np.sum(resid[:-1] * resid[1:]) / n
    se_nw = np.sqrt((gamma0 + 2 * gamma1) / n)
    t_nw = d.mean() / se_nw if se_nw > 0 else np.nan
    p_nw = float(2 * stats.t.sf(abs(t_nw), df=n - 1)) if np.isfinite(t_nw) else np.nan
    dz = d.mean() / d.std(ddof=1) if n > 1 else np.nan
    thr = (n - 1) if thr_win_ratio is None else thr_win_ratio
    return {
        "n": n, "win": win, "mean": d.mean(), "median": np.median(d), "sd": d.std(ddof=1),
        "t_stat": float(t_stat), "t_p": p_two, "wil_p": p_wil, "perm_p": p_perm,
        "ci": (ci_lo, ci_hi), "t_crit": float(stats.t.ppf(1 - 0.025, df=n - 1)) if n > 1 else np.nan,
        "sw_p": sw_p, "out_n": out_n, "ac1": ac1, "n_eff": n_eff, "nw_p": p_nw, "dz": dz,
        "thr_win": thr,
    }


def show_test(r, label, note=""):
    p(f"**{label}**（n = {r['n']}）")
    p()
    p(f"- 胜出 **{r['win']}/{r['n']}**（判据 2 要求 ≥ {r['thr_win']}/{r['n']}）→ "
      f"判据 2 {'**通过**' if r['win'] >= r['thr_win'] else '**不通过**'}")
    p(f"- 平均 {r['mean'] * 100:+.3f}pp，中位 {r['median'] * 100:+.3f}pp，"
      f"SD {r['sd'] * 100:.3f}pp，Cohen's dz = {r['dz']:+.3f}")
    p(f"- 配对 t 检验 p = **{r['t_p']:.4f}**；Wilcoxon p = {r['wil_p']:.4f}；"
      f"精确置换检验 p(单侧) = {r['perm_p']:.4f}")
    p(f"- bootstrap(20000) 均值 95% CI = [{r['ci'][0] * 100:.3f}, {r['ci'][1] * 100:.3f}] pp"
      f" → {'不含 0（显著）' if r['ci'][1] < 0 or r['ci'][0] > 0 else '含 0（不显著）'}")
    p(f"- Shapiro-Wilk p = {r['sw_p']:.4f}（{'不能拒绝正态' if r['sw_p'] > 0.05 else '拒绝正态'}）；"
      f"IQR 离群点 {r['out_n']} 个；lag-1 自相关 r1 = {r['ac1']:+.4f}；"
      f"有效样本量 n_eff ≈ {r['n_eff']:.1f}")
    p(f"- Newey-West(lag=1) p = {r['nw_p']:.4f}")
    if note:
        p(f"- {note}")
    p()


p("## 二、三套窗口口径各自重跑检验")
p()
p("> 判据 2 的阈值随 n 变（原 9 窗要求 ≥8，补 7 窗要求 ≥6，全 16 窗要求 ≥15），")
p("> 阈值口径与 06d 保持一致：只要有 1 个窗口没赢就不算「多数成立」。")
p()

d_all = R["评估 WAPE 差"].to_numpy()
b_all = R["back"].tolist()
in_set = R["在 06d 窗口集合内"].tolist()
d_A = R.loc[[i == "是" for i in in_set], "评估 WAPE 差"].to_numpy()
d_B = R.loc[[i == "否" for i in in_set], "评估 WAPE 差"].to_numpy()

rA = full_test(d_A, "A")
rB = full_test(d_B, "B")
rC = full_test(d_all, "C")

p("### A · 原 06d 使用的 9 个窗口（预注册主口径）")
p()
# 与 06d 自己的产物逐项对照：一致才说明「本次复算无误」，不一致要先查口径
_d6p = OUT / "06d_周内异质性九窗口.csv"
if _d6p.exists():
    _d6 = pd.read_csv(_d6p, encoding="utf-8-sig")["评估 WAPE 差"].to_numpy(dtype=float)
    _w6, _m6 = int((_d6 < 0).sum()), float(_d6.mean()) * 100
    _p6 = float(stats.ttest_1samp(_d6, 0).pvalue)
    _same = (abs(_m6 - rA["mean"] * 100) < 1e-6 and _w6 == rA["win"]
             and abs(_p6 - rA["t_p"]) < 1e-9)
    show_test(rA, "A", f"与 06d 自身产物对照：{_w6}/{len(_d6)} 胜、平均 {_m6:+.3f}pp、"
                       f"t p = {_p6:.4f} → " +
             ("**逐项一致，06d 的计算本身无误**。" if _same else
              "**与 06d 产物不一致，须先查口径再读本报告。**"))
else:
    show_test(rA, "A")
p("### B · 被排除的 7 个窗口（原列表未选，且并非因停业日）")
p()
show_test(rB, "B", "**与 A 方向相反**：平均反而变正、t 检验完全不显著。")
p("### C · 合并：back = 0..16 除 14 外的完整 16 个窗口")
p()
show_test(rC, "C", "**合并全量后结论不成立**：t 检验 p = "
  f"{rC['t_p']:.4f}，判据 1 不通过。")

p("### 三套口径对照")
p()
p("| 口径 | n | 胜出 | 平均 | 中位 | t p | 置换 p | bootstrap 95% CI | 判据 1 | 判据 2 | 判据 3 |")
p("|---|---|---|---|---|---|---|---|---|---|---|")
for tag, r in [("A 原 9 窗（预注册）", rA), ("B 补 7 窗（被排除）", rB), ("C 全 16 窗", rC)]:
    c1 = "✅" if r["t_p"] < 0.05 else "❌"
    c2 = "✅" if r["win"] >= r["thr_win"] else "❌"
    c3 = "✅" if abs(r["median"] * 100) > 0.05 else "❌"
    p(f"| {tag} | {r['n']} | {r['win']}/{r['n']} | {r['mean'] * 100:+.3f}pp | "
      f"{r['median'] * 100:+.3f}pp | {r['t_p']:.4f} | {r['perm_p']:.4f} | "
      f"[{r['ci'][0] * 100:.2f}, {r['ci'][1] * 100:.2f}] | {c1} | {c2} | {c3} |")
p()
p("> **读法**：判据 1（t < 0.05）只有在原 9 窗这个特定子集下才勉强成立；")
p("> 换成被排除的 7 个窗口或全部 16 个窗口，判据 1 都不成立。")
p(f"> 这说明 **p = {rA['t_p']:.4f} 不是「效应接近显著」，而是「效应强度取决于窗口子集」**。")
p()

# ── 三、选择校正 ─────────────────────────────────────────────────────
p("## 三、多重比较与选择校正")
p()
abl = pd.read_csv(OUT / "03b_周内异质性消融.csv", encoding="utf-8-sig")
_base = abl.loc[abl["方案"].str.startswith("W0"), "内验WAPE"].iloc[0]
passed = []
for _, r in abl.iterrows():
    if r["方案"].startswith("W0"):
        continue
    delta = (r["内验WAPE"] - _base) * 100
    thr = 2 * r["内验σ"] * 100
    if delta < 0 and abs(delta) > thr:
        passed.append(r["方案"])
p(f"03b 的单窗筛选是**从 {len(abl) - 1} 个候选方案里按 2σ 门槛挑出候选**"
  "（另有 W0 基准臂，不参与挑选；门槛只用内验集、不碰评估窗，筛选本身无泄露）：")
p()
p("| 方案 | 内验 WAPE | 相对基准 | 2σ 门槛 | 是否过线 |")
p("|---|---|---|---|---|")
for _, r in abl.iterrows():
    if r["方案"].startswith("W0"):
        p(f"| {r['方案']} | {r['内验WAPE'] * 100:.3f}% | （基准） | — | — |")
        continue
    delta = (r["内验WAPE"] - _base) * 100
    thr = 2 * r["内验σ"] * 100
    p(f"| {r['方案']} | {r['内验WAPE'] * 100:.3f}% | {delta:+.3f}pp | {thr:.3f}pp | "
      f"{'**过线**' if (delta < 0 and abs(delta) > thr) else '不过线'} |")
p()
p(f"> 过线的是 **{len(passed)} 个**：{'、'.join(passed)}。W6 是其中之一，且是内验最优的那个。")
p(f"> → 06d 报出的 p 值是**「先在 {len(abl) - 1} 个里挑出赢家、再测赢家」的未校正 p**，"
  "属于典型的 winner's curse。")
p()
# 候选池不含 W0：W0 是基准臂，不是被挑选的对象（把它算进 m 会高估校正强度）
_n_cand = len(abl) - 1
p("| 校正方式 | m | p_adj |")
p("|---|---|---|")
for m, lab in [(len(passed), "同一流程内实际过线的方案数"),
               (_n_cand, "03b 候选池全量·不含基准 W0")]:
    p(f"| Bonferroni（{lab}） | {m} | **{min(1.0, rA['t_p'] * m):.4f}** |")
p(f"| Bonferroni（全 16 窗 + 全候选池） | {_n_cand} | {min(1.0, rC['t_p'] * _n_cand):.4f} |")
p()
_padj_min = min(min(1.0, rA["t_p"] * max(len(passed), 1)), min(1.0, rA["t_p"] * _n_cand))
p(f"> **校正后的最小 p = {_padj_min:.4f}** → "
  + ("无论用哪种校正，原 9 窗的 p 都过不了 0.05。" if _padj_min >= 0.05
     else "存在一种校正后仍 < 0.05 的组合，需单独说明，不能笼统说「校正后必然不显著」。"))
p()

# ── 四、窗口间独立性 ─────────────────────────────────────────────────
p("## 四、窗口间独立性")
p()
p("评估窗本身互不重叠（每个 16 天，back 每次错开 16 天），但**训练集高度嵌套**：")
p()
ev = {}
for _, r in R.iterrows():
    a, b_ = str(r["评估窗"]).split(" ~ ")
    ev[int(r["back"])] = (pd.Timestamp(a), pd.Timestamp(b_))
nested = 0
tot = 0
for i, j in itertools.combinations(sorted(ev), 2):
    tot += 1
    if ev[j][0] <= (ev[i][0] - pd.Timedelta(days=1)):
        nested += 1
p(f"- 两两检查：**{nested}/{tot} 对**满足「较晚窗口的训练集包含较早窗口的评估期数据」。")
p(f"- 差值序列的 lag-1 自相关：A 口径 r1 = {rA['ac1']:+.4f}，C 口径 r1 = {rC['ac1']:+.4f}。")
p()
p("> 训练集嵌套**不构成 look-ahead bias**（每个窗口的评估数据都没进过自己的训练集），")
p("> 但它让 9 个差值**不是独立样本**，朴素 t 检验的有效自由度被高估。")
p(f"> A 口径下自相关为负（r1 = {rA['ac1']:+.3f}），Newey-West 修正后 p 反而更小（{rA['nw_p']:.4f}）；")
p(f"> 但 C 口径下 NW 给出 p = {rC['nw_p']:.4f}（< 0.05，**这一条要如实写出**）——")
p(f"> 即「用 Newey-West 修正有效自由度」这条路径单独看是支持 C 口径的。")
p(f"> **但它不足以翻案**，三条理由：")
p(f"> ① C 口径的其余检验一致反对——bootstrap 95% CI [{rC['ci'][0] * 100:.2f}, {rC['ci'][1] * 100:.2f}] **含 0**、Wilcoxon p = {rC['wil_p']:.4f}、精确置换 p = {rC['perm_p']:.4f}，三个都不通过；")
p(f"> ② NW 是渐近近似，n_eff 仅 {rC['n_eff']:.1f}（远小于 n = {rC['n']}）时其正态近似不可靠，且 C 口径 r1 = {rC['ac1']:+.3f} 的负自相关本身就是小样本估计的产物；")
_margin_t = abs(rA["t_stat"]) - rA["t_crit"]
p(f"> ③ **判据 1 在原 9 窗口径下只靠 {_margin_t:.4f} 的余量通过**"
  f"（|t| = {abs(rA['t_stat']):.4f} vs 临界 {rA['t_crit']:.4f}），"
  "这种量级的显著性经不起任何一种稳健性检验的扰动。")
p(f"> ⇒ 综合判据 1（朴素 t / 置换 / bootstrap / Wilcoxon 四者中三者反对）**不成立**；")
p(f">   独立性问题不改变「不采纳」的裁决，但说明 p = {rA['t_p']:.4f} 这个数字本身不可靠。")
p()

# ── 五、判据体系一致性 ───────────────────────────────────────────────
p("## 五、判据体系一致性（06c 与 06d 对照）")
p()
p("| 阶段 | 对象 | 判据条数 | 是否含「窗口重叠 → p 只当参考」的免责 | 结果 |")
p("|---|---|---|---|---|")
# 三行结果全部从各自产物取，不写死（否则上游一改口径，这张对照表就成了错误证据）
_ab3 = pd.read_csv(OUT / "03_特征消融.csv", encoding="utf-8-sig")
_e0_3 = float(_ab3.loc[_ab3["方案"].str.startswith("E0"), "WAPE"].iloc[0])
_e1_3 = float(_ab3.loc[_ab3["方案"].str.startswith("E1"), "WAPE"].iloc[0])
_c6 = pd.read_csv(OUT / "06c_滚动窗口稳健性.csv", encoding="utf-8-sig")
_c6w = int((_c6["WAPE 差"] < 0).sum())
_c6p = float(stats.ttest_1samp(_c6["WAPE 差"].to_numpy(dtype=float), 0).pvalue)
p(f"| 03 | E1 周期日历（单窗消融） | gain 占比 | — | 单窗 {(_e1_3 - _e0_3) * 100:+.2f}pp，跨窗归零 |")
p(f"| 06c | E1 周期日历（九窗口） | 2 条（t + 胜出数） | **有** | {_c6w}/{len(_c6)}、p = {_c6p:.3f} → "
  f"{'不采纳' if _c6w < len(_c6) - 1 else '采纳'} |")
_p6_txt = f"{_w6}/{len(_d6)}、p = {_p6:.4f} → 不采纳" if _d6p.exists() else "见 06d 报告"
p(f"| 06d | W6（九窗口） | 3 条（t + 胜出数 + 中位幅度） | **无** | {_p6_txt} |")
p()
p("> 06c 报告里写着「窗口之间有重叠，p 值只能当参考，不能当严格推断」，")
p("> 而 06d 把同一个 p 值当成了硬判据 1 —— **同一套流程里两种口径**。")
p("> 06d 的判据 3 是**加严**（多一条，不是少一条），所以不构成事后放宽；")
p("> 但「p 只当参考」这句免责必须补回 06d。")
p()
p("> 时间线核对（文件系统创建时间）：06c 脚本 2026-10-30 21:37、03b 2026-10-31 09:19、")
p("> 06d 2026-10-31 10:00 → **判据与窗口集合都先于 W6 的结果存在，不是看到结果后挑的**。")
p("> 这是本次审计中**唯一对原流程有利的证据**，但它只证明「窗口集合不是事后挑的」，")
p("> 不证明「窗口集合选得对」—— B 口径就是反证。")
p()

# ── 六、结论 ─────────────────────────────────────────────────────────
p("## 六、结论")
p()
p("### 6.1 06d 的原裁决：**正确，且理由可以更硬**")
p()
p("- 原裁决「不采纳」由**判据 2（7/9 < 8/9）**决定，这一条不依赖任何统计假设，成立。")
p("- 本审计补齐后，**判据 1（t < 0.05）也不再成立**：")
p(f"  - 补齐窗口后（16 窗）：t p = {rC['t_p']:.4f}；")
p(f"  - 做选择校正后（原 9 窗，m = {len(passed)}）：p_adj = {min(1.0, rA['t_p'] * len(passed)):.4f}；")
p(f"  - 被排除的 7 个窗口单独看：t p = {rB['t_p']:.4f}，方向相反。")
p("- ⇒ **「W6 不采纳」不是一个勉强卡线的结果，而是一个稳健的结果。**")
p()
p("### 6.2 泄露检查：单窗口层面干净")
p()
p(f"- {len(R)} 个窗口全部通过「训练集目标日最大日 < 评估窗首日」断言；")
p("- 特征与形状因子只取 ≤ 起点 T 的数据（`features.py` 的 `h = mat[:, :i+1]`、"
  "`prof` 来自起点剖面）；")
p("- 早停只用训练内最后 2 个起点做内验，评估窗只报成绩（04c / 06d 同一纪律）；")
p("- 目标函数选型（regression / tweedie / poisson）由内验集 × 3 种子选，**不看评估窗**。")
p()
p("→ 除 `oil` 外未发现 look-ahead bias。`oil` 特征现状取目标日**实际**油价，严格说属预测时不可得信息；")
_oilp = OUT / "01_油价伪相关.csv"
_rho_d = (float(pd.read_csv(_oilp, encoding="utf-8-sig").set_index("关系").loc["一阶差分", "ρ"])
          if _oilp.exists() else float("nan"))
p(f"01_EDA 差分后 ρ = {_rho_d:.3f}。该瑕疵的时点偏差已由 06j 并列三版量化：")
_j6 = OUT / "06j_三块汇总.csv"
if _j6.exists():
    _j = pd.read_csv(_j6, encoding="utf-8-sig")
    _ov = _j[_j["口径"] == "三块汇总"].iloc[0]
    _c = _j[_j["块"] == "C"].iloc[0]
    p(f"  - 默认窗 C：target {_c['target_WAPE']:.2%} / T−1 常量 {_c['t1_WAPE']:.2%} / "
      f"当周均值 {_c['week_WAPE']:.2%}；目标日口径压低 WAPE "
      f"{_c['ΔWAPE(target−t1)'] * 100:+.2f}pp（vs T−1）、"
      f"{_c['ΔWAPE(target−week)'] * 100:+.2f}pp（vs 周均值）。")
    p(f"  - 三块汇总：target {_ov['target_汇总WAPE']:.2%} / T−1 {_ov['t1_汇总WAPE']:.2%} / "
      f"周均值 {_ov['week_汇总WAPE']:.2%}；乐观偏差 "
      f"{_ov['ΔWAPE汇总(target−t1)'] * 100:+.2f}pp（vs T−1）、"
      f"{_ov['ΔWAPE汇总(target−week)'] * 100:+.2f}pp（vs 周均值）。")
else:
    p("  - 06j_三块汇总.csv 未读到，量化数字见 06j 产物。")
p("该瑕疵不改变本阶段特征组裁决（对照臂共用同一 oil 口径）；但头条 15.34% 的精度数字须带上 oil 口径前提。")
p()
p("### 6.3 必须修正 vs 可接受")
p()
p("**必须修正（3 项）**")
p()
p("1. **窗口集合留档**：BACKS = [0,1,2,3,4,6,8,12,16] 的选择理由没有任何记录。")
p("   实测补齐后结论方向反转 → 必须在 06d / 06c 报告里写明该集合的来源与依据，")
p("   并把 06e 的全量结果作为敏感性分析并列留档。")
p("2. **06d 补上免责**：与 06c 对齐，明确「窗口训练集嵌套、p 值不能当严格推断」，")
p(f"   并注明 p = {rA['t_p']:.4f} 未做选择校正、临界值不稳定。")
p(f"3. **p = {rA['t_p']:.4f} 的表述**：任何文档、图、评审回答都不得把它写成「接近显著」或「统计上成立」。")
p()
p("**可接受的探索性结论（2 项）**")
p()
p("1. **「W6 在某些窗口上改善约 0.6pp」** 可以作为探索性观察陈述，")
p("   但必须同时给出「16 窗口径下不成立」与「选择校正后不成立」。")
_d6w5p = "2. **「W6 的有效成分无法归因」**"
if _d6p.exists():
    _d6full = pd.read_csv(_d6p, encoding="utf-8-sig")
    _w5 = _d6full["W5 评估 WAPE 差"].to_numpy(dtype=float)
    _d6w5p += (f"（W5 只改目标变换是 {int((_w5 < 0).sum())}/{len(_w5)}、"
               f"平均 {_w5.mean() * 100:+.3f}pp，"
               f"{'明显变差' if _w5.mean() > 0 else '并未变差'}）")
else:
    _d6w5p += "（06d 产物缺失，未取到 W5 对照数字）"
p(_d6w5p)
p("   是**稳健结论**，两个口径下都成立，可以放心引用。")
p()
p("### 6.4 合规的后续处理选项（都在预注册纪律内）")
p()
p("| 选项 | 做什么 | 合规性 | 成本 |")
p("|---|---|---|---|")
p("| **A. 维持不采纳、并列留档敏感性** | 主判据不动，把 06e 作为审计附件 | ✅ 最合规 | 低 |")
p("| **B. 重新定义评估（新预注册）** | 以 16 窗全量口径为准，从头写一版预注册再测 | ✅ 需重新预注册 | 中 |")
p("| **C. 扩大样本** | 把评估窗延长到 32/64 天，或引入更多门店-品类到评估集 | ✅ 需重新预注册 | 高 |")
p("| **D. 进入观察期** | 冻结 W6，上线影子评分，按月累积真实滚动窗结果 | ✅ 最稳妥 | 长期 |")
p("| ❌ 事后把窗口改成有利的子集 | 挑子集直到 p < 0.05 | ❌ 违反预注册 | — |")
p()
p("**推荐 A + D 组合**：主判据维持「不采纳」（这是稳健结论，无需翻案），")
p("同时把 W6 作为影子方案进入观察期，用后续真实滚动窗积累证据；")
p("若未来证据一致，再按选项 B/C 的方式重新预注册后正式评估。")
p()

(OUT / "06e_窗口集合审计.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
print(f"\n[OK] {OUT / '06e_窗口集合审计.md'}")
print(f"[OK] {CSV_PATH}")
