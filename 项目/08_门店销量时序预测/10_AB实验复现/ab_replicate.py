# -*- coding: utf-8 -*-
"""
项目8 · A/B 测试离线复现（10_AB实验复现）

⚠️ 边界声明（读代码前先读这段）
--------------------------------------------------------------------
本脚本**不是**线上随机分流实验的复刻。数据里没有"哪个门店被随机分配了哪个策略"，
促销是公司按门店规模与档期真实排布的（S1 会量化这一点，r≈0.72）。
所以本脚本做的是三件事，每件都诚实标注：

  ① 诊断：真实促销分配有多不随机 → 说明"直接对比促销店 vs 非促销店"为什么是错的
  ② 复现分流与分析流程：分层随机分流 + AA 测试 + MDE 功效，这套流程与线上 A/B 完全一致，
     只是施加的处理是"重抽样出来的标签"，用来验证流程本身无偏
  ③ 用准实验（双向固定效应）估计真实效应，并量化"分析单位 ≠ 分流单位"的代价

结论可用于评审回答"你做过 A/B 吗"，但**不可写进文档项目区**——它不是一个真实业务实验。

运行：python 10_AB实验复现/ab_replicate.py
输出：10_AB实验复现/out/ 下 result.json 与 结论摘要.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "10_AB实验复现", "out")
os.makedirs(OUT, exist_ok=True)

RNG = np.random.default_rng(20261103)
Z_A = 1.959963985          # 双侧 5%
Z_B = 0.841621234          # 功效 80%
FAMILY = "MEATS"           # 促销率 37%、非促销期零销量仅 7.4%、粗提升 1.66×
YEAR = 2016
N_BOOT_AA = 500
N_BOOT_PLACEBO = 200
KEEP = ["date", "store_nbr", "family", "sales", "onpromotion"]


# ---------------------------------------------------------------- 工具
def twoway_demean(y: np.ndarray, x: np.ndarray, g1: np.ndarray, g2: np.ndarray, iters: int = 10):
    """双向固定效应的交替投影去均值（FWL），返回残差化的 y 与 x。"""
    yw = pd.Series(y, copy=True).astype(float)
    xw = pd.Series(x, copy=True).astype(float)
    s1 = pd.Series(g1)
    s2 = pd.Series(g2)
    for _ in range(iters):
        yw = yw - yw.groupby(s1).transform("mean")
        xw = xw - xw.groupby(s1).transform("mean")
        yw = yw - yw.groupby(s2).transform("mean")
        xw = xw - xw.groupby(s2).transform("mean")
    return yw.to_numpy(), xw.to_numpy()


def ols_with_se(yw: np.ndarray, xw: np.ndarray, cluster: np.ndarray, n_fe: int):
    """对残差化后的单变量 OLS 求 β，并给 iid 与聚类稳健两种标准误。"""
    n = len(yw)
    xx = float((xw * xw).sum())
    if xx <= 0:
        return np.nan, np.nan, np.nan
    beta = float((xw * yw).sum() / xx)
    u = yw - beta * xw
    dof = max(n - 1 - n_fe, 1)

    # iid
    s2 = float((u * u).sum()) / dof
    se_iid = np.sqrt(s2 / xx)

    # 聚类（CR1）
    grp = pd.Series(xw * u).groupby(pd.Series(cluster))
    meat = float((grp.sum() ** 2).sum())
    g = grp.ngroups
    adj = (g / max(g - 1, 1)) * ((n - 1) / dof)
    se_cl = np.sqrt(meat * adj / (xx * xx))
    return beta, se_iid, se_cl


def welch_p(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import stats
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def strat_split(store_meta: pd.DataFrame, seed: int):
    """按门店 type 分层随机分流，并平衡到等量两组。

    坑（本脚本第一版踩过）：奇数层若一律取 floor(n/2)，层内每店的入选概率就不是 0.5，
    构成差异会变成组间均值差 —— AA 测试会直接把它抓出来（偏差 t=4.75）。
    正确做法：奇数层的取舍随机，再用随机补/剔平衡到目标组大小。
    """
    rng = np.random.default_rng(seed)
    n = len(store_meta)
    target = n // 2
    treated = []
    for _, grp in store_meta.groupby("type"):
        ids = grp.store_nbr.to_numpy().copy()
        rng.shuffle(ids)
        k = len(ids) // 2
        if len(ids) % 2 == 1 and rng.random() < 0.5:
            k += 1
        treated.extend(ids[:k].tolist())
    treated = list(dict.fromkeys(treated))

    if len(treated) > target:
        drop = set(rng.choice(len(treated), len(treated) - target, replace=False).tolist())
        treated = [t for i, t in enumerate(treated) if i not in drop]
    elif len(treated) < target:
        rest = np.array([s for s in store_meta.store_nbr.to_numpy() if s not in set(treated)])
        rng.shuffle(rest)
        treated.extend(rest[: target - len(treated)].tolist())
    return np.array(sorted(treated))


# ---------------------------------------------------------------- S0 数据
def load():
    tr = pd.read_csv(os.path.join(DATA, "train.csv"), parse_dates=["date"], usecols=KEEP)
    stores = pd.read_csv(os.path.join(DATA, "stores.csv"))
    d = tr[(tr.family == FAMILY) & (tr.date.dt.year == YEAR)].copy()
    d["promo"] = (d.onpromotion > 0).astype(int)
    d["y"] = np.log1p(d.sales)
    d = d.sort_values(["store_nbr", "date"]).reset_index(drop=True)
    return tr, stores, d


# ---------------------------------------------------------------- S1 选择偏差诊断
def s1_selection_bias(d: pd.DataFrame, stores: pd.DataFrame):
    st = d.groupby("store_nbr").agg(promo_share=("promo", "mean"),
                                    mean_sales=("sales", "mean"),
                                    zero_share=("sales", lambda s: float((s == 0).mean())))
    st = st.join(stores.set_index("store_nbr")[["type", "cluster"]])
    r_share_sales = float(st.promo_share.corr(st.mean_sales))

    # 错误做法：促销行 vs 非促销行（不控制门店）
    naive = float(d.loc[d.promo == 1, "sales"].mean() / d.loc[d.promo == 0, "sales"].mean() - 1)
    # 门店内对比：每家店自己的"促销日均 / 非促销日均"，再取各店比值中位数
    per_store = d.groupby(["store_nbr", "promo"]).sales.mean().unstack()
    per_store = per_store.dropna()
    per_store = per_store[per_store[0] > 0]
    ratio = per_store[1] / per_store[0]
    within_lift = float(ratio.median() - 1)
    return dict(
        r_promo_share_vs_store_size=round(r_share_sales, 3),
        promo_share_min=round(float(st.promo_share.min()), 3),
        promo_share_med=round(float(st.promo_share.median()), 3),
        promo_share_max=round(float(st.promo_share.max()), 3),
        naive_lift=round(naive, 3),
        within_store_lift=round(within_lift, 3),
        within_ratio_q25=round(float(ratio.quantile(0.25)), 3),
        within_ratio_q75=round(float(ratio.quantile(0.75)), 3),
        n_stores=int(len(per_store)),
    )


# ---------------------------------------------------------------- S2 AA 测试
def s2_aa_test(d: pd.DataFrame, stores: pd.DataFrame, days: int = 14):
    """AA 测试：在"未处理"窗口内随机分流，两组本应无差异。
    窗口选促销率最低的连续 N 天，减少处理异质性对噪声的污染。"""
    daily = d.groupby("date").promo.mean()
    roll = daily.rolling(days).mean().dropna()
    end = roll.idxmin()
    start = end - pd.Timedelta(days=days - 1)
    win = d[(d.date >= start) & (d.date <= end)]

    per = win.groupby("store_nbr")["y"].agg(["mean", "size"])
    per = per[(per["size"] >= days - 3) & (per["mean"] > 0)]
    meta = stores[stores.store_nbr.isin(per.index)].copy()

    pvals, diffs = [], []
    for i in range(N_BOOT_AA):
        treated = strat_split(meta, seed=10_000 + i)
        a = per.loc[per.index.isin(treated), "mean"].to_numpy()
        b = per.loc[~per.index.isin(treated), "mean"].to_numpy()
        pvals.append(welch_p(a, b))
        diffs.append(float(a.mean() - b.mean()))
    pvals = np.array(pvals)
    diffs = np.array(diffs)
    return dict(
        window=f"{start.date()} ~ {end.date()}",
        window_promo_rate=round(float(win.promo.mean()), 4),
        n_trials=N_BOOT_AA,
        n_stores_total=int(len(meta)),
        n_treated=int(len(meta) // 2),
        fpr_05=round(float((pvals < 0.05).mean()), 4),
        fpr_01=round(float((pvals < 0.01).mean()), 4),
        diff_mean=round(float(diffs.mean()), 5),
        diff_sd=round(float(diffs.std(ddof=1)), 5),
        diff_sd_pct=round(float(np.expm1(diffs.std(ddof=1)) * 100), 2),
        diff_p95_abs_pct=round(float(np.expm1(np.quantile(np.abs(diffs), 0.95)) * 100), 2),
    )


# ---------------------------------------------------------------- S3 MDE / 功效
def s3_mde(d: pd.DataFrame):
    """用真实门店级波动算最小可检测效应（两组各 27 店），全部在 log 尺度上做，
    这样 MDE 可以直接读作"相对提升"。"""
    mat = d.pivot_table(index="date", columns="store_nbr", values="y", aggfunc="mean")
    mat = mat.dropna(axis=1, thresh=int(len(mat) * 0.5))
    n_per_group = len(mat.columns) // 2
    sd_daily = float(mat.std(axis=1, ddof=1).mean())      # 同一天跨店标准差（log）

    rows = []
    for days in (7, 14, 21, 28):
        roll = mat.rolling(days, min_periods=days).mean().dropna()
        if roll.empty:
            continue
        sd_window = float(roll.std(axis=1, ddof=1).mean())        # 窗口均值仍有的跨店差异
        sd_naive = sd_daily / np.sqrt(days)                       # 天真假设：独立则缩小 √days
        mde = (Z_A + Z_B) * np.sqrt(2.0 / n_per_group) * sd_window
        mde_naive = (Z_A + Z_B) * np.sqrt(2.0 / n_per_group) * sd_naive
        rows.append(dict(
            days=days,
            sd_window=round(sd_window, 3),
            sd_if_independent=round(sd_naive, 3),
            shrink_deficit=round(sd_window / sd_naive, 2),
            mde_log=round(float(mde), 3),
            mde_rel_pct=round(float(np.expm1(mde) * 100), 2),
            mde_rel_if_independent_pct=round(float(np.expm1(mde_naive) * 100), 2),
        ))
    return dict(sd_daily_log=round(sd_daily, 3), n_per_group=int(n_per_group),
                scale="log1p(sales)", curve=rows)


# ---------------------------------------------------------------- S3b CUPED：用前置期数据降方差
def s3b_cuped(d: pd.DataFrame, days: int = 14, pre_days: int = 28):
    """实战里 MDE 太大时的标准解法之一：拿实验前的同一指标当协变量（CUPED）。
    这里滚动取多个窗口，算调整前后的组间标准差，直接给出 MDE 能降多少。"""
    mat = d.pivot_table(index="date", columns="store_nbr", values="y", aggfunc="mean").sort_index()
    rows = []
    for i in range(pre_days, len(mat) - days, 7):
        pre = mat.iloc[i - pre_days:i].mean()
        post = mat.iloc[i:i + days].mean()
        ok = pre.notna() & post.notna()
        x, y = pre[ok].to_numpy(), post[ok].to_numpy()
        if len(x) < 40 or x.std() == 0:
            continue
        theta = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
        y_adj = y - theta * (x - x.mean())
        rows.append(dict(sd_raw=float(y.std(ddof=1)), sd_adj=float(y_adj.std(ddof=1)),
                         theta=theta, n=int(len(x))))
    r = pd.DataFrame(rows)
    n_per = int(r.n.median()) // 2
    f = (Z_A + Z_B) * np.sqrt(2.0 / n_per)
    mde_raw = float(np.expm1(f * r.sd_raw.median()) * 100)
    mde_adj = float(np.expm1(f * r.sd_adj.median()) * 100)
    return dict(
        n_windows=int(len(r)),
        n_per_group=n_per,
        theta_median=round(float(r.theta.median()), 3),
        sd_raw_median=round(float(r.sd_raw.median()), 4),
        sd_cuped_median=round(float(r.sd_adj.median()), 4),
        variance_cut_pct=round(float((1 - (r.sd_adj.median() / r.sd_raw.median()) ** 2) * 100), 1),
        mde_raw_pct=round(mde_raw, 2),
        mde_cuped_pct=round(mde_adj, 2),
        mde_cut_pct=round(float((1 - mde_adj / mde_raw) * 100), 1),
        note="θ 接近 1 是因为该品类门店销量水平极稳定；换波动更大的指标降幅会小得多",
    )


# ---------------------------------------------------------------- S4 真实效应（准实验）
def s4_effect(d: pd.DataFrame, stores: pd.DataFrame):
    import statsmodels.formula.api as smf

    dd = d.merge(stores[["store_nbr", "type", "cluster"]], on="store_nbr", how="left")
    n_fe = dd.store_nbr.nunique() + dd.date.nunique() - 1

    # (a) 双向固定效应 + 三种标准误
    m = smf.ols("y ~ promo + C(store_nbr) + C(date)", data=dd).fit()
    ci_iid = m.conf_int().loc["promo"].tolist()
    m_cl = smf.ols("y ~ promo + C(store_nbr) + C(date)", data=dd).fit(
        cov_type="cluster", cov_kwds={"groups": dd["store_nbr"]})
    ci_cl = m_cl.conf_int().loc["promo"].tolist()
    beta = float(m.params["promo"])

    # (b) 两阶段：每店单独回归（promo + 星期几 + 线性趋势），再对 54 个 β 做 t 检验
    from scipy import stats as st
    betas = []
    for sid, g in dd.groupby("store_nbr"):
        if g.promo.nunique() < 2 or len(g) < 120:
            continue
        g = g.copy()
        g["dow"] = g.date.dt.dayofweek
        g["t"] = (g.date - g.date.min()).dt.days
        mm = smf.ols("y ~ promo + C(dow) + t", data=g).fit()
        betas.append(float(mm.params["promo"]))
    betas = np.array(betas)
    t2, p2 = st.ttest_1samp(betas, 0.0)
    se2 = float(betas.std(ddof=1) / np.sqrt(len(betas)))

    def rel(ci):
        return [round(float(np.expm1(v) * 100), 2) for v in ci]

    return dict(
        n_obs=int(len(dd)), n_stores_used=int(len(betas)),
        beta_log=round(beta, 4),
        effect_pct=round(float(np.expm1(beta) * 100), 2),
        se_iid=round(float(m.bse["promo"]), 5),
        se_cluster=round(float(m_cl.bse["promo"]), 5),
        se_two_stage=round(se2, 5),
        ci_iid_pct=rel(ci_iid),
        ci_cluster_pct=rel(ci_cl),
        se_ratio_cluster_over_iid=round(float(m_cl.bse["promo"] / m.bse["promo"]), 2),
        ci_width_iid=round(float(ci_iid[1] - ci_iid[0]), 4),
        ci_width_cluster=round(float(ci_cl[1] - ci_cl[0]), 4),
        ci_width_ratio=round(float((ci_cl[1] - ci_cl[0]) / (ci_iid[1] - ci_iid[0])), 2),
        two_stage_t=round(float(t2), 2),
        two_stage_p=round(float(p2), 6),
        two_stage_effect_pct=round(float(np.expm1(float(betas.mean())) * 100), 2),
    )


# ---------------------------------------------------------------- S5 安慰剂：假阳性率
def s5_placebo(d: pd.DataFrame):
    """安慰剂：把每家店的整条促销序列随机换给另一家店（保留块结构与星期偏好，
    只切断"这家店的促销"和"这家店的销量"的对应关系）。
    处理效应真实为 0，但门店内的观测相关结构完整保留 —— 正好检验两种标准误的假阳性率。"""
    dd = d.sort_values(["date", "store_nbr"]).reset_index(drop=True)
    y = dd.y.to_numpy()
    g1 = dd.store_nbr.to_numpy()
    g2 = dd.date.to_numpy()
    n_fe = dd.store_nbr.nunique() + dd.date.nunique() - 1
    blocks = [(g.index.to_numpy(), g.promo.to_numpy().astype(float))
              for _, g in dd.groupby("store_nbr")]

    row = []
    for b in range(N_BOOT_PLACEBO):
        x = np.zeros(len(dd), dtype=float)
        perm = RNG.permutation(len(blocks))
        for (idx, _), src in zip(blocks, perm):
            vals = blocks[src][1]
            x[idx] = vals[: len(idx)] if len(vals) >= len(idx) else np.resize(vals, len(idx))
        yw, xw = twoway_demean(y, x, g1, g2)
        beta, se_i, se_c = ols_with_se(yw, xw, g1, n_fe)
        if np.isnan(beta):
            continue
        row.append(dict(beta=beta, t_iid=beta / se_i, t_cl=beta / se_c))
    r = pd.DataFrame(row)
    return dict(
        n_trials=int(len(r)),
        fpr_iid=round(float((r.t_iid.abs() > Z_A).mean()), 3),
        fpr_cluster=round(float((r.t_cl.abs() > Z_A).mean()), 3),
        mean_abs_t_iid=round(float(r.t_iid.abs().mean()), 2),
        mean_abs_t_cluster=round(float(r.t_cl.abs().mean()), 2),
        beta_mean=round(float(r.beta.mean()), 5),
        beta_sd=round(float(r.beta.std(ddof=1)), 5),
        note="安慰剂下真实效应为 0；行级 SE 的假阳性率应明显高于名义 5%",
    )


# ---------------------------------------------------------------- S6 护栏指标
def s6_guardrail(tr: pd.DataFrame, d: pd.DataFrame, stores: pd.DataFrame):
    """护栏：主品类促销时，同店同日其他品类总销量是否被挤压。
    注意构造：先求和再取 log（而不是对 log 求和），否则系数无法解释为百分比。"""
    sub = tr[(tr.date.dt.year == YEAR) & (tr.family != FAMILY)]
    guard = (sub.groupby(["store_nbr", "date"], as_index=False).sales.sum()
             .rename(columns={"sales": "other_sales"}))
    guard["y_other"] = np.log1p(guard.other_sales)
    flag = d[["store_nbr", "date", "promo"]]
    g = guard.merge(flag, on=["store_nbr", "date"], how="inner")

    yw, xw = twoway_demean(g.y_other.to_numpy(), g.promo.to_numpy().astype(float),
                           g.store_nbr.to_numpy(), g.date.to_numpy())
    n_fe = g.store_nbr.nunique() + g.date.nunique() - 1
    beta, se_i, se_c = ols_with_se(yw, xw, g.store_nbr.to_numpy(), n_fe)
    return dict(
        guard_metric="其他品类总销量 log1p(先求和再取log)",
        beta_log=round(float(beta), 4),
        effect_pct=round(float(np.expm1(beta) * 100), 2),
        se_cluster=round(float(se_c), 5),
        t_cluster=round(float(beta / se_c), 2),
        significant=bool(abs(beta / se_c) > Z_A),
        n_obs=int(len(g)),
        note="若显著为负 = 品类间相互挤压，主指标涨了但门店总盘没涨",
    )


# ---------------------------------------------------------------- main
def main():
    print("[S0] 载入数据 ...")
    tr, stores, d = load()
    print(f"      {FAMILY} {YEAR}: {len(d):,} 行 / {d.store_nbr.nunique()} 店 / {d.date.nunique()} 天"
          f" / 促销率 {d.promo.mean():.3f}")

    print("[S1] 选择偏差诊断 ...")
    r1 = s1_selection_bias(d, stores)
    print(f"      门店促销占比 vs 门店规模 r = {r1['r_promo_share_vs_store_size']}"
          f" | 直接对比 {r1['naive_lift']*100:+.1f}% vs 门店内对比 {r1['within_store_lift']*100:+.1f}%")

    print(f"[S2] AA 测试（{N_BOOT_AA} 次分层随机分流）...")
    r2 = s2_aa_test(d, stores)
    print(f"      窗口 {r2['window']}（促销率 {r2['window_promo_rate']}）")
    print(f"      假阳性率 p<0.05: {r2['fpr_05']*100:.1f}%  | 组间差均值 {r2['diff_mean']:+.5f}"
          f" | 组间差天然波动 SD ≈ {r2['diff_sd_pct']:.1f}%")

    print("[S3] MDE / 功效分析 ...")
    r3 = s3_mde(d)
    for row in r3["curve"]:
        print(f"      {row['days']:>2d} 天: MDE {row['mde_rel_pct']:5.2f}%"
              f"（天真假设 {row['mde_rel_if_independent_pct']:5.2f}%，缩减不足 {row['shrink_deficit']}×）")

    print("[S3b] CUPED 协变量调整 ...")
    r3b = s3b_cuped(d)
    print(f"      前置期相关 θ={r3b['theta_median']} | SD {r3b['sd_raw_median']} → {r3b['sd_cuped_median']}"
          f"（方差降 {r3b['variance_cut_pct']}%）| MDE {r3b['mde_raw_pct']}% → {r3b['mde_cuped_pct']}%")

    print("[S4] 真实效应（双向固定效应）...")
    r4 = s4_effect(d, stores)
    print(f"      效应 {r4['effect_pct']:+.2f}%  | SE iid {r4['se_iid']:.5f} → 聚类 {r4['se_cluster']:.5f}"
          f"（放大 {r4['se_ratio_cluster_over_iid']}×）")

    print(f"[S5] 安慰剂检验（{N_BOOT_PLACEBO} 次）...")
    r5 = s5_placebo(d)
    print(f"      假阳性率 行级 {r5['fpr_iid']*100:.1f}% vs 聚类 {r5['fpr_cluster']*100:.1f}%")

    print("[S6] 护栏指标 ...")
    r6 = s6_guardrail(tr, d, stores)
    print(f"      其他品类 {r6['effect_pct']:+.2f}% (t={r6['t_cluster']}, 显著={r6['significant']})")

    out = dict(meta=dict(family=FAMILY, year=YEAR, data_rows=int(len(d)),
                         stores=int(d.store_nbr.nunique()), days=int(d.date.nunique()),
                         promo_rate=round(float(d.promo.mean()), 3),
                         boundary="离线复现，非线上随机实验；真实促销按门店规模分配"),
               S1_selection_bias=r1, S2_aa_test=r2, S3_mde=r3, S3b_cuped=r3b,
               S4_effect=r4, S5_placebo=r5, S6_guardrail=r6)
    with open(os.path.join(OUT, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] 结果已写入 {OUT}/result.json")
    return out


if __name__ == "__main__":
    main()
