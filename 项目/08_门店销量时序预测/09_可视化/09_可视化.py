"""阶段 9 · 可视化（预测效果展示）

表格承载精确数字，但回答不了「预测长什么样」和「误差结构在哪」。
本脚本把 out/ 下既有产物画成 8 张图，**不重新训练、不改任何指标**，保证图与表同源。

  fig1 日总量 实际 vs 预测（含区间）   fig5 单序列 90 天历史 + 16 天预测
  fig2 逐日误差率按星期着色            fig6 区间名义覆盖率 vs 实得覆盖率
  fig3 同一模型四个层级的 WAPE         fig7 九个滚动窗口的 WAPE 差
  fig4 分品类 WAPE × 误差贡献          fig8 备货水平：缺货 vs 过量

用法：python 09_可视化.py（依赖 04/05/06c/07 的产物已存在）
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, FIG, HORIZON, CLOSED_DAYS, N_STARTS
import data as D
import metrics as M
import features as F

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter


FIG.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 全局样式
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "figure.dpi": 130,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.edgecolor": "#B8BFC7",
    "axes.linewidth": 0.8,
    "axes.labelcolor": "#2B2F36",
    "text.color": "#22262B",
    "xtick.color": "#4A5057",
    "ytick.color": "#4A5057",
    "axes.grid": True,
    "grid.color": "#E6E9ED",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

INK = "#22262B"       # 主文字
MUTED = "#6B7280"     # 次要文字
ACTUAL = "#1F2937"    # 实际值（近黑）
PRED = "#1D6FE0"      # 预测（蓝）
WARN = "#C2410C"      # 需要警示（周末 / 长尾 / 失败案例）
OK = "#0F766E"        # 正向
BAND80 = "#BFD7F5"
BAND90 = "#E3EEFB"
GRID = "#E6E9ED"

_WD = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


def save(fig, name, title):
    path = FIG / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] {name}  —— {title}")
    return path


def stamp(ax, main, sub=None, pad=28, fs=12.3):
    """统一标题 + 副标题：主标题 pad 留出 28pt，副标题贴在图上方，避免两者叠在一起
    （首版 pad=10、副标题 y=1.02 直接压在主标题上，2026-10-30 修正）。"""
    ax.set_title(main, fontsize=fs, fontweight="bold", loc="left", pad=pad, color=INK)
    if sub:
        ax.text(0, 1.008, sub, transform=ax.transAxes, fontsize=8.6,
                color=MUTED, va="bottom", ha="left")


def thousands(x, _=None):
    return f"{x:,.0f}"


def _load(name, **kw):
    p = OUT / name
    assert p.exists(), f"缺少产物 {name}，请先运行对应脚本"
    return pd.read_csv(p, **kw)


META = json.loads((OUT / "04c_pred_meta.json").read_text(encoding="utf-8"))
det = _load("04c_预测明细.csv", parse_dates=["date"])
qd = _load("07a_分位数预测.csv", parse_dates=["date"])

# 对齐校验：图上画的必须是和表里评的同一批行
assert len(det) == len(qd) == META["n_rows"], "04c/07a 行数不一致，先重跑 04c 与 07a"
assert det["date"].min() == qd["date"].min() and det["date"].max() == qd["date"].max(), \
    "04c/07a 评估窗不一致"
print(f"评估窗 {META['ev_start']} ~ {META['ev_end']}｜{len(det):,} 行｜模型 {META['model']}")

DAY = det.groupby("date").agg(y=("y", "sum"), p=("pred", "sum"))
DAY["err"] = (DAY["p"] - DAY["y"]) / DAY["y"]
DAY["wd"] = DAY.index.weekday

# 行级指标现场算，不写死（与 04c 报告同源）
ROW_WAPE = float(np.abs(det["pred"] - det["y"]).sum() / det["y"].sum())
ROW_BIAS = float((det["pred"] - det["y"]).sum() / det["y"].sum())

qday = qd.groupby("date").agg(q10=("q10", "sum"), q90=("q90", "sum"),
                              q05=("q05", "sum"), q95=("q95", "sum"), q50=("q50", "sum"))

T = pd.Timestamp(META["T"])


# ================================================================ fig1 主图
def fig1_daily_total():
    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    x = np.arange(len(DAY))
    xl = [d.strftime("%m-%d") + f"\n{_WD[w]}" for d, w in zip(DAY.index, DAY["wd"])]

    ax.fill_between(x, qday["q05"] / 1e3, qday["q95"] / 1e3, color=BAND90,
                    label="90% 区间（q05–q95，逐序列上下界相加）", zorder=1)
    ax.fill_between(x, qday["q10"] / 1e3, qday["q90"] / 1e3, color=BAND80,
                    label="80% 区间（q10–q90，同上）", zorder=2)
    ax.plot(x, DAY["y"] / 1e3, "-o", color=ACTUAL, lw=2.2, ms=4.2, label="实际日总量", zorder=5)
    ax.plot(x, DAY["p"] / 1e3, "--s", color=PRED, lw=1.9, ms=3.6, label="模型预测（tweedie）", zorder=4)

    for i, (r, e) in enumerate(zip(DAY["y"], DAY["err"])):
        if abs(e) >= 0.10:
            ax.annotate(f"{e:+.0%}", (i, r / 1e3), textcoords="offset points",
                        xytext=(0, -18 if e < 0 else 12), ha="center",
                        fontsize=8.5, color=WARN, fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=7.8)
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.set_ylabel("日销量（千件）", fontsize=9.5)
    ax.set_ylim(560, 1360)

    allin = ((DAY["y"] >= qday["q10"]) & (DAY["y"] <= qday["q90"])).mean()
    stamp(ax, "16 天日总量：星期形态抓得住，水平整体偏高",
          f"预测起点 T = {T.date()}｜评估窗 {META['ev_start']} ~ {META['ev_end']}"
          f"｜行级 WAPE {ROW_WAPE:.1%}、BIAS {ROW_BIAS:+.1%}"
          f"｜实际日总量 {allin:.0%} 落在 80% 带内（逐序列区间相加 → 带子必然过宽）")
    ax.legend(loc="upper left", ncol=2, fontsize=8.4)
    return save(fig, "fig1_日总量_实际vs预测.png", "主图：16 天日总量与区间")


# ================================================================ fig2 星期驱动
def fig2_error_by_weekday():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    x = np.arange(len(DAY))
    cols = [WARN if w >= 5 else "#94A3B8" for w in DAY["wd"]]
    ax.bar(x, DAY["err"] * 100, color=cols, width=0.62, zorder=3)
    ax.axhline(0, color=INK, lw=0.9)
    ax.axhline(DAY["err"].mean() * 100, color=PRED, ls="--", lw=1.3,
               label=f"16 天平均 {DAY['err'].mean():+.1%}")
    ax.set_xticks(x); ax.set_xticklabels([d.strftime("%m-%d") for d in DAY.index], fontsize=7.6, rotation=45)
    ax.set_ylabel("误差率 (预测−实际)/实际 (%)", fontsize=9)
    ax.set_title("逐日误差率：深色为周六日", fontsize=11.5, fontweight="bold", loc="left")
    ax.legend(fontsize=8.5, loc="upper left")

    # 右：按星期几汇总 16 天（每天只有一个观测，所以是点 + 均值线）
    ax2 = axes[1]
    for w in range(7):
        sub = DAY[DAY["wd"] == w]
        ax2.scatter([w] * len(sub), sub["err"] * 100, s=42,
                    color=WARN if w >= 5 else "#94A3B8", zorder=3, edgecolor="white", linewidth=0.8)
        if len(sub):
            ax2.hlines(sub["err"].mean() * 100, w - 0.32, w + 0.32,
                       color=INK, lw=2.2, zorder=4)
    ax2.axhline(0, color=INK, lw=0.9)
    ax2.set_xticks(range(7)); ax2.set_xticklabels(_WD, fontsize=8.2)
    wk = DAY[DAY["wd"] >= 5]["err"].mean() * 100
    wd_ = DAY[DAY["wd"] < 5]["err"].mean() * 100
    ax2.set_ylabel("误差率 (%)", fontsize=9)
    ax2.set_title(f"周末 {wk:+.1f}% vs 工作日 {wd_:+.1f}%", fontsize=11.5, fontweight="bold", loc="left")
    fig.tight_layout()
    return save(fig, "fig2_逐日误差_星期驱动.png", "误差由星期驱动，与提前期无关")


# ================================================================ fig3 层级
def fig3_levels():
    lvl = _load("05b_层级WAPE.csv")
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    y = np.arange(len(lvl))[::-1]
    vals = lvl["WAPE"].values * 100
    bars = ax.barh(y, vals, height=0.52, color=[WARN, "#E08A3C", "#4F8FD8", OK], zorder=3)
    for yi, v, n in zip(y, vals, lvl["样本数"]):
        ax.text(v + 0.22, yi, f"{v:.2f}%", va="center", fontsize=10.5, fontweight="bold", color=INK)
        ax.text(v + 2.3, yi, f"n = {int(n):,}", va="center", fontsize=8.4, color=MUTED)
    ax.set_yticks(y); ax.set_yticklabels(lvl["聚合层级"], fontsize=9)
    ax.set_xlim(0, 20)
    ax.set_xlabel("WAPE (%)", fontsize=9.5)
    stamp(ax, "同一个模型、同一批预测，四个聚合层级四种误差率",
          "下降不是「更准」，是正负误差在求和时相互抵消——汇报必须带层级")
    ax.annotate("", xy=(vals[-1] + 0.25, y[-1]), xytext=(vals[0] + 0.25, y[-1]),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.1,
                                connectionstyle="arc3,rad=0.25"))
    return save(fig, "fig3_四个层级WAPE.png",
                f"聚合抵消：{vals[0]:.2f}% → {vals[-1]:.2f}%")


# ================================================================ fig4 WAPE vs 误差贡献
def fig4_family_scatter():
    d = _load("05b_分品类指标.csv")
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    size = 40 + 1400 * d["误差贡献"]
    col = np.where(d["销量占比"] >= 0.01, "#4F8FD8", "#C7CDD6")
    ax.scatter(d["销量占比"] * 100, d["WAPE"] * 100, s=size, c=col,
               alpha=0.85, edgecolor="white", linewidth=0.9, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("销量占比 (%，对数轴)", fontsize=9.5)
    ax.set_ylabel("WAPE (%，对数轴)", fontsize=9.5)
    ax.set_xticks([0.0001, 0.001, 0.01, 0.1, 1, 10, 100])
    ax.set_xticklabels(["0.0001", "0.001", "0.01", "0.1", "1", "10", "100"])
    ax.set_yticks([1, 3, 10, 30, 100, 300, 1000])
    ax.set_yticklabels(["1", "3", "10", "30", "100", "300", "1000"])

    # 轴界必须留出 BOOKS 的位置：它是标题举的例子，被裁到画布外就白讲了
    # 注意横轴画的是「占比 × 100」，轴界也要按同一单位算（首版误用原始比例，把点全裁掉了）
    _xs = d["销量占比"] * 100
    ax.set_xlim(_xs.min() * 0.45, _xs.max() * 3.4)
    ax.set_ylim(1.6, 1600)

    def mark(fam, dx, dy, txt):
        r = d[d["family"] == fam]
        if not len(r):
            return
        r = r.iloc[0]
        ax.scatter([r["销量占比"] * 100], [r["WAPE"] * 100], s=95, facecolor="none",
                   edgecolor=WARN, linewidth=1.8, zorder=6)
        ax.annotate(txt, (r["销量占比"] * 100, r["WAPE"] * 100), textcoords="offset points",
                    xytext=(dx, dy), fontsize=8.3, color=WARN, fontweight="bold",
                    ha="left" if dx > 0 else "right",
                    arrowprops=dict(arrowstyle="-", color=WARN, lw=0.8,
                                    shrinkA=2, shrinkB=7) if abs(dx) >= 20 else None)

    _b = d[d["family"] == "BOOKS"].iloc[0]
    mark("BOOKS", 24, 2, f"只卖 9 件 → WAPE {_b['WAPE']:.0%}")
    # 图注数字一律从 05b 分品类表取（写死会随口径变化静默过期）
    _sch = d[d["family"] == "SCHOOL AND OFFICE SUPPLIES"].iloc[0]
    mark("SCHOOL AND OFFICE SUPPLIES", 20, 8,
         f"返校季被低估 {abs(_sch['BIAS']):.0%}，误差贡献第 {int(_sch['误差贡献排名'])}")
    _cln = d[d["family"] == "CLEANING"].iloc[0]
    mark("CLEANING", 16, 14, f"误差贡献第 {int(_cln['误差贡献排名'])}")
    # 这一条的参考点在右下角，用偏移量放标签必然压到旁边的点，改锚在右下空白区
    _g = d[d["family"] == "GROCERY I"].iloc[0]
    ax.scatter([_g["销量占比"] * 100], [_g["WAPE"] * 100], s=95, facecolor="none",
               edgecolor=WARN, linewidth=1.8, zorder=6)
    ax.annotate(f"销量 {_g['销量占比']:.0%}，WAPE 只有 {_g['WAPE']:.0%}",
                (_g["销量占比"] * 100, _g["WAPE"] * 100),
                xytext=(0.985, 0.055), textcoords="axes fraction", ha="right", va="bottom",
                fontsize=8.3, color=WARN, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=WARN, lw=0.8, shrinkA=3, shrinkB=7,
                                connectionstyle="arc3,rad=0.18"))
    ax.set_title("圆点越大 = 误差贡献越大：WAPE 排出的「最难品类」几乎不是误差大户",
                 fontsize=12.2, fontweight="bold", loc="left", pad=28, color=INK)
    from scipy.stats import spearmanr
    rho, pv = spearmanr(d["WAPE"], d["绝对误差"])
    p_txt = "< 0.001" if pv < 0.001 else f"= {pv:.3f}"
    ax.text(0, 1.008, f"ρ(WAPE, 绝对误差) {rho:+.3f}（p {p_txt}，品类级 n = {len(d)}）"
                     "　→ 按 WAPE 挑改进对象会挑到只卖 9 件的 BOOKS",
            transform=ax.transAxes, fontsize=8.6, color=MUTED, va="bottom")
    ax.scatter([], [], s=40, c="#4F8FD8", label="销量占比 ≥ 1%")
    ax.scatter([], [], s=40, c="#C7CDD6", label="销量占比 < 1%")
    ax.legend(fontsize=8.4, loc="lower left", labelspacing=0.5)
    return save(fig, "fig4_分品类_WAPE与误差贡献.png", "WAPE 排序 ≠ 误差大户")


# ================================================================ fig5 单序列
def fig5_single_series():
    tr = D.load_raw("train")
    tr["date"] = pd.to_datetime(tr["date"])
    # 选训练期销量最大的 (门店, 品类)，作为「主序列」的代表
    top = (tr[tr.date <= T].groupby(["store_nbr", "family"]).sales.sum()
           .sort_values(ascending=False))
    store, fam = top.index[0]
    print(f"    单序列示例：store {store} × {fam}（训练期累计 {top.iloc[0]:,.0f} 件）")

    h = tr[(tr.store_nbr == store) & (tr.family == fam)].set_index("date").sales
    h = h.reindex(pd.date_range(h.index.min(), h.index.max(), freq="D"), fill_value=0.0)
    hist = h.loc[T - pd.Timedelta(days=60): T]

    sub = det[(det.store_nbr == store) & (det.family == fam)].set_index("date").sort_index()
    subq = qd[(qd.store_nbr == store) & (qd.family == fam)].set_index("date").sort_index()

    fig, ax = plt.subplots(figsize=(10.2, 4.3))
    ax.plot(hist.index, hist.values, "-", color=ACTUAL, lw=1.7, label="历史销量（训练期内 60 天）")
    ax.plot(sub.index, sub["y"].values, "-o", color=ACTUAL, lw=2.0, ms=4.0,
            label="评估窗实际", zorder=4)
    ax.fill_between(subq.index, subq["q05"], subq["q95"], color=BAND90, label="90% 区间")
    ax.fill_between(subq.index, subq["q10"], subq["q90"], color=BAND80, label="80% 区间")
    ax.plot(sub.index, sub["pred"].values, "--s", color=PRED, lw=2.0, ms=4.0,
            label="模型预测", zorder=5)
    ax.plot(subq.index, subq["q50"].values, ":", color="#8B5CF6", lw=1.4, label="q50 中位预测")

    ax.axvline(T, color=MUTED, ls="--", lw=1.1)
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.set_ylabel("日销量（件）", fontsize=9.5)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.10)
    ax.annotate(" 预测起点 T", (T, ax.get_ylim()[1] * 0.93), fontsize=8.6, color=MUTED)
    stamp(ax, f"单序列视角：店 {store} × {fam}",
          "区间随点预测的水平一起上移——模型把「水平偏高」和「不确定性」一起带进了区间")
    ax.legend(fontsize=8.2, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), columnspacing=1.2, handlelength=1.6)
    fig.autofmt_xdate()
    return save(fig, "fig5_单序列_历史与预测.png", "单序列：历史 + 16 天预测与区间")


# ================================================================ fig6 区间校准
def fig6_interval_calibration():
    # 五个分位数只够算两个中心区间：q10–q90（名义 80%）、q05–q95（名义 90%）
    pairs = [(0.10, 0.90, 0.80), (0.05, 0.95, 0.90)]
    y = qd["y"].values
    rows = []
    for lo, hi, nm in pairs:
        lo_v, hi_v = qd[f"q{int(lo*100):02d}"].values, qd[f"q{int(hi*100):02d}"].values
        nz = y > 0
        rows.append({"名义": nm,
                     "行级": float(np.mean((y >= lo_v) & (y <= hi_v))),
                     "有销量行": float(np.mean((y[nz] >= lo_v[nz]) & (y[nz] <= hi_v[nz]))),
                     "零销量行": float(np.mean((y[~nz] >= lo_v[~nz]) & (y[~nz] <= hi_v[~nz])))})
    r = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"width_ratios": [1, 1.05]})
    ax = axes[0]
    w = 0.26
    idx = np.arange(2)
    for k, (col_name, c, lb) in enumerate([("行级", "#4F8FD8", f"行级（全部 {len(det):,} 格）"),
                                           ("有销量行", OK, "有销量行"),
                                           ("零销量行", "#B7BFCA", "零销量行")]):
        ax.bar(idx + (k - 1) * w, r[col_name].values * 100, width=w, color=c, label=lb, zorder=3)
        for xi, v in zip(idx + (k - 1) * w, r[col_name].values * 100):
            ax.text(xi, v + 1.0, f"{v:.1f}", ha="center", fontsize=8.4, color=INK)
    ax.axhline(80, color=WARN, ls="--", lw=1.2, zorder=4, label="名义 80%")
    ax.axhline(90, color=WARN, ls=":", lw=1.2, zorder=4, label="名义 90%")
    ax.set_xticks(idx); ax.set_xticklabels(["80% 区间", "90% 区间"], fontsize=9.5)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 112)
    ax.set_ylabel("实得覆盖率 (%)", fontsize=9.5)
    ax.set_title("区间覆盖率：零销量行把行级数字抬上去", fontsize=11.5,
                 fontweight="bold", loc="left", pad=10)
    ax.legend(fontsize=8.2, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              columnspacing=1.1, handlelength=1.6)

    ax2 = axes[1]
    width = (qd["q90"] - qd["q10"]).values
    level = qd["pred_point"].values
    m = level > 0
    ax2.scatter(level[m], width[m] / level[m], s=4, alpha=0.12, color="#4F8FD8",
                edgecolor="none", zorder=3)
    # 分箱取中位而不是均值：比值右偏，均值会被少数大值带走
    bins = np.quantile(level[m], np.linspace(0, 1, 21))
    mid, med = [], []
    for i in range(len(bins) - 1):
        sel = m & (level >= bins[i]) & (level <= bins[i + 1])
        # 中位水平 < 1 件的箱子不画：那一档 q10/q90 大量被截为 0，比值失真
        if sel.sum() > 50 and np.median(level[sel]) >= 1.0:
            mid.append(np.median(level[sel])); med.append(np.median(width[sel] / level[sel]))
    ax2.axvspan(level[m].min(), 1.0, color="#F3F4F6", zorder=0)
    ax2.plot(mid, med, "-o", color=WARN, lw=2.0, ms=4.5, label="分箱中位（20 等分）", zorder=5)
    ax2.set_xscale("log")
    ax2.set_ylim(0, 5)
    ax2.text(0.03, 0.95, "量级 < 1 件：q10 / q90 多被截为 0，\n此区间的比值不可信",
             transform=ax2.transAxes, fontsize=7.8, color=MUTED, va="top")
    ax2.set_xlabel("点预测水平（件，对数轴）", fontsize=9.5)
    ax2.set_ylabel("区间相对宽度 = (q90−q10)/点预测", fontsize=9.5)
    ax2.set_title("量级越大，区间相对越窄", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax2.legend(fontsize=8.4, loc="upper right")
    fig.tight_layout()
    return save(fig, "fig6_区间覆盖率与宽度.png", "区间校准：有销量行覆盖不足")


# ================================================================ fig7 滚动窗口
def fig7_rolling():
    rb = _load("06c_滚动窗口稳健性.csv")
    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    x = np.arange(len(rb))
    d = rb["WAPE 差"].values * 100
    col = [OK if v < 0 else WARN for v in d]
    ax.bar(x, d, color=col, width=0.58, zorder=3)
    ax.axhline(0, color=INK, lw=1.0)
    ax.axhline(d.mean(), color=PRED, ls="--", lw=1.4,
               label=f"九窗口平均 {d.mean():+.3f}pp")
    for xi, v in zip(x, d):
        ax.text(xi, v + (0.07 if v >= 0 else -0.13), f"{v:+.2f}", ha="center",
                fontsize=8.2, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"back={b}\n{s[5:]}~{e[5:]}" for b, s, e in
                        zip(rb["back"], rb["评估窗"].str.split(" ~ ").str[0],
                            rb["评估窗"].str.split(" ~ ").str[1])], fontsize=7.6)
    ax.set_ylabel("WAPE 差 (E1 − E0, pp)", fontsize=9.5)
    ax.set_ylim(min(d.min() - 0.55, -1.3), max(d.max() + 0.45, 1.0))
    _w = int((d < 0).sum())
    ax.set_title(f"周期日历在九个窗口上的效果：{_w} 胜 {len(d) - _w} 负，"
                 f"平均 {d.mean():+.2f}pp",
                 fontsize=12.2, fontweight="bold", loc="left", pad=28, color=INK)
    _tp = float(__import__("scipy.stats", fromlist=["ttest_rel"]).ttest_rel(
        rb["E0 WAPE"], rb["E1 WAPE"]).pvalue)
    ax.text(0, 1.008, f"默认窗（back=0）的 {d[0]:+.2f}pp 只是九个窗口里的一个 → "
            f"单窗不能当结论（配对 t 检验 p = {_tp:.3f}）",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    ax.legend(fontsize=8.6, loc="lower left")
    return save(fig, "fig7_滚动九窗口_WAPE差.png", "滚动检验：单窗改善是噪声")


# ================================================================ fig8 备货
def fig8_stocking():
    y = qd["y"].values
    levels = [("pred_point", "点预测\n（成本最优）"), ("q50", "q50 中位"),
              ("q90", "q90 保守"), ("q95", "q95 极保守")]
    short = [np.maximum(y - qd[k].values, 0).sum() / y.sum() * 100 for k, _ in levels]
    over = [np.maximum(qd[k].values - y, 0).sum() / y.sum() * 100 for k, _ in levels]
    cell = [np.mean(y > qd[k].values) * 100 for k, _ in levels]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    x = np.arange(len(levels))
    ax.bar(x - 0.19, short, width=0.36, color=WARN, label="缺货暴露（件数口径）", zorder=3)
    ax.bar(x + 0.19, over, width=0.36, color="#4F8FD8", label="过量备货（件数口径）", zorder=3)
    for xi, v in zip(x - 0.19, short):
        ax.text(xi, v + 0.7, f"{v:.1f}%", ha="center", fontsize=8.8, color=WARN, fontweight="bold")
    for xi, v in zip(x + 0.19, over):
        ax.text(xi, v + 0.7, f"{v:.1f}%", ha="center", fontsize=8.8, color="#1D4ED8")
    ax.set_xticks(x); ax.set_xticklabels([lb for _, lb in levels], fontsize=9.2)
    ax.set_ylabel("占评估窗实际销量的比例 (%)", fontsize=9.2)
    ax.set_title("备货水平选择：缺货与积压的权衡", fontsize=11.5, fontweight="bold", loc="left")
    ax.legend(fontsize=8.4)

    ax2 = axes[1]
    ax2.plot(x, cell, "-o", color=INK, lw=2.0, ms=7, zorder=4)
    for xi, v in zip(x, cell):
        ax2.annotate(f"{v:.1f}%", (xi, v), textcoords="offset points", xytext=(0, 11),
                     ha="center", fontsize=10, fontweight="bold")
    ax2.axhline(50, color=MUTED, ls="--", lw=1.1)
    ax2.text(0.02, 51.0, "若 q50 是理想条件中位数，这里应为 50%", fontsize=8.2, color=MUTED, va="bottom")
    ax2.set_xticks(x); ax2.set_xticklabels([lb for _, lb in levels], fontsize=9.2)
    ax2.set_ylim(0, max(cell) * 1.55)
    ax2.set_ylabel("备货不足的格子占比 (%)", fontsize=9.2)
    ax2.set_title("换格子口径：q50 实际偏保守", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    fig.tight_layout()
    return save(fig, "fig8_备货水平_缺货与过量.png", "业务落点：点预测成本最低，分位数是买服务水平")


if __name__ == "__main__":
    print(f"输出目录 {FIG}")
    made = [fig1_daily_total(), fig2_error_by_weekday(), fig3_levels(), fig4_family_scatter(),
            fig5_single_series(), fig6_interval_calibration(), fig7_rolling(), fig8_stocking()]
    print(f"\n[OK] 共 {len(made)} 张图 → {FIG}")
