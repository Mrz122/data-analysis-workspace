# -*- coding: utf-8 -*-
"""s6 · 图表：把评估与分层结果落成 7 张图（中文标签，微软雅黑）。"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from metrics import topk_table  # noqa: E402
from paths import DATA, FIG, MAIN_WINDOW, OUT  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
C_MAIN, C_RULE, C_GREY = "#2F6FB2", "#D9822B", "#9AA5B1"


def load_json(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as fh:
        return json.load(fh)


def fig_decile(res):
    d = res["main_W10"]["deciles"]
    base = res["main_W10"]["topk"]["base_rate"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = [r["decile"] for r in d]
    y = [r["pos_rate"] * 100 for r in d]
    ax.bar(x, y, color=C_MAIN, width=0.62)
    ax.axhline(base * 100, color=C_RULE, ls="--", lw=1.2, label=f"总体复购率 {base*100:.2f}%")
    for xi, yi, r in zip(x, y, d):
        ax.text(xi, yi + 0.4, f"{yi:.1f}%", ha="center", fontsize=8)
    ax.set_xlabel("模型分档（1 = 分数最高）")
    ax.set_ylabel("实际复购率（%）")
    first_lift = d[0]["pos_rate"] / base if base > 0 else 0
    ax.set_title(f"复购率的分数单调性：首档为总体的 {first_lift:.1f} 倍", fontsize=11)
    ax.set_xticks(x)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "01_分数分档复购率.png"))
    plt.close(fig)


def fig_alloc(res):
    a = res["allocation"]
    tags = list(a.keys())
    vals = [a[t]["per_1000_repurchase"] for t in tags]
    labels = ["模型全局排序", "频次+近期规则", "RFM 优先分配"]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    bars = ax.bar(labels, vals, color=[C_MAIN, C_GREY, C_RULE], width=0.55)
    for b, v, t in zip(bars, vals, tags):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v} 人", ha="center", fontsize=10)
        ax.text(b.get_x() + b.get_width() / 2, v / 2, f"捕获 {a[t]['capture']*100:.1f}%", ha="center",
                color="white", fontsize=9)
    ax.set_ylabel("每 1,000 次触达换来的复购人数")
    ax.set_title("同样 10% 触达预算下的三种分配方式（W_10）", fontsize=11)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "02_触达预算分配效率.png"))
    plt.close(fig)


def fig_lorenz():
    df = pd.read_parquet(os.path.join(DATA, f"feat_{MAIN_WINDOW}.parquet"), columns=["seller_id", "label"])
    s = df.groupby("seller_id")["label"].agg(["size", "sum"]).sort_values("size", ascending=False)
    cum_cand = np.cumsum(s["size"].to_numpy()) / s["size"].sum()
    cum_pos = np.cumsum(s["sum"].to_numpy()) / s["sum"].sum()
    xs = np.arange(1, len(s) + 1) / len(s)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(xs * 100, cum_cand * 100, color=C_GREY, lw=1.6, label="候选样本（用户×商家）累计占比")
    ax.plot(xs * 100, cum_pos * 100, color=C_MAIN, lw=2.0, label="复购正例累计占比")
    ax.plot([0, 100], [0, 100], color="#CBD2D9", ls=":", lw=1)
    ax.axvline(100 * 100 / len(s), color=C_RULE, ls="--", lw=1)
    top100_share = s["sum"].iloc[:100].sum() / s["sum"].sum() * 100
    top100_frac = 100 / len(s) * 100
    ax.annotate(f"前 100 家商家（{top100_frac:.1f}%）\n贡献 {top100_share:.1f}% 正例",
                xy=(top100_frac, top100_share), xytext=(12, 62),
                fontsize=9, color=C_RULE,
                arrowprops=dict(arrowstyle="->", color=C_RULE, lw=1))
    ax.set_xlabel("商家累计占比（%，按候选量降序）")
    ax.set_ylabel("累计占比（%）")
    ax.set_title("复购正例在商家维度高度集中", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "03_商家集中度.png"))
    plt.close(fig)


def fig_importance(res):
    imp = res["main_W10"]["importance_top15"]
    items = list(imp.items())[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.barh([k for k, _ in items], [v for _, v in items], color=C_MAIN, height=0.68)
    ax.set_xlabel("增益重要性（gain）")
    ax.set_title("特征重要性 Top15：商家复购基线与关系深度主导", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "04_特征重要性.png"))
    plt.close(fig)


def fig_windows(res):
    names = ["W_08（501-731）", "W_09（501-831）", "W_10（501-930）"]
    aucs = [res["rolling"]["W_08"]["oof_auc"], res["rolling"]["W_09"]["oof_auc"], res["main_W10"]["oof_auc"]]
    tr = [None, res["transfer"]["W_08->W_09"]["auc"], res["transfer"]["W_09->W_10"]["auc"]]
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    x = np.arange(len(names))
    ax.bar(x - 0.18, aucs, width=0.34, color=C_MAIN, label="同窗口五折 OOF AUC")
    vals = [v for v in tr if v is not None]
    ax.bar(x[1:] + 0.18, vals, width=0.34, color=C_RULE, label="跨窗外推 AUC（前窗训练）")
    for xi, v in zip(x - 0.18, aucs):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    for xi, v in zip(x[1:] + 0.18, vals):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylim(0.74, 0.86)
    ax.set_ylabel("AUC")
    drops = [res["rolling"]["W_08"]["oof_auc"] - res["transfer"]["W_08->W_09"]["auc"],
             res["rolling"]["W_09"]["oof_auc"] - res["transfer"]["W_09->W_10"]["auc"]]
    drop_max = max(drops) * 100
    ax.set_title(f"三个逐月滚动窗口的稳定性与外推落差（≤{drop_max:.1f} 个百分点）", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "05_窗口稳定性.png"))
    plt.close(fig)


def fig_segments(res):
    segs = [s for s in res["segments"]]
    segs = sorted(segs, key=lambda s: -s["seg_top10_lift_in_seg"])
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    xs = np.arange(len(segs))
    ax.bar(xs - 0.19, [s["seg_top10_lift_in_seg"] for s in segs], width=0.36, color=C_MAIN, label="模型段内 Top10%")
    ax.bar(xs + 0.19, [s["rule_top10_lift_in_seg"] for s in segs], width=0.36, color=C_GREY, label="规则段内 Top10%")
    ax.axhline(1, color=C_RULE, ls="--", lw=1)
    ax.set_xticks(xs, [f"{s['seg']}\n{s['pos_rate']*100:.1f}%" for s in segs], fontsize=8)
    ax.set_ylabel("段内提升度（相对段内均值）")
    lifts = [s["seg_top10_lift_in_seg"] for s in segs]
    ax.set_title(f"同一 RFM 段内，模型仍有 {min(lifts):.1f}~{max(lifts):.1f} 倍区分度；段间复购率差异小于段内", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "06_分组增益.png"))
    plt.close(fig)


def fig_models():
    """两模型五折对照（数据源：out/06_复刻实验.json）。"""
    rep = load_json("06_复刻实验.json")
    m = rep["models"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labels = ["LightGBM\n固定 400 轮", "LightGBM\n早停 50 轮", "随机森林\n深度 16"]
    vals = [m["LightGBM_固定400轮"]["oof_auc"], m["LightGBM_早停"]["oof_auc"], m["随机森林"]["oof_auc"]]
    colors = [C_MAIN, "#6D9FCC", C_GREY]
    bars = ax.bar(labels, vals, color=colors, width=0.52)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0015, f"{v:.4f}", ha="center", fontsize=9)
    ax.set_ylim(0.79, 0.83)
    ax.set_ylabel("五折 OOF AUC")
    gap = (vals[0] - vals[2]) * 100
    ax.set_title(f"随机森林与 LightGBM 同折对比：LightGBM 每折全胜（差距 {gap:.2f}pp）", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "07_两模型对比.png"))
    plt.close(fig)


def main():
    ev = load_json("04_模型评估.json")
    seg = load_json("05_分层与预算.json")
    fig_decile(ev)
    fig_alloc(seg)
    fig_lorenz()
    fig_importance(ev)
    fig_windows(ev)
    fig_segments(seg)
    fig_models()
    print("figs:", sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()
