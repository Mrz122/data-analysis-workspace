"""Top-K 名单宽度 × 单目标客成本曲线：用独立测试批找投放搭配的最优点。

口径（以真实测试为准）：
- 主口径：独立测试批 49,958 行，`03_特征工程/_输出/te_pred_final.npy`
  （18 特征主种子单模，未参与特征构造/筛选/调参/选种子）
- 参照：训练批 5 折 OOF 49,976 行，`05_模型评估/_输出/oof.npy`（交叉验证，非样本内）
- 成本：人均触达 3 元；单目标客成本 = 3 ÷ 该宽度命中率；随机投放 = 3 ÷ 基准率

产出：`02_报告/output/19_topk_curve.png` / `.csv` / `19_topk_tables.json`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "02_报告" / "output"
COST = 3.0          # 人均触达成本（元）
SIX = ["是否经常逛商场的人", "当月是否逛过福州仓山万达", "当月是否到过福州山姆会员店",
       "当月是否看电影", "当月是否景点游览", "当月是否体育场馆消费"]


def _labels(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    df = df[df["用户年龄"] < 91].reset_index(drop=True)
    return (df[SIX].sum(axis=1) >= 3).astype(int).to_numpy()


def load_test() -> tuple[np.ndarray, np.ndarray]:
    """主口径：独立测试批，模型从未见过。"""
    label = _labels(ROOT / "data" / "mobile_fujian_test.csv")
    pred = np.load(ROOT / "03_特征工程" / "_输出" / "te_pred_final.npy")
    assert len(pred) == len(label), (len(pred), len(label))
    return pred, label


def load_oof() -> tuple[np.ndarray, np.ndarray] | None:
    """参照：训练批 5 折 OOF（每行由没见过它的模型打分）。"""
    path = ROOT / "05_模型评估" / "_输出" / "oof.npy"
    if not path.exists():
        return None
    label = _labels(ROOT / "data" / "mobile_fujian_train.csv")
    pred = np.load(path)
    if len(pred) != len(label):
        return None
    return pred, label


def curve(scores: np.ndarray, labels: np.ndarray, grid: np.ndarray) -> pd.DataFrame:
    order = np.argsort(-scores)
    y = labels[order]
    n, pos = len(y), int(y.sum())
    rows = []
    for kp in grid:
        k = max(1, int(round(n * kp)))
        hits = int(y[:k].sum())
        hit = hits / k
        rows.append(dict(k_share=k / n, k=k, hits=hits, hit=hit, lift=hit / (pos / n),
                         cost=COST / hit, coverage=hits / pos,
                         per_wan=10000 / COST * hit))
    return pd.DataFrame(rows)


def elbow(curve_df: pd.DataFrame) -> dict:
    """成本-覆盖率曲线到首尾连线的最大垂直距离点（Kneedle 式拐点）。"""
    x = curve_df["coverage"].to_numpy()
    y = curve_df["cost"].to_numpy()
    xs = (x - x.min()) / (x.max() - x.min())
    ys = (y - y.min()) / (y.max() - y.min())
    dist = ys - xs
    i = int(np.argmax(dist))
    return dict(k_share=float(curve_df["k_share"].iloc[i]), coverage=float(x[i]),
                cost=float(y[i]), gap=float(dist[i]))


def band_marginal(scores: np.ndarray, labels: np.ndarray, step: float = 0.05) -> pd.DataFrame:
    order = np.argsort(-scores)
    y = labels[order]
    n = len(y)
    rows, prev_cost, prev_cov = [], None, 0.0
    for lo in np.arange(0, 1.0, step):
        a, b = int(round(n * lo)), int(round(n * (lo + step)))
        hit = float(y[a:b].mean())
        cum_cov = float(y[:b].sum() / y.sum())
        cost = COST / float(y[:b].mean())
        per_pp = None if prev_cost is None else (cost - prev_cost) / ((cum_cov - prev_cov) * 100)
        rows.append(dict(lo=float(lo), hi=float(lo + step), marginal_hit=hit,
                         marginal_cost=COST / hit, cum_cost=cost, cum_coverage=cum_cov,
                         per_pp=per_pp, need_rc=1 / hit))
        prev_cost, prev_cov = cost, cum_cov
    return pd.DataFrame(rows)


def tables(curve_df: pd.DataFrame, scores: np.ndarray, labels: np.ndarray) -> dict:
    n = len(labels)
    y = labels[np.argsort(-scores)]
    tot = int(y.sum())
    base = tot / n

    budget = []
    for b in (10000, 20000, 30000, 50000, 80000, 120000, 150000):
        k = min(int(b / COST), n)
        hit = float(y[:k].mean())
        budget.append(dict(budget=b, k=k, k_share=k / n, hits=int(y[:k].sum()),
                           hit=hit, cost=COST / hit, per_wan=10000 / COST * hit))

    cover, cum = [], np.cumsum(y)
    for g in (0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 0.90):
        k = int(np.searchsorted(cum, g * tot)) + 1
        cover.append(dict(goal=g, k=k, k_share=k / n, cost=COST / float(y[:k].mean()),
                          hit=float(y[:k].mean())))

    ladder = []
    for kp in (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        k = int(round(n * kp))
        hit = float(y[:k].mean())
        ladder.append(dict(k_share=kp, hit=hit, cost=COST / hit,
                           coverage=float(y[:k].sum() / tot), need_rc=1 / hit))

    tail = []
    for lo, hi in ((0.90, 0.95), (0.95, 1.0), (0.99, 1.0)):
        a, b = int(round(n * lo)), int(round(n * hi))
        hit = float(y[a:b].mean())
        tail.append(dict(lo=lo, hi=hi, hit=hit, lift=float(hit / base), cost=COST / hit))

    return dict(n=n, pos=tot, base=base, budget=budget, coverage=cover,
                ladder=ladder, tail=tail, elbow=elbow(curve_df))


def plot(curve_df: pd.DataFrame, band: pd.DataFrame, ref: pd.DataFrame | None,
         info: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), dpi=200)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.82, bottom=0.15, wspace=0.28)

    ax = axes[0]
    ax.plot(curve_df["k_share"] * 100, curve_df["hit"] * 100, color="#1b4f72", lw=2.4,
            label="独立测试批 49,958（主口径）")
    if ref is not None:
        ax.plot(ref["k_share"] * 100, ref["hit"] * 100, color="#d35400",
                lw=1.6, ls="--", label="训练批 5 折 OOF 49,976（参照）")
    ax.axhline(info["base"] * 100, color="#7f8c8d", lw=1.1, ls=":",
               label=f"随机投放 {info['base']*100:.2f}%")
    ax.axvspan(50, 100, color="#c0392b", alpha=0.07)
    ax.set_xscale("log")
    ax.set_xlim(1, 100)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["1%", "2%", "5%", "10%", "20%", "50%", "100%"])
    ax.set_ylim(0, 80)
    ax.set_xlabel("名单宽度（按分数排序取前 K%）")
    ax.set_ylabel("名单命中率（%）")
    ax.set_title("① 排序能力随宽度衰减：前 5% 仍有 62.3%", fontsize=11.5, pad=8)
    for kp, off, ha in ((0.01, (11, -13), "left"), (0.05, (0, 9), "center"),
                        (0.30, (0, 7), "center")):
        row = curve_df.iloc[int(np.argmin(np.abs(curve_df["k_share"] - kp)))]
        ax.annotate(f"{row['hit']*100:.1f}%", (row["k_share"] * 100, row["hit"] * 100),
                    textcoords="offset points", xytext=off, ha=ha,
                    fontsize=9, color="#1b4f72")
    ax.annotate(f"{info['base']*100:.1f}%", (100, info["base"] * 100),
                textcoords="offset points", xytext=(-6, -14), ha="right",
                fontsize=9, color="#5d6d7e")
    ax.annotate("悬崖区 K>50%", (52, 8), fontsize=9, color="#c0392b")
    ax.legend(loc="lower left", fontsize=8.5, frameon=False)
    ax.grid(alpha=0.25, ls=":")

    ax = axes[1]
    ax.plot(curve_df["coverage"] * 100, curve_df["cost"], color="#1b4f72", lw=2.4)
    ax.axhline(COST / info["base"], color="#7f8c8d", lw=1.1, ls=":")
    ax.text(3, COST / info["base"] - 0.62, f"全量触达 {COST/info['base']:.2f} 元",
            fontsize=8.5, color="#7f8c8d")
    for kp, name, off, ha in ((0.01, "前 1%", (14, -14), "left"),
                              (0.05, "前 5%", (12, 17), "left"),
                              (0.10, "前 10%", (16, -26), "left"),
                              (0.30, "前 30%", (10, 12), "left"),
                              (0.50, "前 50%", (-10, 12), "right")):
        row = curve_df.iloc[int(np.argmin(np.abs(curve_df["k_share"] - kp)))]
        ax.scatter([row["coverage"] * 100], [row["cost"]], s=42, color="#d35400", zorder=5)
        ax.annotate(f"{name} {row['cost']:.2f} 元", (row["coverage"] * 100, row["cost"]),
                    textcoords="offset points", xytext=off, fontsize=8.5,
                    color="#7e3b00", ha=ha)
    ax.axvspan(76, 100, color="#c0392b", alpha=0.07)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 14)
    ax.set_xlabel("累计覆盖率（命中的目标客占全部正例的比例，%）")
    ax.set_ylabel("单目标客触达成本（元）")
    ax.set_title("② 成本-覆盖前沿：靠前的人便宜，尾部极贵", fontsize=11.5, pad=8)
    ax.annotate("覆盖 76% 后\n单价陡增", (78, 11.6), fontsize=8.5, color="#c0392b")
    ax.grid(alpha=0.25, ls=":")

    ax = axes[2]
    x = ((band["lo"] + band["hi"]) / 2 * 100).to_numpy()
    hits = band["marginal_hit"].to_numpy() * 100
    ax.bar(x, hits, width=4.2, color="#2e86c1", alpha=0.85,
           edgecolor="white", linewidth=0.6)
    ax.axhline(info["base"] * 100, color="#c0392b", lw=1.1, ls="--")
    ax.text(62, info["base"] * 100 + 2.0, f"随机 {info['base']*100:.1f}%",
            fontsize=8.5, color="#c0392b",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 72)
    ax.set_xlabel("名单区间（%）")
    ax.set_ylabel("该区间命中率（%）")
    ax.set_title("③ 尾部塌陷：最后 5% 只有 2.0%，是随机的 1/12", fontsize=11.5, pad=8)
    for lo, va in ((2.5, "top"), (32.5, "top"), (52.5, "top"), (97.5, "top")):
        i = int(np.argmin(np.abs(x - lo)))
        ax.annotate(f"{hits[i]:.1f}%", (x[i], hits[i]), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=8.5, color="#154360", va="bottom")
    ax.grid(alpha=0.25, ls=":", axis="y")

    fig.suptitle("Top-K 名单宽度 × 单目标客成本：独立测试批上的投放搭配",
                 fontsize=13.5, y=0.975)
    path = OUT / "19_topk_curve.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def main() -> int:
    scores, labels = load_test()
    grid = np.arange(0.005, 1.0001, 0.005)
    curve_df = curve(scores, labels, grid)
    band = band_marginal(scores, labels)

    ref = load_oof()
    ref_curve = curve(ref[0], ref[1], grid) if ref is not None else None

    info = tables(curve_df, scores, labels)
    info["source"] = "test_batch_18f_single_seed20261029"
    if ref is not None:
        info["reference"] = {"source": "train_oof_18f", **tables(ref_curve, ref[0], ref[1])}
    path = plot(curve_df, band, ref_curve, info)

    curve_df.to_csv(OUT / "19_topk_curve.csv", index=False, encoding="utf-8-sig")
    band.to_csv(OUT / "19_topk_band.csv", index=False, encoding="utf-8-sig")
    if ref_curve is not None:
        ref_curve.to_csv(OUT / "19_topk_curve_oof.csv", index=False, encoding="utf-8-sig")
    with open(OUT / "19_topk_tables.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)

    print(f"测试批 {info['n']}｜正例 {info['pos']}（{info['base']:.2%}）")
    print(f"拐点：K={info['elbow']['k_share']:.1%} 覆盖 {info['elbow']['coverage']:.1%} "
          f"成本 {info['elbow']['cost']:.2f} 元（距弦 {info['elbow']['gap']:.3f}）")
    print("\n预算 → 宽度：")
    for r in info["budget"]:
        print(f"  {r['budget']:>7} 元 K={r['k_share']:.2%} 触达 {r['k']:>5} 命中 {r['hits']:>5} "
              f"单位成本 {r['cost']:.2f} 每万命中 {r['per_wan']:.0f}")
    print("\n覆盖目标 → 宽度：")
    for r in info["coverage"]:
        print(f"  覆盖 {r['goal']:.0%} → K={r['k_share']:.2%} 成本 {r['cost']:.2f} 触达 {r['k']}")
    print("\n盈亏平衡 R/C 阶梯：")
    for r in info["ladder"]:
        print(f"  K={r['k_share']:.0%} 命中 {r['hit']:.4f} 成本 {r['cost']:.2f} "
              f"覆盖 {r['coverage']:.1%} 需 R/C ≥ {r['need_rc']:.2f}")
    print("\n尾部区间：")
    for r in info["tail"]:
        print(f"  {r['lo']:.0%}-{r['hi']:.0%} 命中 {r['hit']:.4f} lift {r['lift']:.2f} "
              f"成本 {r['cost']:.2f}")
    if ref_curve is not None:
        for kp in (0.01, 0.05, 0.30):
            a = ref_curve.iloc[int(np.argmin(np.abs(ref_curve["k_share"] - kp)))]
            b = curve_df.iloc[int(np.argmin(np.abs(curve_df["k_share"] - kp)))]
            print(f"OOF vs 测试 K={kp:.0%}: {a['hit']:.4f} / {b['hit']:.4f} "
                  f"（差 {(b['hit']-a['hit'])*100:+.2f}pp）")
    print(f"\n图：{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
