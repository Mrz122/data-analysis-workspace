# -*- coding: utf-8 -*-
"""重建 07_交互可视化/项目8_结果看板.html —— 看板数据层

看板里有 17 张图（id = c_daily / c_seq / ...），全部由 `out/*.csv` 派生。
本脚本做两件事：

1. **重算**：每张图的数据（含散点的点标签、tooltip 里的文字数字）从 out/ 现场重算；
2. **回写**：只替换 HTML 里 `var OPTS = {...}` 中各图的数据，样式、栅格、图注、CSS
   一律保留——避免"数据变了、排版重做"。

`--check` 只比对不写盘，最大相对偏差 > 0.1% 报错（与 build_p8_charts.py 同一套闸门）。

用法
----
    python tools/build_p8_dashboard.py --check
    python tools/build_p8_dashboard.py
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
DASH = ROOT / "07_交互可视化" / "项目8_结果看板.html"

OPTS_RE = re.compile(r"(var OPTS = )(\{.*?\})(;\s*\nObject\.keys)", re.S)


def csv(name, **kw):
    return pd.read_csv(OUT / name, **kw)


def detail():
    d = csv("04c_预测明细.csv")
    d["date"] = pd.to_datetime(d["date"])
    return d


def wape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(p - y).sum() / y.sum())


def r2(v, n=2):
    return round(float(v), n)


def num(v):
    s = str(v).strip().replace(",", "").replace("+", "")
    return float(s.replace("pp", "").replace("%", ""))


# ---------------------------------------------------------------- 各图数据
def c_daily():
    d = detail().groupby("date").agg(y=("y", "sum"), p=("pred", "sum"))
    dev = [(p - y) / y * 100 for y, p in zip(d["y"], d["p"])]
    return [[r2(v) for v in d["y"]], [r2(v) for v in d["p"]], [r2(v) for v in dev]]


def c_seq():
    """对数-对数散点：横=实际销量、纵=预测销量（对角线即无偏）"""
    d = detail().groupby(["store_nbr", "family"]).agg(y=("y", "sum"), p=("pred", "sum"))
    d = d[d["y"] > 0]
    return [[[r2(y), r2(p, 1)] for y, p in zip(d["y"], d["p"])]]


def c_level():
    d = csv("05b_层级WAPE.csv")
    return [[r2(v * 100) for v in d["WAPE"]]]


def c_cov():
    d = csv("07a_覆盖率.csv").set_index("区间")
    a, b = d.loc["q10–q90"], d.loc["q05–q95"]
    return [[num(a["行级覆盖"]), num(a["零销量行覆盖"]), num(a["有销量行覆盖"]), num(a["序列达标率"])],
            [num(b["行级覆盖"]), num(b["零销量行覆盖"]), num(b["有销量行覆盖"]), num(b["序列达标率"])]]


def c_base():
    b = csv("04a_基线结果.csv")
    m = csv("04c_模型对比.csv")
    model = float(m.loc[m["模型"] == "LightGBM-tweedie", "WAPE"].iloc[0])
    return [[r2(v * 100) for v in b["WAPE"]] + [r2(model * 100)]]


def c_obj():
    d = csv("04c_模型对比.csv")          # 看板按原始行序（tweedie / regression / poisson）
    return [[r2(v * 100) for v in d["内验WAPE"]], [r2(v * 100) for v in d["WAPE"]]]


def c_h():
    d = detail()
    d["ae"] = (d["pred"] - d["y"]).abs()
    g = d.groupby("h").agg(y=("y", "sum"), ae=("ae", "sum"))
    return [[r2(r.ae / r.y * 100) for r in g.itertuples()]]


def c_drift():
    """看板用原值（件/日），与卡片用"万件"不同，保持各自口径"""
    d = csv("05a_水平漂移.csv").set_index("项")["值"]
    keys = ["训练末28天日总量日均", "评估窗实际日均", "模型预测日均"]
    return [[r2(d[k], 0) for k in keys]]


def c_type():
    d = csv("05a_多维误差.csv")
    d = d[d["维度"] == "按门店类型"].sort_values("销量份额", ascending=False)
    return [[r2(v * 100, 1) for v in d["销量份额"]],
            [r2(v * 100, 1) for v in d["误差贡献"]],
            [r2(v, 2) for v in d["超额误差pp"]]]


def c_pareto():
    d = csv("01_品类分布.csv").sort_values("销量占比", ascending=False)
    top, rest = d.head(12), d.iloc[12:]
    raw = list(top["销量占比"] * 100) + [float(rest["销量占比"].sum() * 100)]
    vals = [r2(v) for v in raw]
    cum, acc = [], 0.0
    for v in raw:                      # 累计用未舍入值算，再取 1 位
        acc += v
        cum.append(r2(acc, 1))
    return [vals, cum]


def c_fam():
    """品类散点：口径取 05b_分品类指标.csv（该表 WAPE 为比例，需 ×100）"""
    d = csv("05b_分品类指标.csv").sort_values("销量", ascending=False)
    tot_y, tot_ae = d["销量"].sum(), d["绝对误差"].sum()
    out = []
    for i, row in enumerate(d.itertuples(), start=1):
        share, wp, ea = row.销量 / tot_y * 100, row.WAPE * 100, row.绝对误差 / tot_ae * 100
        out.append({
            "name": "<b>%s</b><br/>销量排名 %d / %d<br/>销量占比 %.3f%%<br/>WAPE %.1f%%<br/>"
                    "绝对误差 %s 件<br/>占总绝对误差 %.2f%%"
                    % (row.family, i, len(d), share, wp,
                       format(int(round(row.绝对误差)), ","), ea),
            "value": [i, r2(wp, 2), r2(row.绝对误差, 0)],
            "symbolSize": r2(0.0258 * math.sqrt(row.绝对误差), 1),
            "label": {"show": True, "position": "top", "fontSize": 9, "color": "#66788d",
                      "formatter": row.family},
        })
    return [out]


PLAN_COLORS = ["#c2653a", "#2d5a4a", "#3d6b8f", "#7a6aa8", "#a8793f"]


def c_plan():
    d = csv("08_备货方案对比.csv")
    out = []
    for i, row in enumerate(d.itertuples()):
        name = str(row.方案)
        short = name.split("（")[0].replace("现状：", "现状（4 周均值）")
        out.append({
            "name": "<b>%s</b><br/>满足率 %.2f%%<br/>加权成本 %s<br/>总备货 %s 万件"
                    % (short, row.满足率 * 100, format(int(round(row.加权成本)), ","),
                       format(round(row.总备货 / 1e4, 0), ".0f")),
            "value": [r2(row.满足率 * 100, 2), r2(row.加权成本, 0), r2(row.总备货, 0)],
            "symbolSize": r2(16 + 1.6 * i, 1),
            "itemStyle": {"color": PLAN_COLORS[i % len(PLAN_COLORS)], "opacity": 0.82},
            "label": {"show": True, "formatter": short},
        })
    return [out]


def c_excess():
    d = csv("05a_多维误差.csv").sort_values("超额误差pp")
    return [[r2(v, 2) for v in d["超额误差pp"]]]


def c_traj():
    d = csv("06f_观察期轨迹.csv")
    return [[r2(v, 2) for v in d["边界"]],
            [None if pd.isna(v) else r2(v, 2) for v in d["z改善"]],
            [r2(v * 100, 1) for v in d["胜出率"]]]


def c_k():
    d = csv("08_安全系数边际成本.csv", thousands=",")
    d.columns = [c.strip() for c in d.columns]
    cost, marg = [], []
    for v in d["每 +1pp 满足率的成本"]:
        marg.append(None if str(v).strip() in ("—", "-", "") else r2(num(v), 0))
    for v in d["加权成本"]:
        cost.append(r2(num(v), 0))
    tmpl = d["加权成本"].notna().values
    return [cost, marg]


def c_sens():
    d = csv("08_成本敏感性.csv", thousands=",")
    cols = ["现状：近4周同星期均值", "模型点预测（tweedie 均值）", "模型 q50", "模型 q90", "模型 q95"]
    return [[r2(num(v), 0) for v in d[c]] for c in cols]


def c_conc():
    d = csv("08_销量集中度.csv")
    return [[r2(num(v), 2) for v in d["评估窗销量份额"]],
            [r2(num(v), 1) for v in d["统一 q90 下备货份额"]],
            [r2(num(v), 2) for v in d["本档满足率(q90)"]]]


BUILDERS = {
    "c_daily": c_daily, "c_seq": c_seq, "c_level": c_level, "c_cov": c_cov,
    "c_base": c_base, "c_obj": c_obj, "c_h": c_h, "c_drift": c_drift,
    "c_type": c_type, "c_pareto": c_pareto, "c_fam": c_fam, "c_excess": c_excess,
    "c_traj": c_traj, "c_plan": c_plan, "c_k": c_k, "c_sens": c_sens, "c_conc": c_conc,
}


# ---------------------------------------------------------------- 回写与校验
def load_opts() -> dict:
    s = io.open(DASH, encoding="utf-8").read()
    m = OPTS_RE.search(s)
    if not m:
        raise SystemExit("看板里找不到 var OPTS = {...};")
    return json.loads(m.group(2))


def merge_series(old: list, new: list) -> list:
    """把重算值合并进旧 series：保留每点样式（dict）与 series 级样式"""
    if len(old) != len(new):
        raise ValueError("series 数不符：卡片 %d / 重算 %d" % (len(old), len(new)))
    for se, vals in zip(old, new):
        tmpl = se.get("data") or []
        out = []
        for i, v in enumerate(vals):
            base = tmpl[i] if i < len(tmpl) and isinstance(tmpl[i], dict) else None
            if isinstance(v, dict):                    # 整点重算（散点带 tooltip 文字）
                item = dict(base or {})
                item.update(v)
                out.append(item)
            elif base:
                item = dict(base)
                item["value"] = v
                out.append(item)
            else:
                out.append(v)
        se["data"] = out
    return old


def deviation(old: list, new: list) -> tuple[float, str]:
    worst, why = 0.0, ""
    for se, vals in zip(old, new):
        tmpl = se.get("data") or []
        if len(tmpl) != len(vals):
            return math.inf, "%s 点数 %d→%d" % (se.get("name"), len(tmpl), len(vals))
        for a, b in zip(tmpl, vals):
            av = a.get("value") if isinstance(a, dict) else a
            bv = b.get("value") if isinstance(b, dict) else b
            if isinstance(av, list) and isinstance(bv, list):
                pairs = list(zip(av, bv))[:2]
            else:
                pairs = [(av, bv)]
            for x, y in pairs:
                if x is None or y is None or not isinstance(x, (int, float)):
                    continue
                dev = abs(float(x) - float(y)) / max(abs(float(x)), 1e-6) * 100
                if dev > worst:
                    worst, why = dev, "%s 点位 %s→%s" % (se.get("name"), x, y)
    return worst, why


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    opts = load_opts()
    fresh = json.loads(json.dumps(opts))          # 深拷贝，用于回写的"新值容器"
    rows, bad = [], 0
    for cid, fn in BUILDERS.items():
        if cid not in opts:
            print("[skip] %s 不在看板里" % cid)
            continue
        spec = fn()
        try:
            dev, why = deviation(opts[cid]["series"], spec)
            merge_series(fresh[cid]["series"], spec)
        except ValueError as e:
            print("[fail] %s: %s" % (cid, e))
            bad += 1
            continue
        rows.append((cid, len(spec), dev, why))
        if dev > 0.1:
            bad += 1

    print("%-9s %5s %9s  %s" % ("图", "序列", "偏差", "最差点"))
    for cid, n, dev, why in rows:
        print("%-9s %5d %8.2f%%  %s" % (cid, n, dev, why[:70]))

    if args.check:
        print("\n校验完成：%d 张超差（阈值 0.1%%）" % bad)
        return 1 if bad else 0

    text = io.open(DASH, encoding="utf-8").read()
    body = json.dumps(fresh, ensure_ascii=False, separators=(",", ":"))
    text = OPTS_RE.sub(lambda m: m.group(1) + body + m.group(3), text, count=1)
    io.open(DASH, "w", encoding="utf-8", newline="\n").write(text)
    print("\n已回写看板：%d 张图" % len(rows))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
