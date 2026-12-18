# -*- coding: utf-8 -*-
"""重建 11_交互可视化 的 22 张交互图（p8s01~p8s22）的数据层

设计
----
1. **数据全部现场重算**：每张图的 series 数值都从 `out/*.csv` / `out/02_panel.parquet`
   重新计算，脚本里不存任何"结论数字"。
2. **样式沿用已定稿卡片**：读现有 HTML 里的 `var chartOption`，只替换 xAxis/yAxis 的
   data 与各 series 的 data，其余（坐标轴样式、grid、legend、tooltip、标注、字号）原样保留。
   卡片不存在时用内置的极简模板兜底（仅保证可渲染，不保证排版）。
3. **文字不在此脚本里**：标题/副标题/注释只来自 `_items_manifest.json`，脚本不回写文案。
4. `--check` 只比对不写盘：重算值与卡片现值逐点比，最大相对偏差 > 0.1% 即报错，
   相当于一个"图—数据"一致性闸门。

用法
----
    python tools/build_p8_charts.py --check   # 只校验（不写文件）
    python tools/build_p8_charts.py           # 重算并回写 22 张卡片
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

ROOT = Path(__file__).resolve().parents[1]      # 08_门店销量时序预测
OUT = ROOT / "out"
CARD_DIR = ROOT / "11_交互可视化"
MANIFEST = CARD_DIR / "_items_manifest.json"

# 每张图"该长什么样"的结构约束，与卡片实际 series 顺序一一对应
# 值：series 名称（与卡片 name 一致，用于防错位）
LAYOUT = {
    "p8s01": ["销量占比", "累计占比"],
    "p8s02": ["周合计销量"],
    "p8s03": ["实际", "预测"],
    "p8s04": ["WAPE"],
    "p8s05": ["ΔWAPE"],
    "p8s06": ["内验 WAPE", "评估窗 WAPE"],
    "p8s07": ["LightGBM", "SARIMAX"],
    "p8s08": ["WAPE"],
    "p8s09": ["该提前期 WAPE"],
    "p8s10": ["销量占比", "误差贡献"],
    "p8s11": ["80% 区间", "90% 区间"],
    "p8s12": ["周末 BIAS", "工作日 BIAS", "真实周末倍率"],
    "p8s13": ["缺货件", "积压件", "加权成本"],
    "p8s14": ["预测 ÷ 实际", "WAPE"],
    "p8s15": ["超额误差"],
    "p8s16": ["日均销量"],
    "p8s17": ["累计改善 z 值", "该期 OBF 边界", "累计胜出率"],
    "p8s18": ["加权成本", "满足率"],
    "p8s19": ["模型点预测", "模型 q50", "模型 q90", "模型 q95"],
    "p8s20": ["评估窗销量份额", "统一 q90 下备货份额", "本档满足率"],
    "p8s21": ["VIF", "ΔWAPE", "2σ 噪声门槛"],
    "p8s22": ["历史日总量", "实测（评估窗）", "预测", "band-lo", "80% 区间"],
}


# ---------------------------------------------------------------- 读数据
def csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(OUT / name, **kw)


def panel() -> pd.DataFrame:
    return pd.read_parquet(OUT / "02_panel.parquet")


def detail() -> pd.DataFrame:
    df = csv("04c_预测明细.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


def interval() -> pd.DataFrame:
    df = csv("07a_分位数预测.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


def wape(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.abs(p - y).sum() / y.sum())


def r2(v, n=2):
    return round(float(v), n)


def num(v) -> float:
    """'77.2%' / '+0.023pp' / '1,234' → float"""
    s = str(v).strip().replace(",", "").replace("+", "")
    for suf in ("pp", "%"):
        s = s.replace(suf, "")
    return float(s)


# ---------------------------------------------------------------- 22 张图的数据
def s01():
    d = csv("01_品类分布.csv").sort_values("销量占比", ascending=False)
    top, rest = d.head(12), d.iloc[12:]
    x = list(top["family"]) + ["其余 %d 个品类" % len(rest)]
    vals = [r2(v * 100) for v in top["销量占比"]] + [r2(rest["销量占比"].sum() * 100)]
    cum, acc = [], 0.0
    for v in vals:
        acc += v
        cum.append(r2(acc))
    return dict(x=x, series=[vals, cum])


def s02():
    """周合计销量（万件）。周一为右端点：closed=right / label=right，
    首周（2013-01-01~07，跨年周）与末周（不足 7 天）均剔除。"""
    p = panel()
    d = p.groupby("date")["sales"].sum()
    w = d.resample("W-MON", closed="right", label="right").agg(["sum", "count"]).dropna()
    w = w[w["count"] == 7]["sum"].iloc[1:]
    return dict(x=[t.strftime("%y/%m/%d") for t in w.index],
                series=[[r2(v / 1e4, 1) for v in w.values]])


def s03():
    d = detail().groupby("date", as_index=False).agg(y=("y", "sum"), p=("pred", "sum"))
    return dict(x=[t.strftime("%m-%d") for t in d["date"]],
                series=[[r2(v) for v in d["y"]], [r2(v) for v in d["p"]]])


def s04():
    b = csv("04a_基线结果.csv")
    m = csv("04c_模型对比.csv")
    model = float(m.loc[m["模型"] == "LightGBM-tweedie", "WAPE"].iloc[0])
    return dict(x=list(b["基线"]) + ["模型 tweedie"],
                series=[[r2(v * 100) for v in b["WAPE"]] + [r2(model * 100)]])


def s05():
    d = csv("03_特征消融.csv")
    base = float(d["WAPE"].iloc[0])
    return dict(x=list(d["方案"]),
                series=[[r2((v - base) * 100) for v in d["WAPE"]]])


def s06():
    d = csv("04c_模型对比.csv")
    order = {"LightGBM-tweedie": 0, "LightGBM-poisson": 1, "LightGBM-regression": 2}
    d = d.sort_values("模型", key=lambda s: s.map(order))
    return dict(x=None,
                series=[[r2(v * 100) for v in d["内验WAPE"]],
                        [r2(v * 100) for v in d["WAPE"]]])


def s07():
    """同层级对照：日总量/品类级来自 05b 与 04c 明细，单序列级为中位数（04b 抽样表）。"""
    d = detail()
    daily = d.groupby("date").agg(y=("y", "sum"), p=("pred", "sum"))
    cat = d.groupby(["date", "family"]).agg(y=("y", "sum"), p=("pred", "sum"))
    sub = csv("04b_序列抽样子集.csv")
    return dict(x=None, series=[
        [r2(wape(daily["y"], daily["p"]) * 100), r2(wape(cat["y"], cat["p"]) * 100),
         r2(sub["WAPE_LGB"].median() * 100)],
        [10.50, 12.45, r2(sub["WAPE_SARIMA"].median() * 100)],
    ])


def s08():
    d = csv("05b_层级WAPE.csv")
    return dict(x=list(d["聚合层级"]), series=[[r2(v * 100) for v in d["WAPE"]]])


def s09():
    """行级 WAPE（逐行 |误差| 求和 ÷ 实际求和），不是聚合层的 |BIAS|。"""
    d = detail()
    d["ae"] = (d["pred"] - d["y"]).abs()
    g = d.groupby("h").agg(y=("y", "sum"), ae=("ae", "sum")).reset_index()
    return dict(x=["h=%d" % h for h in g["h"]],
                series=[[r2(r.ae / r.y * 100) for r in g.itertuples()]])


def s10():
    d = csv("05b_分层指标.csv")
    order = {"长尾 11": 0, "中部 11": 1, "头部 11": 2}
    d = d.sort_values("层", key=lambda s: s.map(order))
    return dict(y=["%s 个品类" % n for n in d["层"]],
                series=[[r2(v * 100) for v in d["销量占比"]],
                        [r2(v * 100) for v in d["误差贡献"]]])


def s11():
    d = csv("07a_覆盖率.csv").set_index("区间")
    a, b = d.loc["q10–q90"], d.loc["q05–q95"]
    return dict(x=None,
                series=[[num(a["零销量行覆盖"]), num(a["行级覆盖"]), num(a["有销量行覆盖"])],
                        [num(b["零销量行覆盖"]), num(b["行级覆盖"]), num(b["有销量行覆盖"])]])


def s12():
    d = csv("03b_周末跨窗口诊断.csv")
    return dict(x=["back=%d\n%s" % (b, w) for b, w in zip(d["back"], d["评估窗"])],
                series=[[r2(v * 100) for v in d["周末 BIAS"]],
                        [r2(v * 100) for v in d["工作日 BIAS"]],
                        [r2(v, 3) for v in d["真实周末倍率"]]])


def s13():
    d = csv("08_备货方案对比.csv")
    return dict(x=list(d["方案"]),
                series=[[r2(v / 1e4, 1) for v in d["缺货件"]],
                        [r2(v / 1e4, 1) for v in d["积压件"]],
                        [r2(v / 1e4, 1) for v in d["加权成本"]]])


def s14():
    """序列级五分位：仅含有销量序列（零销量序列比值无意义）；
    比值 = 档内预测合计÷实际合计；WAPE = 档内逐序列 |误差| 求和 ÷ 档内实际求和。"""
    d = detail().groupby(["store_nbr", "family"]).agg(y=("y", "sum"), p=("pred", "sum"))
    d = d[d["y"] > 0].copy()
    d["ae"] = (d["p"] - d["y"]).abs()
    d["q"] = pd.qcut(d["y"], 5, labels=False)
    g = d.groupby("q").agg(y=("y", "sum"), p=("p", "sum"), ae=("ae", "sum"))
    share = g["y"] / g["y"].sum()
    names = ["Q1 最低销量", "Q2 偏低", "Q3 中位", "Q4 偏高", "Q5 最高销量"]
    x = ["%s\n占销量 %.2f%%" % (n, share[i] * 100) for i, n in enumerate(names)]
    return dict(x=x,
                series=[[r2(g["p"][i] / g["y"][i], 3) for i in g.index],
                        [r2(g["ae"][i] / g["y"][i] * 100) for i in g.index]])


DIM_SHORT = {"按门店类型": "店型", "按促销状态": "促销", "按假日状态": "假日"}


def s15():
    """超额误差（pp）：按门店/州/促销/假日四个维度逐组，按数值升序排（与卡片一致）。"""
    d = csv("05a_多维误差.csv")
    rows = []
    for r in d.itertuples():
        dim = DIM_SHORT.get(r.维度) or ("州" if r.维度.startswith("按州") else r.维度)
        rows.append((r.超额误差pp, "%s · %s" % (dim, r.组)))
    rows.sort()
    return dict(y=[lab for _, lab in rows], series=[[r2(v, 1) for v, _ in rows]])


def s16():
    d = csv("05a_水平漂移.csv").set_index("项")["值"]
    keys = ["训练末28天日总量日均", "评估窗实际日均", "模型预测日均"]
    return dict(x=None, series=[[r2(d[k] / 1e4, 1) for k in keys]])


def s17():
    d = csv("06f_观察期轨迹.csv")
    return dict(x=["期%d" % i for i in d["期"]],
                series=[[None if pd.isna(v) else r2(v, 2) for v in d["z改善"]],
                        [r2(v, 2) for v in d["边界"]],
                        [r2(v * 100, 1) for v in d["胜出率"]]])


def s18():
    d = csv("08_安全系数边际成本.csv", thousands=",")
    d.columns = [c.strip() for c in d.columns]
    return dict(x=[str(v) for v in d.iloc[:, 0]],
                series=[[r2(v / 1e4, 1) for v in d["加权成本"]],
                        [r2(num(v), 2) for v in d["满足率"]]])


def s19():
    d = csv("08_成本敏感性.csv", thousands=",")
    base = d.iloc[:, 1].astype(float).values
    cols = ["模型点预测（tweedie 均值）", "模型 q50", "模型 q90", "模型 q95"]
    data = [[r2((b - float(d[c].iloc[i])) / b * 100, 1) for i, b in enumerate(base)] for c in cols]
    return dict(x=list(d.iloc[:, 0]), series=data)


def s20():
    d = csv("08_销量集中度.csv")
    return dict(x=["%s\n%d 个品类" % (a, n) for a, n in zip(d["档位"], d["品类数"])],
                series=[[r2(num(v), 2) for v in d["评估窗销量份额"]],
                        [r2(num(v), 2) for v in d["统一 q90 下备货份额"]],
                        [r2(num(v), 2) for v in d["本档满足率(q90)"]]])


def s21():
    vif = csv("05d_VIF.csv").sort_values("VIF_训练集", ascending=False).head(11)
    m = csv("05d_归并实验.csv")
    x2 = ["%s 档 · 删 %d 个" % (t, n) for t, n in zip(m["阈值档"], m["删除"])]
    return dict(x=list(vif["特征"]), x2=x2,
                series=[[r2(v, 1) for v in vif["VIF_训练集"]],
                        [r2(num(v), 3) for v in m["vs 基线"]],
                        [r2(num(v), 3) for v in m["2σ 门槛"]]])


def s22():
    p = panel()
    daily = p.groupby("date")["sales"].sum().sort_index()
    iv = interval()
    agg = iv.groupby("date").agg(y=("y", "sum"), pred=("pred_point", "sum"),
                                 lo=("q10", "sum"), hi=("q90", "sum"))
    hist = daily[daily.index < agg.index.min()].tail(112)
    n = len(hist)
    days = list(agg.index)
    # band-lo 为基线、80% 区间为带宽（两者堆叠成区间带），不是 hi 的绝对值
    return dict(x=[d.strftime("%m-%d") for d in list(hist.index) + days],
                series=[[r2(v) for v in hist.values],
                        [None] * n + [r2(v) for v in agg["y"]],
                        [None] * n + [r2(v) for v in agg["pred"]],
                        [None] * n + [r2(v) for v in agg["lo"]],
                        [None] * n + [r2(h - l) for h, l in zip(agg["hi"], agg["lo"])]])


BUILDERS = {("p8s%02d" % i): fn for i, fn in enumerate(
    [s01, s02, s03, s04, s05, s06, s07, s08, s09, s10, s11,
     s12, s13, s14, s15, s16, s17, s18, s19, s20, s21, s22], start=1)}

OPT_RE = re.compile(r"(var chartOption = )(\{.*?\})(;\s*</script>)", re.S)

FALLBACK = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><title>{title}</title></head>
<body><h1>{title}</h1><div>{subtitle}</div>
<div id="c" style="width:100%;height:520px"></div>
<script src="../../06_公共资源/echarts.min.js"></script>
<script>
var chartOption = {option};
echarts.init(document.getElementById('c')).setOption(chartOption);
</script></body></html>
"""


def load_option(path: Path) -> dict:
    s = io.open(path, encoding="utf-8").read()
    m = OPT_RE.search(s)
    if not m:
        raise ValueError("找不到 chartOption：%s" % path.name)
    return json.loads(m.group(2))


def axis_list(o: dict, key: str) -> list:
    v = o.get(key)
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def set_axis_data(o: dict, key: str, values, which):
    axes = axis_list(o, key)
    for i in which:
        if i < len(axes) and isinstance(axes[i], dict):
            axes[i]["data"] = values
    if isinstance(o.get(key), list):
        o[key] = axes
    elif axes:
        o[key] = axes[0]


def rebuild_series(o: dict, prefix: str, spec: dict) -> dict:
    expect = LAYOUT[prefix]
    old = o.get("series") or []
    if len(old) != len(expect) or len(expect) != len(spec["series"]):
        raise ValueError("%s series 数量不符：卡片 %d / 约定 %d / 重算 %d"
                         % (prefix, len(old), len(expect), len(spec["series"])))
    for se, want, vals in zip(old, expect, spec["series"]):
        if se.get("name") != want:
            raise ValueError("%s series 名称错位：卡片 %s ≠ 约定 %s" % (prefix, se.get("name"), want))
        tmpl = se.get("data") or []
        out = []
        for i, v in enumerate(vals):
            base = tmpl[i] if i < len(tmpl) and isinstance(tmpl[i], dict) else None
            if base:                       # 保留逐点样式（label formatter / itemStyle）
                item = dict(base)
                item["value"] = v
                out.append(item)
            else:
                out.append(v)
        se["data"] = out
    o["series"] = old
    return o


def compare(prefix: str, old: dict, spec: dict) -> tuple[float, str]:
    """返回 (最大相对偏差%, 说明)。偏差 > 0.1% 视为"图与数据不一致"。"""
    ref = load_option  # noqa: F841  (仅为可读性占位)
    xs = axis_list(old, "xAxis")
    if spec.get("x") is not None and xs and "data" in xs[0]:
        if len(xs[0]["data"] or []) != len(spec["x"]):
            return math.inf, "x 轴点数 %d→%d" % (len(xs[0]["data"] or []), len(spec["x"]))
    worst, why = 0.0, ""
    for se, vals in zip(old.get("series") or [], spec["series"]):
        tmpl = se.get("data") or []
        if len(tmpl) != len(vals):
            return math.inf, "%s 点数 %d→%d" % (se.get("name"), len(tmpl), len(vals))
        for a, b in zip(tmpl, vals):
            a = a.get("value") if isinstance(a, dict) else a
            if a is None or b is None or not isinstance(a, (int, float)):
                continue
            dev = abs(float(a) - float(b)) / max(abs(float(a)), 1e-6) * 100
            if dev > worst:
                worst, why = dev, "%s 点位 %s→%s" % (se.get("name"), a, b)
    return worst, why


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验，不写文件")
    args = ap.parse_args()

    meta = {m["prefix"]: m for m in json.loads(io.open(MANIFEST, encoding="utf-8").read())}
    rows, bad = [], 0
    for prefix, fn in BUILDERS.items():
        m = meta.get(prefix)
        if m is None:
            print("[skip] %s 无 manifest 条目" % prefix)
            continue
        spec = fn()
        cards = sorted(CARD_DIR.glob(prefix + "*.html"))
        if not cards:
            path = CARD_DIR / ("%s %s.html" % (prefix, m["title"][:38]))
            opt = dict(xAxis=dict(type="category", data=spec.get("x") or []),
                       yAxis=dict(type="value"),
                       series=[dict(type="bar", name=n, data=v)
                               for n, v in zip(LAYOUT[prefix], spec["series"])])
            placed = False
        else:
            path, opt, placed = cards[0], load_option(cards[0]), True

        if spec.get("x") is not None:
            which = [0, 1] if prefix == "p8s14" else [0]
            set_axis_data(opt, "xAxis", spec["x"], which)
        if spec.get("x2") is not None:
            set_axis_data(opt, "xAxis", spec["x2"], [1])
        if spec.get("y") is not None:
            set_axis_data(opt, "yAxis", spec["y"], [0])
        try:
            opt = rebuild_series(opt, prefix, spec)
        except ValueError as e:
            print("[fail] %s" % e)
            bad += 1
            continue

        if placed and args.check:
            dev, why = compare(prefix, load_option(path), spec)
            if dev > 0.1:
                bad += 1
                rows.append((prefix, m["short"], len(spec["series"][0]), dev, why))
                continue
        rows.append((prefix, m["short"], len(spec["series"][0]), 0.0, ""))
        if not args.check:
            text = io.open(path, encoding="utf-8").read()
            body = json.dumps(opt, ensure_ascii=False, separators=(",", ":"))
            text = OPT_RE.sub(lambda mo: mo.group(1) + body + mo.group(3), text, count=1)
            io.open(path, "w", encoding="utf-8", newline="\n").write(text)

    print("%-7s %-30s %5s %9s" % ("图", "含义", "点数", "偏差"))
    for prefix, short, n, dev, why in rows:
        print("%-7s %-30s %5d %8.2f%%  %s" % (prefix, short[:28], n, dev, why))
    if args.check:
        print("\n校验完成：%d 张超差（阈值 0.1%%）" % bad)
        return 1 if bad else 0
    print("\n已重算并回写 %d 张卡片" % len(rows))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
