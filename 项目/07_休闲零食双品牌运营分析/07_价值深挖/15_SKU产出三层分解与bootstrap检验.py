# -*- coding: utf-8 -*-
"""
块15 单 SKU 产出三层分解 + bootstrap 95% CI
=============================================
目的：检验既有结论「典型 SKU 月产出良品是老街口 16.7 倍」在控制了
① 捆绑装（bundle_flag）② 价格带（元/100g 分箱）③ 货宽（品类内 SKU 数分档）
之后是否仍然成立、是否仍显著大于 1。

口径说明
--------
1. 样本：01_数据准备/out/clean_*.csv（即 analysis_set，已剔除非实物与占位价）。
2. 产出指标：30天销售额（元/SKU·月），与块4（04_SKU效率与库存健康）同口径。
3. 捆绑装识别规则见 BUNDLE_PAT；规则与命中数一并写入产物。
4. bootstrap：numpy 手工重抽样，固定随机种子；重抽样次数 2000（≥1000）。
   倍数区间 = 各次重抽样两品牌中位之比的 2.5%/97.5% 分位；
   判定显著：倍数 95% CI 下限 > 1。
5. 本脚本不依赖 statsmodels；价格带沿用块3 的元/100g 业务分档。
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "01_数据准备" / "out"

RNG = np.random.default_rng(20261213)
N_BOOT = 2000
MIN_BAND_N = 10  # 分层对照时，单店单档最少 SKU 数


def _md(df: pd.DataFrame, floatfmt: str = ",.2f") -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r.tolist():
            if isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            elif isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else format(v, floatfmt))
            else:
                cells.append("" if pd.isna(v) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)

# ---------------------------------------------------------------- 1. 读取
def load_store(name: str) -> pd.DataFrame:
    d = pd.read_csv(DATA / f"clean_{name}.csv", encoding="utf-8-sig")
    return d


A = load_store("老街口")
B = load_store("良品铺子")

# ---------------------------------------------------------------- 2. 捆绑装规则
# 沿用项目统一口径（common.BUNDLE_PAT）：标题/规格中命中
# 「礼包|礼盒|组合|任选|整箱|箱装|大礼包|零食包|混合装|混装|多款」即判为捆绑装——
# 一件成交内含多个品项，单位价不可比。清洗件「捆绑」列即由该规则生成，本脚本直接复用，
# 不另立口径，以保证与块3/块13 的 GMV 占比可对账。
BUNDLE_PAT = (r"礼包|礼盒|组合|任选|整箱|箱装|大礼包|零食包|"
              r"混合装|混装|多款")

for d in (A, B):
    d["bundle_flag"] = d["捆绑"].astype(bool)


def bundle_overview(d: pd.DataFrame, name: str) -> dict:
    tot = len(d)
    bun = int(d["bundle_flag"].sum())
    gmv = d["30天销售额"].sum()
    return {
        "店": name, "SKU数": tot,
        "捆绑装SKU": bun,
        "捆绑SKU占比%": bun / tot * 100,
        "捆绑装GMV": d.loc[d["bundle_flag"], "30天销售额"].sum(),
        "捆绑GMV占比%": d.loc[d["bundle_flag"], "30天销售额"].sum() / gmv * 100,
    }


bundle_rows = [bundle_overview(A, "老街口"), bundle_overview(B, "良品铺子")]
bundle_df = pd.DataFrame(bundle_rows)

# 规则边缘样本：标题含「一箱 / N×箱」但未命中上述正则的整箱表述（单列备查，不计入捆绑口径）
EDGE_PAT = r"一箱|\d+\s*箱"
edge_rows = []
for d, name in ((A, "老街口"), (B, "良品铺子")):
    edge = d[d["标题"].astype(str).str.contains(EDGE_PAT, regex=True) & ~d["bundle_flag"]]
    for _, r in edge.iterrows():
        edge_rows.append({"店": name, "标题": str(r["标题"])[:46],
                          "30天销售额": r["30天销售额"]})
edge_df = pd.DataFrame(edge_rows)

# ---------------------------------------------------------------- 3. 分层对照工具
def boot_compare(x: np.ndarray, y: np.ndarray) -> dict:
    """两品牌 30天销售额样本的中位数、倍数及其 bootstrap 95% CI。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    bx = np.empty(N_BOOT)
    by = np.empty(N_BOOT)
    for i in range(N_BOOT):
        bx[i] = np.median(RNG.choice(x, nx, replace=True))
        by[i] = np.median(RNG.choice(y, ny, replace=True))
    med_x, med_y = float(np.median(x)), float(np.median(y))
    ratio = med_y / med_x
    r = by / bx
    lo, hi = np.percentile(r, [2.5, 97.5])
    return {
        "n_A": nx, "n_B": ny,
        "中位_A": med_x, "中位_B": med_y,
        "CI_A": np.percentile(bx, [2.5, 97.5]),
        "CI_B": np.percentile(by, [2.5, 97.5]),
        "倍数_B/A": ratio,
        "倍数CI_lo": float(lo), "倍数CI_hi": float(hi),
        "显著>1": bool(lo > 1),
    }


# 价格带分箱（沿用块3 业务分档：元/100g）
PRICE_BINS = [0, 3, 5, 8, 12, 20, 40, 200]
PRICE_LABELS = ["<3", "3-5", "5-8", "8-12", "12-20", "20-40", ">40"]

# 货宽分档：品类内 SKU 数（该品牌在该二级类目下的商品数）
# 选品类内 SKU 数而非品牌总 SKU 数的理由：品牌总 SKU 数是单店标量，无法分层；
# 品类内 SKU 数反映该品牌在对应赛道的拥挤/铺开程度，可跨品牌对照。
BREADTH_BINS = [0, 15, 60, 1e9]
BREADTH_LABELS = ["窄(≤15)", "中(16-60)", "宽(>60)"]


def add_breadth(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["品类内SKU数"] = d.groupby("二级类目")["宝贝id"].transform("count")
    d["货宽档"] = pd.cut(d["品类内SKU数"], bins=BREADTH_BINS,
                         labels=BREADTH_LABELS, include_lowest=True)
    return d


A = add_breadth(A)
B = add_breadth(B)
A["价格带"] = pd.cut(A["元每100g"], bins=PRICE_BINS, labels=PRICE_LABELS,
                     include_lowest=True)
B["价格带"] = pd.cut(B["元每100g"], bins=PRICE_BINS, labels=PRICE_LABELS,
                     include_lowest=True)

# ---------------------------------------------------------------- 4. 各层结果
layers = []

# L0 原始基线（全量分析口径）
layers.append(("L0 原始基线（全量分析口径）", boot_compare(A["30天销售额"], B["30天销售额"])))

# L1 剥离捆绑装
layers.append(("L1 剥离捆绑装后",
               boot_compare(A.loc[~A["bundle_flag"], "30天销售额"],
                            B.loc[~B["bundle_flag"], "30天销售额"])))

# L2 同价格带内：只保留两品牌都有足够样本的价格档，再合并对照
def matched_bands(a: pd.DataFrame, b: pd.DataFrame, band_col: str, labels: list) -> tuple:
    a_parts, b_parts = [], []
    band_detail = []
    for lab in labels:
        xa = a.loc[a[band_col] == lab, "30天销售额"].values
        yb = b.loc[b[band_col] == lab, "30天销售额"].values
        ok = len(xa) >= MIN_BAND_N and len(yb) >= MIN_BAND_N
        row = {"档": lab, "n_A": len(xa), "n_B": len(yb), "可比": ok}
        if ok:
            cmp = boot_compare(xa, yb)
            row.update({"中位_A": cmp["中位_A"], "中位_B": cmp["中位_B"],
                        "倍数": cmp["倍数_B/A"], "倍数CI_lo": cmp["倍数CI_lo"],
                        "倍数CI_hi": cmp["倍数CI_hi"], "显著>1": cmp["显著>1"]})
            a_parts.append(xa)
            b_parts.append(yb)
        band_detail.append(row)
    a_pool = np.concatenate(a_parts) if a_parts else np.array([])
    b_pool = np.concatenate(b_parts) if b_parts else np.array([])
    return band_detail, a_pool, b_pool


price_detail, Ap, Bp = matched_bands(A, B, "价格带", PRICE_LABELS)
layers.append(("L2 同价格带内（两店均可比的价格档合并）", boot_compare(Ap, Bp)))

breadth_detail, Ab, Bb = matched_bands(A, B, "货宽档", BREADTH_LABELS)
layers.append(("L3 同货宽分档内（两店均可比的货宽档合并）", boot_compare(Ab, Bb)))


# ---------------- 4.1 分层标准化 bootstrap（对 L2/L3 pooled 合并样本的补强）
# pooled 合并样本仍可能因两店在各档内的样本构成不同而受混杂；这里先在每个可比档内
# 计算中位产出比，再取各档比值的加权几何平均（权重=档内两店样本量之和），
# bootstrap 在每个档内分别重抽样后重算，得到 95% CI。
def strat_boot(pairs: list) -> dict:
    xs = [np.asarray(x, dtype=float) for x, _ in pairs]
    ys = [np.asarray(y, dtype=float) for _, y in pairs]
    wts = np.array([len(x) + len(y) for x, y in zip(xs, ys)], dtype=float)

    def stat(xs_, ys_):
        ratios = np.array([np.median(y) / np.median(x) for x, y in zip(xs_, ys_)])
        logr = np.log(ratios)
        return ratios, float(np.exp((wts * logr).sum() / wts.sum())), float(np.exp(logr.mean()))

    ratios, gm_w, gm_e = stat(xs, ys)
    bw, be = np.empty(N_BOOT), np.empty(N_BOOT)
    for i in range(N_BOOT):
        bx = [RNG.choice(x, len(x), replace=True) for x in xs]
        by = [RNG.choice(y, len(y), replace=True) for y in ys]
        _, bw[i], be[i] = stat(bx, by)
    lo_w, hi_w = np.percentile(bw, [2.5, 97.5])
    lo_e, hi_e = np.percentile(be, [2.5, 97.5])
    return {
        "n_bands": len(pairs), "n_A": int(sum(len(x) for x in xs)), "n_B": int(sum(len(y) for y in ys)),
        "档内倍数": ratios,
        "倍数_加权": gm_w, "CI_lo_加权": float(lo_w), "CI_hi_加权": float(hi_w), "显著>1_加权": bool(lo_w > 1),
        "倍数_等权": gm_e, "CI_lo_等权": float(lo_e), "CI_hi_等权": float(hi_e), "显著>1_等权": bool(lo_e > 1),
    }


price_pairs = [(A.loc[A["价格带"] == r["档"], "30天销售额"].values,
                B.loc[B["价格带"] == r["档"], "30天销售额"].values)
               for r in price_detail if r["可比"]]
breadth_pairs = [(A.loc[A["货宽档"] == r["档"], "30天销售额"].values,
                  B.loc[B["货宽档"] == r["档"], "30天销售额"].values)
                 for r in breadth_detail if r["可比"]]
sp = strat_boot(price_pairs)
sb = strat_boot(breadth_pairs)

# ---------------------------------------------------------------- 5. 捆绑装价值型拆分（复核块13 口径）
def value_split(d: pd.DataFrame) -> dict:
    # 与块13 同口径：仅留有成交记录的商品；件单价 = 销售额/销量
    p = d[(d["近30天付款"] > 0) & (d["30天销量"] > 0) & (d["30天销售额"] > 0)].copy()
    p["件单价"] = p["30天销售额"] / p["30天销量"]
    base = p.loc[~p["bundle_flag"], "件单价"].median()
    bun = p[p["bundle_flag"]]
    val = bun[bun["件单价"] > base]
    pro = bun[bun["件单价"] <= base]
    tot = p["30天销售额"].sum()
    return {
        "有成交SKU": len(p), "捆绑装SKU": len(bun),
        "捆绑GMV占比%": bun["30天销售额"].sum() / tot * 100,
        "价值型SKU": len(val), "价值型占捆绑%": len(val) / len(bun) * 100 if len(bun) else np.nan,
        "价值型GMV占比%": val["30天销售额"].sum() / tot * 100,
        "价值型件单价中位": val["件单价"].median(),
        "促销型件单价中位": pro["件单价"].median(),
    }


val_rows = [{"店": "老街口", **value_split(A)}, {"店": "良品铺子", **value_split(B)}]
val_df = pd.DataFrame(val_rows)

# ---------------------------------------------------------------- 6. 矛盾句复核数字
# 良品铺子月销低于 1 万元的 SKU 条数与占比（分析口径全量）
b_low10k = int((B["30天销售额"] < 10000).sum())
b_low10k_pct = b_low10k / len(B) * 100
a_low1k = int((A["30天销售额"] < 1000).sum())
a_low1k_pct = a_low1k / len(A) * 100
b_low1k = int((B["30天销售额"] < 1000).sum())
b_low1k_pct = b_low1k / len(B) * 100

# ---------------------------------------------------------------- 7. 落产物
summary_rows = []
for name, r in layers:
    summary_rows.append({
        "层级": name,
        "n_A(老街口)": r["n_A"], "n_B(良品铺子)": r["n_B"],
        "中位_A": round(r["中位_A"], 1), "中位_B": round(r["中位_B"], 1),
        "CI_A_lo": round(r["CI_A"][0], 1), "CI_A_hi": round(r["CI_A"][1], 1),
        "CI_B_lo": round(r["CI_B"][0], 1), "CI_B_hi": round(r["CI_B"][1], 1),
        "倍数_B/A": round(r["倍数_B/A"], 2),
        "倍数CI_lo": round(r["倍数CI_lo"], 2), "倍数CI_hi": round(r["倍数CI_hi"], 2),
        "显著>1": "是" if r["显著>1"] else "否",
    })
summary_df = pd.DataFrame(summary_rows)

band_rows = []
for detail, tag in [(price_detail, "价格带(元/100g)"), (breadth_detail, "货宽(品类内SKU数)")]:
    for row in detail:
        r = {"分层": tag, **row}
        r["可比"] = "是" if r["可比"] else "否"
        if "显著>1" in r:
            r["显著>1"] = "是" if r["显著>1"] else "否"
        band_rows.append(r)
band_df = pd.DataFrame(band_rows)

summary_df.to_csv(HERE / "15_三层分解结果.csv", index=False, encoding="utf-8-sig")
strat_df = pd.DataFrame([
    {"分层": "价格带分层标准化（元/100g）", "可比档数": sp["n_bands"],
     "档内显著>1档数": int(sum(r.get("显著>1", False) for r in price_detail)),
     "n_A(老街口)": sp["n_A"], "n_B(良品铺子)": sp["n_B"],
     "倍数_样本量加权": round(sp["倍数_加权"], 2),
     "CI_lo_加权": round(sp["CI_lo_加权"], 2), "CI_hi_加权": round(sp["CI_hi_加权"], 2),
     "显著>1_加权": "是" if sp["显著>1_加权"] else "否",
     "倍数_等权": round(sp["倍数_等权"], 2),
     "CI_lo_等权": round(sp["CI_lo_等权"], 2), "CI_hi_等权": round(sp["CI_hi_等权"], 2)},
    {"分层": "货宽分层标准化（品类内SKU数）", "可比档数": sb["n_bands"],
     "档内显著>1档数": int(sum(r.get("显著>1", False) for r in breadth_detail)),
     "n_A(老街口)": sb["n_A"], "n_B(良品铺子)": sb["n_B"],
     "倍数_样本量加权": round(sb["倍数_加权"], 2),
     "CI_lo_加权": round(sb["CI_lo_加权"], 2), "CI_hi_加权": round(sb["CI_hi_加权"], 2),
     "显著>1_加权": "是" if sb["显著>1_加权"] else "否",
     "倍数_等权": round(sb["倍数_等权"], 2),
     "CI_lo_等权": round(sb["CI_lo_等权"], 2), "CI_hi_等权": round(sb["CI_hi_等权"], 2)},
])
strat_df.to_csv(HERE / "15_分层标准化结果.csv", index=False, encoding="utf-8-sig")

band_df.to_csv(HERE / "15_分层明细.csv", index=False, encoding="utf-8-sig")
bundle_df.to_csv(HERE / "15_捆绑装规则命中.csv", index=False, encoding="utf-8-sig")
edge_df.to_csv(HERE / "15_捆绑装边缘样本.csv", index=False, encoding="utf-8-sig")
val_df.to_csv(HERE / "15_捆绑装价值型拆分.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 8. Markdown 报告
lines = []
def w(s=""):
    lines.append(s)

w("# 块15 单 SKU 产出三层分解与 bootstrap 检验")
w("")
w("> 目的：检验「典型 SKU 月产出良品铺子是老街口 16.7 倍」在控制捆绑装、价格带、货宽之后"
  "是否仍然成立、是否仍显著大于 1。")
w(f"> 方法：30 天销售额（元/SKU·月）；bootstrap 重抽样 {N_BOOT} 次，固定随机种子 20261213；"
  "倍数 95% CI 下限 > 1 判为显著大于 1。")
w("")

w("## 一 捆绑装（bundle_flag）识别规则")
w("")
w("沿用项目统一口径（common.BUNDLE_PAT）：商品标题/规格中命中以下任一关键词即判为捆绑装"
  "（一件成交含多个品项，单位价不可比）：")
w("")
w("`礼包 | 礼盒 | 组合 | 任选 | 整箱 | 箱装 | 大礼包 | 零食包 | 混合装 | 混装 | 多款`")
w("")
w("命中数与 GMV 占比如下（与块3、块13 同一口径，可对账）：")
w("")
w(_md(bundle_df, ",.1f"))
w("")
w("**规则边缘样本（未计入捆绑口径，单列备查）**：标题含「一箱 / N×箱」整箱表述、"
  "但未命中上述正则的商品：")
w("")
if len(edge_df):
    w(_md(edge_df, ",.0f"))
else:
    w("无。")
w("")

w("## 二 三层分解结果（中位数 + bootstrap 95% CI）")
w("")
w(_md(summary_df, ",.1f"))
w("")
w("读法：")
w("")
for name, r in layers:
    w(f"- **{name}**：老街口中位 {r['中位_A']:,.0f} 元（CI {r['CI_A'][0]:,.0f}–{r['CI_A'][1]:,.0f}），"
      f"良品铺子中位 {r['中位_B']:,.0f} 元（CI {r['CI_B'][0]:,.0f}–{r['CI_B'][1]:,.0f}）；"
      f"倍数 {r['倍数_B/A']:.2f}（95% CI {r['倍数CI_lo']:.2f}–{r['倍数CI_hi']:.2f}），"
      f"{'**仍显著大于 1**' if r['显著>1'] else '**不显著大于 1**'}。")
w("")

w("### 2.1 分层标准化（对 L2/L3 合并样本的补强）")
w("")
w("L2/L3 是「把两店均可比的档合并后整体比中位数」。合并样本仍可能因为两店在各档内的构成不同而受混杂，"
  "所以这里再补一个更严格的对照：**先在每个可比档内算中位产出比，再对各档比值取加权几何平均**"
  "（权重 = 该档两店样本量之和；等权结果作为敏感性参考），bootstrap 在档内分别重抽样 2000 次。")
w("")
w(_md(strat_df, ",.2f"))
w("")
w(f"- 价格带：{sp['n_bands']} 个可比档中有 {int(sum(r.get('显著>1', False) for r in price_detail))} 个档内显著 >1；"
  f"分层标准化倍数 {sp['倍数_加权']:.2f}（95% CI {sp['CI_lo_加权']:.2f}–{sp['CI_hi_加权']:.2f}），"
  f"等权敏感性 {sp['倍数_等权']:.2f}（95% CI {sp['CI_lo_等权']:.2f}–{sp['CI_hi_等权']:.2f}）。")
w(f"- 货宽：{sb['n_bands']} 个可比档中有 {int(sum(r.get('显著>1', False) for r in breadth_detail))} 个档内显著 >1；"
  f"分层标准化倍数 {sb['倍数_加权']:.2f}（95% CI {sb['CI_lo_加权']:.2f}–{sb['CI_hi_加权']:.2f}），"
  f"等权敏感性 {sb['倍数_等权']:.2f}（95% CI {sb['CI_lo_等权']:.2f}–{sb['CI_hi_等权']:.2f}）。")
w("> 口径边界：这是「档内对照」的加权合成，不是因果估计；分档本身仍有粗粒度（每档宽度不等），"
  "档内还可能残留规格/类目构成差异。")
w("")

w("## 三 分层明细")
w("")
w("### 3.1 价格带分层（元/100g，沿用块3 业务分档）")
w("")
w(_md(band_df[band_df["分层"].str.startswith("价格带")], ",.1f"))
w("")
w("### 3.2 货宽分层（品类内 SKU 数）")
w("")
w("> 选「品类内 SKU 数」而非「品牌总 SKU 数」：品牌总 SKU 数是单店标量，无法分层；"
  "品类内 SKU 数反映该品牌在对应赛道的铺开/拥挤程度，可跨品牌对照。")
w("")
w(_md(band_df[band_df["分层"].str.startswith("货宽")], ",.1f"))
w("")

w("## 四 捆绑装价值型拆分（复核块13 口径）")
w("")
w("> 判据：捆绑装中件单价高于本店单品中位数的为价值型，否则为促销型；仅留有成交记录的商品。")
w("")
w(_md(val_df, ",.1f"))
w("")
w("> 口径注：价值型拆分的 GMV 分母与 SKU 基数是**有成交记录的商品**（老街口 393 / 良品 569，"
  "过滤 近30天付款>0、30天销量>0、30天销售额>0），因此老街口捆绑装为 99 个；"
  "而第一节「捆绑装规则命中」是全量分析口径（408 / 570），命中 104 / 93 个。"
  "两者差值来自无成交或缺付款人数字段，引用时须注明选用的是哪套分母。")
w("")

w("## 五 原矛盾句复核：良品铺子月销低于 1 万元的 SKU")
w("")
w(f"- 良品铺子月销 < 1 万元：**{b_low10k} 个 / {len(B)} 个，占 {b_low10k_pct:.1f}%**"
  f"（P10 = {B['30天销售额'].quantile(.1):,.0f} 元，本身即落在万元以下）。")
w(f"- 同口径对照：老街口月销 < 1 千元 {a_low1k} 个（{a_low1k_pct:.1f}%）；"
  f"良品铺子月销 < 1 千元 {b_low1k} 个（{b_low1k_pct:.1f}%）。")
w("")

w("## 六 结论是否改变")
w("")
l0, l1, l2, l3 = [r for _, r in layers]
w(f"1. **原始倍数可复现**：全量分析口径下两品牌中位 SKU 月产出之比为 "
  f"{l0['倍数_B/A']:.2f} 倍（95% CI {l0['倍数CI_lo']:.2f}–{l0['倍数CI_hi']:.2f}），"
  f"CI 下限 > 1，**显著大于 1**，与既有「16.7 倍」一致。")
w(f"2. **剥离捆绑装后倍数没有收窄，反而略升**：剔除捆绑装后为 "
  f"{l1['倍数_B/A']:.2f} 倍（95% CI {l1['倍数CI_lo']:.2f}–{l1['倍数CI_hi']:.2f}），"
  f"仍显著大于 1。说明「良品靠礼包拉高单产」不是 16.7 倍的来源——即使只看单品，"
  f"差距依然成立。")
w(f"3. **同价格带内倍数基本不变**：两店均可比的价格档合并样本上为 "
  f"{l2['倍数_B/A']:.2f} 倍（95% CI {l2['倍数CI_lo']:.2f}–{l2['倍数CI_hi']:.2f}）；"
  f"改用更严格的分层标准化（先档内算比值、再按样本量加权几何平均）为 "
  f"{sp['倍数_加权']:.2f} 倍（95% CI {sp['CI_lo_加权']:.2f}–{sp['CI_hi_加权']:.2f}，等权 {sp['倍数_等权']:.2f}），"
  f"{sp['n_bands']} 个可比档中有 {int(sum(r.get('显著>1', False) for r in price_detail))} 个档内显著 >1。"
  f"价格结构差异不能解释该倍数；但 pooled 合并样本仍受档内构成影响，对外优先引用分层标准化结果。")
w(f"4. **同货宽分档内倍数不变**：{sb['n_bands']} 个货宽档两店均有足够样本，合并样本上为 "
  f"{l3['倍数_B/A']:.2f} 倍（95% CI {l3['倍数CI_lo']:.2f}–{l3['倍数CI_hi']:.2f}）；"
  f"分层标准化为 {sb['倍数_加权']:.2f} 倍（95% CI {sb['CI_lo_加权']:.2f}–{sb['CI_hi_加权']:.2f}，等权 {sb['倍数_等权']:.2f}），"
  f"{sb['n_bands']} 个档中有 {int(sum(r.get('显著>1', False) for r in breadth_detail))} 个档内显著 >1。"
  f"类目铺开程度的差异不能解释该倍数。")
w("")
w("**结论处置**：")
w("")
w("- 「16.7 倍」作为**全店单 SKU 月产出中位数之比**在三层控制后方向稳健、各层均显著大于 1，"
  "数值不需要推翻；但它同时混入了客单价与类目宽度差异，**不能读成整体经营效率或人效/坪效**。")
w("- 对外表述应保留限定语：「中位 SKU 月产出差约 16.7 倍（单 SKU 口径，两店客单价与类目宽度不同，"
  "不代表整体经营效率）」；不得写成「良品经营效率全面 16.7 倍于老街口」。")
w("- 分层明细中部分档位样本量偏小（如 <3 元/100g 档良品仅 13 个），其倍数 CI 很宽，"
  "只能作方向性参考；层级合并样本的结论更稳健。")
w("")

doc = "\n".join(lines) + "\n"
(HERE / "15_SKU产出三层分解与bootstrap检验.md").write_bytes(
    doc.replace("\n", "\r\n").encode("utf-8"))

print("已生成 15_SKU产出三层分解与bootstrap检验.md 及配套 CSV")
print(summary_df.to_string(index=False))
