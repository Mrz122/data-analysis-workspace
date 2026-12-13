# -*- coding: utf-8 -*-
"""阶段 6c · 稳健性检验（滚动九窗口）

单窗口上「加了周期日历就明显改善」看着很确定。本脚本把评估窗向前滚动九个窗口，
对同一组特征重复实验，用配对 t 检验判断单窗结论能不能站住。

产出 out/06c_滚动窗口稳健性.md / .csv。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, FIG, HORIZON, CLOSED_DAYS, N_STARTS
import data as D
import metrics as M
import features as F
import numpy as np
import pandas as pd


buf = []


def p(s=""):
    buf.append(str(s))


BACKS = [0, 1, 2, 3, 4, 6, 8, 12, 16]
CLOSED = CLOSED_DAYS
rows = []
for b in BACKS:
    ds = F.Dataset(verbose=False, back=b)
    if any(d in CLOSED for d in ds.ev_dates):
        print(f"  back={b} 跳过（评估窗含 12-25 停业日）")
        continue

    Xev, yev, mev = ds.eval_set(full=True)   # 只取 y 与日期，特征列以各方案自己的 feats 重建
    out = {}
    for tag, feats in (("E0", F.BASE_FEAT), ("E1", F.BASE_FEAT + F.CAL_FEAT)):
        Xf, yf, Xv, yv, _ = ds.fit_split(feats)
        m = F.fit_lgb(Xf, yf, Xv, yv, feats, objective="tweedie")
        Xe, _, _ = ds.eval_set(feats)
        pr = np.clip(m.predict(Xe), 0, None)
        err = pr - yev
        out[tag] = (float(np.abs(err).sum() / np.abs(yev).sum()), float(err.sum() / yev.sum()))
        del Xf, yf, Xv, yv, Xe
    rows.append({
        "back": b,
        "评估窗": f"{ds.ev_dates[0].date()} ~ {ds.ev_dates[-1].date()}",
        "E0 WAPE": out["E0"][0], "E1 WAPE": out["E1"][0],
        "E0 BIAS": out["E0"][1], "E1 BIAS": out["E1"][1],
        "WAPE 差": out["E1"][0] - out["E0"][0], "BIAS 差": out["E1"][1] - out["E0"][1],
    })
    print(f"  back={b} {rows[-1]['评估窗']} E0={out['E0'][0]:.2%} E1={out['E1'][0]:.2%} "
          f"差={rows[-1]['WAPE 差']*100:+.2f}pp")
    del Xev, yev, mev, ds

r = pd.DataFrame(rows)

# 抬头里的单窗成绩用 back=0 本窗口实测值填，不写死历史数字
# （2026-10-31 起：上游 val_T7 修正后主模型口径变过，写死会静默过期）
_r0 = r.iloc[0]
buf[:0] = [
    "# 06c 稳健性检验报告 · 周期日历的九窗口重复实验",
    "",
    f"> 背景：03 消融里的 E1（基准 + 周期日历）在默认评估窗（{_r0['评估窗']}）上把 WAPE 从 "
    f"{_r0['E0 WAPE']:.2%} 降到 {_r0['E1 WAPE']:.2%}（{_r0['WAPE 差'] * 100:+.2f}pp）、"
    f"BIAS 从 {_r0['E0 BIAS']:+.2%} 降到 {_r0['E1 BIAS']:+.2%}。"
    "但**只有一个窗口**，必须先排除偶然。",
    "",
    "> 检验方法：把评估窗从末尾往前移 back 个 16 天窗口，每个窗口重新训练，训练集只到该窗口起点。"
    "口径与 back=0 完全一致，特征时点按 T 截断。",
    "",
]

show = r.copy()
for c in ("E0 WAPE", "E1 WAPE", "E0 BIAS", "E1 BIAS"):
    show[c] = (show[c] * 100).round(2).map(lambda v: f"{v:.2f}%")
for c in ("WAPE 差", "BIAS 差"):
    show[c] = (show[c] * 100).round(2).map(lambda v: f"{v:+.2f}pp")

p("## 一、九个窗口的逐窗结果")
p()
p(M.md(show[["back", "评估窗", "E0 WAPE", "E1 WAPE", "WAPE 差", "E0 BIAS", "E1 BIAS", "BIAS 差"]], "{:,.2f}"))
p()

win_w = int((r["WAPE 差"] < 0).sum())
win_b = int((r["BIAS 差"] < 0).sum())
n = len(r)
p(f"- **WAPE 上 A 组优于基准的窗口：{win_w}/{n}**，平均改善 "
  f"**{r['WAPE 差'].mean()*100:+.2f}pp**（中位 {r['WAPE 差'].median()*100:+.2f}pp）")
p(f"- **BIAS 上 A 组优于基准的窗口：{win_b}/{n}**，平均改变 "
  f"**{r['BIAS 差'].mean()*100:+.2f}pp**（中位 {r['BIAS 差'].median()*100:+.2f}pp）")
p(f"- 改善幅度的极差：最好 {r['WAPE 差'].min()*100:+.2f}pp、最差 {r['WAPE 差'].max()*100:+.2f}pp")
p()

# 逐窗差异的 t 检验（配对）
from scipy.stats import wilcoxon, ttest_rel
if n >= 5:
    t_stat, t_p = ttest_rel(r["E0 WAPE"], r["E1 WAPE"])
    try:
        w_stat, w_p = wilcoxon(r["E0 WAPE"], r["E1 WAPE"])
    except ValueError:
        w_p = np.nan
    p(f"**配对检验**：t 检验 p = {t_p:.4f}；Wilcoxon 符号秩检验 p = {w_p:.4f}"
      f"（n = {n} 个窗口，窗口之间有重叠，p 值只能当参考，不能当严格推断）")
    p()
    if t_p < 0.05 and win_w >= n - 1:
        p("→ **结论：A 组的改善在多数窗口上成立**，不是单个窗口的偶然。可以采纳为改进方案。")
    elif t_p < 0.05:
        p(f"→ A 组平均改善显著，但 {n-win_w} 个窗口上反而变差，说明**改善依赖具体窗口**，"
          "不能无条件采纳；应说明适用条件。")
    else:
        p("→ **结论：A 组的改善不稳健**，平均值虽为负，但跨窗口波动大到无法与噪声区分。"
          "**不得写进文档或结论。**")
    p()

r.to_csv(OUT / "06c_滚动窗口稳健性.csv", index=False, encoding="utf-8-sig")
(OUT / "06c_滚动窗口稳健性.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
print(f"\n[OK] {OUT/'06c_滚动窗口稳健性.md'}")
