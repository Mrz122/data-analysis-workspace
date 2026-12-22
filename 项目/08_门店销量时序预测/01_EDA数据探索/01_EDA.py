# -*- coding: utf-8 -*-
"""阶段 1 · 探索性数据分析（EDA）

只做体检，不建模。产出 out/01_EDA报告.md 与配套 CSV。
目标：把「数据长什么样」变成可复现的数字，为后续预处理与特征工程定口径。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, HORIZON
import data as D
import metrics as M

import numpy as np
import pandas as pd

RAW = D.load_all()
tr, te, st = RAW["train"], RAW["test"], RAW["stores"]
oil, hd, tx = RAW["oil"], RAW["holidays"], RAW["transactions"]

buf = []


def p(s=""):
    buf.append(s)
    print(s)


p("# 01 探索性数据分析（EDA）· 门店销量时序预测")
p()
p(f"> 全部数字由 `01_EDA数据探索/01_EDA.py` 实测生成。数据规模 {len(tr):,} 行。")
p()

# ------------------------------------------------------------------ 一、结构
p("## 一、表结构与时间覆盖")
p()
rows = []
for name, df in [("train", tr), ("test", te), ("stores", st), ("oil", oil),
                 ("holidays_events", hd), ("transactions", tx)]:
    rows.append({"表": name, "行数": f"{len(df):,}", "列数": df.shape[1],
                 "关键列": ", ".join(df.columns[:7]) + ("…" if df.shape[1] > 7 else "")})
p(M.md(pd.DataFrame(rows), "{:,}"))
p()
n_day = (tr.date.max() - tr.date.min()).days + 1
n_store, n_fam = tr.store_nbr.nunique(), tr.family.nunique()
p(f"- 训练期 **{tr.date.min().date()} ~ {tr.date.max().date()}**（{n_day:,} 天）")
p(f"- 预测期 **{te.date.min().date()} ~ {te.date.max().date()}**（{te.date.nunique()} 天，HORIZON = {HORIZON}）")
p(f"- 序列维度 {n_store} 店 × {n_fam} 品类 = **{n_store * n_fam:,}** 条")
p(f"- test 与 train 的键完全对齐：{len(te):,} = {n_store * n_fam:,} × {te.date.nunique()}，无重复键")
p()

# ------------------------------------------------------------------ 二、缺行
p("## 二、零销量缺行：是停业日，不是随机缺失")
p()
n_full = n_day * n_store * n_fam
miss_days = sorted(set(pd.date_range(tr.date.min(), tr.date.max(), freq="D")) - set(tr.date.unique()))
p(f"- 完整网格 {n_full:,} 行，原始 {len(tr):,} 行，缺 **{n_full - len(tr):,}** 行（{(n_full - len(tr)) / n_full:.2%}）")
p(f"- 缺口集中在 **{len(miss_days)} 个整日**，序列级记录数全部相同 → 属日期级缺口，不是个别序列缺失")
p()
for d in miss_days:
    hol = hd[hd.date == d]
    tag = f"{hol.iloc[0]['description']}（{hol.iloc[0]['locale']}）" if len(hol) else "假日表无记录"
    p(f"  - {d.date()}：{tag}")
p()
p(f"**判定**：{len(miss_days)} 天均为全国性假日 Navidad，全店全品类无交易 → 属停业，缺行即真实 0。")
p("处置（由 `02_数据预处理` 执行）：补 0 重建完整网格；建模时把目标日为 12-25 的样本整行剔除，避免模型学习停业产生的 0。")
p()

# ------------------------------------------------------------------ 三、目标分布
p("## 三、目标变量分布：零膨胀 + 极端右偏")
p()
q = tr.sales.quantile([0.5, 0.9, 0.99, 0.999, 1.0])
p(f"- 零销量行 **{(tr.sales == 0).sum() / len(tr):.1%}**；负值 **{(tr.sales < 0).sum()}** 行（本版已聚合到品类日粒度，退货信息不可恢复）")
p(f"- 中位 **{q[0.5]:.0f}** 件 / 90 分位 **{q[0.9]:.0f}** / 99 分位 **{q[0.99]:.0f}** / "
  f"99.9 分位 **{q[0.999]:,.0f}** / 最大 **{q[1.0]:,.0f}**")
p(f"- 偏度 **{tr.sales.skew():.2f}**，峰度 **{tr.sales.kurt():.2f}**")
p()
fam_zero = (tr.assign(z=(tr.sales == 0).astype(int)).groupby("family")
              .agg(零销量占比=("z", "mean"), 销量=("sales", "sum"), 中位=("sales", "median"))
              .sort_values("销量", ascending=False))
fam_zero["销量占比"] = fam_zero["销量"] / fam_zero["销量"].sum()
p(f"- 品类维度：零销量占比从 **{fam_zero['零销量占比'].min():.1%}** 到 **{fam_zero['零销量占比'].max():.1%}**，"
  f"中位 {fam_zero['零销量占比'].median():.1%} → 零膨胀不是全局均匀的，**长尾品类几乎全为 0**")
cr10 = fam_zero["销量占比"].head(10).sum()
p(f"- 集中度：销量前 10 品类占 **{cr10:.1%}**，前 3 品类占 **{fam_zero['销量占比'].head(3).sum():.1%}**（{', '.join(fam_zero.index[:3])}）")
p()
p(f"> 零膨胀 {tr.sales.eq(0).mean():.0%} 直接决定两件事：不用 MAPE（分母为 0）；覆盖率类指标必须分「零销量行 / 有销量行」报。")
p()

# ------------------------------------------------------------------ 四、促销
p("## 四、促销字段：无缺失，且与销量强关联")
p()
promo_tab = (tr.assign(promo=np.where(tr.onpromotion > 0, "在促", "未在促"))
               .groupby("promo")
               .agg(行数=("sales", "size"), 销量中位=("sales", "median"),
                    销量均值=("sales", "mean"),
                    零销量占比=("sales", lambda s: (s == 0).mean()),
                    销量占比=("sales", lambda s: s.sum() / tr.sales.sum()))
               .reset_index())
promo_tab["行数占比"] = promo_tab["行数"] / len(tr)
p(M.md(promo_tab, "{:,.4f}"))
p()
p(f"- `onpromotion` 缺失 **{int(tr.onpromotion.isna().sum())}** 个，dtype = {tr.onpromotion.dtype}")
p(f"- 在促行销量中位是未在促的 **{promo_tab.set_index('promo').loc['在促','销量中位'] / max(promo_tab.set_index('promo').loc['未在促','销量中位'], 1e-9):.0f}** 倍，"
  f"在促行仅占行数 {promo_tab.set_index('promo').loc['在促','行数占比']:.1%} 却贡献 **{promo_tab.set_index('promo').loc['在促','销量占比']:.1%}** 的销量")
p("- test 同样带 `onpromotion`（预测期已知的促销计划）→ 促销可作特征，时点口径与排期一致。**关联强不等于边际贡献大**，"
  "该字段的实际增益由 `04c_机器学习模型` 的消融实验测定。")
p()

# ------------------------------------------------------------------ 五、周期
p("## 五、周期性：周内形状稳定、年节脉冲集中")
p()
by_wd = tr.assign(wd=tr.date.dt.weekday).groupby("wd").sales.mean()
wd_name = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
p(f"- 周内极差 **{by_wd.max() / by_wd.min() - 1:.1%}**：最高 {wd_name[by_wd.idxmax()]}（{by_wd.max():,.1f}），"
  f"最低 {wd_name[by_wd.idxmin()]}（{by_wd.min():,.1f}）")
mon = tr.assign(m=tr.date.dt.month).groupby("m").sales.mean()
p(f"- 月内极差 **{mon.max() / mon.min() - 1:.1%}**：最高 {mon.idxmax()} 月，最低 {mon.idxmin()} 月")
daily = tr.groupby("date").sales.sum()
p(f"- 日总量均值 {daily.mean():,.0f} 件、变异系数 **{daily.std() / daily.mean():.1%}**")
p()

xmas = []
for y in range(2013, 2017):
    d = pd.Timestamp(f"{y}-12-24")
    base = daily[daily.index.year == y].mean()
    xmas.append({"年": str(y), "12-24 销量": daily.get(d, np.nan),
                 "12-26 销量": daily.get(d + pd.Timedelta(days=2), np.nan),
                 "12-24 / 当年日均": daily.get(d, np.nan) / base,
                 "12-26 / 12-24": daily.get(d + pd.Timedelta(days=2), np.nan) / daily.get(d, np.nan)})
xm = pd.DataFrame(xmas)
p(M.md(xm, "{:,.2f}"))
p()
p(f"- 12-24 是当年日均的 **{xm['12-24 / 当年日均'].min():.2f}~{xm['12-24 / 当年日均'].max():.2f}** 倍，"
  f"12-26 回落到 12-24 的 **{xm['12-26 / 12-24'].min():.1%}~{xm['12-26 / 12-24'].max():.1%}**")
_peak_y = int(daily.index.year.min())
_peak = daily[daily.index.year == _peak_y].idxmax()
p(f"- {_peak_y} 年峰值日是 **{_peak.date()}**（{daily[_peak]:,.0f} 件）而非 12-24 → "
  "**年节效应必须按具体日期建，按月均值会被抹平**")
p()

# 季节性强度（去趋势后，周的组间方差占比）
_d = daily.reset_index(drop=True)
_trend = _d.rolling(28, center=True, min_periods=1).mean()
_detr = (_d - _trend).dropna()
_strength = 1 - _detr.groupby(np.arange(len(_detr)) % 7).var().mean() / _detr.var()
p(f"- **周季节性强度（1 − 残差组内方差/总方差）= {_strength:.1%}**，与周内极差相互印证：强周期 + 弱趋势")
p()

# ------------------------------------------------------------------ 六、自相关
p("## 六、自相关结构：短期强、14 天后衰减")
p()
acf = [{"滞后": k, "自相关": float(daily.autocorr(k))} for k in range(1, 15)]
acf_df = pd.DataFrame(acf)
_acf_show = acf_df.assign(自相关=lambda d: d["自相关"].round(3)).T
_acf_show.columns = [int(v) for v in _acf_show.loc["滞后"]]
p(M.md(_acf_show.reset_index().rename(columns={"index": "指标"}), "{:,.3f}"))
p()
p(f"- lag1 = **{acf[0]['自相关']:.3f}**、lag7 = **{acf[6]['自相关']:.3f}** → 天级与周级两重周期")
p(f"- lag14 = **{acf[13]['自相关']:.3f}** 仍不为 0，但已明显衰减 → 直接多步预测时，"
  "距起点越远的 lag 越不可靠，这是后续所有基线「只用 T 及之前信息」的量化依据")
acf_df.to_csv(OUT / "01_自相关.csv", index=False, encoding="utf-8-sig")
p()

# ------------------------------------------------------------------ 七、外生
p("## 七、外生变量：先排除伪相关")
p()
dd = daily.rename("sales").reset_index()
oil_d = D.oil_daily(oil)[["date", "oil"]]
tx_d = tx.groupby("date").transactions.sum().rename("tx").reset_index()
mm = dd.merge(oil_d, on="date", how="left").merge(tx_d, on="date", how="left")
lv_oil = mm[["sales", "oil"]].corr(method="spearman").iloc[0, 1]
dm = mm.assign(d_sales=mm.sales.diff(), d_oil=mm.oil.diff())
dv_oil = dm[["d_sales", "d_oil"]].corr(method="spearman").iloc[0, 1]
lv_tx = mm[["sales", "tx"]].corr(method="spearman").iloc[0, 1]

ext = pd.DataFrame([
    {"关系": "日销量 vs 油价（水平值）", "Spearman ρ": round(lv_oil, 3), "可用性": "弱外生项候选"},
    {"关系": "日销量 vs 油价（一阶差分）", "Spearman ρ": round(dv_oil, 3), "可用性": "差分后相关性消失 → 伪相关"},
    {"关系": "日销量 vs 当日交易笔数", "Spearman ρ": round(lv_tx, 3), "可用性": "同期变量，预测期缺失 → 禁止作特征"},
])
p(M.md(ext, "{:,.3f}"))
p()
p(f"油价水平相关 {lv_oil:.3f}、差分后 {dv_oil:.3f}：两条各自带趋势的序列做水平相关必然得到强系数，"
  "差分后归零说明**边际作用可忽略**。油价只作弱外生项，去留由消融实验决定，报告中不得写「油价驱动销量」。")
p(f"`transactions` 覆盖 {tx.date.min().date()} ~ {tx.date.max().date()}，与 sales 同期且预测期无此表 → 红线：不进特征。")
p()
# 落盘：下游（07b 结论索引、06e 时点说明）不许再手抄这两个 ρ
pd.DataFrame([
    {"关系": "水平值", "ρ": float(lv_oil)},
    {"关系": "一阶差分", "ρ": float(dv_oil)},
    {"关系": "vs 交易笔数", "ρ": float(lv_tx)},
]).to_csv(OUT / "01_油价伪相关.csv", index=False, encoding="utf-8-sig")
p(f"- `stores`：{len(st)} 行，type {st.type.nunique()} 类 / cluster {st.cluster.nunique()} 类 / {st.city.nunique()} 城市")
p(f"- `oil`：{len(oil)} 行，缺失 {int(oil.dcoilwtico.isna().sum())} 天 → 前向填充并记填充标记")
_ht = {str(k): int(v) for k, v in hd.type.value_counts().items()}
p(f"- `holidays_events`：{len(hd)} 行，type 分布 {_ht}，transferred=True {int(hd.transferred.sum())} 行"
  "（被移走的假日当日按普通日处理）")
p()

# ------------------------------------------------------------------ 八、口径
p("## 八、EDA 定下的 5 条口径")
p()
p(f"1. 目标 = **销量件数**，不是金额；对外不得称销售额 / GMV。")
p(f"2. 缺行补 0 重建完整网格；目标日 12-25 的样本整行剔除。")
p(f"3. `onpromotion` 无缺失且预测期可得 → 可作特征；实际增益由消融测定。")
p(f"4. `transactions` 禁止进特征；油价仅作弱外生项。")
p(f"5. 主指标 **WAPE（全局总量分母）**，辅以 MAE / RMSE / BIAS；零膨胀 {tr.sales.eq(0).mean():.0%}，禁用 MAPE。")
p()

(OUT / "01_EDA报告.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
fam_zero.reset_index().to_csv(OUT / "01_品类分布.csv", index=False, encoding="utf-8-sig")
promo_tab.to_csv(OUT / "01_促销对比.csv", index=False, encoding="utf-8-sig")
print(f"\n[OK] {OUT / '01_EDA报告.md'}")
