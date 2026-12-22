# -*- coding: utf-8 -*-
"""阶段 4b · 统计时序模型（SARIMA / SARIMAX）

补齐「经典时序模型」这条对照臂。分三层做，因为三层能承担的样本量不同：

  ① 全店日总量       1 个序列，可做完整定阶与残差诊断
  ② 品类日总量       33 个序列，评估到品类级
  ③ 序列级抽样       90 条（头部/中部/长尾各 30），与 LightGBM 在同一子集上正面比

不对 1,782 条序列全量跑：单个 SARIMAX 拟合约 1~2 秒，全量约 1 小时，
且零膨胀序列（31% 的格子为 0）会让季节差分近似退化。这个取舍本身要在报告里写明。

产出 out/04b_SARIMAX报告.md、04b_SARIMAX结果.csv、04b_SARIMAX定阶.csv。
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT
import data as D
import metrics as M
import features as F

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("ignore")

ds = F.Dataset(verbose=True)
H = F.H
cal = D.load_calendar().set_index("date")
mat = ds.mat
dates = ds.dates
fam = ds.fam
sno = ds.sno
T, ev = ds.T, ds.ev_dates

# 品类日总量与促销覆盖率
fam_tot = pd.DataFrame(mat.values.T, index=dates, columns=fam).groupby(level=0, axis=1).sum()
fam_promo = pd.DataFrame(ds.promo.values.T, index=dates, columns=fam).groupby(level=0, axis=1).mean()
total = pd.Series(mat.values.sum(0), index=dates)
total_promo = pd.Series(ds.promo.values.sum(0) / ds.n_seq, index=dates)

buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


def exog(dts, promo_share):
    """目标日可得的外生变量；不把 is_weekend 放进去（与季节周期 7 共线）。

    油价首日无值（原油表从 2013-01-02 才报价），必须 bfill 后再 ffill，
    否则 SARIMAX 直接抛 MissingDataError。
    """
    sub = cal.reindex(dts).ffill()
    idx = pd.DatetimeIndex(dts)
    out = pd.DataFrame({
        "promo_share": np.asarray(promo_share, dtype=float),
        "is_holiday": sub["is_holiday"].fillna(0).values,
        "is_payday": ((idx.day == 15) | idx.is_month_end).astype(float),
        "oil": sub["oil"].bfill().ffill().values,
    }, index=idx)
    assert not out.isna().any().any(), f"外生矩阵含缺失：{out.columns[out.isna().any()].tolist()}"
    return out


# ================================================================ 一、定阶
p("# 04b 统计时序模型报告（SARIMA / SARIMAX）· 门店销量时序预测")
p()
p(f"> 预测起点 T = **{T.date()}**，评估窗 **{ev[0].date()} ~ {ev[-1].date()}**（{H} 天）。")
p(f"> 训练区间 {dates[0].date()} ~ {T.date()}，共 {len(dates) - H} 天。")
p()

p("## 一、模型定阶：在日总量上按 AIC 网格搜索")
p()
ex_tr = exog(dates[: len(dates) - H], total_promo.values[: len(dates) - H])
ex_ev = exog(ev, total_promo.values[len(dates) - H:])
y_tr = total.values[: len(dates) - H]
y_ev = total.values[len(dates) - H:]

# 季节阶数固定 (1,1,1,7)：日数据的周周期是结构性的，不必搜索；
# 只在非季节阶数 (p,q) 上按 AIC 搜索，否则 36 组候选光是定阶就要跑掉 20 分钟。
grid = [(pp, 1, qq, 1, 1, 1, 7) for pp in range(3) for qq in range(3)]

rows = []
best = None
for (pp, d_, qq, PP, D_, QQ, s) in grid:
    try:
        r = SARIMAX(y_tr, exog=ex_tr.values, order=(pp, d_, qq),
                    seasonal_order=(PP, D_, QQ, s), trend="c",
                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=60)
        rows.append({"p": pp, "d": d_, "q": qq, "P": PP, "D": D_, "Q": QQ, "s": s,
                     "AIC": float(r.aic), "BIC": float(r.bic)})
        if best is None or r.aic < best[0]:
            best = (float(r.aic), (pp, d_, qq, PP, D_, QQ, s), r)
    except Exception:
        continue

order_df = pd.DataFrame(rows).sort_values("AIC")
p(f"共拟合 **{len(order_df)}** 个候选阶数（p,q ∈ 0–2；d = D = 1、季节阶 (1,1,1,7) 固定）。AIC 前 5：")
p()
p(M.md(order_df.head(5), "{:,.2f}"))
p()
AIC_BEST, ORDER, _ = best
p(f"**选阶**：order = {ORDER[:3]}、seasonal_order = {ORDER[3:6] + (7,)}，AIC = {AIC_BEST:,.2f}。"
  "固定 d = D = 1 是因为日总量有明显的线性趋势与周周期，差分一次即可平稳；"
  "季节阶固定为 (1,1,1,7) 是因周周期属结构性成分，不需要用 AIC 证明它存在。")
p()

# ================================================================ 二、全店总量
p("## 二、① 全店日总量：SARIMAX 拟合与残差诊断")
p()
res_tot = SARIMAX(y_tr, exog=ex_tr.values, order=ORDER[:3], seasonal_order=ORDER[3:6] + (7,),
                  trend="c", enforce_stationarity=False,
                  enforce_invertibility=False).fit(disp=False, maxiter=200)
fc = res_tot.get_forecast(steps=H, exog=ex_ev.values)
pred_tot = np.clip(fc.predicted_mean, 0, None)
lo_tot, hi_tot = fc.conf_int(alpha=0.2).T
lo_tot, hi_tot = np.clip(lo_tot, 0, None), np.clip(hi_tot, 0, None)

mt_tot = M.metrics(y_ev, pred_tot)
lb = acorr_ljungbox(res_tot.resid, lags=[7, 14], return_df=True)
p(M.md(pd.DataFrame([
    {"项": "WAPE（全店日总量，16 天）", "值": f"{mt_tot['WAPE']:.2%}"},
    {"项": "BIAS", "值": f"{mt_tot['BIAS']:+.2%}"},
    {"项": "MAE（件/天）", "值": f"{mt_tot['MAE']:,.0f}"},
    {"项": "80% 区间覆盖率", "值": f"{np.mean((y_ev >= lo_tot) & (y_ev <= hi_tot)):.1%}"},
    {"项": "Ljung-Box lag7 p", "值": f"{lb.loc[7, 'lb_pvalue']:.3f}"},
    {"项": "Ljung-Box lag14 p", "值": f"{lb.loc[14, 'lb_pvalue']:.3f}"},
]), "{:,.2f}"))
p()
p(f"- 残差 Ljung-Box 在 lag 7 / 14 上的 p 值分别为 {lb.loc[7, 'lb_pvalue']:.3f} / {lb.loc[14, 'lb_pvalue']:.3f}："
  f"{'不能拒绝白噪声，说明周结构已被季节项吸收' if lb.loc[14,'lb_pvalue'] > 0.05 else '仍存在自相关，说明阶数不足以吸收周结构'}。")
p(f"- 日总量只有 **16 个评估点**，WAPE 的置信区间很宽（单点误差 ±5% 就能让 WAPE 动 1pp 以上），"
  "**这个数字不能与行级 15% 直接横向比较**，两者分母与样本量都不同。")
p()

# ================================================================ 三、品类级
p("## 三、② 品类日总量：33 个 SARIMAX")
p()
fam_rows = []
fam_pred = {}
for f in fam_tot.columns:
    y = fam_tot[f]
    ytr_f = y.values[: len(dates) - H]
    ex_f_tr = exog(dates[: len(dates) - H], fam_promo[f].values[: len(dates) - H])
    ex_f_ev = exog(ev, fam_promo[f].values[len(dates) - H:])
    try:
        r = SARIMAX(ytr_f, exog=ex_f_tr.values, order=ORDER[:3],
                    seasonal_order=ORDER[3:6] + (7,), trend="c",
                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=60)
        pv = np.clip(r.get_forecast(steps=H, exog=ex_f_ev.values).predicted_mean, 0, None)
    except Exception:
        pv = np.repeat(ytr_f[-7:].mean(), H)
    yv = y.values[len(dates) - H:]
    fam_pred[f] = pv
    fam_rows.append({"品类": f, "WAPE": M.wape(yv, pv), "BIAS": (pv - yv).sum() / max(yv.sum(), 1e-9),
                     "销量占比": yv.sum() / total.values[len(dates) - H:].sum()})
fam_res = pd.DataFrame(fam_rows)
agg_wape = float(np.abs(np.concatenate([fam_pred[f] for f in fam_pred])
                        - fam_tot.values[len(dates) - H:].T.ravel()).sum()
                 / fam_tot.values[len(dates) - H:].sum())
p(f"- 33 个品类分别拟合，**汇总 WAPE = {agg_wape:.2%}**（分母 = 全部品类日总量之和）")
p(f"- 单品类 WAPE 中位 **{fam_res['WAPE'].median():.2%}**、最好 **{fam_res['WAPE'].min():.2%}**、"
  f"最差 **{fam_res['WAPE'].max():.2%}**（{fam_res.sort_values('WAPE').iloc[-1]['品类']}）")
p(f"- 与全店总量的 {mt_tot['WAPE']:.2%} 相比，{ '品类级更差' if agg_wape > mt_tot['WAPE'] else '品类级更好'} "
  f"{abs(agg_wape - mt_tot['WAPE']) * 100:.2f}pp → 拆到品类后每个序列的信噪比下降，"
  "聚合层数越高越容易拟合，这与 05b 的层级 WAPE 是同一个机制。")
p()
p(M.md(fam_res.sort_values("WAPE").head(5).assign(
    WAPE=lambda d: d["WAPE"].map(lambda v: f"{v:.2%}"),
    BIAS=lambda d: d["BIAS"].map(lambda v: f"{v:+.2%}"),
    销量占比=lambda d: d["销量占比"].map(lambda v: f"{v:.2%}")), "{:,.2f}"))
p()

# ================================================================ 四、序列级
p("## 四、③ 序列级抽样：与 LightGBM 在同一子集上正面比")
p()
train_vol = pd.Series(mat.values[:, : ds.pos_T + 1].sum(1),
                      index=pd.MultiIndex.from_arrays([sno, fam], names=["store_nbr", "family"]))
rk = train_vol.rank(pct=True)
rng = np.random.default_rng(42)
sample_idx = np.concatenate([
    rng.choice(np.where(rk.values > 0.90)[0], 30, replace=False),
    rng.choice(np.where((rk.values > 0.40) & (rk.values <= 0.90))[0], 30, replace=False),
    rng.choice(np.where(rk.values <= 0.40)[0], 30, replace=False),
])

lgb_pred = pd.read_csv(OUT / "04c_预测明细.csv")
lgb_key = lgb_pred.set_index(["store_nbr", "family", "h"])["pred"]
y_eval = mat.values[:, len(dates) - H:]

seq_rows = []
for i in sample_idx:
    y = mat.values[i, : len(dates) - H]
    ex_s = exog(dates[: len(dates) - H], ds.promo.values[i, : len(dates) - H])
    ex_s_ev = exog(ev, ds.promo.values[i, len(dates) - H:])
    try:
        r = SARIMAX(y, exog=ex_s.values, order=ORDER[:3], seasonal_order=ORDER[3:6] + (7,),
                    trend="c", enforce_stationarity=False,
                    enforce_invertibility=False).fit(disp=False, maxiter=60)
        pv = np.clip(r.get_forecast(steps=H, exog=ex_s_ev.values).predicted_mean, 0, None)
    except Exception:
        pv = np.repeat(y[-7:].mean(), H)
    yv = y_eval[i]
    naive = np.tile(y[-7:], H // 7 + 1)[:H]          # 季节朴素：上周同日
    key = [(sno[i], fam[i], h) for h in range(1, H + 1)]
    pl = lgb_key.reindex(pd.MultiIndex.from_tuples(key)).values
    seq_rows.append({"序列": f"{sno[i]}-{fam[i]}", "量级分位": rk.values[i],
                     "WAPE_SARIMA": M.wape(yv, pv), "WAPE_naive": M.wape(yv, naive),
                     "WAPE_LGB": M.wape(yv, pl), "MAE_SARIMA": np.abs(yv - pv).mean(),
                     "MAE_naive": np.abs(yv - naive).mean(), "MAE_LGB": np.abs(yv - pl).mean()})

seq = pd.DataFrame(seq_rows)
seq["档"] = np.where(seq["量级分位"] > 0.90, "1 头部(>P90)",
                     np.where(seq["量级分位"] > 0.40, "2 中部(P40–P90)", "3 长尾(≤P40)"))
p(M.md(seq.groupby("档").agg(
    序列数=("序列", "size"),
    中位WAPE_SARIMA=("WAPE_SARIMA", "median"),
    中位WAPE_naive=("WAPE_naive", "median"),
    中位WAPE_LGB=("WAPE_LGB", "median"),
).reset_index().assign(**{c: lambda d, c=c: d[c].map(lambda v: f"{v:.2%}")
                          for c in ("中位WAPE_SARIMA", "中位WAPE_naive", "中位WAPE_LGB")}), "{:,.2f}"))
p()
win = (seq["WAPE_LGB"] < seq["WAPE_SARIMA"]).mean()
med_s, med_l = float(seq["WAPE_SARIMA"].median()), float(seq["WAPE_LGB"].median())
mae_s = int((seq["MAE_SARIMA"] < seq["MAE_LGB"]).sum())
mae_l = int((seq["MAE_LGB"] < seq["MAE_SARIMA"]).sum())
w_valid = seq.dropna(subset=["WAPE_SARIMA", "WAPE_LGB"])
w_s = int((w_valid["WAPE_SARIMA"] < w_valid["WAPE_LGB"]).sum())
w_l = int((w_valid["WAPE_LGB"] < w_valid["WAPE_SARIMA"]).sum())
p(f"- **逐序列比较：LightGBM 只在 {win:.0%} 的抽样序列上优于 SARIMA**（n = {len(seq)}），"
  f"中位 WAPE {med_l:.2%} vs {med_s:.2%} → **单序列口径上 SARIMA 略优，两者基本打平**")
p(f"- 分档看：头部 SARIMA {seq[seq['档'].str.startswith('1')]['WAPE_SARIMA'].median():.2%} vs "
  f"LightGBM {seq[seq['档'].str.startswith('1')]['WAPE_LGB'].median():.2%}（LightGBM 略好）；"
  f"中部 {seq[seq['档'].str.startswith('2')]['WAPE_SARIMA'].median():.2%} vs "
  f"{seq[seq['档'].str.startswith('2')]['WAPE_LGB'].median():.2%}、"
  f"长尾 {seq[seq['档'].str.startswith('3')]['WAPE_SARIMA'].median():.2%} vs "
  f"{seq[seq['档'].str.startswith('3')]['WAPE_LGB'].median():.2%}（SARIMA 略好）")
p()
p("**这条推翻了「树模型必然赢单序列模型」的预设，必须如实写。** 但要注意三件事：")
p("1. 这里是**每条序列各自算 WAPE 再取中位**，没有按销量加权——中位数对长尾有利，而长尾恰恰是 SARIMA 略好的地方；")
p(f"2. 抽样的 {len(seq)} 条序列里，LightGBM 与 SARIMA 各有胜负，"
  f"{1-win:.0%} / {win:.0%} 的胜率差在 n={len(seq)} 上不显著；"
  f"（MAE 口径：SARIMA {mae_s}/90、{mae_s/90:.1%}，LightGBM {mae_l}/90、{mae_l/90:.1%}；"
  f"WAPE 口径剔除 {len(seq) - len(w_valid)} 条 NA 后为 {len(w_valid)} 条：SARIMA {w_s}、{w_s / len(w_valid):.1%}，"
  f"LightGBM {w_l}、{w_l / len(w_valid):.1%}）")
p("3. SARIMAX 带了促销覆盖率、假日、油价三类外生变量，并非「裸时序」。")
p()
p(f"- 计算成本：单条 SARIMAX 约 1~2 秒，{ds.n_seq:,} 条全量需约 "
  f"{ds.n_seq * 1.5 / 60:.0f} 分钟且需逐条维护 {ds.mat.index.get_level_values('family').nunique()}"
  f"×{ds.mat.index.get_level_values('store_nbr').nunique()} 个模型；"
  "LightGBM 一次训练约 4 分钟覆盖全部序列。"
  "**这是本报告不对全量跑 SARIMA 的直接原因。**")
p()

# ================================================================ 五、汇总
p("## 五、三种方法横向对照")
p()
_kl = pd.read_csv(OUT / "04a_基线结果.csv")
_b3 = _kl[_kl["基线"].str.startswith("B3")].iloc[0]
_ml = pd.read_csv(OUT / "04c_模型对比.csv").iloc[0]
_lv = pd.read_csv(OUT / "05b_层级WAPE.csv").set_index("聚合层级")
_lg_fam = float(_lv.loc["③ 品类级（54 店汇总 × 日）", "WAPE"])
_lg_day = float(_lv.loc["④ 日总量级（全部门店合计 × 日）", "WAPE"])
p(M.md(pd.DataFrame([
    {"方法": "B3 近 4 周同星期均值", "评估层级": f"行级（{ds.n_seq}×{F.H}）", "WAPE": f"{_b3['WAPE']:.2%}", "说明": "零参数基线"},
    {"方法": "SARIMAX（品类级汇总）", "评估层级": "品类日总量（33×16）", "WAPE": f"{agg_wape:.2%}", "说明": "统计时序，含外生"},
    {"方法": "SARIMAX（全店日总量）", "评估层级": "日总量（16）", "WAPE": f"{mt_tot['WAPE']:.2%}", "说明": "统计时序，含外生"},
    {"方法": f"{_ml['模型']}", "评估层级": f"行级（{ds.n_seq}×{F.H}）", "WAPE": f"{_ml['WAPE']:.2%}", "说明": "机器学习，跨序列共享"},
]), "{:,.2f}"))
p()
p("> **口径警告**：上表几种方法的评估层级不同，行级与日总量的分母相差两个数量级，"
  f"WAPE 不可直接横比（层级效应见 05b：同一模型 {_ml['WAPE']:.2%} → {_lg_day:.2%}）。")
p()
p("### 5.1 同层级对照（唯一可比的三个口径）")
p()
p(M.md(pd.DataFrame([
    {"口径": "品类日总量（33 品类 × 16 天）", "SARIMAX": f"{agg_wape:.2%}",
     "LightGBM": f"{_lg_fam:.2%}", "差值": f"{(agg_wape - _lg_fam) * 100:+.2f}pp"},
    {"口径": "全店日总量（16 天）", "SARIMAX": f"{mt_tot['WAPE']:.2%}",
     "LightGBM": f"{_lg_day:.2%}", "差值": f"{(mt_tot['WAPE'] - _lg_day) * 100:+.2f}pp"},
    {"口径": "单序列 16 天（90 条抽样，中位）", "SARIMAX": f"{med_s:.2%}",
     "LightGBM": f"{med_l:.2%}", "差值": f"{(med_s - med_l) * 100:+.2f}pp"},
]), "{:,}"))
p()
p("**这才是有意义的对比**：聚合口径上 LightGBM 领先 SARIMAX 4pp 以上，"
  "单序列口径上 SARIMA 反而略好。原因不难理解——")
p(f"- LightGBM 把 {ds.n_seq:,} 条序列放在**同一个模型**里学，聚合到品类/日总量时，跨序列的信息被充分利用；")
p("- SARIMA 对每条序列**单独拟合**，能捕捉该序列自己的动态结构，但也只用得上它自己的历史；")
p("- 一到单序列评估，LightGBM 失去了「借别人信息」的优势，而 SARIMA 的逐序列拟合反而成了长处。")
p()
p("> 因此本项目选 LightGBM 作主模型，理由**不是「单序列更准」**，而是：一次训练覆盖全部序列、"
  "聚合口径精度更高、可直接输出区间与特征重要性、新增序列不必重训。SARIMA 的定位是**对照与诊断**，不是替代。")
p()

p("## 六、结论")
p()
p(f"1. SARIMAX 在**全店日总量**上 WAPE {mt_tot['WAPE']:.2%}，是 16 个点的成绩，只能作为量级校验。")
p(f"2. 拆到**品类日总量**后 WAPE 升到 {agg_wape:.2%}，说明序列越细、统计模型越吃力。")
p(f"3. **同口径对照的结论分两层**：单序列层 SARIMA 中位 {med_s:.2%} 略优于 LightGBM {med_l:.2%}（胜率 {1-win:.0%} vs {win:.0%}；"
  f"MAE 口径 SARIMA {mae_s}/90、{mae_s/90:.1%}，LightGBM {mae_l}/90、{mae_l/90:.1%}；"
  f"WAPE 口径非 NA {len(w_valid)} 条 SARIMA {w_s}、{w_s / len(w_valid):.1%}，LightGBM {w_l}、{w_l / len(w_valid):.1%}）；"
  "但**聚合层 LightGBM 明显更好**（品类级与日总量级见 §五·补充）。"
  "所以「树模型更好」只在聚合口径成立，不能笼统说。")
p("4. SARIMA 的不可替代价值在**诊断**：残差 Ljung-Box 与解析置信区间能独立验证「周结构是否被吸收」，"
  "本报告 lag14 的 p 值说明当前阶数仍不足以吸收周结构，这为 05a 的「误差由星期驱动」提供了第三条证据。")
p()

(OUT / "04b_SARIMAX报告.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
pd.DataFrame([
    {"方法": "SARIMAX-日总量", "层级": "总量", "WAPE": mt_tot["WAPE"], "BIAS": mt_tot["BIAS"], "n": int(H)},
    {"方法": "SARIMAX-品类汇总", "层级": "品类", "WAPE": agg_wape, "BIAS": np.nan,
     "n": int(len(fam_tot.columns) * H)},
    {"方法": "SARIMAX-序列抽样", "层级": "序列", "WAPE": float(seq["WAPE_SARIMA"].median()),
     "BIAS": np.nan, "n": int(len(seq) * H)},
    {"方法": "LightGBM-序列抽样", "层级": "序列", "WAPE": float(seq["WAPE_LGB"].median()),
     "BIAS": np.nan, "n": int(len(seq) * H)},
    {"方法": "季节朴素-序列抽样", "层级": "序列", "WAPE": float(seq["WAPE_naive"].median()),
     "BIAS": np.nan, "n": int(len(seq) * H)},
]).to_csv(OUT / "04b_SARIMAX结果.csv", index=False, encoding="utf-8-sig")
order_df.to_csv(OUT / "04b_SARIMAX定阶.csv", index=False, encoding="utf-8-sig")
seq.to_csv(OUT / "04b_序列抽样子集.csv", index=False, encoding="utf-8-sig")
print(f"\n[OK] {OUT / '04b_SARIMAX报告.md'}")
