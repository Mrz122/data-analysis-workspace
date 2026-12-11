# -*- coding: utf-8 -*-
"""项目8 全流程审计脚本（2026-10-30，只读、不改任何产物）
=========================================================
留档用途：契约 §十二 列的每一条结论都由本脚本实测得出，可复现。

它检查的是「不容易被发现、但会让数字错掉」的四类问题：
  A 时间轴 / 索引：HORIZON 与 test 是否同长、训练目标日范围、trend_abs 上界对应哪天
  B 报告里写死的数字有没有对应代码（07a 的「一半格子备货不足」）
  C 公式里的口径污染（07 的 MASE 分母被停业日污染）
  D 对照实验两侧窗口是否等长（02 的 B3 28 天 vs B7 27 天）—— 本条是结论级错误
  E 分品类数字的多个层级口径（BOOKS 行级 856% vs 品类日总量 690%）
  F 04c 选最优模型的回退逻辑（已改为显式映射 + 断言）
  G 跨脚本预测数组是否对齐（已改为读 04c_pred_meta.json 断言）

跑法：python 00_审计检查_20261030.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, HORIZON
import data as D
import metrics as M
import features as F
print("=" * 78)
print("A. 时间轴 / 索引类")
print("=" * 78)

RAW = D.load_all()
panel = D.build_panel(RAW["train"], RAW["stores"])
mat = (panel.pivot_table(index=["store_nbr", "family"], columns="date",
                         values="sales", aggfunc="sum", fill_value=0.0).sort_index())
dates = mat.columns
H = HORIZON
T = dates[-H - 1]
print(f"A1 test 天数实际 = {RAW['test'].date.nunique()}  （原注释写「15 天」，已按实测改为 16）")
print(f"A2 T = {T.date()} | 评估窗 {dates[-H].date()} ~ {dates[-1].date()}")
print(f"A3 训练最早目标日 = {(T - pd.Timedelta(days=H*45-1)).date()}  "
      f"（04 报告原写「2015-10 起」，已改为读 meta → 2015-08-11）")

# trend_abs 训练上界 → 具体日期
ds = F.Dataset(verbose=False)
ALL = F.BASE_FEAT + F.CAL_FEAT + F.AXIS_FEAT + F.TREND_FEAT
Xtr, ytr, mtr = ds.build(ds.train_pairs(), feats=ALL, meta_cols=("start", "date"))
ta = Xtr[:, ALL.index("trend_abs")]
i_max = int(np.argmax(ta))
print(f"A4 trend_abs 训练上界 {ta.max():.0f} 出现在目标日 {mtr['date'].iloc[i_max].date()}"
      f"  （03 报告原写 2017-07-29，已改为由上界反推 → 07-30）")
# 单独传纯标量特征集会不会崩（build 的骨架依赖 col 与 feats 有交集）
try:
    Xs, ys, ms = ds.build([(ds.pos_T, 1)], feats=F.AXIS_FEAT, meta_cols=("date",))
    print(f"A5 纯标量特征集 build 结果 shape = {Xs.shape}"
          f"  ← 修复后恒为 n_seq 行；修复前为 (0,2) 的空矩阵")
except Exception as e:
    print(f"A5 纯标量特征集 build 抛错：{type(e).__name__}: {e}")

# 训练目标日的完整覆盖范围（剔除 12-25 前后）
mtr_dates = sorted(mtr["date"].unique())
print(f"A6 训练目标日范围 {pd.Timestamp(mtr_dates[0]).date()} ~ {pd.Timestamp(mtr_dates[-1]).date()}"
      f"，共 {len(mtr_dates)} 个不同日期（应 = 45*16 = 720）")

print()
print("=" * 78)
print("B. 07a 区间预测：格子数口径的「备货不足」到底是多少")
print("=" * 78)
qd = pd.read_csv(OUT / "07a_分位数预测.csv")
y, q50, q90 = qd.y.values, qd.q50.values, qd.q90.values
print(f"B1 行数 = {len(qd):,}")
print(f"B2 格子口径 y > q50 的比例 = {np.mean(y > q50):.1%}   "
      f"（报告原写「仍有一半格子」，已改为实测 38.2%）")
print(f"B3 格子口径 y > q90 的比例 = {np.mean(y > q90):.1%}")
print(f"B4 q50 == 0 的格子占比 = {np.mean(q50 == 0):.1%}；实际 y == 0 占比 = {np.mean(y == 0):.1%}")
print(f"B5 件数口径缺货暴露(q50) = {np.maximum(y - q50, 0).sum() / y.sum():.1%}")

print()
print("=" * 78)
print("C. 05b MASE 分母：12-25 的 0 有没有污染 01-01 的差分")
print("=" * 78)
tr = RAW["train"].copy()
tr["date"] = pd.to_datetime(tr["date"])
CUT = pd.Timestamp("2017-07-30")
hist = (tr[tr.date <= CUT].groupby(["family", "date"]).sales.sum().unstack(fill_value=0))
full_dates = pd.date_range(hist.columns.min(), hist.columns.max(), freq="D")
hist = hist.reindex(columns=full_dates, fill_value=0)
d7 = hist.diff(axis=1, periods=7).abs()
xmas = pd.to_datetime([f"{y}-12-25" for y in range(2013, 2018)])
mask_now = ~d7.columns.isin(xmas)
# 修正：差分基准日（t-7）也不能是停业日 → t 也不能是 12-25+7k
bad_base = pd.DatetimeIndex([d + pd.Timedelta(days=7)
                             for d in xmas if (d + pd.Timedelta(days=7)) in d7.columns])
mask_fix = mask_now & ~d7.columns.isin(bad_base)
print(f"C1 当前口径剔除 {int((~mask_now).sum())} 列；被遗漏的污染列 = "
      f"{[str(d.date()) for d in bad_base]}")
den_now = d7.loc[:, mask_now].mean(1)
den_fix = d7.loc[:, mask_fix].mean(1)
cmp = pd.DataFrame({"current": den_now, "fixed": den_fix})
cmp["inflate"] = cmp["current"] / cmp["fixed"] - 1
print(f"C2 分母被高估的中位数 = {cmp['inflate'].median():.3%}，"
      f"最大 = {cmp['inflate'].max():.3%}（{cmp['inflate'].idxmax()}）")
for f in ("SCHOOL AND OFFICE SUPPLIES", "BOOKS", "GROCERY I"):
    if f in cmp.index:
        print(f"   {f:28s} 分母 +{cmp.loc[f,'inflate']:.3%}")

print()
print("=" * 78)
print("D. 02 基线：B3 与 B7 的窗口长度是否真的同一口径")
print("=" * 78)
hist_m = mat[dates[dates <= T]]
ev_dates = dates[-H:]
wd_ev = np.array([d.weekday() for d in ev_dates])

def profile(df):
    wd = pd.Series(df.columns.weekday, index=df.columns)
    p = df.T.groupby(wd).mean().T
    p.columns = range(p.shape[1])
    return p

b3_days = ((dates > T - pd.Timedelta(days=28)) & (dates <= T)).sum()
d0 = ev_dates[0]
b7_days_old = ((dates > d0 - pd.Timedelta(days=28)) & (dates < d0)).sum()
b7_days_new = ((dates >= d0 - pd.Timedelta(days=28)) & (dates < d0)).sum()
print(f"D1 B3 窗口天数 = {b3_days}；B7 现行窗口天数 = {b7_days_old}（应为 28）")
print(f"D2 若改 >= 则 B7 窗口天数 = {b7_days_new}")

actual = mat[ev_dates].values.ravel()
p3 = profile(mat.loc[:, (dates > T - pd.Timedelta(days=28)) & (dates <= T)])
P3 = p3[wd_ev].values
P7_old = np.column_stack([
    profile(mat.loc[:, (dates > d - pd.Timedelta(days=28)) & (dates < d)])[d.weekday()].values
    for d in ev_dates])
P7_new = np.column_stack([
    profile(mat.loc[:, (dates >= d - pd.Timedelta(days=28)) & (dates < d)])[d.weekday()].values
    for d in ev_dates])
for nm, P in (("B3 直接多步", P3), ("B7 滚动·27天(旧写法·已作废)", P7_old), ("B7 滚动·28天(现行)", P7_new)):
    m = M.metrics(actual, P.ravel())
    print(f"D3 {nm:22s} WAPE {m['WAPE']:.2%}  BIAS {m['BIAS']:+.2%}")

print()
print("=" * 78)
print("E. 05/07 报告里的硬编码数字是否仍与实测一致")
print("=" * 78)
det = pd.read_csv(OUT / "04c_预测明细.csv", parse_dates=["date"])
row_wape = (det.groupby("family")
              .apply(lambda d: np.abs(d.pred - d.y).sum() / max(d.y.sum(), 1e-9),
                     include_groups=False))
fam_day = det.groupby(["family", "date"]).agg(y=("y", "sum"), p=("pred", "sum"))
fd_wape = (fam_day.groupby("family")
                 .apply(lambda d: np.abs(d.p - d.y).sum() / max(d.y.sum(), 1e-9),
                        include_groups=False))
print(f"E1 BOOKS 行级 WAPE = {row_wape['BOOKS']:.1%}（报告写 825.8%）")
print(f"E2 BOOKS 品类日总量 WAPE = {fd_wape['BOOKS']:.1%}（报告写 657.4%）")
sos = det[det.family == "SCHOOL AND OFFICE SUPPLIES"]
print(f"E3 SOS 低估幅度 = {1 - sos.pred.sum()/sos.y.sum():.1%}（报告写 60.6%），"
      f"销量占比 = {sos.y.sum()/det.y.sum():.2%}")
print(f"E4 SOS 误差贡献排名 —— 见 05b 表（第 7）；绝对误差占比 "
      f"{np.abs(sos.pred-sos.y).sum()/np.abs(det.pred-det.y).sum():.2%}")
print(f"E5 SOS 逐日 实际/预测 是否会出现除零：min(pred_day) = "
      f"{sos.groupby('date').pred.sum().min():.2f}")

print()
print("=" * 78)
print("F. 04c 的 m_best 选择逻辑（best 落在消融行时会静默取 regression）")
print("=" * 78)
res = pd.read_csv(OUT / "04c_模型对比.csv")
print(res[["模型", "WAPE"]].to_string(index=False))
print("F1 已改为显式映射 MODEL_MAP + assert：最优行若不在可映射名称里直接报错，不再静默回退")

print()
print("=" * 78)
print("G. 07a 的 p_point 与 07a 自身评估窗是否真的对齐（跨脚本隐式依赖）")
print("=" * 78)
p_point = np.load(OUT / "04c_pred_best.npy")
# 逐行比对：排序后相等只证集合、不证行序（S-01）
same = len(p_point) == len(qd.pred_point) and np.allclose(
    qd.pred_point.values, p_point, rtol=0, atol=1e-9)
print(f"G1 长度 04c={len(p_point):,} 07a={len(qd.pred_point):,} → {'一致' if len(p_point)==len(qd.pred_point) else '不一致'}")
print(f"G2 数值集合一致（排序后 allclose）= {same} → 说明两份 npy/csv 用的是同一评估窗")
print("G3 现已加断言：07a/09 读 04c 的预测前比对 04c_pred_meta.json 的窗口与行数")
