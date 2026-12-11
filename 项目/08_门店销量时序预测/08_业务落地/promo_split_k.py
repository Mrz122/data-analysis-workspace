# -*- coding: utf-8 -*-
"""促销日与非促销日的需求预测误差、区间覆盖与安全系数 k 扫描（备货成本口径 缺货:CU=2 / 积压:CO=1）。

输入  out/02_panel.parquet、out/04c_预测明细.csv、out/07a_分位数预测.csv、data/test.csv
输出  out/08x_促销脉冲.csv       品类 × 促销日脉冲倍数
      out/08x_促销误差.csv       子集 × WAPE / BIAS
      out/08x_促销覆盖.csv       子集 × 区间覆盖 / q90 满足率
      out/08x_分档k.csv          子集 × k × 缺货 / 积压 / 满足率 / 加权成本
      out/08x_分档成本分解.csv   k=1.00 与 1.20 的成本项分解
      out/08x_规则成本.csv       三种规则的全局加权成本
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
DATA = ROOT / "data"
CU, CO = 2.0, 1.0


def dump(name, rows, cols):
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    print(f"\n[{name}] {len(df)} rows")
    print(df.to_string(index=False))


def wape(y, yhat):
    s = np.abs(y).sum()
    return float(np.abs(y - yhat).sum() / s) if s else np.nan


def bias(y, yhat):
    s = np.abs(y).sum()
    return float((yhat - y).sum() / s) if s else np.nan


def sim(sub, k):
    stock = np.clip(k * sub.pred_point.values, 0, None)
    y = sub.y.values
    short = float(np.clip(y - stock, 0, None).sum())
    over = float(np.clip(stock - y, 0, None).sum())
    return short, over, 1 - short / y.sum(), CU * short + CO * over


# ---------------------------------------------------------------- 载入
pan = pd.read_parquet(OUT / "02_panel.parquet")
pan["date"] = pd.to_datetime(pan["date"])
fc = pd.read_csv(OUT / "04c_预测明细.csv", parse_dates=["date"])
q = pd.read_csv(OUT / "07a_分位数预测.csv", parse_dates=["date"])
promo = pan[["date", "store_nbr", "family", "onpromotion"]]
fc = fc.merge(promo, on=["date", "store_nbr", "family"], how="left")
q = q.merge(promo, on=["date", "store_nbr", "family"], how="left")
fc["promo"] = (fc.onpromotion.fillna(0) > 0).astype(int)
q["promo"] = (q.onpromotion.fillna(0) > 0).astype(int)

print(f"window={fc.date.min():%Y-%m-%d}~{fc.date.max():%Y-%m-%d} rows={len(fc):,} "
      f"promo_rows={fc.promo.mean():.4f} promo_sales_share={fc.loc[fc.promo == 1, 'y'].sum() / fc.y.sum():.4f}")

# ---------------------------------------------------------------- 1 事前可知性
test = pd.read_csv(DATA / "test.csv", parse_dates=["date"])
print(f"test: {test.date.min():%Y-%m-%d}~{test.date.max():%Y-%m-%d} rows={len(test):,} "
      f"promo_rows={(test.onpromotion > 0).mean():.4f}")

# ---------------------------------------------------------------- 2 脉冲
key = ["store_nbr", "family"]
grp = pan.groupby(key)
seq = pd.concat([
    grp.apply(lambda g: g.loc[g.onpromotion == 0, "sales"].mean(), include_groups=False).rename("base_mean"),
    grp.apply(lambda g: g.loc[g.onpromotion > 0, "sales"].mean(), include_groups=False).rename("promo_mean"),
    grp.apply(lambda g: int((g.onpromotion > 0).sum()), include_groups=False).rename("promo_days"),
], axis=1).reset_index()
seq = seq[(seq.base_mean >= 1) & (seq.promo_days >= 5)].copy()
seq["lift"] = seq.promo_mean / seq.base_mean
pooled = seq.promo_mean.sum() / seq.base_mean.sum()
print(f"seq={len(seq):,} pooled_lift={pooled:.4f} median={seq.lift.median():.4f} "
      f"p25={seq.lift.quantile(.25):.4f} p75={seq.lift.quantile(.75):.4f}")

promo_sales = pan[pan.onpromotion > 0].groupby("family").sales.sum()
fam_sales = pan.groupby("family").sales.sum()
byfam = (seq.groupby("family").agg(序列数=("lift", "size"), 中位倍数=("lift", "median"))
         .join((promo_sales / fam_sales).rename("促销日销量占比")))
byfam = byfam[byfam.序列数 >= 5].sort_values("中位倍数", ascending=False)
dump("08x_促销脉冲.csv",
     [[fam, int(r["序列数"]), round(r["中位倍数"], 2), round(r["促销日销量占比"] * 100, 1)]
      for fam, r in byfam.iterrows()],
     ["品类", "可用序列数", "促销日相对常态倍数", "促销日销量占该品类%"])

# ---------------------------------------------------------------- 3 误差
err_rows = []
for name, sub in [("促销日", fc[fc.promo == 1]), ("非促销日", fc[fc.promo == 0]), ("全部", fc)]:
    err_rows.append([name, len(sub), round(sub.y.sum()),
                     round(wape(sub.y.values, sub.pred.values) * 100, 2),
                     round(bias(sub.y.values, sub.pred.values) * 100, 2)])
dump("08x_促销误差.csv", err_rows, ["子集", "行数", "实际销量", "WAPE%", "BIAS%"])

pairs = []
for _, g in fc.groupby(["store_nbr", "family"]):
    a, b = g[g.promo == 1], g[g.promo == 0]
    if len(a) >= 3 and len(b) >= 3:
        pairs.append([wape(a.y.values, a.pred.values), wape(b.y.values, b.pred.values)])
pairs = pd.DataFrame(pairs, columns=["W_pr", "W_np"]).dropna()
pairs["diff"] = (pairs.W_pr - pairs.W_np) * 100
print(f"pairs={len(pairs):,} diff_median={pairs['diff'].median():+.4f}pp "
      f"p25={pairs['diff'].quantile(.25):+.4f} p75={pairs['diff'].quantile(.75):+.4f} "
      f"worse_share={(pairs['diff'] > 0).mean():.4f}")

# ---------------------------------------------------------------- 4 区间覆盖
q["cov80"] = ((q.y >= q.q10) & (q.y <= q.q90)).astype(int)
cov_rows = []
for name, sub in [("促销日", q[q.promo == 1]), ("非促销日", q[q.promo == 0])]:
    pos = sub[sub.y > 0]
    fill90 = 1 - np.clip(sub.y - sub.q90, 0, None).sum() / sub.y.sum()
    cov_rows.append([name, len(sub), round(sub.cov80.mean() * 100, 1),
                     round(pos.cov80.mean() * 100, 1), round(fill90 * 100, 2)])
dump("08x_促销覆盖.csv", cov_rows, ["子集", "行数", "80%区间行级覆盖%", "有销量行覆盖%", "q90满足率%"])

# ---------------------------------------------------------------- 5 k 扫描
Ks = np.round(np.arange(0.80, 1.45, 0.05), 2)
k_rows, best = [], {}
for name, sub in [("促销日", q[q.promo == 1]), ("非促销日", q[q.promo == 0])]:
    for k in Ks:
        s, o, f, c = sim(sub, k)
        k_rows.append([name, f"{k:.2f}", round(s), round(o), round(f * 100, 2), round(c)])
    best[name] = min([r for r in k_rows if r[0] == name], key=lambda r: r[5])
dump("08x_分档k.csv", k_rows, ["子集", "安全系数k", "缺货件", "积压件", "满足率%", "加权成本"])
for name, b in best.items():
    print(f"{name}: k*={b[1]} fill={b[4]:.2f} cost={b[5]:,}")

# 成本项分解：k = 1.00 vs 1.20（促销日）
s1, o1, f1, c1 = sim(q[q.promo == 1], 1.00)
s2, o2, f2, c2 = sim(q[q.promo == 1], 1.20)
cut_short, add_over = s1 - s2, o2 - o1
dump("08x_分档成本分解.csv",
     [["缺货件_k100", round(s1)], ["缺货件_k120", round(s2)], ["积压件_k100", round(o1)],
      ["积压件_k120", round(o2)], ["满足率_k100%", round(f1 * 100, 2)], ["满足率_k120%", round(f2 * 100, 2)],
      ["缺货损失节省", round(cut_short * CU)], ["积压成本增加", round(add_over * CO)],
      ["净成本增加", round(c2 - c1)], ["投入产出比", round(add_over * CO / (cut_short * CU), 2)],
      ["新增备货销量转化率%", round(cut_short / add_over * 100, 1)]],
     ["指标", "值"])

# ---------------------------------------------------------------- 6 规则成本
uni = min(((k, sim(q, k)[3]) for k in Ks), key=lambda t: t[1])
k1_cost = sim(q, 1.00)[3]
mix_cost = c2 + sim(q[q.promo == 0], 1.00)[3]
dump("08x_规则成本.csv",
     [["①统一 k=1.00", round(k1_cost), 0.0],
      [f"②统一最优 k={uni[0]:.2f}", round(uni[1]), round((uni[1] - k1_cost) / k1_cost * 100, 2)],
      ["③促销 k=1.20 + 非促销 k=1.00", round(mix_cost), round((mix_cost - k1_cost) / k1_cost * 100, 2)]],
     ["规则", "全局加权成本", "相对①%"])
print(f"\nk1={k1_cost:,.0f}  mix={mix_cost:,.0f}  delta={mix_cost - k1_cost:,.0f}")
