# -*- coding: utf-8 -*-
"""阶段 6i · 月度三窗口复核

按自然月划分评估期，取数据末端的三个完整自然月（2017-05、06、07）。
模型是 16 天直接预测，一个月无法一次覆盖，故每月用两个相邻 16 天前向窗
（月初、月中各一个起点，超出月末的部分裁掉），月内先合并 Σ|误差| 与 Σ|销量|
再算 WAPE / BIAS，三个月再合并出合计。

支持断点续跑：out/06i_月度分段结果.csv 已记录的窗口直接复用其累计量，不重训。
产出 out/06i_月度分段结果.csv、out/06i_月度汇总.csv。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT
import features as F
import numpy as np
import pandas as pd

ARMS = {
    "E0": F.BASE_FEAT,
    "E1": F.BASE_FEAT + F.CAL_FEAT,
    "EW": F.BASE_FEAT + F.WEEK_FEAT,
}

# (月份, 窗口起点, 计入的起日, 计入的止日)
ROUNDS = [
    ("2017-05", "2017-05-01", "2017-05-01", "2017-05-31"),
    ("2017-05", "2017-05-17", "2017-05-17", "2017-05-31"),
    ("2017-06", "2017-06-01", "2017-06-01", "2017-06-30"),
    ("2017-06", "2017-06-17", "2017-06-17", "2017-06-30"),
    ("2017-07", "2017-07-01", "2017-07-01", "2017-07-31"),
    ("2017-07", "2017-07-17", "2017-07-17", "2017-07-31"),
    # 8 月只有半月（数据止于 08-15），只作补充读数，不计入三月合计
    ("2017-08", "2017-07-31", "2017-08-01", "2017-08-15"),
]
MONTHS = ["2017-05", "2017-06", "2017-07"]

SUMS = [f"Σabs_{t}" for t in ARMS] + [f"Σy_{t}" for t in ARMS] \
       + [f"Σerr_{t}" for t in ARMS] + [f"Σyraw_{t}" for t in ARMS]

cache_path = OUT / "06i_月度分段结果.csv"
done = {}
if cache_path.exists():
    old = pd.read_csv(cache_path, encoding="utf-8-sig")
    if set(SUMS).issubset(old.columns):
        wanted = {r[1] for r in ROUNDS}
        done = {r["窗口起点"]: r for _, r in old.iterrows() if r["窗口起点"] in wanted}

rows = []
for month, start, lo, hi in ROUNDS:
    if start in done:
        rows.append(done[start].to_dict())
        print(f"{month} {start} 复用缓存", flush=True)
        continue

    ds = F.Dataset(verbose=False, win_start=start)
    keep = set(d for d in ds.ev_dates if pd.Timestamp(lo) <= d <= pd.Timestamp(hi))
    assert keep, f"{start} 与 [{lo}, {hi}] 无交集"
    _, _, meta = ds.eval_set(full=True)
    mask = meta["date"].isin(keep).values
    _, yall, _ = ds.eval_set(full=True)
    yall = np.asarray(yall, dtype=np.float64)[mask]

    row = {"月份": month, "窗口起点": start, "天数": len(keep), "行数": int(mask.sum()),
           "评估窗": f"{min(keep).date()} ~ {max(keep).date()}"}

    for tag, feats in ARMS.items():
        Xf, yf, Xv, yv, _ = ds.fit_split(feats)
        mdl = F.fit_lgb(Xf, yf, Xv, yv, feats, objective="tweedie")
        Xe, _, _ = ds.eval_set(feats)
        pred = np.clip(mdl.predict(Xe), 0, None).astype(np.float64)[mask]
        err = pred - yall
        row[f"Σabs_{tag}"] = float(np.abs(err).sum())
        row[f"Σy_{tag}"] = float(np.abs(yall).sum())
        row[f"Σerr_{tag}"] = float(err.sum())
        row[f"Σyraw_{tag}"] = float(yall.sum())
        row[f"{tag} WAPE"] = row[f"Σabs_{tag}"] / row[f"Σy_{tag}"]
        row[f"{tag} BIAS"] = row[f"Σerr_{tag}"] / row[f"Σyraw_{tag}"]
        del Xf, yf, Xv, yv, Xe, pred, err, mdl

    rows.append(row)
    print(f"{month} {row['评估窗']} 行数 {row['行数']:,} "
          + " ".join(f"{t}={row[f'{t} WAPE']:.2%}" for t in ARMS), flush=True)
    del ds, yall

seg = pd.DataFrame(rows)
for c in [f"{t} WAPE" for t in ARMS] + [f"{t} BIAS" for t in ARMS]:
    seg[c] = seg[c].astype(float).round(6)
seg.to_csv(cache_path, index=False, encoding="utf-8-sig")

HIDDEN = [s for s in SUMS]
summ = []
groups = [(m, seg[seg["月份"] == m]) for m in MONTHS]
groups.append(("合计", seg[seg["月份"].isin(MONTHS)]))
for name, g in groups:
    r = {"月份": name, "窗数": len(g),
         "评估窗": f"{g['评估窗'].iloc[0].split(' ~ ')[0]} ~ {g['评估窗'].iloc[-1].split(' ~ ')[1]}",
         "天数": int(g["天数"].sum()), "行数": int(g["行数"].sum())}
    for t in ARMS:
        a, y = g[f"Σabs_{t}"].sum(), g[f"Σy_{t}"].sum()
        e, yr = g[f"Σerr_{t}"].sum(), g[f"Σyraw_{t}"].sum()
        r[f"{t} WAPE"] = a / y
        r[f"{t} BIAS"] = e / yr
    r["E1−E0"] = r["E1 WAPE"] - r["E0 WAPE"]
    r["EW−E0"] = r["EW WAPE"] - r["E0 WAPE"]
    summ.append(r)

df = pd.DataFrame(summ)
for c in [f"{t} WAPE" for t in ARMS] + [f"{t} BIAS" for t in ARMS] + ["E1−E0", "EW−E0"]:
    df[c] = df[c].round(6)
df.to_csv(OUT / "06i_月度汇总.csv", index=False, encoding="utf-8-sig")

print()
print(df[["月份", "天数", "行数", "E0 WAPE", "E1 WAPE", "EW WAPE", "E1−E0", "EW−E0"]]
      .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print()
print(df[["月份", "E0 BIAS", "E1 BIAS", "EW BIAS"]]
      .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\n[OK] {OUT / '06i_月度汇总.csv'}")
