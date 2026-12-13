# -*- coding: utf-8 -*-
"""阶段 6j · 最后三块 rolling-origin 后验 + oil 时点争议量化

一、rolling-origin 三块后验
- 把评估期末端切成 **3 个互不重叠** 的 16 天块（A / B / C），块长 = HORIZON = 16；
- 每块**只用块起始日之前的数据训练**：沿用 ``lib/features.py`` 构造期内置的
  「训练目标日最大日 < 评估窗首日」断言（Dataset 构造时即硬检查，越界立即中止），
  本脚本再独立复核一次块间不重叠、评估窗不含停业日、训练截止日 T = 块起始日 − 1；
- 三块各自独立训练 + 预测（LightGBM-tweedie，seed=42，特征 BASE_FEAT，与 04c 主模型同口径），
  输出每块 WAPE / BIAS / MAE（lib/metrics.py 口径），并汇总三块 WAPE 均值 / 极差 / 最差块。

二、oil 时点争议量化（三版并列，不改动 lib/features.py）
- ``target``：现状口径，取**目标日**油价（目标日落在预测窗内，严格说属未来信息）；
- ``t1``：取训练截止日（预测起点前一天 T）的油价，常量外推整个预测窗；
- ``week``：取训练截止日所在自然周（周一至截止日，只取 ≤ 截止日的已知值）的油价均值，常量外推。

实现方式：特征矩阵先按现状构造完成，再按 oil 版本**覆写 oil 列**——训练起点 p 对应
截止日 = 该起点日期；评估窗截止日 = 块 T。不在 lib/features.py 内改逻辑，既有产物不受影响。

产出：
- ``out/06j_三块后验.csv``：块 × oil 版本 的逐块指标长表；
- ``out/06j_三块汇总.csv``：三块汇总、三版对照与 ΔWAPE（乐观偏差）；
- ``out/06j_复核说明.md``：口径、日期、断言与读法。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, HORIZON as H, CLOSED_DAYS
import metrics as M
import features as F

# 块顺序：A 最早 → C 最晚；三块连续、互不重叠，末端对齐数据最后一天 2017-08-15
BLOCKS = [
    ("A", "2017-06-29"),
    ("B", "2017-07-15"),
    ("C", "2017-07-31"),
]
OIL_MODES = ["target", "t1", "week"]
OIL_LABEL = {"target": "目标日油价（现状）", "t1": "T−1 截止日油价", "week": "当周均值（周一至截止日）"}

# 既有单窗口径锚点：out/04c_模型对比.csv · LightGBM-tweedie（块 C 即原评估窗）
ANCHOR_WAPE = 0.1533989181057294


# ---------------------------------------------------------------- oil 取值
def oil_at(oil_series, cutoff, mode):
    """截止日 cutoff 下、某 oil 版本对应的常量油价。target 不在此覆写。"""
    v = oil_series.get(pd.Timestamp(cutoff), np.nan)
    if mode == "t1":
        return float(v) if not pd.isna(v) else np.nan
    if mode == "week":
        mon = pd.Timestamp(cutoff) - pd.Timedelta(days=pd.Timestamp(cutoff).weekday())
        win = oil_series.loc[mon:pd.Timestamp(cutoff)].dropna()
        if len(win) >= 2:
            return float(win.mean())
        return float(v) if not pd.isna(v) else float(oil_series.dropna().iloc[-1])
    raise ValueError(mode)


def apply_oil(X, meta, ds, mode, oi):
    """按 oil 版本覆写特征矩阵的 oil 列。meta 每行带 start（训练起点 / 评估截止日）。"""
    if mode == "target":
        return X
    X = X.copy()
    cutoffs = pd.to_datetime(meta["start"].values)
    vals = np.array([oil_value for oil_value in
                     (oil_at(ds.oil, c, mode) for c in cutoffs)], dtype=np.float64)
    X[:, oi] = vals.astype(X.dtype)
    return X


# ---------------------------------------------------------------- 主流程
def main():
    rows, acc = [], {}
    # 块间不重叠、连续：后一块首日 = 前一块末日 + 1 天
    prev_end = None
    for _, start in BLOCKS:
        s = pd.Timestamp(start)
        e = s + pd.Timedelta(days=H - 1)
        if prev_end is not None:
            assert s == prev_end + pd.Timedelta(days=1), f"块 {start} 与上一块重叠或留缝"
        prev_end = e

    for tag, start in BLOCKS:
        ds = F.Dataset(verbose=False, win_start=start)
        ev0, ev1 = ds.ev_dates[0], ds.ev_dates[-1]
        cutoff = ds.T

        # ---- 硬检查（构造期断言已生效，这里独立复核并落盘）----
        tr_max = ds.dates[max(p + H for p in ds.start_pos)]
        assert tr_max < ev0, f"块 {tag} 训练目标日 {tr_max.date()} 晚于评估窗首日 {ev0.date()}（泄露）"
        assert not any(d in CLOSED_DAYS for d in ds.ev_dates), f"块 {tag} 评估窗含停业日"
        assert cutoff == ev0 - pd.Timedelta(days=1), f"块 {tag} 训练截止日 T 不是块起始日前一天"
        assert len(ds.ev_dates) == H, f"块 {tag} 长度不是 {H} 天"

        # ---- 构造训练 / 内验 / 评估矩阵（现状 oil 口径，一次构造、三版覆写）----
        Xfit, yfit, Xva, yva, (mf, mv) = ds.fit_split(feats=F.BASE_FEAT, with_meta=True)
        Xev, yev, mev = ds.build(ds.eval_pairs(), feats=F.BASE_FEAT,
                                 meta_cols=("date", "h", "start"))
        yev = np.asarray(yev, dtype=np.float64)
        oi = F.BASE_FEAT.index("oil")

        # 评估窗截止日统一为块 T（eval_pairs 的 start = pos_T 对应日期）
        mev = mev.copy()
        mev["start"] = cutoff

        train_target_max = pd.to_datetime(pd.concat([mf["date"], mv["date"]]).max())
        block_acc = {m: {"abs": 0.0, "y": 0.0, "err": 0.0, "yraw": 0.0, "mae": []}
                     for m in OIL_MODES}

        for mode in OIL_MODES:
            Xf = apply_oil(Xfit, mf, ds, mode, oi)
            Xv = apply_oil(Xva, mv, ds, mode, oi)
            Xe = apply_oil(Xev, mev, ds, mode, oi)
            mdl = F.fit_lgb(Xf, yfit, Xv, yva, F.BASE_FEAT, objective="tweedie", seed=42)
            pred = np.clip(mdl.predict(Xe), 0, None).astype(np.float64)
            mt = M.metrics(yev, pred)

            row = {
                "块": tag,
                "块起": str(ev0.date()),
                "块止": str(ev1.date()),
                "训练截止日T": str(cutoff.date()),
                "训练目标日最大": str(train_target_max.date()),
                "oil版本": mode,
                "oil版本说明": OIL_LABEL[mode],
                "WAPE": mt["WAPE"],
                "BIAS": mt["BIAS"],
                "MAE": mt["MAE"],
                "RMSE": mt["RMSE"],
                "n": mt["n"],
                "训练行数": int(len(yfit) + len(yva)),
                "oil_T1": oil_at(ds.oil, cutoff, "t1"),
                "oil_周均值": oil_at(ds.oil, cutoff, "week"),
            }
            rows.append(row)

            err = pred - yev
            block_acc[mode]["abs"] += float(np.abs(err).sum())
            block_acc[mode]["y"] += float(np.abs(yev).sum())
            block_acc[mode]["err"] += float(err.sum())
            block_acc[mode]["yraw"] += float(yev.sum())
            block_acc[mode]["mae"].append(float(np.abs(err).mean()))
            print(f"块 {tag} {ev0.date()}~{ev1.date()} [{mode:6s}] "
                  f"WAPE {mt['WAPE']:.4%}  BIAS {mt['BIAS']:+.4%}  MAE {mt['MAE']:.2f}",
                  flush=True)
            del mdl, pred, Xf, Xv, Xe

        acc[tag] = {"start": str(ev0.date()), "end": str(ev1.date()),
                    "T": str(cutoff.date()), "train_max": str(train_target_max.date()),
                    "n": int(len(yev)), "acc": block_acc}
        del ds, Xfit, yfit, Xva, yva, Xev, yev, mf, mv, mev

    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "06j_三块后验.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- 汇总
    sum_rows = []
    pooled = {m: {"abs": 0.0, "y": 0.0, "err": 0.0, "yraw": 0.0} for m in OIL_MODES}
    for tag, _ in BLOCKS:
        r = {"块": tag, "块起": acc[tag]["start"], "块止": acc[tag]["end"],
             "训练截止日T": acc[tag]["T"], "n": acc[tag]["n"]}
        for m in OIL_MODES:
            a = acc[tag]["acc"][m]
            r[f"{m}_WAPE"] = a["abs"] / a["y"]
            r[f"{m}_BIAS"] = a["err"] / a["yraw"]
            r[f"{m}_MAE"] = np.mean(a["mae"])
            pooled[m]["abs"] += a["abs"]
            pooled[m]["y"] += a["y"]
            pooled[m]["err"] += a["err"]
            pooled[m]["yraw"] += a["yraw"]
        # 乐观偏差 ΔWAPE = 修正版 − 目标日版（>0 表示目标日油价让 WAPE 偏乐观）
        r["ΔWAPE(target−t1)"] = r["t1_WAPE"] - r["target_WAPE"]
        r["ΔWAPE(target−week)"] = r["week_WAPE"] - r["target_WAPE"]
        sum_rows.append(r)

    summary = pd.DataFrame(sum_rows)

    # 现状（目标日油价）三块：均值 / 极差 / 最差块
    tgt = summary["target_WAPE"]
    worst_idx = tgt.idxmax()
    overall = {
        "口径": "三块汇总",
        "块起": acc["A"]["start"], "块止": acc["C"]["end"],
        "三块WAPE均值_target": float(tgt.mean()),
        "三块WAPE极差_target": float(tgt.max() - tgt.min()),
        "最差块": summary.loc[worst_idx, "块"],
        "最差块WAPE_target": float(tgt.max()),
    }
    for m in OIL_MODES:
        p = pooled[m]
        overall[f"{m}_汇总WAPE"] = p["abs"] / p["y"]
        overall[f"{m}_汇总BIAS"] = p["err"] / p["yraw"]
    overall["ΔWAPE汇总(target−t1)"] = overall["t1_汇总WAPE"] - overall["target_汇总WAPE"]
    overall["ΔWAPE汇总(target−week)"] = overall["week_汇总WAPE"] - overall["target_汇总WAPE"]
    overall["既有单窗口径WAPE(04c)"] = ANCHOR_WAPE
    overall["块C_target vs 既有锚点差"] = (
        float(summary.loc[summary["块"] == "C", "target_WAPE"].iloc[0]) - ANCHOR_WAPE)

    summary = pd.concat([summary, pd.DataFrame([overall])], ignore_index=True)
    summary.to_csv(OUT / "06j_三块汇总.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- 说明 md
    def pct(x):
        return "—" if pd.isna(x) else f"{x * 100:.2f}%"

    buf = ["# 06j 三块 rolling-origin 后验与 oil 时点争议量化", ""]
    buf += ["> 三块互不重叠、各自只用块起始日之前的数据训练；oil 三版并列覆写，"
            "未改动 `lib/features.py`，既有产物未覆盖。", ""]
    buf += ["## 一、三块划分（块长 16 天，末端对齐数据最后一天 2017-08-15）", ""]
    buf += ["| 块 | 评估期 | 训练截止日 T | 训练目标日最大 | 评估行数 |",
            "|---|---|---|---|---|"]
    for tag, _ in BLOCKS:
        buf.append(f"| {tag} | {acc[tag]['start']} ~ {acc[tag]['end']} | "
                   f"{acc[tag]['T']} | {acc[tag]['train_max']} | {acc[tag]['n']:,} |")
    buf += ["", "## 二、逐块指标（WAPE / BIAS / MAE，metrics.py 口径）", ""]
    buf += ["| 块 | oil 版本 | WAPE | BIAS | MAE |", "|---|---|---|---|---|"]
    for _, r in detail.iterrows():
        buf.append(f"| {r['块']} | {r['oil版本说明']} | {pct(r['WAPE'])} | "
                   f"{r['BIAS'] * 100:+.2f}% | {r['MAE']:.2f} |")
    buf += ["", "## 三、三块汇总", ""]
    buf.append(f"- 现状（目标日油价）三块 WAPE 均值 **{pct(overall['三块WAPE均值_target'])}**，"
               f"极差 **{overall['三块WAPE极差_target'] * 100:.2f}pp**，"
               f"最差块 **{overall['最差块']}**（{pct(overall['最差块WAPE_target'])}）。")
    buf.append(f"- 既有单窗口径 WAPE = {pct(ANCHOR_WAPE)}（04c，即块 C 现状口径）；"
               f"本脚本块 C 现状复算偏差 {overall['块C_target vs 既有锚点差'] * 100:+.4f}pp"
               "（应为 0 附近，用于口径对齐核对）。")
    buf += ["", "| 口径 | target 目标日 | t1 截止日 | week 当周均值 | "
               "ΔWAPE(目标日−t1) | ΔWAPE(目标日−周均值) |",
            "|---|---|---|---|---|---|"]
    for tag, _ in BLOCKS:
        s = summary[summary["块"] == tag].iloc[0]
        buf.append(f"| 块 {tag} | {pct(s['target_WAPE'])} | {pct(s['t1_WAPE'])} | "
                   f"{pct(s['week_WAPE'])} | {s['ΔWAPE(target−t1)'] * 100:+.2f}pp | "
                   f"{s['ΔWAPE(target−week)'] * 100:+.2f}pp |")
    buf.append(f"| 三块汇总 | {pct(overall['target_汇总WAPE'])} | {pct(overall['t1_汇总WAPE'])} | "
               f"{pct(overall['week_汇总WAPE'])} | "
               f"{overall['ΔWAPE汇总(target−t1)'] * 100:+.2f}pp | "
               f"{overall['ΔWAPE汇总(target−week)'] * 100:+.2f}pp |")
    buf += ["", "## 四、读法", ""]
    buf += ["- ΔWAPE = 修正版 WAPE − 目标日版 WAPE；**正值**表示用目标日油价把 WAPE "
            "压得更低（乐观偏差），负值表示目标日口径反而更差。",
            "- 训练起点 p 的截止日取 p 当日；评估窗截止日取块 T。week 版本只取周一至截止日"
            "（含）的已知油价，不引入截止日之后的值。",
            "- 本复核只替换 oil 一个特征；其余特征时点口径与 04c / 06h 一致。", ""]
    (OUT / "06j_复核说明.md").write_text("\n".join(buf) + "\n", encoding="utf-8")

    print("\n=== 汇总 ===")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n[OK] {OUT / '06j_三块后验.csv'}")
    print(f"[OK] {OUT / '06j_三块汇总.csv'}")
    print(f"[OK] {OUT / '06j_复核说明.md'}")


if __name__ == "__main__":
    main()
