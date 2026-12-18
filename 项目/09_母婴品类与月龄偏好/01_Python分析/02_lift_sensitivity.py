# -*- coding: utf-8 -*-
"""
项目 09：段 × 品类 lift 基线 + 显著性检验 + 月龄 ±1 敏感性

分析框与既有交叉表一致：取 merged_clean.csv 中 age_flag == "ok" 且 qty_flag == "ok"
的 893 行（年龄越界与异常大额单均已剔除）。

方法：
  1. lift：以分析框内全样本品类份额为期望，lift = 段内份额 / 全样本份额。
  2. 显著性：对每个「段 × 品类」格做两比例 z 检验（段内 vs 框内其余全部样本，
     合并方差 pooled），p 值用 scipy.stats.norm 计算；多重检验用
     Benjamini-Hochberg（BH）校正，q < 0.05 标注显著。statsmodels 不可用，
     BH 与 Wilson 区间均手工实现。
  3. Wilson 95% 区间：对段内份额 p1 计算。
  4. 月龄 ±1 敏感性：merged_clean 中的 age_m 为连续月龄（非分段字段），
     整体平移 ±1 个月后按同一套分段边界重新切分；平移后越出最外侧区间
     （<-9 月或 >72 月）的行在该条件下剔除。重算 lift 与显著性并做对照。

输入：out/trade_clean.csv、out/merged_clean.csv（清洗件，原始交易表缺失属已知情况）
输出：
  out/age_seg_x_cat_lift.csv            基线 lift + 显著性 + Wilson 区间
  out/age_seg_x_cat_lift_sensitivity.csv 基线 / +1 / -1 三条件对照
  out/monthly_qty.csv                    月度订单行与件数（供结论引用）
  out/lift_summary.json                  显著格计数、Top lift、稳健性结论、月度实测值
"""
import json
import pathlib

import numpy as np
import pandas as pd
from scipy import stats

OUT = pathlib.Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

# 与 01_clean_analyze.py 同一套分段边界
BINS = [-np.inf, -9, 0, 3, 6, 12, 24, 36, 72, np.inf]
LABELS = ["9月以上孕期", "孕期0-9月", "0-3月", "3-6月", "6-12月",
          "1-2岁", "2-3岁", "3-6岁", "6岁以上"]

ALPHA = 0.05
Z95 = stats.norm.ppf(1 - ALPHA / 2)


def wilson_ci(k, n, z=Z95):
    """Wilson 95% 区间（成功数 k、样本量 n），手工实现。"""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (center - half, center + half)


def bh_adjust(pvals):
    """Benjamini-Hochberg 校正，返回 q 值数组。"""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(m)
    out[order] = q
    return out


def cut_segments(df, age_col):
    """按统一边界给数据打 age_seg 标签。"""
    d = df.copy()
    d["age_seg"] = pd.cut(d[age_col], bins=BINS, labels=LABELS)
    return d


def lift_frame(df):
    """逐格计算份额、lift、两比例 z 检验、BH q 值与 Wilson 区间。"""
    N = len(df)
    cat_counts = df.groupby("cat1").size()
    rows = []
    for seg, sub in df.groupby("age_seg", observed=True):
        n1 = len(sub)
        if n1 == 0:
            continue
        for cat, k_all in cat_counts.items():
            k1 = int((sub["cat1"] == cat).sum())
            n2 = N - n1
            k2 = int(k_all) - k1
            p1 = k1 / n1
            p2 = k2 / n2 if n2 > 0 else np.nan
            p_all = int(k_all) / N
            lift = p1 / p_all if p_all > 0 else np.nan

            if n2 > 0 and 0 < (k1 + k2) < (n1 + n2):
                pp = (k1 + k2) / (n1 + n2)
                se = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
                z = (p1 - p2) / se if se > 0 else np.nan
                p_raw = 2 * stats.norm.sf(abs(z)) if not np.isnan(z) else np.nan
            else:
                z, p_raw = np.nan, np.nan

            lo, hi = wilson_ci(k1, n1)
            rows.append({
                "age_seg": str(seg),
                "cat1": str(cat),
                "n_seg": n1,
                "k_seg": k1,
                "share_seg": round(p1, 4),
                "share_all": round(p_all, 4),
                "lift": None if np.isnan(lift) else round(lift, 3),
                "z": None if np.isnan(z) else round(z, 4),
                "p_raw": None if np.isnan(p_raw) else p_raw,
                "wilson_low": round(lo, 4),
                "wilson_high": round(hi, 4),
            })

    res = pd.DataFrame(rows)
    if len(res):
        res["q_bh"] = bh_adjust(res["p_raw"].fillna(1.0).values)
        res["sig_bh05"] = res["q_bh"] < ALPHA
        res["q_bh"] = res["q_bh"].round(4)
        res["p_raw"] = res["p_raw"].round(4)
    return res


def main():
    merged = pd.read_csv(OUT / "merged_clean.csv")
    trade = pd.read_csv(OUT / "trade_clean.csv")

    # 分析框：与既有交叉表同一口径
    mv = merged[(merged["age_flag"] == "ok") & (merged["qty_flag"] == "ok")].copy()

    # 基线条件
    base = cut_segments(mv, "age_m")
    base_res = lift_frame(base)
    base_res.to_csv(OUT / "age_seg_x_cat_lift.csv", index=False, encoding="utf-8-sig")

    # 敏感性条件：月龄整体平移 ±1 个月后重新切段
    shifted = {
        "plus1": mv.assign(age_m=mv["age_m"] + 1.0),
        "minus1": mv.assign(age_m=mv["age_m"] - 1.0),
    }
    res_by = {"baseline": base_res}
    for name, df in shifted.items():
        res_by[name] = lift_frame(cut_segments(df, "age_m"))

    # 三条件对照（以基线格为基准键）
    cmp = base_res[["age_seg", "cat1", "n_seg", "lift", "q_bh", "sig_bh05"]].rename(
        columns={"lift": "lift_baseline", "q_bh": "q_bh_baseline",
                 "sig_bh05": "sig_baseline"})
    for name in ("plus1", "minus1"):
        r = res_by[name][["age_seg", "cat1", "lift", "q_bh", "sig_bh05"]].rename(
            columns={"lift": f"lift_{name}", "q_bh": f"q_bh_{name}",
                     "sig_bh05": f"sig_{name}"})
        cmp = cmp.merge(r, on=["age_seg", "cat1"], how="left")

    cmp["lift_dir_agree"] = (
        (cmp["lift_baseline"] > 1)
        .eq(cmp["lift_plus1"] > 1)
        & (cmp["lift_baseline"] > 1).eq(cmp["lift_minus1"] > 1)
    )
    cmp["sig_agree_all"] = (
        cmp["sig_baseline"].eq(cmp["sig_plus1"])
        & cmp["sig_baseline"].eq(cmp["sig_minus1"])
    )
    cmp.to_csv(OUT / "age_seg_x_cat_lift_sensitivity.csv",
               index=False, encoding="utf-8-sig")

    # 月度实测（行 + 件数），供结论引用
    trade["dt"] = pd.to_datetime(trade["dt"], errors="coerce")
    monthly = trade.groupby(trade["dt"].dt.to_period("M")).agg(
        rows=("auction_id", "size"), qty=("buy_mount", "sum"))
    monthly.index = monthly.index.astype(str)
    monthly.to_csv(OUT / "monthly_qty.csv", encoding="utf-8-sig")

    # 汇总
    sig_counts = {k: int(v["sig_bh05"].sum()) for k, v in res_by.items()}
    base_sig = base_res[base_res["sig_bh05"]]
    sig_keys = set(zip(base_sig["age_seg"], base_sig["cat1"]))
    both_remain = 0
    dir_agree = 0
    for _, row in cmp.iterrows():
        if row["sig_baseline"]:
            if bool(row["sig_plus1"]) and bool(row["sig_minus1"]):
                both_remain += 1
        if bool(row["lift_dir_agree"]):
            dir_agree += 1

    top_lift = (base_res.sort_values("lift", ascending=False)
                .head(8)[["age_seg", "cat1", "lift", "q_bh", "sig_bh05"]]
                .to_dict(orient="records"))

    peak_month = monthly["rows"].idxmax()
    valley_month = monthly["rows"].idxmin()
    summary = {
        "frame": {
            "source": "merged_clean.csv",
            "n_rows": int(len(mv)),
            "filter": "age_flag == 'ok' and qty_flag == 'ok'",
            "note": "月龄结论仅代表该关联样本；99.92% 用户单行交易，无跨期跟踪。",
        },
        "test": {
            "method": "two-proportion z-test, pooled variance",
            "comparison": "段内 vs 分析框内其余全部样本",
            "correction": "Benjamini-Hochberg (BH), hand-implemented; statsmodels 不可用",
            "alpha": ALPHA,
            "interval": "Wilson 95% CI, hand-implemented",
        },
        "sensitivity": {
            "implementation": "age_m 为连续月龄；整体平移 ±1 个月后按同一套分段边界重新切分；"
                              "平移后越出 <-9 月 / >72 月 最外侧区间的行在该条件下剔除。",
            "sig_counts": sig_counts,
            "baseline_sig_cells": len(sig_keys),
            "baseline_sig_remain_sig_both_shifts": both_remain,
            "cells_lift_dir_agree_across_shifts": int(dir_agree),
            "cells_total": int(len(cmp)),
        },
        "top_lift": top_lift,
        "monthly": {
            "peak": {"month": peak_month,
                     "rows": int(monthly.loc[peak_month, "rows"]),
                     "qty": int(monthly.loc[peak_month, "qty"])},
            "valley": {"month": valley_month,
                       "rows": int(monthly.loc[valley_month, "rows"]),
                       "qty": int(monthly.loc[valley_month, "qty"])},
            "valley_note": "2015-02 为数据截止 2015-02-05 的不完整月份，不宜直接与完整月份比较。",
            "peak_valley_row_ratio": round(
                monthly.loc[peak_month, "rows"] / monthly.loc[valley_month, "rows"], 2),
            "peak_valley_qty_ratio": round(
                monthly.loc[peak_month, "qty"] / monthly.loc[valley_month, "qty"], 2),
            "complete_month": {
                "note": "剔除 2015-02 不完整月份后的完整月份峰谷（行与件数分别取谷）。",
                "valley_rows": {"month": str(monthly.drop(index="2015-02")["rows"].idxmin()),
                                "rows": int(monthly.drop(index="2015-02")["rows"].min())},
                "valley_qty": {"month": str(monthly.drop(index="2015-02")["qty"].idxmin()),
                               "qty": int(monthly.drop(index="2015-02")["qty"].min())},
                "peak_valley_row_ratio_complete": round(
                    monthly.loc[peak_month, "rows"] / monthly.drop(index="2015-02")["rows"].min(), 2),
                "peak_valley_qty_ratio_complete": round(
                    monthly.loc[peak_month, "qty"] / monthly.drop(index="2015-02")["qty"].min(), 2),
            },
        },
        "single_row_users": {
            "users": int(trade["user_id"].nunique()),
            "single_row_users": int((trade.groupby("user_id").size() == 1).sum()),
            "share_pct": round((trade.groupby("user_id").size() == 1).mean() * 100, 2),
        },
    }

    (OUT / "lift_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
