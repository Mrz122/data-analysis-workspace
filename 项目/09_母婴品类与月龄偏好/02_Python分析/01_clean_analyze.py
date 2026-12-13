# -*- coding: utf-8 -*-
"""
母婴购物数据集：清洗 + 品类结构与儿童月龄偏好
数据源：阿里云天池 dataset/45（(sample) 样本版）
  交易表 sam_tianchi_mum_baby_trade_history.csv  user_id, auction_id, cat_id, cat1, property, buy_mount, day
  儿童表 sam_tianchi_mum_baby.csv                 user_id, birthday, gender

输出：out/ 下干净明细与各维度汇总
"""
import json
import pathlib

import numpy as np
import pandas as pd

BASE = pathlib.Path(__file__).resolve().parents[3] / "数据源"   # 仓库根/数据源（数据集不入库，仅本地存在）
OUT = pathlib.Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

TRADE = BASE / "(sample)sam_tianchi_mum_baby_trade_history.csv"
BABY = BASE / "(sample)sam_tianchi_mum_baby.csv"

# 清洗阈值
QTY_CAP = 100          # 单笔购买量上限，超过视为批发/误填
AGE_MIN = -9.0         # 早于出生 9 个月以内算孕期囤货
AGE_MAX = 72.0         # 超过 6 岁不属母婴消费区间
REPORT = {}


def load():
    t = pd.read_csv(TRADE, encoding="utf-8")
    b = pd.read_csv(BABY, encoding="utf-8")
    REPORT["raw"] = {"trade_rows": len(t), "baby_rows": len(b)}
    return t, b


def clean_trade(t):
    n0 = len(t)
    t = t.copy()
    t["dt"] = pd.to_datetime(t["day"].astype(str), format="%Y%m%d", errors="coerce")
    bad_dt = int(t["dt"].isna().sum())

    # 购买量：先标记，不直接删。业务上大额单可能是企业采购，不能当脏数据删掉
    t["qty_flag"] = np.where(t["buy_mount"] > QTY_CAP, "over_cap", "ok")

    # property 是 "键:值;键:值" 串，解析出属性个数与是否含多值
    prop = t["property"].fillna("")
    t["prop_cnt"] = prop.apply(lambda s: 0 if not s else len(s.split(";")))
    t["prop_missing"] = t["property"].isna()

    REPORT["clean_trade"] = {
        "rows": n0,
        "date_parse_fail": bad_dt,
        "qty_over_cap_rows": int((t["qty_flag"] == "over_cap").sum()),
        "qty_over_cap_share_pct": round((t["qty_flag"] == "over_cap").mean() * 100, 2),
        "property_missing_rows": int(t["prop_missing"].sum()),
        "auction_dup_rows": int(n0 - t["auction_id"].nunique()),
        "auction_dup_but_multi_user": int(
            (t.groupby("auction_id")["user_id"].nunique() > 1).sum()
        ),
    }
    return t


def clean_baby(b, t):
    b = b.copy()
    b["bd"] = pd.to_datetime(b["birthday"].astype(str), format="%Y%m%d", errors="coerce")
    b["gender_label"] = b["gender"].map({0: "女", 1: "男", 2: "未知"})

    # 生日异常：早于 1990 年基本是家长本人；晚于交易最晚日期 + 280 天不合常理
    last_dt = t["dt"].max()
    b["bd_flag"] = "ok"
    b.loc[b["bd"] < pd.Timestamp("1990-01-01"), "bd_flag"] = "too_early_1990"
    b.loc[b["bd"] > last_dt + pd.Timedelta(days=280), "bd_flag"] = "later_than_window"

    REPORT["clean_baby"] = {
        "rows": len(b),
        "birthday_min": str(b["bd"].min().date()),
        "birthday_max": str(b["bd"].max().date()),
        "flag_counts": b["bd_flag"].value_counts().to_dict(),
        "gender_counts": b["gender_label"].value_counts().to_dict(),
    }
    return b


def merge_and_age(t, b):
    m = t.merge(b[["user_id", "bd", "gender_label", "bd_flag"]], on="user_id", how="inner")
    m["age_m"] = (m["dt"] - m["bd"]).dt.days / 30.44

    m["age_flag"] = "ok"
    m.loc[m["age_m"] < AGE_MIN, "age_flag"] = "too_early"
    m.loc[m["age_m"] > AGE_MAX, "age_flag"] = "too_old"

    bins = [-np.inf, -9, 0, 3, 6, 12, 24, 36, 72, np.inf]
    labels = ["9月以上孕期", "孕期0-9月", "0-3月", "3-6月", "6-12月",
              "1-2岁", "2-3岁", "3-6岁", "6岁以上"]
    m["age_seg"] = pd.cut(m["age_m"], bins=bins, labels=labels)

    REPORT["merge"] = {
        "matched_rows": len(m),
        "matched_users": int(m["user_id"].nunique()),
        "trade_users": int(t["user_id"].nunique()),
        "coverage_pct": round(m["user_id"].nunique() / t["user_id"].nunique() * 100, 2),
        "age_min": round(float(m["age_m"].min()), 1),
        "age_median": round(float(m["age_m"].median()), 1),
        "age_max": round(float(m["age_m"].max()), 1),
        "flag_counts": m["age_flag"].value_counts().to_dict(),
    }
    return m


def analyze(t, m):
    # 1) 品类结构（全量，剔除超限单后做敏感度）
    def cat_table(df, name):
        g = df.groupby("cat1").agg(
            rows=("auction_id", "size"),
            users=("user_id", "nunique"),
            qty=("buy_mount", "sum"),
            qty_median=("buy_mount", "median"),
        )
        g["qty_share_pct"] = (g["qty"] / g["qty"].sum() * 100).round(2)
        g["row_share_pct"] = (g["rows"] / g["rows"].sum() * 100).round(2)
        g = g.sort_values("rows", ascending=False)
        g.to_csv(OUT / f"cat_{name}.csv", encoding="utf-8-sig")
        return g

    cat_all = cat_table(t, "all")
    cat_clean = cat_table(t[t["qty_flag"] == "ok"], "drop_overcap")

    # 2) 月龄段 × 品类（仅可关联样本，且剔除年龄越界）
    mv = m[(m["age_flag"] == "ok") & (m["qty_flag"] == "ok")]
    pivot = pd.crosstab(mv["age_seg"], mv["cat1"], normalize="index").round(4) * 100
    pivot.to_csv(OUT / "age_seg_x_cat_pct.csv", encoding="utf-8-sig")

    seg_cnt = mv["age_seg"].value_counts().reindex(pivot.index)
    pivot_cnt = pd.crosstab(mv["age_seg"], mv["cat1"])
    pivot_cnt.to_csv(OUT / "age_seg_x_cat_cnt.csv", encoding="utf-8-sig")

    # 3) 每个品类的主力月龄段
    top_seg = {}
    for c in pivot.columns:
        s = pivot[c].sort_values(ascending=False)
        top_seg[str(c)] = {"top_seg": s.index[0], "share_pct": round(float(s.iloc[0]), 1)}

    # 4) 性别 × 品类
    gv = m[(m["gender_label"].isin(["男", "女"])) & (m["qty_flag"] == "ok")]
    gp = pd.crosstab(gv["gender_label"], gv["cat1"], normalize="index").round(4) * 100
    gp.to_csv(OUT / "gender_x_cat_pct.csv", encoding="utf-8-sig")

    # 5) 时间趋势
    monthly = t.groupby(t["dt"].dt.to_period("M")).agg(
        rows=("auction_id", "size"), users=("user_id", "nunique")
    )
    monthly.index = monthly.index.astype(str)
    monthly.to_csv(OUT / "monthly.csv", encoding="utf-8-sig")

    REPORT["cat_all"] = cat_all.to_dict(orient="index")
    REPORT["cat_drop_overcap"] = cat_clean.to_dict(orient="index")
    REPORT["top_seg_by_cat"] = top_seg
    REPORT["age_seg_n"] = {str(k): int(v) for k, v in seg_cnt.items()}
    REPORT["monthly_peak"] = {
        "max_month": str(monthly["rows"].idxmax()),
        "max_rows": int(monthly["rows"].max()),
        "min_month": str(monthly["rows"].idxmin()),
        "min_rows": int(monthly["rows"].min()),
    }
    return cat_all, cat_clean, pivot, gp, monthly


def main():
    t, b = load()
    t = clean_trade(t)
    b = clean_baby(b, t)
    m = merge_and_age(t, b)
    analyze(t, m)

    m.to_csv(OUT / "merged_clean.csv", index=False, encoding="utf-8-sig")
    t.to_csv(OUT / "trade_clean.csv", index=False, encoding="utf-8-sig")

    (OUT / "report.json").write_text(
        json.dumps(REPORT, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(REPORT, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
