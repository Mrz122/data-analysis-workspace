# -*- coding: utf-8 -*-
"""信贷专题下钻数据：为可细分的交互图准备二级视图。

评估集口径见 `_p3_const.N_RECENT`；实际行数与违约率运行时打印，不写进注释。

输出 tools/drill_data_p3.json，结构同已有的 drill_data.json：
    {table_name: {"<主图 x 轴标签>": [{"name": ..., "value": ...}, ...]}}
"""
import json

import numpy as np
import pandas as pd

from _p3_const import HC_OUT, N_RECENT, PROJ, SRC_08, SRC_09

R, S8, S9 = HC_OUT, SRC_08, SRC_09
OUT = PROJ / "tools/drill_data_p3.json"

CATS = ["NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "OCCUPATION_TYPE", "CODE_GENDER",
        "NAME_CONTRACT_TYPE", "NAME_FAMILY_STATUS"]
NUMS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "DAYS_BIRTH", "DAYS_EMPLOYED",
        "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]
# 缺失图会出现的字段（15 个），额外取原表所有房屋族，统一判断
MISS_PREFIX = ("COMMONAREA", "LIVINGAPARTMENTS", "NONLIVINGAPARTMENTS", "FLOORSMIN", "YEARS_BUILD",
               "NONLIVINGAREA", "LIVINGAREA", "APARTMENTS", "BASEMENTAREA",
               "LANDAREA", "TOTALAREA")

SHORT2FULL = {
    "EXT_S3": "EXT_SOURCE_3", "EXT_S2": "EXT_SOURCE_2", "EXT_S1": "EXT_SOURCE_1",
    "OCCUPATION": "OCCUPATION_TYPE", "INCOME_TYPE": "NAME_INCOME_TYPE",
    "EDUCATION": "NAME_EDUCATION_TYPE", "ORGANIZATION": "ORGANIZATION_TYPE",
    "REGION_RATING": "REGION_RATING_CLIENT", "PHONE_CHANGE": "DAYS_LAST_PHONE_CHANGE",
    "DAYS_EMPLOYED": "DAYS_EMPLOYED", "DAYS_BIRTH": "DAYS_BIRTH",
    "AMT_CREDIT": "AMT_CREDIT", "AMT_ANNUITY": "AMT_ANNUITY",
    "CNT_CHILDREN": "CNT_CHILDREN", "AMT_INCOME_TOTAL": "AMT_INCOME_TOTAL",
}

AGE_EDGES = [20, 25, 30, 35, 40, 45, 50, 55, 60, 200]
AGE_LABELS = ["20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60+"]


def fnum(x, nd=2):
    """JSON 里不放 NaN / inf。"""
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), nd)


print("[1/4] 读宽表 …")
cols = ["TARGET", "DAYS_ID_PUBLISH", "SK_ID_CURR"]
hdr = list(pd.read_csv(R / "wide_table_v4.csv", nrows=1).columns)
# 主图上出现的 15 个字段一定得有；再补前缀匹配到的其它缺失字段
named = pd.read_csv(S8 / "stage_eda_missing.csv").name.tolist()
miss_cols = [c for c in hdr if c in named or c.upper().startswith(MISS_PREFIX)]
want = cols + CATS + NUMS + miss_cols
want = list(dict.fromkeys([c for c in want if c in hdr]))
df = pd.read_csv(R / "wide_table_v4.csv", usecols=want, low_memory=False)
print(f"  {df.shape[0]:,} 行 × {df.shape[1]} 列")

recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
ev = df.loc[df.index.difference(recent)].sort_index().reset_index(drop=True)
y = ev.TARGET.to_numpy().astype(int)
base = float(y.mean())
print(f"  评估集 {len(ev):,} 行，违约率 {base*100:.4f}%")

ev["age"] = (ev.DAYS_BIRTH / -365.25).round(2)
ev["age_band"] = pd.cut(ev.age, bins=AGE_EDGES, labels=AGE_LABELS, right=False).astype(str)
ev["income_w"] = ev.AMT_INCOME_TOTAL / 10000.0
ev["emp_year"] = np.where(ev.DAYS_EMPLOYED == 365243, np.nan, -ev.DAYS_EMPLOYED / 365.25)
# 宽表已在 00_data_cleaning 里把 365243 清成 NaN（preprocess 有 guard），所以按缺失判定占位组
ev["has_sentinel"] = np.where(ev.DAYS_EMPLOYED.isna(), "哨兵 365243", "正常取值")

drill = {}


def rate_by(g, key, val="name", nd=2):
    d = ev.groupby(key, observed=True).TARGET.agg(["count", "mean"])
    return {str(k): [{"name": str(i), "value": fnum(v, nd)} for i, v in r.items()]
            for k, r in d.iterrows()}


# ---------------------------------------------------------------- EDA
print("[2/4] EDA 下钻 …")

# 1) 学历 → 该学历下各年龄段违约率
g = ev.groupby(["NAME_EDUCATION_TYPE", "age_band"], observed=True).TARGET.agg(["count", "mean"])
drill["edu_to_age"] = {
    str(k1): [{"name": str(k2), "value": fnum(v2.mean * 100)}
              for (kk1, k2), v2 in sub.iterrows() if v2["count"] >= 100]
    for k1, sub0 in [("", None)] for (k1, sub) in [(None, None)] if False
}
drill["edu_to_age"] = {}
for k1, sub in g.groupby(level=0):
    rows = [{"name": str(k2), "value": fnum(v["mean"] * 100)}
            for (_, k2), v in sub.iterrows() if v["count"] >= 100]
    drill["edu_to_age"][str(k1)] = rows

# 2) 年龄段 → 该段的学历人数构成（%）
drill["age_to_edu"] = {}
g2 = ev.groupby(["age_band", "NAME_EDUCATION_TYPE"], observed=True).TARGET.agg(["count"])
for k1, sub in g2.groupby(level=0):
    tot = sub["count"].sum()
    rows = sorted([{"name": str(k2), "value": fnum(v["count"] / tot * 100)}
                   for (_, k2), v in sub.iterrows()],
                  key=lambda r: -(r["value"] or 0))[:5]
    drill["age_to_edu"][str(k1)] = rows

# 3) 缺失字段 → 有值 / 缺失两组的违约率
miss_rows, miss_rates = [], {}
for c in miss_cols:
    m = ev[c].isna()
    if m.sum() < 100 or (~m).sum() < 100:
        continue
    r_ok, r_na = float(ev.loc[~m, "TARGET"].mean() * 100), float(ev.loc[m, "TARGET"].mean() * 100)
    miss_rates[c] = [{"name": "有值", "value": fnum(r_ok)}, {"name": "缺失", "value": fnum(r_na)}]
    miss_rows.append((c, r_na - r_ok, int(m.sum())))
drill["miss_to_rate"] = miss_rates

# ---------------------------------------------------------------- 预处理
print("[3/4] 预处理 / 特征下钻 …")

# 4) 占位值组 → 收入分位违约率
drill["sentinel_to_income"] = {}
ev["income_band"] = pd.qcut(ev.income_w, 5, labels=["最低 20%", "20-40%", "40-60%", "60-80%", "最高 20%"])
g4 = ev.groupby(["has_sentinel", "income_band"], observed=True).TARGET.agg(["count", "mean"])
for k1, sub in g4.groupby(level=0):
    drill["sentinel_to_income"][str(k1)] = [
        {"name": str(k2), "value": fnum(v["mean"] * 100)} for (_, k2), v in sub.iterrows()]

# 5) IV 前 8 字段 → 该字段各分箱违约率（解释 IV 从哪来）
uni = pd.read_csv(S9 / "stat_univariate.csv")
top8 = uni.head(8).feature.tolist()
drill["iv_to_bin"] = {}
for c in top8:
    if c not in ev.columns:
        continue
    s = ev[c]
    if c in NUMS:
        try:
            b = pd.qcut(s, 10, duplicates="drop", labels=False)
        except ValueError:
            continue
        b = b.map(lambda x: f"第{int(x)+1}档" if pd.notna(x) else "缺失")
        # 固定次序，否则 groupby 会按字符串排成「第10档、第1档、第2档…」
        b = pd.Categorical(b, categories=[f"第{i}档" for i in range(1, 11)] + ["缺失"],
                           ordered=True)
    else:
        vc = s.astype(str).value_counts()
        keep = set(vc.head(8).index)
        b = s.astype(str).where(s.astype(str).isin(keep), "其他")
    t = ev.assign(_b=b).groupby("_b", observed=True).TARGET.agg(["count", "mean"])
    rows = [{"name": str(k), "value": fnum(v["mean"] * 100)} for k, v in t.iterrows()]
    short = next((k for k, v in SHORT2FULL.items() if v == c), c)
    drill["iv_to_bin"][short] = rows

# 6) LR 系数（按模型名）
lr = pd.read_csv(S9 / "stat_lr_coef.csv")
lr_top = lr.reindex(lr.coef.abs().sort_values(ascending=False).index).head(10)
drill["lr_to_coef"] = {
    "逻辑回归评分卡": [{"name": r.feature, "value": fnum(r.coef, 3)}
                  for _, r in lr_top.iterrows()]
}

print("[4/4] 评估 / 验证下钻 …")

# 7) 十分位 → 该档关键特征的标准化偏移（z）
oof = np.load(R / "oof_final_v2.npy")
ev["_score"] = oof
ev["_dec"] = pd.qcut(ev["_score"].rank(method="first", ascending=False), 10,
                     labels=[str(i) for i in range(1, 11)])
PROFILE = {"EXT_SOURCE_3": "外部评分 3", "EXT_SOURCE_2": "外部评分 2", "EXT_SOURCE_1": "外部评分 1",
           "age": "年龄", "income_w": "年收入", "emp_year": "工龄", "AMT_CREDIT": "申请额度",
           "AMT_ANNUITY": "月供"}
z = {}
for c, lbl in PROFILE.items():
    mu, sd = float(ev[c].mean()), float(ev[c].std())
    if not np.isfinite(sd) or sd == 0:
        continue
    z[c] = ((ev.groupby("_dec", observed=True)[c].mean() - mu) / sd).round(2)
drill["decile_to_profile"] = {
    str(k): [{"name": PROFILE[c], "value": fnum(z[c].loc[k], 2)} for c in z]
    for k in z["age"].index
}

# 8) SHAP → 该特征 SHAP 值的分位分布（bundle 只存了 raw_score，无原始特征值，故用分位点）
b = np.load(R / "shap_true_bundle.npz", allow_pickle=True)
sv, fnames = b["sv"], [str(x) for x in b["feat_names"]]
drill["shap_to_dist"] = {}
for f in pd.read_csv(S8 / "shap_top.csv").feature.head(20):
    if f not in fnames:
        continue
    j = fnames.index(f)
    v = np.asarray(sv[:, j], dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 100:
        continue
    qs = np.percentile(v, np.arange(0, 101, 10))
    drill["shap_to_dist"][f] = [
        {"name": f"P{p}", "value": fnum(qq, 4)} for p, qq in zip(range(0, 101, 10), qs)
    ]

# 9) 校准图某档 → 三个模型在该档的实际违约率
cal = pd.read_csv(S9 / "chart_calibration.csv")
NAME_CN = {"lr": "逻辑回归", "base": "LightGBM 基线", "final": "LightGBM 最终"}
drill["cal_to_check"] = {}
for _, r in cal.iterrows():
    rows = [{"name": NAME_CN[m], "value": fnum(r[m])}
            for m in ("lr", "base", "final")
            if m in cal.columns and pd.notna(r.get(m))]
    if rows:
        drill["cal_to_check"][str(int(r.bucket))] = rows

OUT.write_text(json.dumps(drill, ensure_ascii=False), encoding="utf-8")
size = OUT.stat().st_size / 1024
print(f"\n-> {OUT}  ({size:.1f} KB)")
for k, v in drill.items():
    keys = len(v)
    avg = np.mean([len(x) for x in v.values()]) if v else 0
    print(f"  {k:22s} keys={keys:3d} 平均行数={avg:.1f}")
print("\n注意：以下主图 x 标签需与 key 完全一致")
print("  edu_to_age      ->", list(drill['edu_to_age'])[:3])
print("  age_to_edu      ->", list(drill['age_to_edu'])[:3])
print("  miss_to_rate    ->", list(drill['miss_to_rate'])[:3])
print("  sentinel_to_income ->", list(drill['sentinel_to_income']))
print("  iv_to_bin       ->", list(drill['iv_to_bin']))
print("  decile_to_profile ->", list(drill['decile_to_profile'])[:3])
print("  shap_to_dist    ->", list(drill['shap_to_dist'])[:3])
print("  cal_to_check    ->", list(drill['cal_to_check'])[:3])
