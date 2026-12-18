# -*- coding: utf-8 -*-
"""为信贷专题补 EDA / 预处理 / 特征 / 评估 四段链路的数据（全部从真实产物算，不手写数字）。

输出到 项目3_.../03_交互可视化/_src/stage_*.csv
"""
import json
import re

import numpy as np
import pandas as pd

from _p3_const import HC_OUT, N_RECENT, SRC_08

R, SRC = HC_OUT, SRC_08
SRC.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 读宽表
use = ["TARGET", "DAYS_ID_PUBLISH", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
       "CODE_GENDER", "DAYS_BIRTH", "DAYS_EMPLOYED_ANOM", "AMT_INCOME_TOTAL",
       "AMT_CREDIT", "AMT_ANNUITY"]
head = pd.read_csv(R / "wide_table_v4.csv", nrows=1)
all_cols = list(head.columns)
df = pd.read_csv(R / "wide_table_v4.csv", usecols=all_cols, low_memory=False)
print(f"宽表 {df.shape[0]:,} 行 × {df.shape[1]} 列")

# 评估集：剔除最近 5000 个申请（按 DAYS_ID_PUBLISH 降序）
recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
ev = df.loc[df.index.difference(recent)].copy()
print(f"评估集 {len(ev):,} 行，违约率 {ev.TARGET.mean()*100:.4f}%")

BASE_RATE = float(ev.TARGET.mean())


def rate_table(gcol, min_n=0, sort_by_rate=True):
    g = ev.groupby(gcol, observed=True).TARGET.agg(["count", "sum"])
    g.columns = ["n", "bad"]
    g["rate"] = g.bad / g.n
    g = g[g.n >= min_n]
    if sort_by_rate:
        g = g.sort_values("rate", ascending=False)
    out = g.reset_index().rename(columns={gcol: "name"})
    out["rate_pct"] = (out.rate * 100).round(2)
    return out[["name", "n", "bad", "rate_pct"]]


# ---------------------------------------------------------------- EDA
# 1) 收入类型
inc = rate_table("NAME_INCOME_TYPE", min_n=500)
inc.to_csv(SRC / "stage_eda_income.csv", index=False, encoding="utf-8")
print("\n[EDA] 收入类型\n", inc.to_string(index=False))

# 2) 教育程度
edu = rate_table("NAME_EDUCATION_TYPE", min_n=500)
edu.to_csv(SRC / "stage_eda_edu.csv", index=False, encoding="utf-8")
print("\n[EDA] 教育程度\n", edu.to_string(index=False))

# 3) 年龄分段
ev["age"] = (-ev.DAYS_BIRTH / 365.25).round(1)
bins = [20, 25, 30, 35, 40, 45, 50, 55, 60, 100]
labels = ["20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60+"]
ev["age_band"] = pd.cut(ev.age, bins=bins, labels=labels, right=False)
age = (ev.groupby("age_band", observed=True).TARGET.agg(["count", "sum"])
       .rename(columns={"count": "n", "sum": "bad"}).reset_index())
age.columns = ["name", "n", "bad"]
age["rate_pct"] = (age.bad / age.n * 100).round(2)
age.to_csv(SRC / "stage_eda_age.csv", index=False, encoding="utf-8")
print("\n[EDA] 年龄\n", age.to_string(index=False))

# 4) 缺失率 Top15（只看原始申请字段：HomeCredit 原始列名全大写；自建聚合列是小写）
raw_cols = [c for c in all_cols if c == c.upper() and c not in ("SK_ID_CURR", "TARGET")]
miss = ev[raw_cols].isna().mean()
miss = (miss * 100).round(2).sort_values(ascending=False).head(15)
mf = pd.DataFrame({"name": miss.index, "miss_pct": miss.values})
mf.to_csv(SRC / "stage_eda_missing.csv", index=False, encoding="utf-8")
print(f"\n[EDA] 原始字段 {len(raw_cols)} 个，缺失>50% 的有 "
      f"{int((ev[raw_cols].isna().mean() > 0.5).sum())} 个")
print("[EDA] 缺失 Top15\n", mf.to_string(index=False))

# ---------------------------------------------------------------- 预处理
# 5) 哨兵值 365243
sent = (ev.groupby("DAYS_EMPLOYED_ANOM", observed=True).TARGET.agg(["count", "sum"])
        .rename(columns={"count": "n", "sum": "bad"}).reset_index())
sent["name"] = sent.DAYS_EMPLOYED_ANOM.map({0: "正常取值", 1: "哨兵 365243"})
sent["rate_pct"] = (sent.bad / sent.n * 100).round(2)
sent = sent[["name", "n", "bad", "rate_pct"]]
sent.to_csv(SRC / "stage_prep_sentinel.csv", index=False, encoding="utf-8")
print("\n[预处理] 哨兵值\n", sent.to_string(index=False))

# 6) 七张表规模（从数据质量审计报告解析，避免手抄）
qa = (R / "data_quality_report.txt").read_text(encoding="utf-8")
tables = []
for m in re.finditer(r"== (\w+): ([\d,]+) 行 x (\d+) 列 ==", qa):
    tables.append({"name": m.group(1), "rows": int(m.group(2).replace(",", "")),
                   "cols": int(m.group(3))})
tb = pd.DataFrame(tables)
LABEL = {"app": "申请表", "bureau": "征信查询", "bureau_bal": "征信月余额",
         "prev": "历史申请", "pos": "活跃分期", "card": "信用卡流水", "inst": "分期还款"}
tb["label"] = tb.name.map(LABEL).fillna(tb.name)
tb = tb.sort_values("rows", ascending=False)
tb.to_csv(SRC / "stage_prep_tables.csv", index=False, encoding="utf-8")
print("\n[预处理] 表规模\n", tb.to_string(index=False))
print("明细合计(不含申请表):", f"{tb[tb.name!='app'].rows.sum():,}")

# ---------------------------------------------------------------- 特征工程：RFE 曲线
rfe_txt = (R / "rfe_selection.txt").read_text(encoding="utf-8")
rows = {}
for m in re.finditer(r"fold\d: ([\d\s维\.]+)", rfe_txt):
    for seg in re.finditer(r"(\d+)维 ([\d.]+)", m.group(1)):
        k, v = int(seg.group(1)), float(seg.group(2))
        rows.setdefault(k, []).append(v)
rfe = pd.DataFrame([{"n_feat": k, "auc": round(float(np.mean(v)), 6), "folds": len(v)}
                    for k, v in rows.items()]).sort_values("n_feat", ascending=False)
rfe.to_csv(SRC / "stage_feat_rfe.csv", index=False, encoding="utf-8")
print("\n[特征] RFE 曲线\n", rfe.to_string(index=False))

# ---------------------------------------------------------------- 评估
oof_f = np.load(R / "oof_final_v2.npy")
oof_b = np.load(R / "oof_base.npy")
y = ev.TARGET.to_numpy()


def auc(yy, s):
    yy = np.asarray(yy)
    s = np.asarray(s)
    order = np.argsort(s, kind="mergesort")
    ss, ys = s[order], yy[order]
    uniq, inv, cnt = np.unique(ss, return_inverse=True, return_counts=True)
    ranks = np.arange(1, len(s) + 1, dtype=float)
    sumr = np.zeros(len(uniq))
    np.add.at(sumr, inv, ranks)
    sr = (sumr / cnt)[inv]
    n1, n0 = ys.sum(), len(ys) - ys.sum()
    return (sr[ys == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


print(f"\n[评估] AUC final={auc(y, oof_f):.5f} base={auc(y, oof_b):.5f}")

# 7) 十分位违约率
dec = []
for tag, sc in [("最终模型", oof_f), ("基线模型", oof_b)]:
    q = pd.qcut(pd.Series(sc).rank(method="first", ascending=False), 10,
                labels=list(range(1, 11)))
    t = pd.DataFrame({"d": q, "y": y}).groupby("d", observed=True).y.agg(["count", "sum"])
    t["rate_pct"] = (t["sum"] / t["count"] * 100).round(2)
    t["lift"] = (t.rate_pct / (BASE_RATE * 100)).round(2)
    dec.append(t.reset_index().assign(model=tag))
decf = pd.concat(dec)
decf.to_csv(SRC / "stage_eval_decile.csv", index=False, encoding="utf-8")
print("\n[评估] 十分位（最终）\n", decf[decf.model == "最终模型"].to_string(index=False))

# 8) KS / 捕获率曲线（按拒绝比例 0~100%，1% 一档）+ 精确 KS
def capture(sc):
    order = np.argsort(-sc)  # 分数高（风险高）在前
    ys = y[order]
    n1, n0 = ys.sum(), len(ys) - ys.sum()
    cbad = np.cumsum(ys)
    cgood = np.cumsum(1 - ys)
    gap = cbad / n1 - cgood / n0
    idx = np.linspace(0, len(ys) - 1, 101).astype(int)
    rej = (idx + 1) / len(ys) * 100
    return rej, cbad[idx] / n1 * 100, cgood[idx] / n0 * 100, gap


rej, tpr_f, fpr_f, gap_f = capture(oof_f)
_, tpr_b, fpr_b, gap_b = capture(oof_b)
ks_f, ks_b = float(gap_f.max()), float(gap_b.max())
ks_pt = int(np.argmax(gap_f))
ks_reject = round((ks_pt + 1) / len(y) * 100, 1)
print(f"[评估] KS 最终={ks_f:.4f}@{ks_reject}%  基线={ks_b:.4f}")
ks = pd.DataFrame({"reject_pct": rej.round(1),
                   "tpr_final": tpr_f.round(2), "fpr_final": fpr_f.round(2),
                   "tpr_base": tpr_b.round(2), "fpr_base": fpr_b.round(2)})
ks.to_csv(SRC / "stage_eval_ks.csv", index=False, encoding="utf-8")

# 供写 annotation 时引用
summary = {
    "eval_rows": int(len(ev)), "base_rate": round(BASE_RATE * 100, 4),
    "auc_final": round(auc(y, oof_f), 5), "auc_base": round(auc(y, oof_b), 5),
    "ks_final": round(float(ks_f), 4), "ks_base": round(float(ks_b), 4),
    "ks_reject": ks_reject,
    "decile_top_final": float(decf[(decf.model == "最终模型") & (decf.d == 1)].rate_pct.iloc[0]),
    "decile_top_base": float(decf[(decf.model == "基线模型") & (decf.d == 1)].rate_pct.iloc[0]),
    "detail_rows": int(tb[tb.name != "app"].rows.sum()),
    "wide_cols": int(df.shape[1]),
    "sentinel_n": int(sent.loc[sent.name == "哨兵 365243", "n"].iloc[0]),
    "sentinel_pct": round(float(sent.loc[sent.name == "哨兵 365243", "n"].iloc[0] / len(ev) * 100), 2),
}
(SRC / "stage_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
print("\n=== summary ===")
print(json.dumps(summary, ensure_ascii=False, indent=2))
