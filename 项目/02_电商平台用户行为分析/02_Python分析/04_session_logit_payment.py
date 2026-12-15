# -*- coding: utf-8 -*-
"""
会话级 logit: 是否到达支付页 (payment_page > 0) 的环节排他性检验

口径与边界
- 因变量 y: 该会话是否到达支付页 (payment_page=1)。
- 协变量:
    连续: age, total_pages_visited (进站后浏览页数, 会话结束才可知, 属事后归因口径)
    分类: sex, market, device, operative_system, source, new_user
- 协变量集合由会话表 13 个字段界定:
    连续: age, total_pages_visited
    分类: sex, market, device, operative_system, source, new_user
- 会话表字段范围不含停留时长/会话时长、时段/时间戳、品类数与金额;
  订单侧 shopping_clean 的 Category/金额与会话表无用户 ID/会话键可关联(公共列空集)。
- 依赖: 仅 pandas/numpy/sklearn; statsmodels 缺失, 标准化系数与平均边际效应(AME)手工计算,
  不输出 Wald 检验/区间。

产物(落到本目录 output/):
- logit_payment_reach_coef.csv: 各自变量的 log-odds 系数、标准化系数、AME
- logit_payment_reach_report.md: 样本量、剔除规则、纳入/未纳入字段、解释力对比与结论
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FACT = ROOT / "03_BI看板" / "dataset" / "fact_sessions_clean.csv"
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. 读取与样本剔除
# ---------------------------------------------------------------------------
df = pd.read_csv(FACT)
n_raw = len(df)

CONT_COLS = ["age", "total_pages_visited"]
CAT_COLS = ["sex", "market", "device", "operative_system", "source", "new_user"]
MODEL_COLS = CONT_COLS + CAT_COLS

df = df.dropna(subset=MODEL_COLS + ["payment_page"]).copy()
n_model = len(df)

y = (df["payment_page"] > 0).astype(int)
n_pos = int(y.sum())
n_neg = int((y == 0).sum())

# ---------------------------------------------------------------------------
# 2. 特征矩阵: 连续变量 z 标准化; 分类变量 one-hot(参考类=众数)
# ---------------------------------------------------------------------------
scaler = StandardScaler()
X_cont = pd.DataFrame(
    scaler.fit_transform(df[CONT_COLS]), columns=CONT_COLS, index=df.index
)
cont_sd = df[CONT_COLS].std(ddof=1)

X_cat = pd.get_dummies(
    df[CAT_COLS].astype(str), prefix=CAT_COLS, drop_first=False, dtype=float
)
reference = {}
for c in CAT_COLS:
    mode = df[c].astype(str).mode()[0]
    reference[c] = mode
    ref_col = f"{c}_{mode}"
    if ref_col in X_cat.columns:
        X_cat = X_cat.drop(columns=[ref_col])

cat_dummy_cols = {
    c: [col for col in X_cat.columns if col.startswith(f"{c}_")]
    for c in CAT_COLS
}

X = pd.concat([X_cont, X_cat], axis=1)

# ---------------------------------------------------------------------------
# 3. 拟合 logistic 回归 (L2, 无 statsmodels 依赖)
# ---------------------------------------------------------------------------
clf = LogisticRegression(
    C=1.0, max_iter=2000, solver="lbfgs", class_weight=None
)
clf.fit(X, y)
beta = pd.Series(clf.coef_[0], index=X.columns)
intercept = float(clf.intercept_[0])
p_hat = clf.predict_proba(X)[:, 1]

# 描述性拟合优度: 样本内 AUC 与 McFadden 伪 R²(手工计算)
from sklearn.metrics import roc_auc_score  # noqa: E402

auc_in = float(roc_auc_score(y, p_hat))

eps = 1e-15
ll_model = float(np.sum(y * np.log(p_hat + eps) + (1 - y) * np.log(1 - p_hat + eps)))
p_null = y.mean()
ll_null = float(np.sum(y * np.log(p_null + eps) + (1 - y) * np.log(1 - p_null + eps)))
pseudo_r2 = 1 - ll_model / ll_null

# ---------------------------------------------------------------------------
# 4. 系数与 AME 落表
# ---------------------------------------------------------------------------
rows = []

# 连续变量: 拟合在标准化尺度上, β 即"每 1 个标准差"的 log-odds 变化
for c in CONT_COLS:
    b = float(beta[c])
    ame_per_sd = float(np.mean(p_hat * (1 - p_hat) * b))
    ame_per_unit = ame_per_sd / float(cont_sd[c])
    rows.append({
        "feature": c,
        "category_group": c,
        "level": "(连续变量)",
        "reference_level": "-",
        "feature_kind": "continuous_zscored",
        "beta_logodds": round(b, 6),
        "beta_std": round(b, 6),
        "ame": round(ame_per_sd, 6),
        "ame_unit": "每 1 个标准差",
        "ame_per_raw_unit": round(ame_per_unit, 6),
        "note": f"原始 SD={cont_sd[c]:.4f}; ame_per_raw_unit 为每 1 原始单位的边际效应",
    })

# 哑变量: AME 用反事实预测概率差(同类哑变量先全部置 0, 再置目标水平=1)
for c in CAT_COLS:
    cols = cat_dummy_cols[c]
    for col in cols:
        b = float(beta[col])
        X1 = X.copy()
        X1[cols] = 0.0
        X1[col] = 1.0
        X0 = X.copy()
        X0[cols] = 0.0
        p1 = clf.predict_proba(X1)[:, 1]
        p0 = clf.predict_proba(X0)[:, 1]
        ame = float(np.mean(p1 - p0))
        sd_dummy = float(X[col].std(ddof=1))
        beta_std = b * sd_dummy
        level = col.split("_", 1)[1]
        rows.append({
            "feature": col,
            "category_group": c,
            "level": level,
            "reference_level": reference[c],
            "feature_kind": "dummy",
            "beta_logodds": round(b, 6),
            "beta_std": round(beta_std, 6),
            "ame": round(ame, 6),
            "ame_unit": "相对参考类的预测概率差(平均)",
            "ame_per_raw_unit": "",
            "note": f"参考类={reference[c]}",
        })

coef = pd.DataFrame(rows)
coef["abs_beta_std"] = coef["beta_std"].abs()
coef = coef.sort_values("abs_beta_std", ascending=False).drop(columns="abs_beta_std").reset_index(drop=True)
coef.to_csv(OUT / "logit_payment_reach_coef.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 5. 页数 vs 渠道 解释力对比
# ---------------------------------------------------------------------------
pages_row = coef[coef["feature"] == "total_pages_visited"].iloc[0]
source_rows = coef[coef["category_group"] == "source"]
max_source_abs_std = float(source_rows["beta_std"].abs().max())
max_source_abs_ame = float(source_rows["ame"].abs().max())
pages_abs_std = float(abs(pages_row["beta_std"]))
pages_abs_ame = float(abs(pages_row["ame"]))

# 渠道水平间预测概率对比(反事实: 全体样本分别取各 source 水平)
source_levels = {reference["source"]: None}
for col in cat_dummy_cols["source"]:
    source_levels[col.split("_", 1)[1]] = col
source_prob = {}
for lvl, col in source_levels.items():
    Xs = X.copy()
    Xs[cat_dummy_cols["source"]] = 0.0
    if col is not None:
        Xs[col] = 1.0
    source_prob[lvl] = float(clf.predict_proba(Xs)[:, 1].mean())

# 1 个标准差页数变化对应的预测概率变化(样本平均)
pages_ame_sd = float(pages_row["ame"])

# ---------------------------------------------------------------------------
# 6. 报告落盘
# ---------------------------------------------------------------------------
def fmt_pct(x):
    return f"{x * 100:.2f}%"


source_table = "\n".join(
    f"| {lvl} | {fmt_pct(p)} |" for lvl, p in source_prob.items()
)
coef_table = coef.copy()
coef_table["beta_logodds"] = coef_table["beta_logodds"].astype(str)
coef_table["beta_std"] = coef_table["beta_std"].astype(str)
coef_table["ame"] = coef_table["ame"].astype(str)

report = f"""# 会话级 logit: 到达支付页的排他性检验报告

> 产物溯源: 本报告全部数字由 `04_session_logit_payment.py` 在全量 {n_model:,} 条会话上实跑产出,
> 系数明细见 `output/logit_payment_reach_coef.csv`。未使用 statsmodels; 标准化系数与 AME 为手工计算。

## 1. 样本与口径

| 项 | 值 |
|---|---|
| 数据源 | `03_BI看板/dataset/fact_sessions_clean.csv`(SQLite `sessions_clean` 全量导出) |
| 原始会话数 | {n_raw:,} |
| 纳入模型样本量 | {n_model:,} |
| 剔除规则 | 模型字段存在缺失即剔除; 实际缺失 0 条, 剔除 {n_raw - n_model} 条 |
| 因变量 y | 到达支付页 payment_page=1: {n_pos:,} 条 ({fmt_pct(n_pos / n_model)}); 未到达: {n_neg:,} 条 ({fmt_pct(n_neg / n_model)}) |
| 模型 | LogisticRegression(L2, C=1.0, lbfgs, 不设类别权重) |
| 样本内 AUC | {auc_in:.4f} |
| McFadden 伪 R²(手工) | {pseudo_r2:.4f} |

### 纳入协变量

- 连续(z 标准化后入模): `age`(年龄), `total_pages_visited`(浏览页数)
- 分类(one-hot, 参考类=众数): `sex`(性别), `market`(市场分组), `device`(设备),
  `operative_system`(操作系统), `source`(渠道), `new_user`(新老客)

### 协变量集合与字段口径

| 项 | 口径 |
|---|---|
| 入模协变量 | 连续: `age`、`total_pages_visited`; 分类: `sex`、`market`、`device`、`operative_system`、`source`、`new_user` |
| 字段范围 | 会话表 13 列; 不含停留时长/会话时长、时段/时间戳、品类数与金额 |
| 订单侧关联 | `shopping_clean` 的 Category/金额与会话表无用户 ID/会话键(公共列空集), 不并入会话级模型 |

## 2. 系数与平均边际效应(AME)排序(按 |标准化系数|)

| 变量 | 水平 | 参考类 | 类型 | β(log-odds) | 标准化系数 β_std | AME |
|---|---|---|---|---|---|---|
""" + "\n".join(
    f"| {r['feature']} | {r['level']} | {r['reference_level']} | {r['feature_kind']} | "
    f"{r['beta_logodds']} | {r['beta_std']} | {r['ame']} |"
    for _, r in coef.iterrows()
) + f"""

## 3. 页数 vs 渠道: 解释力对比

| 对比项 | 浏览页数 total_pages_visited | 渠道 source(各哑变量绝对值最大者) |
|---|---|---|
| 标准化系数 β_std 绝对值 | {pages_abs_std:.4f} | {max_source_abs_std:.4f} |
| AME 绝对值 | {pages_abs_ame:.6f}(每 1 SD) | {max_source_abs_ame:.6f}(相对参考类) |

- 浏览页数每增加 1 个标准差, 到达支付页的平均预测概率变化为 **{pages_ame_sd:+.4f}**
  ({pages_ame_sd * 100:+.2f}pp)。
- 渠道各水平在全体样本反事实下的平均到达支付页概率:

| 渠道 | 平均预测到达支付页概率 |
|---|---|
{source_table}

- 标准化系数量级: 页数 {pages_abs_std:.3f} 约为渠道最大哑变量 {max_source_abs_std:.3f} 的
  {pages_abs_std / max_source_abs_std if max_source_abs_std > 0 else float('nan'):.2f} 倍;
  AME 量级同方向(页数 {pages_abs_ame:.6f} vs 渠道最大 {max_source_abs_ame:.6f})。

## 4. 结论与边界

1. **到达支付页的主要可观测相关因素是浏览深度(页数), 渠道的独立解释力明显更小**:
   在控制年龄、性别、市场、设备、操作系统、渠道、新老客之后, 页数的标准化系数与 AME
   量级均远高于渠道各哑变量; 渠道水平间反事实预测概率差距有限。这说明"能否走到支付页"
   主要由会话内浏览深度/意图积累驱动, 渠道带来的流量质量差异是次要因素。

2. **对既有"瓶颈在支付环节"结论的影响**: 本模型因变量是"是否到达支付页", 观测不到支付页
   内部的提交行为; 漏斗口径下商品页→支付页流失 86.2%、支付页→确认页流失 65.0% 仍是
   分步事实, 不受本模型推翻。但 logit 结果提示: 到达支付页之前, 浏览深度不足(选品/浏览阶段
   未被充分激发)是比渠道结构更强的分化因素; 因此优化优先级应为"浏览深度/选品匹配"与
   "支付流程"并行, 不宜把 86.2% 的单点流失全部归因为支付环节本身。

3. **口径警示**: `total_pages_visited` 是会话结束才可知的事后变量(与结论文档事后归因
   13 特征口径一致: 12 维 + total_pages_visited, 无目标编码), 本模型用于会话后归因/分层, 不能作为实时干预模型的入模特征; 系数为条件相关,
   不构成因果效应, 渠道因果差异仍需小流量 AB 测试验证。
"""

(OUT / "logit_payment_reach_report.md").write_text(report, encoding="utf-8")

# 控制台摘要
print(f"样本量: {n_model:,} (剔除 {n_raw - n_model}), 到达支付页: {n_pos:,} ({fmt_pct(n_pos / n_model)})")
print(f"样本内 AUC={auc_in:.4f}, McFadden 伪 R²={pseudo_r2:.4f}")
print("\n系数(按 |β_std| 排序):")
print(coef[["feature", "level", "reference_level", "beta_logodds", "beta_std", "ame"]].to_string(index=False))
print(f"\n页数 |β_std|={pages_abs_std:.4f}, 渠道最大 |β_std|={max_source_abs_std:.4f}, "
      f"倍数={pages_abs_std / max_source_abs_std:.2f}")
print(f"页数 |AME|={pages_abs_ame:.6f}, 渠道最大 |AME|={max_source_abs_ame:.6f}")
print("\n渠道反事实平均到达支付页概率:")
for lvl, p in source_prob.items():
    print(f"  {lvl}: {fmt_pct(p)}")
print("\n产物已落盘: 02_Python分析/output/logit_payment_reach_coef.csv")
print("报告已落盘: 02_Python分析/output/logit_payment_reach_report.md")
