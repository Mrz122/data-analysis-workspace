# -*- coding: utf-8 -*-
"""把 09_统计建模/_src 的统计结果整理成 dsh-smart-charts 能吃的宽表。"""
import numpy as np
import pandas as pd

from _p3_const import HC_DIR, SRC_09

S = SRC_09
AUC_SCALE = 10_000  # AUC 放大后作图，避免小数被格式化吞掉
TOP_N = 8           # IV 图只放降序前 N 条

# 1) IV 降序前 TOP_N 条
uni = pd.read_csv(S / "stat_univariate.csv")
SHORT = {"EXT_SOURCE_3": "EXT_S3", "EXT_SOURCE_2": "EXT_S2", "EXT_SOURCE_1": "EXT_S1",
         "OCCUPATION_TYPE": "OCCUPATION", "NAME_INCOME_TYPE": "INCOME_TYPE",
         "NAME_EDUCATION_TYPE": "EDUCATION", "ORGANIZATION_TYPE": "ORGANIZATION",
         "REGION_RATING_CLIENT": "REGION_RATING",
         "DAYS_LAST_PHONE_CHANGE": "PHONE_CHANGE"}
ivt = uni[["feature", "iv"]].head(TOP_N).copy()
ivt["feature"] = ivt.feature.map(lambda x: SHORT.get(x, x))
ivt.to_csv(S / "chart_iv.csv", index=False, encoding="utf-8")

# 2) 模型对比（AUC ×10000，避免小数被格式化掉）
m = pd.read_csv(S / "stat_models.csv")
m["auc_k"] = (m.auc * AUC_SCALE).round(1)
m["ks_k"] = (m.ks * AUC_SCALE).round(1)
m.to_csv(S / "chart_models.csv", index=False, encoding="utf-8")

# 3) 校准曲线：三个模型并排
cal = pd.read_csv(S / "stat_calibration.csv")
cal["model"] = cal.model.map({"逻辑回归评分卡": "lr", "LightGBM 基线": "base",
                              "LightGBM 最终": "final"})
# 三模型分箱点不同，统一到 1% 宽的桶，再取桶内均值，x 才能共享
cal["bucket"] = np.floor(cal.pred_pct).astype(int)
piv = (cal.groupby(["bucket", "model"])
          .agg(pred=("pred_pct", "mean"), actual=("actual_pct", "mean"))
          .reset_index()
          .pivot(index="bucket", columns="model", values="actual")
          .sort_index())
piv.index = piv.index.astype(int)
piv.to_csv(S / "chart_calibration.csv", encoding="utf-8")
print("校准桶:", piv.shape, "空值数:", int(piv.isna().sum().sum()))

# 4) 决策曲线（把 treat_all 放到最后一列便于配系列名）
dca = pd.read_csv(S / "stat_dca.csv")
dca = dca.rename(columns={"nb_final": "model_final", "nb_base": "model_base",
                          "treat_all": "treat_all"})
dca[["threshold_pct", "model_final", "model_base", "treat_all"]].to_csv(
    S / "chart_dca.csv", index=False, encoding="utf-8")

# 5) 跨期分段：宽表
seg = pd.read_csv(S / "stat_segments.csv")
wide = seg.pivot_table(index="segment", columns="model", values="auc").reset_index()
wide = wide.rename(columns={"逻辑回归评分卡": "lr", "LightGBM 基线": "base", "LightGBM 最终": "final"})
wide = wide[["segment", "lr", "base", "final"]]
for c in ["lr", "base", "final"]:
    wide[c] = (wide[c] * AUC_SCALE).round(1)
wide.to_csv(S / "chart_segments.csv", index=False, encoding="utf-8")

# 6) 五折稳定性
f = pd.read_csv(S / "stat_folds.csv")
for c in ["lr", "base", "final"]:
    f[c] = (f[c] * AUC_SCALE).round(1)
f.to_csv(S / "chart_folds.csv", index=False, encoding="utf-8")

# 7) PSI 分档分布
psi = pd.read_csv(S / "stat_psi.csv")
psi[["bin", "early_pct", "late_pct"]].to_csv(S / "chart_psi.csv", index=False, encoding="utf-8")

# 8) AUC 双口径（OOF vs 时间外推测试集）
hm = pd.read_csv(S / "holdout_models.csv")
scope = hm[hm["hold_auc"].notna()][["model", "oof_auc", "hold_auc"]].copy()
scope["delta"] = (scope["hold_auc"] - scope["oof_auc"]).round(5)
scope.to_csv(S / "chart_auc_scope.csv", index=False, encoding="utf-8")

# 9) 校准偏差双口径（OOF 与测试集都按最终模型预测分数五等分）
opt = pd.read_csv(HC_DIR / "output" / "wide_table_v4.csv",
                  usecols=["SK_ID_CURR", "TARGET", "DAYS_ID_PUBLISH"])
recent_idx = opt.sort_values("DAYS_ID_PUBLISH", ascending=False).head(5000).index
y_ev = opt.drop(recent_idx).reset_index(drop=True)["TARGET"].to_numpy()
p_ev = np.load(HC_DIR / "output" / "oof_final_v2.npy")
edges = np.quantile(p_ev, np.linspace(0, 1, 6))
oof_gap = []
for i in range(5):
    m = (p_ev >= edges[i]) & (p_ev <= edges[i + 1] if i == 4 else p_ev < edges[i + 1])
    oof_gap.append(round((y_ev[m].mean() - p_ev[m].mean()) * 100, 2))
hcal = pd.read_csv(S / "holdout_calibration.csv")[["bin", "gap_pp"]]
hcal.insert(1, "oof_gap", oof_gap)
hcal.rename(columns={"gap_pp": "hold_gap"}).to_csv(
    S / "chart_calib_scope.csv", index=False, encoding="utf-8")

print("生成完成：")
for p in sorted(S.glob("chart_*.csv")):
    df = pd.read_csv(p)
    print(f"  {p.name:24s} {df.shape[0]:>3d} 行  {list(df.columns)}")
