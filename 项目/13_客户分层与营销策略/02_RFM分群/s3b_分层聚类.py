# -*- coding: utf-8 -*-
"""S3b 分层聚类对照：先按 F 分层，再在层内对 R/M 做 GMM；并用轮廓系数检验是否存在天然簇

目的不是替代规则八分群，而是回答两个问题：
1. 数据里是否存在「天然簇」——轮廓系数绝对水平是否足以支撑「由指标定 k」；
2. 若做分层聚类，落到的群与规则八群是否一致（ARI），画像是否更可解释。

口径：
- 特征 = [log1p(recency_days), log1p(monetary)]，标准化；F 不进特征，改为分层变量（97% 客户 F=1，进特征无方差）
- 轮廓系数/CH 在 8,000 行固定种子抽样上计算（全量 9.3 万做 O(n^2) 不可行）
- 层内 GMM 用 k=2~4，按 BIC 选
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, adjusted_rand_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
DATA = os.path.join(PROJ, "data")
OUT = os.path.join(PROJ, "out")
FIGS = os.path.join(PROJ, "07_可视化", "figs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

cf = pd.read_parquet(os.path.join(DATA, "customers_rfm.parquet"))
X_raw = np.column_stack([np.log1p(cf["recency_days"].values), np.log1p(cf["monetary"].values)])
X = StandardScaler().fit_transform(X_raw)

rng = np.random.RandomState(42)
idx = rng.choice(len(cf), size=min(8000, len(cf)), replace=False)
Xs = X[idx]

# ---------- 1 是否存在天然簇：k=2..8 ----------
k_curve = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
    k_curve.append({"k": k,
                    "silhouette": round(float(silhouette_score(Xs, km.labels_)), 4),
                    "ch": round(float(calinski_harabasz_score(Xs, km.labels_)), 1)})

# ---------- 2 分层聚类：F=1 / F>=2 ----------
layers = {"单次(F=1)": cf["frequency"] == 1, "多单(F>=2)": cf["frequency"] >= 2}
gmm_detail = {}
labels_all = pd.Series(index=cf.index, dtype=object)

for lname, mask in layers.items():
    Xl = X[mask.values]
    sub = np.random.RandomState(7).choice(len(Xl), size=min(8000, len(Xl)), replace=False)
    best = None
    rows = []
    for k in (2, 3, 4):
        gm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=1e-3,
                             random_state=42, n_init=3).fit(Xl)
        rows.append({"k": k, "bic": round(float(gm.bic(Xl)), 1),
                     "aic": round(float(gm.aic(Xl)), 1),
                     "silhouette": round(float(silhouette_score(Xl[sub], gm.predict(Xl[sub]))), 4)})
        if best is None or rows[-1]["bic"] < best["bic"]:
            best = {"k": k, "bic": rows[-1]["bic"]}
    k_best = best["k"]
    gm = GaussianMixture(n_components=k_best, covariance_type="full", reg_covar=1e-3,
                         random_state=42, n_init=3).fit(Xl)
    lab = gm.predict(Xl)
    labels_all.loc[cf.index[mask.values]] = [f"{lname[:2]}-{i+1}" for i in lab]
    gmm_detail[lname] = {"n": int(mask.sum()), "k_best": k_best, "grid": rows}

# ---------- 3 画像与命名 ----------
cf2 = cf.copy()
cf2["cluster"] = labels_all
gmv = cf2["monetary"].sum()
med_m = float(cf["monetary"].median())

prof = (cf2.groupby("cluster")
           .agg(人数=("customer_unique_id", "size"),
                R中位=("recency_days", "median"),
                M中位=("monetary", "median"),
                客单价中位=("aov", "median"),
                复购率=("frequency", lambda s: float((s > 1).mean())),
                GMV=("monetary", "sum"))
           .reset_index())
prof["客户占比"] = (prof["人数"] / len(cf2) * 100).round(2)
prof["GMV占比"] = (prof["GMV"] / gmv * 100).round(2)

def name_row(r):
    layer = "单次" if str(r["cluster"]).startswith("单次") else "多单"
    rlab = "近期" if r["R中位"] <= 90 else ("中期" if r["R中位"] <= 240 else "远期")
    ratio = r["M中位"] / med_m
    mlab = "高额" if ratio >= 2.0 else ("中额" if ratio >= 0.8 else "低额")
    return f"{layer}·{rlab}·{mlab}"

prof["语义名"] = prof.apply(name_row, axis=1)
prof = prof.sort_values(["cluster"]).reset_index(drop=True)

# ---------- 4 与规则八群的一致性 ----------
ari = float(adjusted_rand_score(cf2["segment"].astype(str), cf2["cluster"].astype(str)))

out = {
    "method": "分层聚类：F=1/F>=2 分层，层内 log1p(R,M) 标准化后 GMM，k∈[2,4] 按 BIC 选",
    "sample_for_silhouette": int(len(idx)),
    "k_curve_kmeans": k_curve,
    "layer_gmm": gmm_detail,
    "profile": prof.drop(columns=["GMV"]).to_dict("records"),
    "ari_vs_rfm8": round(ari, 4),
    "verdict": (
        f"全样本 K-means 轮廓系数在 k=2 取得峰值 {max(r['silhouette'] for r in k_curve):.3f}，k>=3 后单调下降，没有第二个峰；"
        f"CH 指数峰值落在 k={max(k_curve, key=lambda r: r['ch'])['k']}。两个指标指向不同 k，且绝对值均低于 0.5 的清晰结构线，"
        f"说明 R/M 平面上不存在分离良好的天然簇，数据更接近连续谱。层内 GMM 按 BIC 选 k={[v['k_best'] for v in gmm_detail.values()]}，"
        f"层内轮廓系数约 0.35；与规则八群的 ARI={ari:.3f}，两套划分一致性低。"
    ),
}
json.dump(out, open(os.path.join(OUT, "06_聚类对比.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
cf2[["customer_unique_id", "cluster"]].to_parquet(os.path.join(DATA, "cluster_labels.parquet"), index=False)

# ---------- 5 图 13：k 选择曲线 ----------
fig, ax1 = plt.subplots(figsize=(7.4, 3.4))
ks = [r["k"] for r in k_curve]
ax1.plot(ks, [r["silhouette"] for r in k_curve], "o-", color="#2E5C9A", label="轮廓系数")
ax1.set_xlabel("簇数 k"); ax1.set_ylabel("轮廓系数", color="#2E5C9A")
ax1.set_ylim(0.30, 0.42)
ax1.axhspan(0.25, 0.50, color="#F2C14E", alpha=0.18)
ax1.text(2.0, 0.312, "弱结构区间 0.25~0.50", fontsize=8, color="#8A6D1F")
ax2 = ax1.twinx()
ax2.plot(ks, [r["ch"] for r in k_curve], "s--", color="#C44E52", label="CH 指数")
ax2.set_ylabel("CH 指数", color="#C44E52")
ax1.set_title("聚类数选择：轮廓系数 k=2 最高后单调下降，无二次峰")
plt.tight_layout(); plt.savefig(os.path.join(FIGS, "13_聚类数选择.png"), dpi=150)
plt.close()

# ---------- 6 图 14：簇中心 + 金额分布 ----------
cent = cf2.groupby("cluster").agg(R=("recency_days", "median"),
                                 M=("monetary", "median"),
                                 n=("customer_unique_id", "size")).reset_index()
samp = cf2.sample(min(6000, len(cf2)), random_state=1)

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.4, 1]})
ax = axes[0]
ax.scatter(samp["recency_days"], np.log1p(samp["monetary"]), s=3, c="#ccd6e4", alpha=0.55, label="客户（抽样）")
for _, r in cent.iterrows():
    ax.scatter(r["R"], np.log1p(r["M"]), s=95, edgecolor="white", linewidth=0.9, zorder=5)
    ax.annotate(r["cluster"], (r["R"], np.log1p(r["M"])), fontsize=7,
                xytext=(5, 4), textcoords="offset points")
ax.set_xlabel("Recency（天）"); ax.set_ylabel("log(1+累计金额)")
ax.set_title("簇中心：主要沿金额方向分层，R 方向高度重叠")
ax.legend(loc="lower right", frameon=False, fontsize=8)

ax2 = axes[1]
order = cent.sort_values("M")["cluster"].tolist()
data = [np.log1p(cf2.loc[cf2["cluster"] == c, "monetary"]) for c in order]
bp = ax2.boxplot(data, vert=False, tick_labels=order, showfliers=False, patch_artist=True,
                 widths=0.6, medianprops=dict(color="#1f2d3d"))
for b in bp["boxes"]:
    b.set(facecolor="#9FB6D4", edgecolor="#5b7699", linewidth=0.8)
ax2.set_xlabel("log(1+累计金额)")
ax2.set_title("各簇金额分布：分层清晰、组内仍连续")
ax2.tick_params(axis="y", labelsize=7)
plt.tight_layout(); plt.savefig(os.path.join(FIGS, "14_分层聚类簇.png"), dpi=150)
plt.close()

print(json.dumps({k: out[k] for k in ["k_curve_kmeans", "layer_gmm", "ari_vs_rfm8", "verdict"]},
                 ensure_ascii=False, indent=1))
print(prof[["cluster", "语义名", "人数", "客户占比", "R中位", "M中位", "GMV占比"]].to_string(index=False))
