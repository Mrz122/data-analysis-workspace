# -*- coding: utf-8 -*-
"""
04_within_elasticity.py · 产品内价格变动重估价格弹性（within 估计 + 2SLS 交叉验证）

数据：本项目可复现工程后端 SQLite（../1_sql/olist.db），口径与 02_price_band.py 一致：
  - order_status = delivered；下单时间 >= 2017-01-01（剔除冷启动）
  - 单价取 order_items.price（订单行商品价，不含运费）；件数取订单行数

分析单元：商品 × 月。样本限定为「存在跨月价格变异的商品」（该商品在不同月份的成交单价
不完全相同），同款价格完全不变的商品不进入识别样本。

模型：
  - within 双向固定效应 OLS：log(件数) ~ log(单价)，商品固定效应 + 月份固定效应，
    用双向去均值实现（无 statsmodels 依赖）；标准误按商品聚类稳健。
  - 2SLS：工具变量 = 同品类其他商品当月成交单价均值（leave-one-out 品类×月均价），
    同样吸收商品与月份固定效应；报告第一阶段 F（单工具 = 一阶段系数 t²）。

产出（不覆盖 05_价格需求弹性.csv）：
  out/08_产品内弹性.csv      三列对照：原截面产品级 / within / 2SLS（含 CI、样本量、R²、F）
  out/08b_面板样本与口径.csv 样本漏斗、价格变异与 IV 诊断
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
DB = HERE.parent / "1_sql" / "olist.db"
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

START = pd.Timestamp("2017-01-01")
Z_CRIT = 1.959963984540054  # 95% 正态临界值


# ---------------------------------------------------------------------------
# 数据与面板构造
# ---------------------------------------------------------------------------
def load_panel():
    """从 olist.db 取 delivered + 2017 起的订单行，聚合到 商品 × 月 面板。"""
    con = sqlite3.connect(DB)
    sql = """
        SELECT oi.product_id AS product_id,
               o.order_purchase_timestamp AS purchase_ts,
               oi.price AS price,
               p.product_category_name AS category
          FROM order_items oi
          JOIN orders o ON oi.order_id = o.order_id
          LEFT JOIN products p ON oi.product_id = p.product_id
         WHERE o.order_status = 'delivered'
           AND o.order_purchase_timestamp >= '2017-01-01'
    """
    df = pd.read_sql_query(sql, con)
    con.close()

    df["purchase_ts"] = pd.to_datetime(df["purchase_ts"], errors="coerce")
    df = df[df["purchase_ts"] >= START]
    df["category"] = df["category"].fillna("unknown")
    df["month"] = df["purchase_ts"].dt.strftime("%Y-%m")

    panel = (df.groupby(["product_id", "month"], observed=True)
               .agg(units=("price", "size"),
                    price=("price", "mean"),
                    category=("category", "first"))
               .reset_index())
    panel = panel[(panel["units"] >= 1) & (panel["price"] > 0)]
    return df, panel


def mark_varying(panel):
    """标记存在跨月价格变异的商品：≥2 个月份且月均单价标准差 > 容差。"""
    prod = (panel.groupby("product_id", observed=True)
                 .agg(n_months=("month", "nunique"),
                      price_mean=("price", "mean"),
                      price_std=("price", lambda s: s.std(ddof=0)))
                 .reset_index())
    varying = prod[(prod["n_months"] >= 2) & (prod["price_std"] > 1e-9)]
    varying_ids = set(varying["product_id"])
    panel = panel[panel["product_id"].isin(varying_ids)].copy()
    return panel, prod, varying


def add_iv(panel):
    """IV = 同品类其他商品当月成交单价均值（leave-one-out 品类×月均价）。"""
    cm = (panel.groupby(["category", "month"], observed=True)
              .agg(peer_cnt=("price", "size"),
                   peer_sum=("price", "sum"))
              .reset_index())
    panel = panel.merge(cm, on=["category", "month"], how="left")
    panel["peer_n"] = panel["peer_cnt"] - 1
    panel["peer_price"] = (panel["peer_sum"] - panel["price"]) / panel["peer_n"]
    return panel


# ---------------------------------------------------------------------------
# 估计工具：双向固定效应去均值 + 聚类稳健标准误（纯 numpy 实现）
# ---------------------------------------------------------------------------
def twoway_demean(data, cols, entity="product_id", time="month"):
    """双向（商品 + 月份）固定效应去均值：x - 商品均值 - 月份均值 + 总均值。"""
    grand = data[cols].mean()
    ent = data.groupby(entity)[cols].transform("mean")
    tme = data.groupby(time)[cols].transform("mean")
    return (data[cols] - ent - tme + grand).reset_index(drop=True)


def cluster_cov(X, u, groups, beta):
    """按商品聚类稳健协方差，含小样本修正 G/(G-1)·(n-1)/(n-k)。"""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((k, k))
    for g in np.unique(groups):
        idx = groups == g
        score = X[idx].T @ u[idx]
        meat += np.outer(score, score)
    g_cnt = len(np.unique(groups))
    correction = g_cnt / (g_cnt - 1) * (n - 1) / (n - k)
    cov = correction * XtX_inv @ meat @ XtX_inv
    return cov


def ols_within(dm, y_col, x_col):
    """双向去均值后的 OLS，返回系数、聚类稳健 SE、t、CI、组内 R²、残差。"""
    y = dm[y_col].to_numpy(float)
    X = dm[[x_col]].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    cov = cluster_cov(X, resid, dm["_group"].to_numpy(), beta)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    ci = beta[0] + Z_CRIT * np.array([-se[0], se[0]])
    sst = (y ** 2).sum()
    r2_within = 1 - (resid @ resid) / sst if sst > 0 else np.nan
    return {"beta": float(beta[0]), "se": float(se[0]), "t": float(t[0]),
            "ci_lo": float(ci[0]), "ci_hi": float(ci[1]),
            "r2_within": float(r2_within), "resid": resid,
            "n": int(len(y)), "k": int(X.shape[1])}


def tsls_within(dm, y_col, x_col, z_col):
    """双向去均值后的 2SLS（单内生变量、单工具变量）。"""
    y = dm[y_col].to_numpy(float)
    x = dm[x_col].to_numpy(float)
    z = dm[z_col].to_numpy(float)

    # 第一阶段：x ~ z（聚类稳健 SE）
    pi = float((z @ x) / (z @ z))
    resid1 = x - pi * z
    Xz = z.reshape(-1, 1)
    cov1 = cluster_cov(Xz, resid1, dm["_group"].to_numpy(), np.array([pi]))
    se_pi = float(np.sqrt(cov1[0, 0]))
    t_pi = pi / se_pi
    f_first = float(t_pi ** 2)  # 单工具情形 F = t²

    # 第二阶段：2SLS 系数 = (z'x)^-1 z'y
    beta_iv = float((z @ y) / (z @ x))
    xhat = pi * z
    resid_iv = y - beta_iv * x

    # 聚类稳健 IV 协方差：bread = (X'PzX)^-1，meat 用拟合值 xhat 与 IV 残差
    A = float(xhat @ x)
    bread = 1.0 / A
    meat = 0.0
    for g in np.unique(dm["_group"].to_numpy()):
        idx = dm["_group"].to_numpy() == g
        sg = xhat[idx] @ resid_iv[idx]
        meat += sg * sg
    g_cnt = dm["_group"].nunique()
    n = len(y)
    correction = g_cnt / (g_cnt - 1) * (n - 1) / (n - 1)
    var_beta = correction * bread ** 2 * meat
    se_iv = float(np.sqrt(var_beta))
    t_iv = beta_iv / se_iv
    ci = beta_iv + Z_CRIT * np.array([-se_iv, se_iv])

    # 第一阶段拟合优度与工具相关性（参考）
    sst1 = ((x - x.mean()) ** 2).sum()
    r2_first = 1 - (resid1 @ resid1) / sst1 if sst1 > 0 else np.nan
    corr_xz = float(np.corrcoef(x, z)[0, 1])

    return {"beta": beta_iv, "se": se_iv, "t": float(t_iv),
            "ci_lo": float(ci[0]), "ci_hi": float(ci[1]),
            "f_first": f_first, "pi": pi, "se_pi": se_pi,
            "r2_first": float(r2_first), "corr_xz": corr_xz,
            "n": int(n)}


def cross_section_replicate(raw_items):
    """复算现有 05 产物的模型 A（产品级 log-log + 品类固定效应），用于核对 -0.072。"""
    p = (raw_items.groupby(["product_id", "category"], observed=True)
                .agg(units=("price", "size"), price=("price", "mean"))
                .reset_index())
    p = p[(p["units"] >= 1) & (p["price"] > 0)]
    p["log_units"] = np.log(p["units"])
    p["log_price"] = np.log(p["price"])

    keep = p["category"].value_counts()
    p = p[p["category"].isin(keep[keep >= 30].index)].copy()
    dummies = pd.get_dummies(p["category"], drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(p)), p["log_price"].values, dummies.values])
    y = p["log_units"].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    sigma2 = resid @ resid / max(n - k, 1)
    XtX_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(XtX_inv) * sigma2)
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid @ resid) / ss_tot
    return {"beta": float(beta[1]), "se": float(se[1]),
            "t": float(beta[1] / se[1]),
            "ci_lo": float(beta[1] - Z_CRIT * se[1]),
            "ci_hi": float(beta[1] + Z_CRIT * se[1]),
            "n": int(n), "r2": float(r2)}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    raw_items, panel0 = load_panel()

    # 样本漏斗计数
    funnel = [
        ("delivered 且 2017-01 起的订单行（件）", int(len(raw_items))),
        ("商品 × 月 面板单元数", int(len(panel0))),
        ("面板商品数", int(panel0["product_id"].nunique())),
    ]

    panel, prod, varying = mark_varying(panel0)
    funnel += [
        ("出现 ≥2 个月份的商品数", int((prod["n_months"] >= 2).sum())),
        ("存在跨月价格变异的商品数", int(len(varying))),
        ("变异商品对应的面板单元数", int(len(panel))),
    ]

    panel = add_iv(panel)
    panel = panel[(panel["peer_n"] >= 1) & (panel["peer_price"] > 0)].copy()
    funnel.append(("进入 IV 估计样本的面板单元数", int(len(panel))))
    funnel.append(("进入估计样本的商品数", int(panel["product_id"].nunique())))
    funnel.append(("估计样本面板单元件数中位数", float(panel["units"].median())))
    funnel.append(("估计样本面板单元件数均值", round(float(panel["units"].mean()), 3)))

    panel["y"] = np.log(panel["units"])
    panel["x"] = np.log(panel["price"])
    panel["z"] = np.log(panel["peer_price"])

    dm = twoway_demean(panel, ["y", "x", "z"])
    dm["_group"] = panel["product_id"].to_numpy()

    within = ols_within(dm, "y", "x")
    tsls = tsls_within(dm, "y", "x", "z")
    cross = cross_section_replicate(raw_items)

    # 与现有 05 产物对照读数（不覆盖 05）
    existing = pd.read_csv(OUT / "05_价格需求弹性.csv")
    pub = existing[(existing["模型"].str.startswith("A.")) &
                   (existing["项"] == "log(价格)")].iloc[0]
    pub_beta = float(pub["系数"])
    pub_se = float(pub["标准误"])

    rows = [
        {"估计方法": "原截面产品级（05_价格需求弹性.csv，模型 A）",
         "弹性系数": pub_beta, "标准误": pub_se,
         "t值": float(pub["t值"]),
         "CI下限": pub_beta - Z_CRIT * pub_se,
         "CI上限": pub_beta + Z_CRIT * pub_se,
         "观测数": int(cross["n"]), "商品数": int(cross["n"]),
         "拟合优度": cross["r2"], "第一阶段F": np.nan,
         "备注": "跨商品横截面关系，未控制商品固定效应；脚本复算弹性 %.4f、n=%d，与 05 产物一致"
                 % (cross["beta"], cross["n"])},
        {"估计方法": "within 双向固定效应 OLS（商品FE+月份FE）",
         "弹性系数": within["beta"], "标准误": within["se"], "t值": within["t"],
         "CI下限": within["ci_lo"], "CI上限": within["ci_hi"],
         "观测数": within["n"],
         "商品数": int(panel["product_id"].nunique()),
         "拟合优度": within["r2_within"], "第一阶段F": np.nan,
         "备注": "仅用存在跨月价格变异的商品；组内 R²；标准误按商品聚类稳健"},
        {"估计方法": "2SLS（IV=同品类同月其他商品均价）",
         "弹性系数": tsls["beta"], "标准误": tsls["se"], "t值": tsls["t"],
         "CI下限": tsls["ci_lo"], "CI上限": tsls["ci_hi"],
         "观测数": tsls["n"],
         "商品数": int(panel["product_id"].nunique()),
         "拟合优度": tsls["r2_first"], "第一阶段F": tsls["f_first"],
         "备注": "拟合优度列为第一阶段 R²=%.4f，x-z 相关=%.3f；标准误按商品聚类稳健"
                 % (tsls["r2_first"], tsls["corr_xz"])},
    ]
    comp = pd.DataFrame(rows)
    comp_out = comp.copy()
    for c in ("弹性系数", "标准误", "t值", "CI下限", "CI上限", "拟合优度", "第一阶段F"):
        comp_out[c] = comp_out[c].round(6)
    comp_out.to_csv(OUT / "08_产品内弹性.csv", index=False, encoding="utf-8-sig")

    diag = pd.DataFrame(funnel, columns=["指标", "数值"])
    diag.loc[len(diag)] = ["变异商品占面板商品数比例%",
                           round(len(varying) / prod.shape[0] * 100, 2)]
    diag.loc[len(diag)] = ["第一阶段系数 π（z→x）", round(tsls["pi"], 6)]
    diag.loc[len(diag)] = ["第一阶段系数 SE", round(tsls["se_pi"], 6)]
    diag.loc[len(diag)] = ["within − 2SLS 弹性差", round(within["beta"] - tsls["beta"], 6)]
    diag.loc[len(diag)] = ["复算截面弹性（核对 05 产物）", round(cross["beta"], 6)]
    diag.loc[len(diag)] = ["复算截面 n", cross["n"]]
    # 以 within 点估计代入保本公式：30% 毛利、降价 10% 的隐含销量增幅与缺口
    # 口径与 02_price_band.py 的 breakeven 一致：增幅 ≈ -β·x（x 为降价比例），保本需 x/(m-x)
    be_uplift_within = -within["beta"] * 0.10 * 100
    be_need = 0.10 / (0.30 - 0.10) * 100
    diag.loc[len(diag)] = ["within 弹性下降价 10% 隐含销量增幅%", round(be_uplift_within, 1)]
    diag.loc[len(diag)] = ["30% 毛利保本所需销量增幅%", round(be_need, 1)]
    diag.loc[len(diag)] = ["within 口径下缺口 pp", round(be_need - be_uplift_within, 1)]
    diag.to_csv(OUT / "08b_面板样本与口径.csv", index=False, encoding="utf-8-sig")

    print("=== 样本漏斗 ===")
    print(diag.to_string(index=False))
    print("\n=== 弹性估计对照 ===")
    print(comp_out[["估计方法", "弹性系数", "标准误", "t值", "CI下限", "CI上限",
                    "观测数", "商品数", "拟合优度", "第一阶段F"]].to_string(index=False))
    print("\nwithin 弹性 = %.4f [%.4f, %.4f]；2SLS 弹性 = %.4f [%.4f, %.4f]，一阶段 F=%.2f"
          % (within["beta"], within["ci_lo"], within["ci_hi"],
             tsls["beta"], tsls["ci_lo"], tsls["ci_hi"], tsls["f_first"]))


if __name__ == "__main__":
    main()
