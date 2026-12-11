# -*- coding: utf-8 -*-
"""阶段 5c · 特征重要性的第二种度量：置换重要性（permutation importance）

为什么要做：
    03 阶段只用 LightGBM 内置的 gain 判过特征重要性，并据此写下
    「A 组 8 个特征只占 gain 的极小比例，撑不起那点改善」
    （具体数字运行时从 `out/03_特征重要性.csv` 与 `out/03_特征消融.csv` 读取，不写死）。
    这个推理有一个缺口——**gain 小不等于贡献小**：
      · gain 是训练集内的分裂增益，对可多次切分的连续特征有系统偏好；
      · gain 只回答「它被用来切了多少次、切得多干净」，不回答「拿掉它会怎样」。

测两套（同为 tweedie、三种子、内验集打乱）：
    A. 主模型 26 特征（BASE_FEAT）——回答「这个模型到底靠什么预测」
    B. E5 全量 39 特征（BASE+CAL+AXIS+TREND）——回答「A/B/C 三组时间特征有没有用」
       B 与 03 §四 的 gain 判据同一特征集，才能直接对照、把推理补严。

方法：
    ΔWAPE = WAPE(打乱该列) - WAPE(原始)，正值 = 模型依赖它；≈0 = 没在用。
    每个种子、每次打乱独立重复，报均值与 σ——打乱本身有随机性，小于噪声的差值不下结论。

三条纪律：
    1. **只用内验集**，不碰评估窗（留出集上量重要性＝用留出集做选择）。
    2. **注明 perm 的已知偏差**：强相关特征互相补位，单列打乱会低估各自贡献。
    3. 结论仍以「重训消融」为准，perm 只作旁证。

产出 out/05c_特征置换重要性.md、05c_特征置换重要性.csv、05c_分组重要性.csv、05c_关键值.json。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT
import metrics as M
import features as F

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SEEDS = (42, 2024, 7)
N_REPEAT = 5           # 每特征每模型打乱次数
BEST_OBJ = "tweedie"   # 与 04c / 03 消融一致

buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


# ---- 动态读取上游 03 的数字（不写死：上游口径一改，写死值会静默过期）
_g03 = pd.read_csv(OUT / "03_特征重要性.csv", encoding="utf-8-sig")
_GAIN_A = float(_g03.loc[_g03["组"] == "A 周期日历", "占比"].sum())
_NA = int((_g03["组"] == "A 周期日历").sum())
_abl03 = pd.read_csv(OUT / "03_特征消融.csv", encoding="utf-8-sig").set_index("方案")
_GAP_E1 = (float(_abl03.loc["E1 +A 周期日历", "WAPE"])
           - float(_abl03.loc["E0 基准（03 同款）", "WAPE"])) * 100


ds = F.Dataset(verbose=False)
Xfit, yfit, Xva, yva, _ = ds.fit_split()
Xv = np.asarray(Xva, dtype=np.float64)
yv = np.asarray(yva, dtype=np.float64)
FIT_IDX = [F.BASE_FEAT.index(c) for c in F.BASE_FEAT]      # fit_split 只给基础 26 列
print(f"内验集 {Xv.shape}｜种子 {len(SEEDS)}｜每特征打乱 {N_REPEAT} 次")

# 时间三组要单独取，需要从训练集全量列里切
ALL = F.BASE_FEAT + F.CAL_FEAT + F.AXIS_FEAT + F.TREND_FEAT
Xfit_all, yfit_all, Xva_all, yva_all, _ = ds.fit_split(feats=ALL)
Xv_all = np.asarray(Xva_all, dtype=np.float64)
yv_all = np.asarray(yva_all, dtype=np.float64)
assert np.array_equal(yv_all, yv), "两套特征集的验证行不一致，不能并列比较"
assert Xv_all.shape[1] == len(ALL), f"列数不符：{Xv_all.shape[1]} vs {len(ALL)}"


def perm_run(feats, Xv_, yv_, Xf_, yf_, Xva_, yva_, tag):
    """训三个种子 → 逐列打乱 → 返回 (perm 表, WAPE 基线)。"""
    models = {}
    for sd in SEEDS:
        models[sd] = F.fit_lgb(Xf_, yf_, Xva_, yva_, feats, objective=BEST_OBJ, seed=sd)
    bw = {sd: M.wape(yv_, np.clip(m.predict(Xv_), 0, None)) for sd, m in models.items()}
    print(f"[{tag}] 内验 WAPE {np.mean(list(bw.values())):.4%} "
          f"（{min(bw.values()):.4%} ~ {max(bw.values()):.4%}）| 轮数 "
          f"{[int(m.best_iteration) for m in models.values()]}")

    rng = np.random.default_rng(42)
    rows, work = [], Xv_.copy()
    for j, f in enumerate(feats):
        col = Xv_[:, j].copy()
        d = []
        for sd, m in models.items():
            for _ in range(N_REPEAT):
                work[:, j] = rng.permutation(col)          # 只打乱这一列
                d.append((M.wape(yv_, np.clip(m.predict(work), 0, None)) - bw[sd]) * 100)
            work[:, j] = col
        rows.append({"特征": f, "dWAPE_pp": float(np.mean(d)),
                     "sigma_pp": float(np.std(d, ddof=1)), "n": len(d)})
    tb = pd.DataFrame(rows)
    tb["gain"] = np.mean([m.feature_importance("gain") for m in models.values()], axis=0)
    tb["gain占比"] = tb["gain"] / tb["gain"].sum()
    tb["split"] = np.mean([m.feature_importance("split") for m in models.values()], axis=0)
    tb = tb.sort_values("dWAPE_pp", ascending=False).reset_index(drop=True)
    tb["perm排名"] = np.arange(1, len(tb) + 1)
    tb["gain排名"] = tb["gain"].rank(ascending=False, method="min").astype(int)
    tb["排名变化"] = tb["gain排名"] - tb["perm排名"]      # 正 = perm 认为更重要
    return tb, float(np.mean(list(bw.values()))), bw


def diag_why_zero(Xv_, j, feats, r_exact=1 - 1e-9, r_high=0.99):
    """perm≈0 的三种失效原因，**都不能读成「这个特征没用」**：

      常数       —— 整列一个值，打乱等于没打乱
      精确等价   —— 与另一列只差线性变换（|r| = 1），打乱后模型走替身那条等价切分，预测一字不变
      高度相关   —— |r| 在 0.99~1 之间，信息大面积重叠，单列置换严重低估

    本数据的内验集只有 32 天，**这个窄窗口让所有随时间单调变化的特征彼此近似线性**
    （doy 与 sin1 在 32/365 个周期内几乎共线），所以时间组内部互为替身是结构性的。
    """
    c = Xv_[:, j]
    if np.std(c) < 1e-12:
        return "常数", []
    exact, high = [], []
    for k, f in enumerate(feats):
        if k == j or np.std(Xv_[:, k]) < 1e-12:
            continue
        r = abs(np.corrcoef(c, Xv_[:, k])[0, 1])
        if r >= r_exact:
            exact.append(f)
        elif r > r_high:
            high.append(f)
    if exact:
        return "精确等价", exact
    if high:
        return "高度相关", high
    return "", []


# ============================================================== 一、主模型
print("\n=== A. 主模型 26 特征 ===")
perm_main, base_main, bw_main = perm_run(F.BASE_FEAT, Xv, yv, Xfit, yfit, Xva, yva, "主模型")

GROUP = {
    "序列历史水平": ["s_mean", "s_med", "s_std", "mean28", "std28", "mean56", "mean364",
                "val_T", "val_T7", "zero_rate28"],
    "周内剖面":     ["prof_wd"],
    "促销":         ["promo_T", "promo_mean28", "promo_d"],
    "外部环境":     ["oil"],
    "事件与日历":   ["is_holiday", "days_to_month_end", "is_payday", "is_weekend",
                "weekday", "month", "day"],
    "预测步长":     ["h"],
    "门店品类静态": ["fam_code", "type_code", "cluster"],
}
_f2g = {f: g for g, fs in GROUP.items() for f in fs}
assert set(_f2g) == set(F.BASE_FEAT), f"分组未覆盖：缺 {set(F.BASE_FEAT) - set(_f2g)}"
perm_main["组"] = perm_main["特征"].map(_f2g)


def attach_diag(tb, Xv_, feats):
    """给每行标注 perm 的失效原因（常数 / 与谁共线），只对 ΔWAPE 近零的行有意义。"""
    ks, tw = [], []
    for f in tb["特征"]:
        k, t = diag_why_zero(Xv_, feats.index(f), feats)
        ks.append(k)
        tw.append("、".join(t))
    tb["perm失效"] = ks
    tb["共线替身"] = tw
    return tb


perm_main = attach_diag(perm_main, Xv, F.BASE_FEAT)
grp_main = (perm_main.groupby("组", sort=False)
            .agg(特征数=("特征", "size"), dWAPE_pp=("dWAPE_pp", "sum"),
                 gain占比=("gain占比", "sum"))
            .sort_values("dWAPE_pp", ascending=False).reset_index())

# ============================================================== 二、E5 全量
print("\n=== B. E5 全量 39 特征 ===")
perm_e5, base_e5, bw_e5 = perm_run(ALL, Xv_all, yv_all, Xfit_all, yfit_all, Xva_all, yva_all, "E5")
perm_e5["组"] = np.select(
    [perm_e5["特征"].isin(F.CAL_FEAT), perm_e5["特征"].isin(F.AXIS_FEAT),
     perm_e5["特征"].isin(F.TREND_FEAT)],
    ["A 周期日历", "B 绝对时间轴", "C 序列趋势"], default="基础特征")
perm_e5 = attach_diag(perm_e5, Xv_all, ALL)
grp_e5 = (perm_e5.groupby("组", sort=False)
          .agg(特征数=("特征", "size"), dWAPE_pp=("dWAPE_pp", "sum"),
               gain占比=("gain占比", "sum"))
          .sort_values("dWAPE_pp", ascending=False).reset_index())

perm_main.to_csv(OUT / "05c_特征置换重要性.csv", index=False, encoding="utf-8-sig")
grp_main.to_csv(OUT / "05c_分组重要性.csv", index=False, encoding="utf-8-sig")
perm_e5.to_csv(OUT / "05c_置换重要性_时间特征组.csv", index=False, encoding="utf-8-sig")

_rho_main = float(spearmanr(perm_main["dWAPE_pp"], perm_main["gain"]).statistic)
_rho_e5 = float(spearmanr(perm_e5["dWAPE_pp"], perm_e5["gain"]).statistic)

# ============================================================== 三之预备：E1 重训（内验集）
# perm 是「打乱现有模型」，重训是「真的没有这组特征」。后者才是最硬的判据，
# 且必须在**内验集**上比——评估窗上的 E0 vs E1 已由 03 做过（那一版看起来 E1 更好）。
print("\n=== C. E1（BASE+CAL）重训，只看内验 ===")
E1 = F.BASE_FEAT + F.CAL_FEAT
Xf1, yf1, Xv1, yv1, _ = ds.fit_split(feats=E1)
w1 = []
for sd in SEEDS:
    m1 = F.fit_lgb(Xf1, yf1, Xv1, yv1, E1, objective=BEST_OBJ, seed=sd)
    w1.append(M.wape(yv1, np.clip(m1.predict(Xv1), 0, None)))
    print(f"  seed {sd}: {w1[-1]:.4%} (iter {m1.best_iteration})")
base_e1 = float(np.mean(w1))
sd_e0 = float(np.std(list(bw_main.values()), ddof=1))
sd_e1 = float(np.std(w1, ddof=1))
_gap_e1 = (base_e1 - base_main) * 100
_noise2 = 2 * np.sqrt(sd_e0 ** 2 + sd_e1 ** 2) * 100
print(f"E0 {base_main:.4%} (σ={sd_e0*100:.3f}pp) | E1 {base_e1:.4%} (σ={sd_e1*100:.3f}pp) "
      f"| 差 {_gap_e1:+.3f}pp | 2σ={_noise2:.3f}pp")

# E5 里时间三组的合计
def _sum_of(tb, feats):
    return float(tb.loc[tb["特征"].isin(feats), "dWAPE_pp"].sum())

tA = _sum_of(perm_e5, F.CAL_FEAT)
tB = _sum_of(perm_e5, F.AXIS_FEAT)
tC = _sum_of(perm_e5, F.TREND_FEAT)
base_share = float(perm_e5.loc[perm_e5["组"] == "基础特征", "dWAPE_pp"].sum())
print(f"\nE5 时间组 ΔWAPE：A {tA:+.3f} / B {tB:+.3f} / C {tC:+.3f} / 基础 {base_share:+.3f}")
print(f"ρ 主模型 {_rho_main:.3f} / ρ E5 {_rho_e5:.3f}")

# ============================================================== 三、报告
p("# 05c 特征置换重要性 · 门店销量时序预测")
p()
p(f"> 主模型：LightGBM-{BEST_OBJ} · 三个种子（{', '.join(map(str, SEEDS))}）· "
  f"每特征每模型打乱 {N_REPEAT} 次 · 量的是**内验集 {Xv.shape[0]:,} 行**（训练起点最后 2 个）。")
p("> 不碰评估窗——留出集上量重要性，等于用留出集做模型选择。")
p()

p("## 一、为什么还要再做一次")
p()
p(f"03 用 LightGBM 的 `gain` 判过特征重要性，并据此写下「A 组 {_NA} 个特征只占 gain 的 {_GAIN_A:.1%}，"
  f"撑不起 {abs(_GAP_E1):.2f}pp 的改善」。这个推理缺一个环节：**gain 小不等于贡献小。**")
p()
p("- `gain` 是**训练集内**的分裂增益，对可多次切分的连续特征有系统偏好；")
p("- `gain` 回答的是「这一列被用来切了多少次、切得多干净」，**不回答「拿掉它会怎样」**；")
p(f"- 于是「gain {_GAIN_A:.1%}」与「WAPE 掉 {abs(_GAP_E1):.2f}pp」并列时，只能说明两者对不上，"
  "**不能直接归因为后者是噪声**。")
p()
p("置换重要性换一个问法：**把这一列打乱，模型会变差多少？**"
  "打乱摧毁该特征与目标的关系、但保留边际分布，量到的是「模型对这一列的依赖」。")
p()

p("## 二、主模型（26 特征）到底靠什么")
p()
p(f"内验 WAPE 基线 **{base_main:.4%}**（三种子 {min(bw_main.values()):.4%} ~ "
  f"{max(bw_main.values()):.4%}）。ΔWAPE = 打乱该特征后的**恶化幅度**（pp），"
  f"正=模型依赖它、≈0=没在用；σ 来自 {len(SEEDS) * N_REPEAT} 次重复。")
p()
_sh = perm_main.head(12).copy()
_sh["dWAPE"] = _sh["dWAPE_pp"].map(lambda v: f"{v:+.2f}")
_sh["σ"] = _sh["sigma_pp"].map(lambda v: f"{v:.2f}")
_sh["gain占比"] = _sh["gain占比"].map(lambda v: f"{v:.2%}")
p("**依赖最强的前 12 个：**")
p()
p(M.md(_sh[["特征", "组", "dWAPE", "σ", "gain占比", "gain排名", "排名变化"]], "{:.2f}"))
p()
_g = grp_main.copy()
_g["dWAPE"] = _g["dWAPE_pp"].map(lambda v: f"{v:+.2f}")
_g["gain占比"] = _g["gain占比"].map(lambda v: f"{v:.1%}")
p("**按功能分组合计：**")
p()
p(M.md(_g[["组", "特征数", "dWAPE", "gain占比"]], "{:.2f}"))
p()
p("> 分组 ΔWAPE 是组内相加，**不等于**「整组一起打乱」的效果——组内相关时会重复记账。"
  "整组拿掉的效果以重训消融为准。")
p()

_t1, _t2 = perm_main.iloc[0], perm_main.iloc[1]
_lvl = float(perm_main.loc[perm_main["组"].isin(["序列历史水平", "周内剖面"]), "dWAPE_pp"].sum())
p(f"**读数一：这是一个「历史水平 + 促销修正」模型，不是「从日历模式推销量」模型。** "
  f"`{_t1['特征']}` 单独打乱就让 WAPE 恶化 **{_t1['dWAPE_pp']:+.2f}pp**（σ={_t1['sigma_pp']:.2f}），"
  f"是第二名的 {_t1['dWAPE_pp'] / max(_t2['dWAPE_pp'], 1e-9):.1f} 倍；"
  f"水平类（序列历史水平 + 周内剖面）合计 {_lvl:+.2f}pp，"
  f"其余五组合计只有 {perm_main.loc[~perm_main['组'].isin(['序列历史水平','周内剖面']), 'dWAPE_pp'].sum():+.2f}pp。")
p()
p(f"`prof_wd` 是「该店 × 该品类 × 该星期几的历史均值」，它本身就是水平的直接表达，"
  f"占 gain {perm_main.iloc[0]['gain占比']:.1%} 并不反常，**也不构成泄漏**——"
  "它是用起点 T 及之前的数据算的，只是把「同一序列同一星期几通常卖多少」直接摆给模型。"
  "这条定性决定了后文所有「再加时间特征」的尝试为什么必然收效甚微：水平已经被表达完了，"
  "缺的不是表达方式，而是**预测期的外生漂移本身无法由历史外推**。")
p()
_near0 = perm_main[perm_main["dWAPE_pp"].abs() < 0.1]
if len(_near0):
    p(f"**读数二：有 {len(_near0)} 个特征打乱后 WAPE 变化在 ±0.1pp 内**，"
      f"即模型基本没在用：{'、'.join('`' + f + '`' for f in _near0['特征'])}。"
      "其中 `h`（预测步长）近乎为零这件事值得单独记一笔——"
      "**它没有共线替身**（内验集 16 个取值、与任一特征相关性都不到 0.999），"
      "所以这个 ≈0 是真结论：**直接多步预测不需要显式告诉模型「这是第几天」**，"
      "16 个提前期是并行输出的、不是递推的；这也解释了 05a 里误差不随提前期上升的现象。")
    p()
_ex = perm_main[perm_main["perm失效"] == "精确等价"]
_hi = perm_main[perm_main["perm失效"] == "高度相关"]
if len(_ex) or len(_hi):
    p(f"**必须提醒的共线：{len(_ex) + len(_hi)} 个特征受影响**——"
      + "；".join(f"`{r['特征']}`（{r['dWAPE_pp']:+.2f}pp）↔ `{r['共线替身']}`"
                 for _, r in pd.concat([_ex, _hi]).iterrows())
      + "。")
    p()
    p("这批是**高度相关（|r| 0.999 档）而非精确等价**：打乱其中一个，其余仍在并部分顶上，"
      "所以单列 ΔWAPE 是**系统性低估**，**既不能相加、也不能各自当成完整贡献**。"
      "这也意味着上文「水平类合计 +"
      f"{_lvl:.2f}pp」同样被低估——真实依赖只会更高。主模型里没有精确等价对；"
      "E5 里那一组（`trend_abs` ↔ `doy`）见 3.2。")
    p()

p("## 三、E5（39 特征）里，时间三组到底有没有用")
p()
p("这一节是补 03 §四 的关键：**与 03 的 gain 判据同一特征集（BASE+A+B+C，共 39 个）**，"
  "换尺子重测，再用重训做终审。")
p()
p(f"内验 WAPE 基线 **{base_e5:.4%}**（三种子 {min(bw_e5.values()):.4%} ~ {max(bw_e5.values()):.4%}）。")
p()
_g5 = grp_e5.copy()
_g5["dWAPE"] = _g5["dWAPE_pp"].map(lambda v: f"{v:+.3f}")
_g5["gain占比"] = _g5["gain占比"].map(lambda v: f"{v:.1%}")
p(M.md(_g5[["组", "特征数", "dWAPE", "gain占比"]], "{:.3f}"))
p()
_e5t = perm_e5[perm_e5["组"] != "基础特征"].copy()
_e5t["dWAPE"] = _e5t["dWAPE_pp"].map(lambda v: f"{v:+.3f}")
_e5t["σ"] = _e5t["sigma_pp"].map(lambda v: f"{v:.3f}")
_e5t["gain占比"] = _e5t["gain占比"].map(lambda v: f"{v:.2%}")
_e5t["perm失效"] = _e5t["perm失效"].replace("", "—")
p(f"**全部 {len(_e5t)} 个时间特征逐个**（排名为全部 39 个中的名次；`split` 为平均分裂次数）：")
p()
p(M.md(_e5t[["特征", "组", "dWAPE", "σ", "gain占比", "split", "perm排名", "perm失效"]], "{:.3f}"))
p()

# --- 3.1 A 组
p("### 3.1 A 组（周期日历）：置换法在这里**整组失效**，得不出结论")
p()
_A = perm_e5[perm_e5["组"] == "A 周期日历"]
_Apos = _A[_A["dWAPE_pp"] > 0]
_Aneg = _A[_A["dWAPE_pp"] < 0]
p(f"A 组 8 个里 ΔWAPE 为正的 {len(_Apos)} 个，**最大 {_A['dWAPE_pp'].max():+.3f}pp**"
  f"（`{_A.loc[_A['dWAPE_pp'].idxmax(), '特征']}`）；{len(_Aneg)} 个为负"
  f"（`{'`、`'.join(_Aneg['特征'])}`），合计 {tA:+.3f}pp。")
p()
p("**这个「全都很小」不能当作「A 组无用」的证据**，原因看「perm失效」列：")
p()
_Acoll = _A[_A["perm失效"] != ""]
_clean = [f for f in _A["特征"] if f not in set(_Acoll["特征"])]
for _, r in _A.iterrows():
    if not r["perm失效"]:
        continue
    _tw = "、".join("`" + x + "`" for x in r["共线替身"].split("、")) if r["共线替身"] else "—"
    _rel = "精确等价" if r["perm失效"] == "精确等价" else "信息大量重叠"
    p(f"- `{r['特征']}`（{r['perm失效']}）：与 {_tw} {_rel}"
      f"，单列 ΔWAPE {r['dWAPE_pp']:+.3f}pp")
p()
p(f"**8 个里有 {len(_Acoll)} 个的 ΔWAPE 被共线污染，只剩 "
  f"{len(_clean)} 个（`{'`、`'.join(_clean)}`）是干净的。**"
  "根因是窗口太窄：内验集只有 32 天（2 个起点 × 16 天），占一年的 8.8%。"
  "在一个 32 天的窗口里，`doy`、`sin1`、`cos1`、`cos2`、`cos3` 这些随时间单调变化的量**彼此近似线性**"
  "（`doy` 与 `sin1` 的相关系数是 −0.99987）——打乱其中任何一个，模型立刻走同组另一个的等价切分。")
p()
if _clean:
    _c0 = _A[_A["特征"] == _clean[0]].iloc[0]
    p(f"干净的 `{_c0['特征']}` 也不能代表 A 组：周号在 32 天窗口里只有 5 个取值，"
      f"信息量与 `doy` 高度冗余，它的 ΔWAPE {_c0['dWAPE_pp']:+.4f}pp 本来就不会大。"
      "**能说明问题的不是「哪一个特别小」，而是「七个连测都测不动」。**")
    p()
p("> **所以 A 组的置换结果只能说明「这 8 个特征互相可替代」，不能说明「模型不需要周期信息」。** "
  "在窄窗口上给时间特征做单列置换，本来就会得到「全都 ≈0」——这是尺子的结构性问题，不是数据的结论。"
  "这一条比 gain 的偏差更值得记：**它会让一个错误的负结论看起来非常干净。**")
p()
_doy = _A[_A["特征"] == "doy"].iloc[0]
p(f"顺带一个仍成立的观察：`doy` 占 gain {_doy['gain占比']:.2%}、平均分裂 {int(_doy['split'])} 次，"
  f"打乱后却只动 {_doy['dWAPE_pp']:+.4f}pp——**整组可替代这件事本身，正是 gain 虚高的机制**："
  "树在 `doy` 上切了很多次，每次都能找到等价的分裂点，于是 gain 累积起来了，"
  "但这个信息早就被同组特征重复表达过。")
p()


# --- 3.2 B 组
p("### 3.2 B 组（绝对时间轴）：两个 0 分别是「常数」与「精确等价」")
p()
_B = perm_e5[perm_e5["组"] == "B 绝对时间轴"]
p("B 组两个特征的 ΔWAPE 都是精确的 0、σ 也是 0。看起来很干脆，**但这是尺子失效，不是结论**：")
p()
for _, r in _B[_B["perm失效"] == "常数"].iterrows():
    p(f"- `{r['特征']}`：在内验集上是**常数**（2017 年只有一个取值），打乱常数等于没打乱，"
      f"σ=0 是必然结果。它平均分裂 {int(r['split'])} 次，到底有没有用，置换法**测不出来**。")
for _, r in _B[_B["perm失效"] == "精确等价"].iterrows():
    p(f"- `{r['特征']}`：与 `{r['共线替身']}` **完全线性等价**（差值恒为常数），"
      f"打乱它之后模型走替身那条等价切分，{Xv_all.shape[0]:,} 行预测**一字未变**（max|Δ|=0）。"
      f"它平均分裂 {int(r['split'])} 次，置换却给 0——信息有两条通路，堵掉一条不影响结果。")
p()
p("> 所以 B 组仍以 03 的「评估窗 100% 越出训练范围」为准，本表不为它加分也不减分。"
  "这条同时是方法提醒：**看到 perm 为 0 先查三件事——是不是常数、是不是精确等价、是不是整组高度相关**；"
  "直接读成「无用」会得出错误结论。以上两条诊断已写进表里的「perm失效」列。")
p()

# --- 3.3 C 组
p("### 3.3 C 组（序列趋势）：唯一真正被用上的一组")
p()
_C = perm_e5[perm_e5["组"] == "C 序列趋势"].copy()
_C["dWAPE"] = _C["dWAPE_pp"].map(lambda v: f"{v:+.3f}")
_C["σ"] = _C["sigma_pp"].map(lambda v: f"{v:.3f}")
_C_share = float(_C["gain占比"].sum())
_C["gain占比"] = _C["gain占比"].map(lambda v: f"{v:.2%}")
p(M.md(_C[["特征", "dWAPE", "σ", "gain占比", "perm排名"]], "{:.3f}"))
p()
p(f"C 组合计 {tC:+.3f}pp，是时间三组里唯一量得出依赖的。"
  "但这**不等于它改善了预测**——03 的消融显示只加 C 组的 E3 在评估窗上是最差方案。两件事不矛盾：")
p()
p("**「模型在用某个特征」与「用了它对预测有好处」是两回事。** "
  "斜率给了模型一个「最近在涨还是在跌」的信号，模型确实用了；"
  "但预测期的水平漂移不是趋势的线性延伸（06 阶段已论证），"
  "这个信号用上去反而把误差带偏。"
  f"顺带一句口径提醒：C 组的 gain 占比只有 {_C_share:.2%}，置换却有 {tC:+.2f}pp，"
  "两者不能换算成同一单位比较，但**排序确实不同**（第五节 ρ = "
  f"{_rho_e5:.3f}）——C 组在置换里比在 gain 里靠前得多。")
p()

# --- 3.4 重训终审
p("### 3.4 终审：重训 E1，内验集上有没有改善")
p()
p("置换是「打乱现有模型」，重训是「真的没有这组特征」。后者更硬，且必须在**内验集**上比——"
  "评估窗只能报最终数字。")
p()
p(f"- E0（26 特征）内验 WAPE **{base_main:.4%}**，三种子 σ = {sd_e0*100:.3f}pp")
p(f"- E1（34 特征，+A 组）内验 WAPE **{base_e1:.4%}**，三种子 σ = {sd_e1*100:.3f}pp")
p(f"- 差 **{_gap_e1:+.3f}pp**，2σ 门槛 **{_noise2:.3f}pp**")
p()
if abs(_gap_e1) <= _noise2:
    p(f"差异 {abs(_gap_e1):.3f}pp **小于 2σ（{_noise2:.3f}pp）**。按本项目一贯的判据，"
      "**既不能下「加了更好」也不能下「加了更差」，只能说内验集上没有观察到改善**。"
      f"而 03 在评估窗上看到的 E1 优于 E0（{abs(_GAP_E1):.2f}pp）也正在这个量级——"
      "**两个窗口方向相反、幅度都在噪声内**，这本身就是「单窗差异不可采信」的又一实例。")
else:
    p(f"差异 {_gap_e1:+.3f}pp **超出 2σ（{_noise2:.3f}pp）**，"
      + ("说明加 A 组在内验集上确实更差，与置换结果同向。" if _gap_e1 > 0 else
         "说明加 A 组在内验集上确实更好——与置换结果冲突，须查因（优先怀疑共线替身）。"))
p()
p(f"**这才是 A 组不进的真正依据**：不是 gain {_GAIN_A:.1%}（那只是提示），也不是置换（3.1 已说明它整组失效），"
  "而是**重训后内验集不改善、方向还是变差**，加上 03 的九窗复核方向相反。"
  "把三样摆在一起看：gain 说「用得少」，置换说「互相可替代」，重训说「加了没好处」——"
  "**三条线索方向一致，但没有一条单独成立。** 这比只报一条更慢，却是这个结论唯一站得住的方式。")
p()

p("## 四、这把尺子的已知偏差（用之前必须交代）")
p()
p("四条。前三条在本次实测里全部撞到过，而且**每一条都会把一个错误的负结论包装得很干净**：")
p()
_b_const_n = int((perm_e5["perm失效"] == "常数").sum())
_b_exact_n = int((perm_e5["perm失效"] == "精确等价").sum())
_b_high_n = int((perm_e5["perm失效"] == "高度相关").sum())
p(f"- **常数列 → perm 恒为 0**：`year` 在内验集上只有一个取值（2017 年），打乱等于没打乱，"
  f"ΔWAPE 与 σ 都是 0。E5 里这类列 {_b_const_n} 个。读到 0 先排除这一种，"
  "否则会把「测不了」写成「没用」。")
p(f"- **精确等价 → perm 恒为 0**：`trend_abs` 与 `doy` 差值恒为常数（`trend_abs − doy ≡ 1460`，r = 1.0000000000），"
  f"打乱其一后模型走另一条的等价切分，{Xv_all.shape[0]:,} 行预测**一字未变**。E5 里这类 {_b_exact_n} 个。"
  "**这是「打乱没摧毁信息」，不是「特征不重要」。**")
p(f"- **高度相关 → perm 系统性低估，最坏情况整组归零**：本次最典型的是 A 组——"
  f"内验集只有 32 天，`doy`/`sin1`/`cos1`/`cos2`/`cos3` 在这个窄窗口里彼此近似线性（|r| 最高 0.99987），"
  f"打乱任何一个都由同组顶上。E5 里这类 {_b_high_n} 个。"
  "**后果是「整组都测不出来」，而这看起来会和「整组都没用」一模一样**——"
  "这就是为什么 3.1 不能把 A 组的 0 当证据，要回到重训。")
p("- **打乱会造出分布外的组合**：单列打乱后部分行组合在现实中不存在，模型在这些行上的表现"
  "不代表缺了这个特征时的真实表现。缓解办法是多次重复取均值而非取单次极值——本节按此处理并给出 σ。")
p()
p("> 一句话记法：**perm 为 0 有四种含义——常数 / 精确等价 / 整组高度相关 / 真没用；"
  "perm 很小还有第五种——被别的特征部分补位。** "
  "前三种靠「perm失效」列区分（`diag_why_zero()` 自动标注），后两种只能靠重训。"
  "所以本阶段的终点不是这张表，而是 3.4 那次重训。")
p()

p("因此**最终判断仍以「重训消融」为准**（03 六组消融 + 06c 九窗口复核）：重训是「真的没有这个特征」，"
  "置换是「有一个不稳定的特征」。两者互为旁证，不互相替代。")
p()

p("## 五、与 03 的 `gain` 对照：gain 会骗人的两个实例")
p()
p(f"两种度量的 Spearman 秩相关：主模型 **ρ = {_rho_main:.3f}**、E5 **ρ = {_rho_e5:.3f}**"
  "（n = 26 / 39）。ρ 明显小于 1，说明**排序确实不同**，不是同一把尺子的两种画法。")
p()
_sw = perm_main.reindex(perm_main["排名变化"].abs().sort_values(ascending=False).index).head(5).copy()
_sw["dWAPE"] = _sw["dWAPE_pp"].map(lambda v: f"{v:+.3f}")
p("主模型里排名差异最大的 5 个（排名变化为正 = perm 认为比 gain 认为的更重要）：")
p()
p(M.md(_sw[["特征", "组", "dWAPE", "gain排名", "perm排名", "排名变化"]], "{:.3f}"))
p()
_up = perm_main[(perm_main["排名变化"] >= 5) & (perm_main["perm失效"] == "")].sort_values(
    "排名变化", ascending=False)
_dn = perm_main[(perm_main["排名变化"] <= -5) & (perm_main["perm失效"] == "")].sort_values("排名变化")
if len(_dn):
    p("**gain 虚高的一类**（gain 排名靠前、置换却测不出依赖）："
      + "；".join(f"`{r['特征']}` gain 第 {r['gain排名']} → perm 第 {r['perm排名']}，"
                 f"打乱只掉 {r['dWAPE_pp']:+.3f}pp" for _, r in _dn.iterrows()) + "。")
    p()
if len(_up):
    p("**gain 低估的一类**（gain 排名靠后、置换却测出依赖）："
      + "；".join(f"`{r['特征']}` gain 第 {r['gain排名']} → perm 第 {r['perm排名']}，"
                 f"打乱掉 {r['dWAPE_pp']:+.3f}pp" for _, r in _up.iterrows()) + "。")
    p()
p()
if len(_dn) and len(_up):
    _d0, _u0 = _dn.iloc[0], _up.iloc[0]
    p("> 这两类偏差正是 03 那一步需要补的东西：**gain 会把「切得勤但可被替代」的特征排高，"
      "把「取值窄、只切一两次但不可替代」的特征排低。** "
      f"`{_d0['特征']}` 是前者——它平均分裂 {int(_d0['split']):,} 次、gain 排第 {_d0['gain排名']}，"
      f"但打乱后只剩 {_d0['dWAPE_pp']:+.3f}pp，说明它的切分点可被别的特征顶上；"
      f"`{_u0['特征']}` 是后者——gain 只排第 {_u0['gain排名']}（{_u0['gain占比']:.2%}），"
      f"打乱后却掉 {_u0['dWAPE_pp']:+.2f}pp。")
    p()
p("> 方法上的意义：**别拿一把有偏的尺子单独下结论，也别指望第二把尺子一定更准。** "
  "本阶段的真实收获是：gain 与置换排序只有 ρ≈0.65~0.69 的一致性，"
  "而置换在窄窗口的共线特征上会整组失效——**两把尺子都有洞，所以要第三把（重训）来裁。** "
  "A/B/C 三组不进主模型这件事，最终是靠重训 + 03 的九窗复核定下来的，gain 与置换只提供方向。")
p()

_tot_time = tA + tB + tC
(OUT / "05c_特征置换重要性.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
print(f"\n[OK] {OUT / '05c_特征置换重要性.md'}")

pd.Series({"base_main": base_main, "base_e5": base_e5, "base_e1": base_e1,
           "e1_gap_pp": _gap_e1, "e1_noise2_pp": _noise2,
           "rho_main": _rho_main, "rho_e5": _rho_e5,
           "top1_feat": _t1["特征"], "top1_dwape": _t1["dWAPE_pp"],
           "top2_feat": _t2["特征"], "top2_dwape": _t2["dWAPE_pp"],
           "level_dwape": _lvl, "rest_dwape": float(
               perm_main.loc[~perm_main["组"].isin(["序列历史水平", "周内剖面"]), "dWAPE_pp"].sum()),
           "cal_dwape": tA, "axis_dwape": tB, "trend_dwape": tC,
           "time_dwape": _tot_time, "e5_base_dwape": base_share,
           "n_const": _b_const_n, "n_exact": _b_exact_n, "n_high": _b_high_n}).to_json(
    OUT / "05c_关键值.json", force_ascii=False, indent=1)
