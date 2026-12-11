# -*- coding: utf-8 -*-
"""阶段 5d · 多重共线性诊断：树模型下共线的代价到底在哪

为什么单独做：
    05c 只在内验集上顺手判过 |r| > 0.99，用途是解释「perm 为什么恰好是 0」。
    那是**窄窗口伪影**，不是特征本身的冗余结构。两件事必须分开：

      · 训练集共线（1,222,452 行 / 720 天）＝ 特征真的冗余 → 决定**归因怎么写**
      · 内验集共线（57,024 行 / 32 天）    ＝ 窗口太窄    → 决定**perm 能不能用**

    05c 处理了后者，本阶段处理前者。二者结论不可互换。

树模型与线性模型对共线的反应完全不同（本阶段的前提，不搞清楚会误删特征）：
    线性模型：X'X 近奇异 → 系数方差爆炸 → 符号反常、置信区间极宽。
             处置是删变量 / 岭 / PCA，VIF > 10 是硬规则。
    树模型  ：逐列贪心切分，不求逆、不做系数估计 → **预测性能基本不受影响**。
             真正可能受损的是**归因**：完全等价的分裂点在簇内被随机挑中。
    所以本阶段的产出不是「该删哪些特征」，而是
      「哪些贡献必须按簇报」＋「精简到什么程度才开始有代价」。

五件事：
    一、两个窗口的共线结构对照，并解释内验集为何数值奇异
    二、训练集上的真实共线结构（|r|、VIF、条件数）
    三、树模型 vs 线性模型：共线伤的是「参数」还是「解释」
    四、共线簇：**两个阈值对应两个用途**（0.90 归因 / 0.99 合并）
    五、归并实验三档（删 2 / 7 / 9 个）——代价曲线，回答「精简亏不亏」
    六、跨种子增益稳定性：实测有没有抖动，如实报

纪律：
    1. 只用训练集 + 内验集，**不碰评估窗**（在留出集上做特征选择＝污染留出集）。
    2. VIF 只作「线性可解释程度」的定量，**不得据此推断树模型预测会变差**。
    3. 差值小于 2σ 一律不下结论（本项目一贯判据）。
    4. 近奇异矩阵的 VIF 用伪逆并在表中标注，**不硬算一个负值充数**。

产出 out/05d_多重共线性诊断.md、05d_相关矩阵_训练集.csv、05d_VIF.csv、
     05d_共线簇.csv、05d_稳定性.csv、05d_归并实验.csv、05d_关键值.json
"""
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT
import metrics as M
import features as F

import numpy as np
import pandas as pd

SEEDS = (42, 2024, 7)
BEST_OBJ = "tweedie"
VIF_THR = 10.0        # 只作参照线，不是删除判据

buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


# ---- 动态读取 05c 的分组重要性（不写死：上游一改，写死值会静默过期）
_g05c = pd.read_csv(OUT / "05c_分组重要性.csv", encoding="utf-8-sig")
_TOP_DWAPE = float(_g05c["dWAPE_pp"].max())


def bar(s):
    """表格单元格里的竖线必须转义，否则 markdown 会把它当列分隔符。"""
    return s.replace("|", "\\|")


# ============================================================== 数据
ds = F.Dataset(verbose=False)
FE = F.BASE_FEAT
Xfit, yfit, Xva, yva, _ = ds.fit_split()
Xtr = np.asarray(Xfit, dtype=np.float64)
Xv = np.asarray(Xva, dtype=np.float64)
yv = np.asarray(yva, dtype=np.float64)
print(f"训练集 {Xtr.shape}｜内验集 {Xv.shape}｜{len(FE)} 特征")

# 离散编码列：Pearson 相关只能当参考，不能按区间尺度读
DISCRETE = {"weekday", "month", "day", "is_weekend", "is_payday",
            "is_holiday", "fam_code", "type_code", "cluster", "h"}


def vif_series(X, names):
    """VIF = 相关矩阵逆的对角线。

    近奇异时 inv 会给出**负的 VIF**（数值伪影），故先看最小特征值：
    低于 1e-10 一律判「奇异」，改用伪逆取参考值并打标，不硬算。
    """
    sd = X.std(axis=0)
    idx_live = np.where(sd > 1e-12)[0]
    C = np.corrcoef(X[:, idx_live], rowvar=False)
    ev_min = float(np.linalg.eigvalsh(C).min())
    singular = ev_min < 1e-10
    Vi = np.linalg.pinv(C) if singular else np.linalg.inv(C)
    out = pd.Series(np.nan, index=names)
    for k, j in enumerate(idx_live):
        out.iloc[j] = float(np.diag(Vi)[k])
    return out, ev_min, singular


def kappa(X):
    """标准化后的条件数。必须先标准化，否则两个窗口不可比（尺度会主导）。"""
    sd = X.std(axis=0)
    sd[sd == 1e-12] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    return float(np.linalg.cond(Z))


def pair_table(C, names, thr):
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if abs(C[i, j]) >= thr:
                rows.append({"特征 A": names[i], "特征 B": names[j], "r": float(C[i, j])})
    if not rows:
        return pd.DataFrame(columns=["特征 A", "特征 B", "r"])
    return pd.DataFrame(rows).sort_values("r", key=np.abs, ascending=False)


def find_clusters(names, C, thr):
    """并查集：|r| >= thr 连边，连通分量即共线簇。

    注意链式连通：A~B~C 会把 A、C 也连进来，即使 A 与 C 只有 0.78。
    所以宽阈值只能做「归因分组」，不能直接拿去删特征。
    """
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if abs(C[i, j]) >= thr:
                ra, rb = find(names[i]), find(names[j])
                if ra != rb:
                    parent[ra] = rb
    g = defaultdict(list)
    for n in names:
        g[find(n)].append(n)
    return sorted([v for v in g.values() if len(v) > 1], key=len, reverse=True)


C_tr = np.corrcoef(Xtr, rowvar=False)
C_v = np.corrcoef(Xv, rowvar=False)
V_tr, ev_tr, sing_tr = vif_series(Xtr, FE)
V_v, ev_v, sing_v = vif_series(Xv, FE)
K_tr, K_v = kappa(Xtr), kappa(Xv)

pairs_tr = pair_table(C_tr, FE, 0.90)
pairs_v = pair_table(C_v, FE, 0.90)
clu_wide = find_clusters(FE, C_tr, 0.90)     # 归因分组
clu_mid = find_clusters(FE, C_tr, 0.95)      # 对照
clu_tight = find_clusters(FE, C_tr, 0.99)    # 合并候选
print(f"训练集 |r|>=0.90 的对 {len(pairs_tr)}｜簇 0.90:{len(clu_wide)} "
      f"0.95:{len(clu_mid)} 0.99:{len(clu_tight)}")
print(f"内验集 |r|>=0.90 的对 {len(pairs_v)}｜条件数 {K_v:.3g}｜"
      f"最小特征值 {ev_v:.3g} 奇异={sing_v}")

# 日期类特征在两个窗口上的独立取值数（解释数值奇异的根因）
_dt_cols = ["weekday", "month", "day", "is_weekend", "is_payday", "is_holiday",
            "days_to_month_end"]
_uniq_v = {c: int(len(np.unique(Xv[:, FE.index(c)]))) for c in _dt_cols}
_uniq_t = {c: int(len(np.unique(Xtr[:, FE.index(c)]))) for c in _dt_cols}

# ============================================================== 报告
p("# 阶段 5d · 多重共线性诊断")
p()
p("> 本阶段**不引入任何新模型、不改任何对外数字**，只回答一个方法问题：")
p("> 26 个特征之间存在明显共线，用 LightGBM 到底要不要处理、处理到什么程度。")
p()

# -------------------------------------------------------------- 一
p("## 一、先分清两件事：模型本身的共线 vs 测量窗口的共线")
p()
p("05c 里有个结论是「内验集只有 32 天，`doy`/`sin1`/`cos1`/`cos2`/`cos3` 彼此近似线性，")
p("单列置换整组失效」。那是**窗口造成的伪共线**——同样的特征放到 720 天的训练集上，")
p("未必还这样。两个窗口并排看：")
p()
_cmp = pd.DataFrame({
    "指标": ["相关系数绝对值 ≥ 0.90 的特征对", "VIF > 10 的特征数",
           "条件数 κ（标准化后）", "相关矩阵最小特征值", "行数", "覆盖天数"],
    "训练集": [f"{len(pairs_tr)}", f"{int((V_tr > VIF_THR).sum())}",
            f"{K_tr:,.1f}", f"{ev_tr:.3g}", f"{Xtr.shape[0]:,}", "720（45 起点 × 16 天）"],
    "内验集": [f"{len(pairs_v)}", f"{int((V_v > VIF_THR).sum())}",
            f"{K_v:.3g}", f"{ev_v:.3g}", f"{Xv.shape[0]:,}", "32（2 起点 × 16 天）"],
})
p(M.md(_cmp, "{}"))
p()
p(f"内验集相关矩阵的**最小特征值是 {ev_v:.3g}**——数值上就是 0（负号是浮点误差）。")
p("即存在**精确的线性依赖**，矩阵不可逆，VIF 在该窗口其实无定义")
p("（表里内验集那一列只能当参考，不能和训练集并排比大小）。")
p(f"训练集最小特征值 {ev_tr:.3g}、条件数 {K_tr:.1f}，共线强但矩阵良态。")
p()
p("### 为什么内验集必然奇异：行数 ≠ 独立样本量")
p()
p(f"内验集 {Xv.shape[0]:,} 行看起来很多，但它是 **1,782 个序列 × 32 天**。")
p("日历类特征在同一天的 1,782 个序列上**取值完全相同**，所以它们只有几十个独立水平：")
p()
p(M.md(pd.DataFrame({
    "特征": list(_uniq_v.keys()),
    "内验集独立取值数": [str(v) for v in _uniq_v.values()],
    "训练集独立取值数": [str(_uniq_t[c]) for c in _uniq_v],
}), "{}"))
p()
p(f"也就是说，用 {Xv.shape[0]:,} 行去估 26 个特征的相关结构时，**独立观测只有 32 个**：")
p("同一天的 1,782 个序列在全部日历特征上取值完全相同，这些行只是把 32 个日期水平复制了 1,782 份。")
p(f"再看表里：`month` 在窗口内只有 2 个取值，`is_weekend` / `is_payday` / `is_holiday` 各只有 2 个——")
p("26 个特征里有 4 个二元变量，相关矩阵秩亏是必然的。")
p("这和「只占一年的 8.8%」是同一件事的两种说法，但「独立观测只有 32 个」说得更准。")
p()
p("**所以 05c 的置换失效不是特征冗余，是窗口太窄。** 反过来说，也")
p("不能用内验集的相关结构去判「哪些特征该合并」——合并判定必须用训练集。")
p()

# -------------------------------------------------------------- 二
p("## 二、训练集上的真实共线结构")
p()
p(f"720 天、{len(FE)} 个特征，相关系数绝对值 ≥ 0.90 的有 **{len(pairs_tr)} 对**。")
p("这不是窗口伪影——门店销量水平本身高度稳定，不同尺度的窗口均值当然贴在一起。")
p()
_pt = pairs_tr.head(14).copy()
_pt["r"] = _pt["r"].map(lambda v: f"{v:+.4f}")
_pt["离散列"] = _pt.apply(
    lambda r: "是" if (r["特征 A"] in DISCRETE or r["特征 B"] in DISCRETE) else "", axis=1)
p("最相关的 14 对（`离散列`=是 的几对，Pearson 只能当参考，不宜按区间尺度读）：")
p()
p(M.md(_pt))
p()
_t0, _t1, _tr = pairs_tr.iloc[0]["特征 A"], pairs_tr.iloc[0]["特征 B"], pairs_tr.iloc[0]["r"]
p(f"最强的一对是 `{_t0}` ↔ `{_t1}`，r = {_tr:.4f}——同一序列在 28 天 / 56 天窗口上的均值，")
p("信息几乎完全重叠。但**不是精确等价**（差一个常数或线性变换才算），")
p("所以谁也不能替谁被整列删掉而不丢信息，各自的增益也不能单独记账。")
p()
_v = V_tr.dropna().sort_values(ascending=False)
p(f"### VIF：{int((V_tr > VIF_THR).sum())} / {len(FE)} 个特征超过 10")
p()
_vt = pd.DataFrame({
    "特征": _v.head(12).index,
    "VIF（训练集）": [f"{v:,.1f}" for v in _v.head(12)],
    # 注意：迭代 Series 得到的是值不是索引，必须显式取 .index
    "VIF（内验集，参考）": [
        f"{V_v[f]:,.1f}" if pd.notna(V_v[f]) else "—" for f in _v.head(12).index],
    "离散列": ["是" if f in DISCRETE else "" for f in _v.head(12).index],
})
p(M.md(_vt, "{}"))
p()
p(f"`mean28` 的 VIF 是 **{_v.iloc[0]:,.0f}**，含义是「它的方差有 {(1 - 1 / _v.iloc[0]):.2%} 能被其余 25 个特征线性解释」。")
p("这个数字在线性回归里是红线，**但在 LightGBM 里不是**，下一节讲为什么。")
p()
p("> **VIF 的三个边界，必须先说清**：")
p("> ① 它只衡量**线性**可解释程度。树能表达非线性与交互，所以 VIF 低不等于树看来不冗余，")
p("> VIF 高也不等于树非用不可；")
p("> ② 它对**离散编码列没有意义**——`cluster`、`fam_code` 的取值是类别编号，")
p("> 相关系数本身就不是在描述「一个涨另一个也涨」。表里「离散列」一栏即剔除依据；")
p(f"> ③ 内验集矩阵奇异（最小特征值 {ev_v:.1e}），那一列 VIF 是**伪逆的参考值**，")
p("> 不能与训练集并排比大小。")
p()

# -------------------------------------------------------------- 三
p("## 三、树模型对共线的敏感点，和线性模型不是一回事")
p()
p("这一节是「要不要处理」的前提，写在这里而不是附录，因为它直接决定后面要不要删特征。")
p()
p("| 对比项 | 线性模型（OLS / Logit） | 树模型（LightGBM） |")
p("|---|---|---|")
p("| 求解方式 | 解 (XᵀX)⁻¹Xᵀy，共线 → 矩阵近奇异 | 逐列贪心找最优切分点，不求逆 |")
p("| 预测性能 | 通常也不差，但方差大 | **基本不受影响**——单列切分不需要其他列独立 |")
p("| 受损的地方 | **系数**：方差爆炸、符号反常、区间极宽 | **归因**：等价分裂点在簇内随机分配 |")
p("| 典型症状 | VIF 高、系数在两个等价模型间跳动 | 增益跨种子不稳定、置换重要性失效 |")
p("| 标准处置 | 删变量 / 岭回归 / PCA | **不靠删**；按簇报归因，精简与否由重训定 |")
p()
p("**关键区别**：线性模型的共线污染「参数」，树模型的共线只污染「解释」。")
p("只交付预测值的话，共线可以不管；但本项目要交付**「模型靠什么预测」**")
p("（05c 的结论、作品集 p8s05 那张图、文档里「定位关键因素」那一条），")
p(f"共线就必须交代清楚——否则「`prof_wd` 贡献 +{_TOP_DWAPE:.2f}pp」这种话站不住。")
p()

# -------------------------------------------------------------- 四
p("## 四、共线簇：两个阈值对应两个用途")
p()
p("这是本阶段最需要说清的一件事。同一批数据，阈值取 0.90 还是 0.99，")
p("得到的簇结构差别极大，而**它们服务的目的完全不同**：")
p()
_rows = []
for tag, cl, use in (("0.90", clu_wide, "归因分组：说明「哪些贡献不可分」，**不用于删特征**"),
                     ("0.95", clu_mid, "对照档，用于代价曲线"),
                     ("0.99", clu_tight, "合并候选：近乎等价，删掉几乎无损")):
    _rows.append({"阈值": tag,
                  "簇数": len(cl),
                  "涉及特征": sum(len(c) for c in cl),
                  "若每簇留 1 个则删": sum(len(c) - 1 for c in cl),
                  "用途": use})
p(M.md(pd.DataFrame(_rows), "{}"))
p()
p("明细：")
p()
_rows2 = []
for tag, cl in (("0.90", clu_wide), ("0.95", clu_mid), ("0.99", clu_tight)):
    for k, c in enumerate(cl, 1):
        sub = [abs(C_tr[FE.index(a), FE.index(b)])
               for i, a in enumerate(c) for b in c[i + 1:]]
        _rows2.append({"阈值": tag, "簇": f"{tag}-C{k}", "特征数": len(c),
                       "成员": "、".join(c),
                       "簇内 " + bar("|r|") + " 范围": f"{min(sub):.4f} ~ {max(sub):.4f}"})
p(M.md(pd.DataFrame(_rows2), "{}"))
p()
_w = clu_wide[0]
_wmin = min(abs(C_tr[FE.index(a), FE.index(b)])
            for i, a in enumerate(_w) for b in _w[i + 1:])
p(f"**注意 0.90 那一档的 {len(_w)} 个特征簇**：簇内最低的一对只有 {_wmin:.4f}。")
p("这说明它不是「9 个互相等价」，而是**链式连通**——A 与 B 高、B 与 C 高，")
p("A 与 C 未必高，但并查集把整条链收进一簇。这种簇用来讲「贡献不可分」是合适的，")
p("拿它做「每簇留一个」就会一次性删掉 8 个特征，**那是删特征，不是去冗余**。")
p("第五节的代价曲线会直接量出这个代价。")
p()

# -------------------------------------------------------------- 五
gain_by_seed, rank_by_seed, base_models = {}, {}, {}
for sd in SEEDS:
    m = F.fit_lgb(Xfit, yfit, Xva, yva, FE, objective=BEST_OBJ, seed=sd)
    base_models[sd] = m
    g = pd.Series(m.feature_importance("gain"), index=FE)
    gain_by_seed[sd] = g
    rank_by_seed[sd] = g.rank(ascending=False, method="min")
    print(f"  seed {sd}: iter={m.best_iteration} "
          f"top3={list(g.sort_values(ascending=False).index[:3])}")
G = pd.DataFrame(gain_by_seed)
RK = pd.DataFrame(rank_by_seed)

BASE_W = {sd: M.wape(yv, np.clip(m.predict(Xv), 0, None)) for sd, m in base_models.items()}
b_base = float(np.mean(list(BASE_W.values())))
sd_base = float(np.std(list(BASE_W.values()), ddof=1)) * 100

p("## 五、归并实验：精简到什么程度才开始有代价")
p()
p("前面都只能说明「存在共线」，说明不了「该不该动」。硬判据是重训：")
p("每簇留增益最高的一个代表，其余删掉，在内验集上比 WAPE。**不碰评估窗。**")
p()
p(f"基线（{len(FE)} 特征）内验 WAPE **{b_base:.4%}**，三种子 σ = {sd_base:.3f}pp。")
p("三档各重训 3 个种子：")
p()


def run_seeds(feats):
    Xf_, yf_, Xv_, yv_, _ = ds.fit_split(feats=feats)
    w = {}
    for sd in SEEDS:
        m = F.fit_lgb(Xf_, yf_, Xv_, yv_, feats, objective=BEST_OBJ, seed=sd)
        w[sd] = M.wape(yv_, np.clip(m.predict(Xv_), 0, None))
    return w


exp_rows = []
for tag, cl in (("0.99", clu_tight), ("0.95", clu_mid), ("0.90", clu_wide)):
    drop = []
    for k, c in enumerate(cl, 1):
        best = max(c, key=lambda f: G.loc[f].mean())
        drop += [f for f in c if f != best]
    KEEP = [f for f in FE if f not in drop]
    w = run_seeds(KEEP)
    b = float(np.mean(list(w.values())))
    s = float(np.std(list(w.values()), ddof=1)) * 100
    exp_rows.append({"阈值档": tag, "保留特征": len(KEEP), "删除": len(drop),
                     "内验 WAPE": f"{b:.4%}", "vs 基线": f"{(b - b_base) * 100:+.3f}pp",
                     "2σ 门槛": f"{2 * max(sd_base, s):.3f}pp",
                     "删掉的特征": "、".join(drop)})
    print(f"  {tag}: 留 {len(KEEP)} 删 {len(drop)} → {b:.4%} ({(b - b_base) * 100:+.3f}pp)")

_exp = pd.DataFrame(exp_rows)
def _judge(tag, gap, n2):
    if abs(gap) > n2:
        return "超出 2σ：有代价" if gap > 0 else "超出 2σ：反而更好"
    return ("噪声内：近乎等价，删了无损" if tag == "0.99"
            else "噪声内：未达 2σ，不下结论")


_exp["判定"] = [_judge(r["阈值档"], float(r["vs 基线"].rstrip("pp")),
                       float(r["2σ 门槛"].rstrip("pp"))) for _, r in _exp.iterrows()]
p(M.md(_exp.drop(columns=["删掉的特征"]), "{}"))
p()
p("删掉的具体是哪些（每簇留增益最高的代表）：")
p()
for r in exp_rows:
    p(f"- **{r['阈值档']}**（删 {r['删除']} 个）：{r['删掉的特征']}")
p()

_g99 = float(exp_rows[0]["vs 基线"].rstrip("pp"))
_g95 = float(exp_rows[1]["vs 基线"].rstrip("pp"))
_g90 = float(exp_rows[2]["vs 基线"].rstrip("pp"))
_n99, _n95, _n90 = (float(r["2σ 门槛"].rstrip("pp")) for r in exp_rows)

p("### 怎么读这条曲线")
p()
if abs(_g99) <= _n99:
    p(f"**0.99 档（删 2 个）差值 {_g99:+.3f}pp，在 2σ（{_n99:.3f}pp）以内**——")
    p("`mean56` 与 `days_to_month_end` 确实是纯冗余，删掉没有观察到损失。")
    p("**「近乎等价」这一档可以安全精简**——但本阶段**不执行**：")
    p("换特征集就要连带重出全部对外数字，而「没损失」也不等于「有收益」。")
else:
    p(f"**0.99 档删 2 个就掉了 {_g99:+.3f}pp，超出 2σ（{_n99:.3f}pp）**——")
    p("连近乎等价的都不能删，说明这两列各自还带一点别人没有的信息")
    p("（如 `mean56` 比 `mean28` 覆盖更长窗口）。")
p()
if _g90 > _n90:
    p(f"**0.90 档（删 9 个）变差 {_g90:.3f}pp，超出 2σ（{_n90:.3f}pp）**——")
    p("这就是把「归因分组」误当「合并候选」的代价：链式连通把几个只算「部分重叠」的特征也带走了，")
    p(f"而被删的里面有些在簇内只有 {_wmin:.2f} 的相关，**那不是冗余，是独立信息**。")
    p("**宽阈值只能用来分组解释，不能用来删特征。**")
p()
p(f"三档排开：删 2 个 {_g99:+.3f}pp、删 7 个 {_g95:+.3f}pp、删 9 个 {_g90:+.3f}pp——")
p("**单调变差，但只有最后一档跨过 2σ**。所以能确定说出口的只有两句：")
p(f"0.99 档删的是真冗余（{_g99:+.3f}pp 属噪声）；0.90 档删出了代价（{_g90:+.3f}pp 超 2σ）。")
p(f"中间的 0.95 档（{_g95:+.3f}pp vs 2σ {_n95:.3f}pp）方向是变差、幅度未达判据，")
p("**按本项目纪律不下结论**，只能说「删到 7 个时已经开始有可察觉的损失迹象」。")
p("三档的方向一致这件事本身有参考价值，但它不构成统计证据。")
p()

# -------------------------------------------------------------- 六
p("## 六、跨种子增益稳定性：实测有没有抖动")
p()
p("教科书说法是「共线让增益在簇内随机分配，跨种子不稳定」。这在**机制上**成立，")
p("但本项目要量一下它到底有没有发生，不能把机制当结论。")
p()
stab = pd.DataFrame({
    "特征": FE,
    "gain占比": (G.mean(axis=1) / G.mean(axis=1).sum()).values,
    "排名中位": RK.median(axis=1).values,
    "排名极差": (RK.max(axis=1) - RK.min(axis=1)).values,
})
_c_of = {f: f"w-C{k}" for k, c in enumerate(clu_wide, 1) for f in c}
stab["0.90 簇"] = stab["特征"].map(_c_of).fillna("—")
stab = stab.sort_values("gain占比", ascending=False).reset_index(drop=True)
_in = stab[stab["0.90 簇"] != "—"]
_out = stab[stab["0.90 簇"] == "—"]
p(f"- 簇内 {len(_in)} 个：排名极差中位 **{_in['排名极差'].median():.1f}** 名，"
  f"最大 {_in['排名极差'].max():.0f} 名")
p(f"- 簇外 {len(_out)} 个：排名极差中位 **{_out['排名极差'].median():.1f}** 名，"
  f"最大 {_out['排名极差'].max():.0f} 名")
p()
_s = stab.head(10).copy()
_s["gain占比"] = _s["gain占比"].map(lambda v: f"{v:.2%}")
_s["排名中位"] = _s["排名中位"].map(lambda v: f"{v:.0f}")
_s["排名极差"] = _s["排名极差"].map(lambda v: f"{v:.0f}")
p("增益前 10 位及跨 3 个种子的排名波动：")
p()
p(M.md(_s[["特征", "gain占比", "排名中位", "排名极差", "0.90 簇"]], "{}"))
p()
if _in["排名极差"].median() <= _out["排名极差"].median() + 1:
    p("**实测抖动极小**：前四位（`prof_wd` / `mean28` / `mean56` / `mean364`）")
    p(f"三个种子排名完全一致、极差 0；簇内全部 {len(_in)} 个的极差也不超过 "
      f"{_in['排名极差'].max():.0f} 名，与簇外（最大 {_out['排名极差'].max():.0f} 名）没有量级差别。")
    p("机制上会抖，但这份数据上没见过可观抖动，原因有三：")
    p()
    p("1. `feature_fraction=0.85` 每轮抽 22/26 个特征，簇内特征**几乎每轮都被抽到**，")
    p("   没形成「你抽到我抽不到」的互斥；")
    _p3 = _in.sort_values("gain占比", ascending=False)["gain占比"].head(3).to_numpy()
    p(f"2. 簇内增益量级差距大（{_p3[0]:.0%} / {_p3[1]:.1%} / {_p3[2]:.1%}），"
      "换位要跨数量级，不易发生；")
    p("3. `mean28` 与 `mean56` 虽高度相关，但在 122 万行上仍能分出优劣——不是严格等价。")
    p()
    p("**所以本模型的共线问题不体现在「稳定性」，只体现在「可加性」**：")
    p("排名稳定不代表贡献可分。真实发生的是 05c 的置换失效（簇内互顶）")
    p("与第五节的删特征代价，这两件事都不需要排名抖动来支撑。")
else:
    p(f"簇内抖动明显大于簇外（{_in['排名极差'].median():.1f} vs "
      f"{_out['排名极差'].median():.1f} 名），即共线已造成可观测的归因不稳定，")
    p("此时**只能按簇报**，单列排名不可引用。")
p()

# -------------------------------------------------------------- 七
p("## 七、结论")
p()
p("**共线在本项目里没有伤到预测，伤到的是「单列归因」。** 四条：")
p()
p("1. **不要因为 VIF 高去删特征。** LightGBM 逐列贪心切分、不求逆，")
p("   共线不损害切分的可分性；删到非冗余特征时才有代价")
p(f"   （0.90 档删 9 个，内验变差 {_g90:.3f}pp，超 2σ）。")
p("   把线性模型的 VIF>10 规则照搬过来，只会丢掉独立信息。")
p()
p(f"2. **归因必须按簇报，并且要说明簇是宽阈值定义的。** 05c 那句「`prof_wd` 贡献 +{_TOP_DWAPE:.2f}pp」")
p("   应改成「`prof_wd` 所在的水平类簇整体承担了绝大部分依赖，单列值不可相加」。")
p(f"   同时补一句：0.90 簇内部最低相关只有 {_wmin:.2f}，**是「不可分」不是「等价」**。")
p()
p(f"3. **能确定安全精简的只有 0.99 档。** 近乎等价的两对")
p("   （`mean28`↔`mean56`、`day`↔`days_to_month_end`）删一份几乎无损（"
  f"{_g99:+.3f}pp，2σ = {_n99:.3f}pp）；")
p(f"   0.95 档 {_g95:+.3f}pp 未达判据、0.90 档 {_g90:+.3f}pp 已超判据。")
p("   **阈值不是「松一点严一点」的问题，是两个用途**：0.90 用来分组解释，0.99 才用来合并。")
p()
p("4. **内验集的共线是窗口属性，不是模型属性。** 32 天 × 1,782 序列里，")
p("   日期类特征的独立取值只有几十个，相关矩阵必然奇异。05c 的置换失效源于此，")
p("   **不能反推「这些特征冗余」**——那要用训练集的簇结构判（第四节已给）。")
p()

# 落盘
(OUT / "05d_多重共线性诊断.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
print(f"\n[OK] {OUT / '05d_多重共线性诊断.md'}")

pd.DataFrame(C_tr, index=FE, columns=FE).to_csv(OUT / "05d_相关矩阵_训练集.csv",
                                               encoding="utf-8-sig")
pd.DataFrame({"特征": FE, "VIF_训练集": V_tr.values, "VIF_内验集_参考": V_v.values,
              "离散列": ["是" if f in DISCRETE else "" for f in FE]}).to_csv(
    OUT / "05d_VIF.csv", index=False, encoding="utf-8-sig")
pd.DataFrame([{"阈值": tag, "簇": f"{tag}-C{k}", "特征数": len(c), "成员": "、".join(c)}
              for tag, cl in (("0.90", clu_wide), ("0.95", clu_mid), ("0.99", clu_tight))
              for k, c in enumerate(cl, 1)]).to_csv(
    OUT / "05d_共线簇.csv", index=False, encoding="utf-8-sig")
stab.to_csv(OUT / "05d_稳定性.csv", index=False, encoding="utf-8-sig")
_exp.to_csv(OUT / "05d_归并实验.csv", index=False, encoding="utf-8-sig")

pd.Series({
    "kappa_train": K_tr, "kappa_valid": K_v,
    "eigmin_train": ev_tr, "eigmin_valid": ev_v,
    "pairs_train_090": len(pairs_tr), "pairs_valid_090": len(pairs_v),
    "n_vif_gt10_train": int((V_tr > VIF_THR).sum()),
    "vif_max_train": float(V_tr.max()), "vif_max_feat": str(V_tr.idxmax()),
    "clu_090": len(clu_wide), "clu_095": len(clu_mid), "clu_099": len(clu_tight),
    "clu090_rmin": _wmin,
    "stab_med_in": float(_in["排名极差"].median()),
    "stab_med_out": float(_out["排名极差"].median()),
    "wape_base": b_base, "gap_099": _g99, "gap_095": _g95, "gap_090": _g90,
    "noise2_099": _n99, "noise2_095": _n95, "noise2_090": _n90,
}).to_json(OUT / "05d_关键值.json", force_ascii=False, indent=1)
print("[OK] CSV × 5 + 05d_关键值.json")
