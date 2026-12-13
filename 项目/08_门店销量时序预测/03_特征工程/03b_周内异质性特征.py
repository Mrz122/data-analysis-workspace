# -*- coding: utf-8 -*-
"""阶段 3b · 周内异质性特征

回答一个问题：周末量比工作日大（历史市场层面周末 uplift 中位 1.43），
现有特征能不能让模型把这个结构学进去？

诊断先行（§一、§二、§三）：
  1. 周末偏差在总偏差里占多大比例 —— 本阶段自训基准模型后按周末/工作日拆开
  2. 偏差是模型结构性偏差还是外生漂移 —— 滚动窗口复算
  3. 若为外生漂移，则特征真正能攻的是「周末预测精度」与「周末抬升重复计入」

特征方案（§四）：
  W1 星期几哑变量      weekday 是序数，树只能切阈值，分不开周六与周日
  W2 水平 / 形状解耦   mean28 含周末（混合水平），prof_wd 是周末专属水平，两者重复计入
  W3 假日链            假日落在周末 / 移位到工作日，客流被吸走
  W5 去季节化目标      把「水平 × 形状」拆开建模：先学去季节水平，再乘回星期几形状

判据：内验集（训练起点最后 2 个）× 3 种子，差异必须超出 2σ 才算真改善。
评估窗只报成绩，不用于选型。

红线：不引用下游阶段产物（否则 03b → 04c → 03b 成环）；基准模型在本脚本内自训。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, HORIZON, CLOSED_DAYS
import data as D
import metrics as M
import features as F

import numpy as np
import pandas as pd

H = F.H
SEEDS = (42, 2024, 7)

buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


ds = F.Dataset(verbose=False)

# ============================================================ 一、周末效应有多大
p("# 03b 周内异质性特征报告 · 门店销量时序预测")
p()
p("> 问题：周末量比工作日大，预测会不会有偏差？如果有，是特征没建够，还是别的原因？")
p()
p(f"> 全部数字由本脚本实测生成。特征库 `lib/features.py`，W 组三块共 {len(F.WEEK_FEAT)} 个特征。")
p()

p("## 一、先把「周末效应」量化成可比的数")
p()

daily = pd.Series(ds.mat.sum(0).values, index=ds.dates)
_wday = np.array([d.weekday() for d in ds.dates])
_wk = pd.DataFrame({"s": daily.values, "is_we": (_wday >= 5).astype(int)}, index=ds.dates)
_m = _wk.groupby("is_we")["s"].agg(["mean", "median", "count"])
MKT_UPLIFT = float(_m.loc[1, "mean"] / _m.loc[0, "mean"])
p(M.md(pd.DataFrame([
    {"口径": "周末日均 / 工作日日均", "值": f"{MKT_UPLIFT:.4f}"},
    {"口径": "周末中位 / 工作日中位", "值": f"{_m.loc[1, 'median'] / _m.loc[0, 'median']:.4f}"},
    {"口径": "周末天数", "值": f"{int(_m.loc[1, 'count']):,}"},
    {"口径": "工作日天数", "值": f"{int(_m.loc[0, 'count']):,}"},
]), "{:,.4f}"))
p()
p(f"→ **前提成立且量级不小**：全期周末日均是工作日的 **{MKT_UPLIFT:.2f} 倍**。")
p()

# 序列级：每条序列自己的周末抬升强度
_prof = ds.cache[ds.pos_T]["prof56"]
_wk_ratio = F.Dataset._wk_ratio(_prof)
p(f"序列级周末抬升强度（56 天剖面）分布："
  f"中位 **{np.median(_wk_ratio):.3f}**，"
  f"p10 {np.percentile(_wk_ratio, 10):.3f}、p90 {np.percentile(_wk_ratio, 90):.3f}。")
p()
p("> 即：不是「所有序列周末都涨同样多」，而是**每条序列的周末抬升强度不同**——")
p("> 建模时必须让模型能按序列区分，这正是 W2 组要解决的问题。")
p()

# ============================================================ 二、当前偏差里周末占多少
p("## 二、当前模型的偏差，有多少是周末造成的")
p()
p("> 基准模型在本脚本内自训（tweedie + BASE_FEAT + seed 42），不引用 04c 产物——")
p("> 否则 03b 与 04c 互相依赖，运行顺序成环。")
p()

ALLF = F.BASE_FEAT + F.WEEK_FEAT
_tr_pairs = ds.train_pairs()
_ev_pairs = ds.eval_pairs()
Xtr, ytr, mtr = ds.build(_tr_pairs, feats=ALLF, meta_cols=("start", "date"))
_ok = ~mtr["date"].isin(CLOSED_DAYS).values
Xtr, ytr, mtr = Xtr[_ok], ytr[_ok], mtr[_ok].reset_index(drop=True)
_vstarts = [ds.dates[q] for q in ds.start_pos[-2:]]
_vmask = mtr["start"].isin(_vstarts).values
Xev, yev, mev = ds.build(_ev_pairs, feats=ALLF, meta_cols=("date", "h", "store_nbr", "family"))

_m0 = F.fit_lgb(Xtr[:, :len(F.BASE_FEAT)][~_vmask], ytr[~_vmask],
                Xtr[:, :len(F.BASE_FEAT)][_vmask], ytr[_vmask], F.BASE_FEAT,
                objective="tweedie", seed=42)
_pred0 = np.clip(_m0.predict(Xev[:, :len(F.BASE_FEAT)]), 0, None)

det = pd.DataFrame({"date": mev["date"].values, "y": yev, "pred": _pred0})
det["is_we"] = (det["date"].dt.weekday >= 5).astype(int)
det["err"] = det["pred"] - det["y"]

_dwe = det[det.is_we == 1]
_dwd = det[det.is_we == 0]
tot_b = det.err.sum() / det.y.sum()
we_b = _dwe.err.sum() / det.y.sum()
wd_b = _dwd.err.sum() / det.y.sum()
p(M.md(pd.DataFrame([
    {"组": "全部", "组内 BIAS": f"{tot_b:+.2%}", "对总 BIAS 的贡献": f"{tot_b:+.2%}",
     "WAPE": f"{np.abs(det.err).sum() / det.y.sum():.2%}", "销量占比": "100%"},
    {"组": "周末", "组内 BIAS": f"{_dwe.err.sum() / _dwe.y.sum():+.2%}",
     "对总 BIAS 的贡献": f"{we_b:+.2%}",
     "WAPE": f"{np.abs(_dwe.err).sum() / _dwe.y.sum():.2%}",
     "销量占比": f"{_dwe.y.sum() / det.y.sum():.1%}"},
    {"组": "工作日", "组内 BIAS": f"{_dwd.err.sum() / _dwd.y.sum():+.2%}",
     "对总 BIAS 的贡献": f"{wd_b:+.2%}",
     "WAPE": f"{np.abs(_dwd.err).sum() / _dwd.y.sum():.2%}",
     "销量占比": f"{_dwd.y.sum() / det.y.sum():.1%}"},
]), "{:,.2f}"))
p()
p(f"- **周末贡献了总偏差的 {we_b / tot_b:.1%}**（{we_b:+.2%} / {tot_b:+.2%}）。")
p(f"- 工作日组内 BIAS 只有 **{_dwd.err.sum() / _dwd.y.sum():+.2%}** —— 接近零。")
p(f"- 若周末偏差归零，总 BIAS 从 {tot_b:+.2%} 降到 **{wd_b:+.2%}**。")
p()
p("→ 所以「周末让预测有偏」这个判断**在数据上成立**：偏差几乎全部集中在周末。")
p()

# ============================================================ 三、但它是结构性偏差吗
p("## 三、关键判别：这是模型的结构性偏差，还是评估窗的偶然")
p()
p("> 只看一个窗口不能下结论（03 阶段在时间特征上已经吃过一次亏）。")
p("> 把评估窗向前平移若干个 16 天窗口重算，看「周末组内 BIAS」是否稳定为正。")
p()

_cw = []
for b in (0, 1, 2, 3, 4, 6, 8, 12, 16):
    _d = F.Dataset(verbose=False, back=b)
    if any(x in CLOSED_DAYS for x in _d.ev_dates):
        continue
    _Xf, _yf, _Xv, _yv, _ = _d.fit_split()
    _m = F.fit_lgb(_Xf, _yf, _Xv, _yv, F.BASE_FEAT, objective="tweedie")
    _Xe, _ye, _me = _d.eval_set(full=True)
    _pr = np.clip(_m.predict(_Xe), 0, None)
    _d2 = pd.DataFrame({"y": _ye, "p": _pr,
                        "is_we": (_me["date"].dt.weekday >= 5).astype(int).values})
    _a, _b2 = _d2[_d2.is_we == 1], _d2[_d2.is_we == 0]
    _cw.append({
        "back": b, "评估窗": f"{_d.ev_dates[0].date()} ~ {_d.ev_dates[-1].date()}",
        "总 BIAS": (_d2.p - _d2.y).sum() / _d2.y.sum(),
        "周末 BIAS": (_a.p - _a.y).sum() / _a.y.sum(),
        "工作日 BIAS": (_b2.p - _b2.y).sum() / _b2.y.sum(),
        "周末 WAPE": np.abs(_a.p - _a.y).sum() / _a.y.sum(),
        "工作日 WAPE": np.abs(_b2.p - _b2.y).sum() / _b2.y.sum(),
        "真实周末倍率": _a.y.mean() / _b2.y.mean(),
        "预测周末倍率": _a.p.mean() / _b2.p.mean(),
    })
    print(f"  back={b:2d} {_cw[-1]['评估窗']} 周末BIAS={_cw[-1]['周末 BIAS']:+.2%}")
    del _d, _Xf, _yf, _Xv, _yv, _Xe

CW = pd.DataFrame(_cw)
_show = CW.copy()
for c in ("总 BIAS", "周末 BIAS", "工作日 BIAS", "周末 WAPE", "工作日 WAPE"):
    _show[c] = (_show[c] * 100).round(2).map(lambda v: f"{v:+.2f}%")
_show["真实周末倍率"] = _show["真实周末倍率"].round(3)
_show["预测周末倍率"] = _show["预测周末倍率"].round(3)
p(M.md(_show, "{:,.2f}"))
p()
_n_we_pos = int((CW["周末 BIAS"] > 0).sum())
p(f"- **周末 BIAS 为正的窗口只有 {_n_we_pos}/{len(CW)} 个**，中位 "
  f"**{CW['周末 BIAS'].median():+.2%}** —— 若周末高估是模型的结构性偏差，应当稳定为正。")
p(f"- 工作日 BIAS 为正的窗口 {int((CW['工作日 BIAS'] > 0).sum())}/{len(CW)}，中位 "
  f"{CW['工作日 BIAS'].median():+.2%}。")
p(f"- 默认窗口（back=0）的周末 BIAS {CW.iloc[0]['周末 BIAS']:+.2%} 是**离群值**，"
  f"不是常态：全组周末 BIAS 的中位是 {CW['周末 BIAS'].median():+.2%}，"
  f"最好 {CW['周末 BIAS'].min():+.2%}、最差 {CW['周末 BIAS'].max():+.2%}。")
p()

# 为什么默认窗这么高？该窗的周末倍率本身落在历史低位
_iso = pd.DataFrame({"s": daily.values, "is_we": (_wday >= 5).astype(int)}, index=ds.dates)
_iso["k"] = _iso.index.isocalendar().year.astype(int) * 100 + _iso.index.isocalendar().week.astype(int)
_u = _iso.groupby("k").apply(
    lambda x: pd.Series({"we": x.loc[x.is_we == 1, "s"].mean(),
                          "wd": x.loc[x.is_we == 0, "s"].mean(),
                          "n_we": (x.is_we == 1).sum(), "n_wd": (x.is_we == 0).sum()}),
    include_groups=False).dropna()
_u = _u[(_u.n_we >= 2) & (_u.n_wd >= 3)]
_u["uplift"] = _u["we"] / _u["wd"]
_ev_uplift = _u.tail(2)["uplift"]
_q = [float((_u["uplift"] < v).mean()) for v in _ev_uplift]
p(f"**原因找到了**：默认评估窗那两周，市场层面的周末倍率是 "
  f"{_ev_uplift.iloc[0]:.3f} 与 {_ev_uplift.iloc[1]:.3f}，"
  f"在全部 {len(_u)} 个历史周里分别只排到 **{_q[0]:.1%}** 与 **{_q[1]:.1%}** 分位"
  f"（历史中位 {_u['uplift'].median():.3f}）。")
p()
p("> 也就是说：这两周的周末是真的特别弱，而模型是按历史常态（周末 ×1.4 左右）去预测的。")
p("> **这是外生漂移，不是模型没学会周末。** 任何特征都修不了一个「本期周末本来就弱」的事实。")
p()

# 落盘倍率分布：07b / 文档 / 契约引用「历史 4~5% 分位」时必须从这里取，不许手抄
pd.DataFrame([
    {"项": "全期周末日均/工作日日均", "值": float(MKT_UPLIFT)},
    {"项": "历史周数（有效）", "值": float(len(_u))},
    {"项": "历史周末倍率中位", "值": float(_u["uplift"].median())},
    {"项": "历史周末倍率 p10", "值": float(_u["uplift"].quantile(0.10))},
    {"项": "历史周末倍率 p90", "值": float(_u["uplift"].quantile(0.90))},
    {"项": "默认窗第 1 周倍率", "值": float(_ev_uplift.iloc[0])},
    {"项": "默认窗第 2 周倍率", "值": float(_ev_uplift.iloc[1])},
    {"项": "默认窗第 1 周分位", "值": float(_q[0])},
    {"项": "默认窗第 2 周分位", "值": float(_q[1])},
]).to_csv(OUT / "03b_周末倍率分位.csv", index=False, encoding="utf-8-sig")
p("**但这不等于特征无用。** 真正可改进的是另外两件事：")
p()
p(f"1. **周末的预测精度**：周末 WAPE {CW.iloc[0]['周末 WAPE']:.2%} vs 工作日 "
  f"{CW.iloc[0]['工作日 WAPE']:.2%}，差 {(CW.iloc[0]['周末 WAPE'] - CW.iloc[0]['工作日 WAPE']) * 100:.1f} 个百分点。"
  "这跨窗口普遍存在，是特征能攻的方向。")
p("2. **重复计入**：`mean28` 是含周末的混合水平，`prof_wd` 是周末专属水平，"
  "两者同时给模型，周末抬升被算了两次 —— 见 §四。")
p()

# ============================================================ 四、特征消融
if "--dry" in sys.argv:
    print("\n".join(buf))
    sys.exit(0)

p("## 四、W 组特征消融：内验集选型，2σ 判据")
p()
p("> 固定 tweedie 目标函数（04c 选定），每组跑 **3 个随机种子**（42 / 2024 / 7），")
p("> 用内验集（训练起点最后 2 个 × 16 天）的均值与 σ 比较。")
p("> **两组之间的差距必须超出 2σ 才算真改善**；评估窗数字只作展示，不参与选型。")
p()


def shape_factors(dset, pairs):
    """每个样本行的星期几形状因子 s = prof[目标星期几] / prof 的周均。

    prof 来自起点及之前 → 特征时点按 T 截断。裁剪到 [0.2, 3.0] 防止整周零销量时除零放大。
    返回长度与 build() 的行序一致（pair 优先、序列次之）。
    """
    out = []
    for pp, hh in pairs:
        d = dset.dates[pp + hh]
        c = dset.cache[pp]
        s = c["prof"][:, int(d.weekday())] / np.maximum(c["prof_mean"], 1e-6)
        out.append(np.clip(s, 0.2, 3.0))
    return np.concatenate(out)


SCHEMES = [
    ("W0 基准", F.BASE_FEAT, "none", "现有基础集"),
    ("W1 +星期几哑变量", F.BASE_FEAT + F.W1_DUMMY, "none", "weekday 是序数，树只能切阈值"),
    ("W2 +水平形状解耦", F.BASE_FEAT + F.W2_SHAPE, "none", "剥离周末抬升，拆成水平 × 倍率"),
    ("W3 +假日链", F.BASE_FEAT + F.W3_HOLIDAY, "none", "假日落周末 / 移位到工作日"),
    ("W4 +全部 W 组", F.BASE_FEAT + F.WEEK_FEAT, "none", "三块一起"),
    ("W5 去季节化目标", F.BASE_FEAT, "deseason", "先学去季节水平，再乘回星期几形状"),
    ("W6 W 组 + 去季节化", F.BASE_FEAT + F.WEEK_FEAT, "deseason", "两者叠加"),
]

S_tr = shape_factors(ds, _tr_pairs)[_ok]
S_ev = shape_factors(ds, _ev_pairs)
_iswe_va = (mtr[_vmask]["date"].dt.weekday >= 5).values
_iswe_ev = (mev["date"].dt.weekday >= 5).values

res, preds = [], {}
for name, feats, mode, note in SCHEMES:
    idx = [ALLF.index(c) for c in feats]
    Xf, Xv, Xe = Xtr[:, idx], Xtr[_vmask][:, idx], Xev[:, idx]
    yf, yv = ytr, ytr[_vmask]
    if mode == "deseason":
        Sf, Sv = S_tr, S_tr[_vmask]
        yf, yv = yf / Sf, yv / Sv
    va, vv = [], []
    for sd in SEEDS:
        m = F.fit_lgb(Xf[~_vmask], yf[~_vmask], Xv, yv, feats, objective="tweedie", seed=sd)
        _pv = np.clip(m.predict(Xv), 0, None)
        if mode == "deseason":
            _pv = _pv * Sv
        va.append(M.wape(ytr[_vmask], _pv))
        vv.append(float(np.abs(_pv[_iswe_va] - ytr[_vmask][_iswe_va]).sum()
                        / max(ytr[_vmask][_iswe_va].sum(), 1e-9)))
        if sd == 42:
            _pe = np.clip(m.predict(Xe), 0, None)
            if mode == "deseason":
                _pe = _pe * S_ev
    preds[name] = _pe
    _err = _pe - yev
    res.append({
        "方案": name, "特征数": len(feats), "模式": mode,
        "内验WAPE": float(np.mean(va)), "内验σ": float(np.std(va, ddof=1)),
        "内验周末WAPE": float(np.mean(vv)),
        "评估WAPE": float(np.abs(_err).sum() / yev.sum()),
        "评估BIAS": float(_err.sum() / yev.sum()),
        "评估周末BIAS": float(_err[_iswe_ev].sum() / yev[_iswe_ev].sum()),
        "评估周末WAPE": float(np.abs(_err[_iswe_ev]).sum() / yev[_iswe_ev].sum()),
        "说明": note,
    })
    print(f"  {name:20s} 内验 {res[-1]['内验WAPE']:.4%} ±{res[-1]['内验σ'] * 100:.3f}pp  "
          f"评估 {res[-1]['评估WAPE']:.4%}")

R = pd.DataFrame(res)
base_w, base_s = R.iloc[0]["内验WAPE"], R.iloc[0]["内验σ"]
_show = R.copy()
_show["内验WAPE"] = (_show["内验WAPE"] * 100).round(3).map(lambda v: f"{v:.3f}%")
_show["内验σ"] = (_show["内验σ"] * 100).round(3).map(lambda v: f"±{v:.3f}pp")
_show["内验周末WAPE"] = (_show["内验周末WAPE"] * 100).round(2).map(lambda v: f"{v:.2f}%")
for c in ("评估WAPE", "评估BIAS", "评估周末BIAS", "评估周末WAPE"):
    _show[c] = (_show[c] * 100).round(2).map(lambda v: f"{v:+.2f}%" if "BIAS" in c else f"{v:.2f}%")
_show["内验 WAPE 变化"] = (R["内验WAPE"] - base_w).map(lambda v: f"{v * 100:+.3f}pp")
_show["2σ 门槛"] = (2 * np.hypot(R["内验σ"], base_s)).map(lambda v: f"{v * 100:.3f}pp")
p(M.md(_show[["方案", "特征数", "内验WAPE", "内验σ", "内验 WAPE 变化", "2σ 门槛",
              "内验周末WAPE", "评估WAPE", "评估BIAS", "评估周末WAPE", "评估周末BIAS"]], "{:,.2f}"))
p()

passed = []
for _, r in R.iterrows():
    if r["方案"] == "W0 基准":
        continue
    gap = (r["内验WAPE"] - base_w) * 100
    thr = 2 * np.hypot(r["内验σ"], base_s) * 100
    ok = gap < -thr
    passed.append((r["方案"], gap, thr, ok))
    p(f"- {r['方案']}：内验差值 **{gap:+.3f}pp**，2σ 门槛 **{thr:.3f}pp** → "
      + ("**超出噪声**" if ok else "在噪声内，不能断言有效"))
p()
BEST = next((x[0] for x in passed if x[3]), None)
if BEST:
    p(f"**单窗筛选结果：{BEST} 通过 2σ 判据，作为候选进入跨窗口复核。**")
    p()
    p("> ⚠️ **这只是单窗结论，不能直接采纳。** 2σ 门槛本身是单窗判据，"
      "过线不等于站得住——03 阶段的时间特征就是在这个地方被自己推翻的"
      "（单窗看着好，九窗口平均归零，见 `out/06c_滚动窗口稳健性.md`）。"
      "本阶段的候选最终是否采纳，以阶段 6d 的九窗口复核为准，见 "
      "`out/06d_周内异质性九窗口.md`。")
else:
    p("**结论：W 组全部落在噪声内 → 不采纳。**")
p()

# 周末 WAPE 是否改善（即便总 WAPE 没过判据，周末精度是本阶段的目标口径）
_show2 = R[["方案", "内验周末WAPE", "评估周末WAPE", "评估周末BIAS"]].copy()
_show2["内验周末WAPE"] = (_show2["内验周末WAPE"] * 100).round(2).map(lambda v: f"{v:.2f}%")
_show2["评估周末WAPE"] = (_show2["评估周末WAPE"] * 100).round(2).map(lambda v: f"{v:.2f}%")
_show2["评估周末BIAS"] = (_show2["评估周末BIAS"] * 100).round(2).map(lambda v: f"{v:+.2f}%")
p("### 周末口径的单独看（这是本阶段的目标口径）")
p()
p(M.md(_show2, "{:,.2f}"))
p()

# 重要性
if BEST:
    _feats = next(s[1] for s in SCHEMES if s[0] == BEST)
    _mode = next(s[2] for s in SCHEMES if s[0] == BEST)
    _idx = [ALLF.index(c) for c in _feats]
    _yf2 = ytr / S_tr if _mode == "deseason" else ytr
    _yv2 = (ytr[_vmask] / S_tr[_vmask]) if _mode == "deseason" else ytr[_vmask]
    _m = F.fit_lgb(Xtr[:, idx][~_vmask], _yf2[~_vmask], Xtr[:, idx][_vmask], _yv2,
                   _feats, objective="tweedie", seed=42)
    _imp = pd.DataFrame({"特征": _feats, "gain": _m.feature_importance("gain")})
    _imp["占比"] = _imp["gain"] / _imp["gain"].sum()
    _wk = _imp[_imp["特征"].isin(F.WEEK_FEAT)]
    p(f"### W 组特征的重要性（gain 占比，方案 {BEST}）")
    p()
    _w = _wk.copy()
    _w["占比"] = (_w["占比"] * 100).round(2).map(lambda v: f"{v:.2f}%")
    p(M.md(_w.sort_values("gain", ascending=False)[["特征", "占比"]], "{:,.2f}"))
    p()
    p(f"- W 组 {len(_wk)} 个特征合计占 gain 的 **{_wk['占比'].sum():.1%}**。")
    p()

# ============================================================ 五、结论
p("## 五、结论")
p()
p("| 问题 | 实测结论 |")
p("|---|---|")
p(f"| 周末量是不是真的比工作日大 | **是**。全期周末日均是工作日的 {MKT_UPLIFT:.2f} 倍；"
  f"但**每条序列的抬升强度不同**（序列级中位 {np.median(_wk_ratio):.3f}、p10 {np.percentile(_wk_ratio, 10):.3f}）|")
p(f"| 周末是不是当前偏差的主因 | **是**。总 BIAS {tot_b:+.2%} 里周末贡献 {we_b / tot_b:.1%}，"
  f"工作日组内 BIAS 仅 {_dwd.err.sum() / _dwd.y.sum():+.2%} |")
p(f"| 是模型的结构性偏差吗 | **不是**。{len(CW)} 个滚动窗口里周末 BIAS 仅 {_n_we_pos}/{len(CW)} 为正、"
  f"中位 {CW['周末 BIAS'].median():+.2%}；默认窗的 {CW.iloc[0]['周末 BIAS']:+.2%} 是离群值，"
  f"因为该窗两周的周末倍率落在历史 {_q[0]:.0%}~{_q[1]:.0%} 分位 |")
p("| 特征能改进什么 | 周末的**预测精度**（周末 WAPE 比工作日高 "
  f"{(CW.iloc[0]['周末 WAPE'] - CW.iloc[0]['工作日 WAPE']) * 100:.1f}pp，跨窗口普遍），"
  "以及消除**周末抬升的重复计入**（混合水平 mean28 与周末专属水平 prof_wd 同时进模型）|")
p(f"| W 组是否采纳 | **单窗筛出候选 {BEST}**，但 2σ 是单窗判据；"
  "**九窗口复核后不采纳**——胜出窗口数未达预注册门槛，"
  "具体数字与审计过程见 `out/06d_周内异质性九窗口.md` 与 `out/06e_窗口集合审计.md`"
  "（本阶段不复制下游数字，避免口径二次维护）|")
p()
p("> 口径提醒：**「周末比工作日量大」是真的，「所以周末预测会偏」在默认评估窗上也是真的，")
p("> 但两者的因果链不是「特征没建够」**。默认窗的周末高估主要来自该窗周末本身偏弱（外生漂移），")
p("> 特征改不了这件事；特征能改的是周末的预测精度与偏差的重复计入。")
p()
p("> 方法上的意义：**先做归因，再选特征。** 如果跳过 §三 直接加周内特征，")
p("> 很可能在默认窗上看到一个漂亮的改善，然后把它写进结论 —— 这正是 03 阶段在时间特征上")
p("> 已经犯过一次并自己推翻的错误。")

R.to_csv(OUT / "03b_周内异质性消融.csv", index=False, encoding="utf-8-sig")
CW.to_csv(OUT / "03b_周末跨窗口诊断.csv", index=False, encoding="utf-8-sig")
pd.DataFrame({"date": mev["date"].values, "y": yev, **preds}).to_csv(
    OUT / "03b_各组预测明细.csv", index=False, encoding="utf-8-sig")
(OUT / "03b_周内异质性特征.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
print(f"\n[OK] {OUT / '03b_周内异质性特征.md'}")
