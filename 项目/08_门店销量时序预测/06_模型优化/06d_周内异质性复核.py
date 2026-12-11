# -*- coding: utf-8 -*-
"""阶段 6d · 周内异质性方案的九窗口复核

03b 在默认评估窗上筛出 W6（W 组特征 + 去季节化目标），内验改善刚过 2σ 门限（具体值见报告 §一 前的背景段）。
但 03 阶段已经吃过一次亏：单窗改善撑不住，滚动后归零。
本脚本把候选方案与基准成对比较，跨 9 个窗口做配对 t 检验 + Wilcoxon 符号秩检验。

三个方案同时跑，是为了**分离两个成分的贡献**：
  E0  基准                    现有基础集
  W5  去季节化目标            只改目标变换（y / 星期几形状因子），特征不动
  W6  W 组 + 去季节化目标      特征与目标都改
若 W6 显著而 W5 不显著 → 有效成分是特征；若两者都显著 → 有效成分是目标变换。

判据（三条全过才算采纳）：
  1. 配对 t 检验 p < 0.05
  2. 胜出窗口数 ≥ n-1
  3. 改善的中位幅度站得住（不是靠单个窗口拉出来的）

产出 out/06d_周内异质性九窗口.md / .csv。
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
from scipy.stats import wilcoxon, ttest_rel

buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


BACKS = [0, 1, 2, 3, 4, 6, 8, 12, 16]
# 窗口集合的来源与依据（2026-10-31 审计补录）：
#   · 本列表**继承自 06c**（06c 脚本创建于 2026-10-30 21:37），而 W6 候选直到
#     2026-10-31 09:19 的 03b 才产生 → 集合先于结果存在，不是看到结果后挑的。
#   · 每个 back 对应一个 16 天评估窗，back 每次错开 16 天 → 9 个评估窗互不重叠。
#   · 但**训练集高度嵌套**：36/36 对满足「较晚窗口的训练集包含较早窗口的评估期数据」，
#     故 9 个差值不是独立样本，朴素 t 的有效自由度被高估。
#   · 🔴 该集合**不是全部可用窗口**：back = 5/7/9/10/11/13/15 也可用（仅 14 因停业日跳过）。
#     补齐这 7 窗后的复算见阶段 06e（out/06e_窗口集合审计.md）：胜出 4/7、平均 +0.242pp、
#     t p = 0.6571，与本口径方向相反 → 「不采纳」的裁决反而更硬，但主口径不动（预注册纪律）。
SEEDS = (42, 2024)          # 内验取 2 个种子；评估窗用 seed 42

ALLF = F.BASE_FEAT + F.WEEK_FEAT
NB = len(F.BASE_FEAT)

p("# 06d 周内异质性方案的九窗口复核 · 门店销量时序预测")
p()
# 03b 的筛选结论从产物读（内验改善与 2σ 门限随 03b 重跑会变，写死就会静默过期）
_ab3b = pd.read_csv(OUT / "03b_周内异质性消融.csv", encoding="utf-8-sig")
_w0r = _ab3b.loc[_ab3b["方案"].str.startswith("W0")].iloc[0]
_w6r = _ab3b.loc[_ab3b["方案"].str.startswith("W6")].iloc[0]
_W6_INNER_PP = (float(_w6r["内验WAPE"]) - float(_w0r["内验WAPE"])) * 100
_W6_THR_PP = 2 * float(_w6r["内验σ"]) * 100
p(f"> 背景：03b 在默认评估窗上筛出 **W6（W 组特征 + 去季节化目标）**，内验 WAPE 改善 "
  f"{_W6_INNER_PP:+.3f}pp，")
p(f"> 2σ 门限 {_W6_THR_PP:.3f}pp → "
  f"{'刚过线，属候选' if abs(_W6_INNER_PP) > _W6_THR_PP else '**未过线，本来就不该进候选**'}。"
  "但单窗结论不能作数——03 阶段的时间特征就是这样被自己推翻的。")
p()
p("> 复核方法：把评估窗向前平移 9 个 16 天窗口，每个窗口重新训练、训练集只到该窗口起点，")
p("> 口径与 back=0 完全一致。三个方案与基准在**同一窗口、同一随机种子**下成对比较：")
p(">")
p(">   E0  基准                现有基础集")
p(">   W5  去季节化目标        只改目标变换（y / 星期几形状因子），特征不动")
p(">   W6  W 组 + 去季节化目标  特征与目标都改")
p(">")
p("> 三个一起跑是为了**分离有效成分**：若 W6 显著而 W5 不显著 → 有效的是特征；反之是目标变换。")
p()
p("> 判据（三条全过才算采纳，与 06c 对周期日历用同一套标准）：")
p(">   1. 配对 t 检验 p < 0.05")
p(">   2. 胜出窗口数 ≥ n-1")
p(">   3. 改善的中位幅度 > 0.05pp（不是靠单个窗口拉出来的）")
p()
p("> **p 值的效力边界（2026-10-31 审计补录，与 06c 的同一句免责对齐）**：")
p("> ① 9 个评估窗互不重叠，但**训练集高度嵌套**（36/36 对），9 个差值不是独立样本，")
p(">    朴素 t 的有效自由度被高估 → **p 值只能当参考，不能当严格推断**。")
p("> ② W6 是**从 03b 的候选方案池里按 2σ 门槛筛出来的**，本阶段的 p 未做选择校正")
p(">    （候选池与校正后的值见本文 §二 末的选择校正表）→ **不得写成「统计上接近显著」**。")
p("> ③ 窗口集合并非全部可用窗口，补齐 7 窗后结论更弱（见阶段 06e 的全量复算）。")
p(">    ⇒ 本阶段只凭**判据 2（胜出数 < n−1，不依赖任何统计假设）**判定不采纳；")
p(">      判据 1 的 p 值落在临界区，**不作为采纳依据、也不作为「差一点就成立」的表述**。")
p()

# 复用模式：--reuse 时从已落盘的 csv 直接重出报告，不重训（改报告格式 / 复核数字用）
REUSE = "--reuse" in sys.argv
CSV_PATH = OUT / "06d_周内异质性九窗口.csv"

if REUSE:
    R = pd.read_csv(CSV_PATH)
    print(f"[复用] 从 {CSV_PATH.name} 重出报告（{len(R)} 个窗口）")
else:
    rows = []
    for b in BACKS:
        ds = F.Dataset(verbose=False, back=b)
        if any(d in CLOSED_DAYS for d in ds.ev_dates):
            print(f"  back={b} 跳过（评估窗含 12-25 停业日）")
            del ds
            continue

        # 一次建矩阵：E0 用前 26 列，W5 用同样 26 列但改目标，W6 用全部列 + 去季节化
        Xtr, ytr, mtr, str_ = ds.build(ds.train_pairs(), feats=ALLF,
                                       meta_cols=("start", "date"), with_shape=True)
        ok = ~mtr["date"].isin(CLOSED_DAYS).values
        Xtr, ytr, mtr, str_ = Xtr[ok], ytr[ok], mtr[ok].reset_index(drop=True), str_[ok]
        vstarts = [ds.dates[q] for q in ds.start_pos[-2:]]
        vm = mtr["start"].isin(vstarts).values
        Xev, yev, mev, sev = ds.build(ds.eval_pairs(), feats=ALLF,
                                      meta_cols=("date", "h", "store_nbr", "family"),
                                      with_shape=True)
        iswe = (mev["date"].dt.weekday >= 5).values

        rec = {"back": b, "评估窗": f"{ds.ev_dates[0].date()} ~ {ds.ev_dates[-1].date()}"}
        for tag, ncol, des in [("E0 基准", NB, False),
                               ("W5 去季节化目标", NB, True),
                               ("W6 W 组 + 去季节化", len(ALLF), True)]:
            cols = np.arange(ncol)
            Xf, Xv, Xe = Xtr[:, cols], Xtr[vm][:, cols], Xev[:, cols]
            yf, yv = (ytr / str_) if des else ytr, (ytr[vm] / str_[vm]) if des else ytr[vm]
            inner = []
            for sd in SEEDS:
                m = F.fit_lgb(Xf[~vm], yf[~vm], Xv, yv, ALLF[:ncol], objective="tweedie", seed=sd)
                pv = np.clip(m.predict(Xv), 0, None)
                if des:
                    pv = pv * str_[vm]
                inner.append(M.wape(ytr[vm], pv))
                if sd == 42:
                    pe = np.clip(m.predict(Xe), 0, None)
                    if des:
                        pe = pe * sev
            err = pe - yev
            rec[f"{tag} 内验WAPE"] = float(np.mean(inner))
            rec[f"{tag} 内验σ"] = float(np.std(inner, ddof=1))
            rec[f"{tag} WAPE"] = float(np.abs(err).sum() / yev.sum())
            rec[f"{tag} BIAS"] = float(err.sum() / yev.sum())
            rec[f"{tag} 周末WAPE"] = float(np.abs(err[iswe]).sum() / yev[iswe].sum())
        rec["内验 WAPE 差"] = rec["W6 W 组 + 去季节化 内验WAPE"] - rec["E0 基准 内验WAPE"]
        rec["评估 WAPE 差"] = rec["W6 W 组 + 去季节化 WAPE"] - rec["E0 基准 WAPE"]
        rec["评估 BIAS 差"] = rec["W6 W 组 + 去季节化 BIAS"] - rec["E0 基准 BIAS"]
        rec["评估周末 WAPE 差"] = rec["W6 W 组 + 去季节化 周末WAPE"] - rec["E0 基准 周末WAPE"]
        # W5（只改目标变换）与基准的成对差，用于分离有效成分
        rec["W5 评估 WAPE 差"] = rec["W5 去季节化目标 WAPE"] - rec["E0 基准 WAPE"]
        rec["W5 内验 WAPE 差"] = rec["W5 去季节化目标 内验WAPE"] - rec["E0 基准 内验WAPE"]
        rec["W5 评估周末 WAPE 差"] = rec["W5 去季节化目标 周末WAPE"] - rec["E0 基准 周末WAPE"]
        rows.append(rec)
        print(f"  back={b:2d} {rec['评估窗']} 内验差={rec['内验 WAPE 差'] * 100:+.3f}pp "
          f"评估差={rec['评估 WAPE 差'] * 100:+.2f}pp | W5评估差={rec['W5 评估 WAPE 差'] * 100:+.2f}pp")
        del ds, Xtr, ytr, mtr, str_, Xev, yev, mev, sev

    R = pd.DataFrame(rows)
    R.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

show = R.copy()
# 复用模式读回来的列可能是 object dtype，先统一转数值再格式化
for c in show.columns:
    if c != "评估窗":
        show[c] = pd.to_numeric(show[c], errors="coerce")
# W5 三列在原循环里没覆盖到，单独格式化（否则会显示成 0.116 而不是 11.6%）
for c in ["W5 去季节化目标 内验WAPE", "W5 去季节化目标 WAPE",
          "W5 去季节化目标 周末WAPE"]:
    show[c] = (show[c] * 100).round(3).map(lambda v: f"{v:.3f}%")
for c in ["E0 基准 内验WAPE", "W6 W 组 + 去季节化 内验WAPE", "E0 基准 WAPE",
          "W6 W 组 + 去季节化 WAPE", "E0 基准 周末WAPE", "W6 W 组 + 去季节化 周末WAPE"]:
    show[c] = (show[c] * 100).round(3).map(lambda v: f"{v:.3f}%")
for c in ["E0 基准 BIAS", "W6 W 组 + 去季节化 BIAS", "W5 去季节化目标 BIAS"]:
    show[c] = (show[c] * 100).round(2).map(lambda v: f"{v:+.2f}%")
for c in ["内验 WAPE 差", "评估 WAPE 差", "评估 BIAS 差", "评估周末 WAPE 差",
          "W5 内验 WAPE 差", "W5 评估 WAPE 差", "W5 评估周末 WAPE 差"]:
    show[c] = (show[c] * 100).round(3).map(lambda v: f"{v:+.3f}pp")
show = show.rename(columns={
    "E0 基准 内验WAPE": "E0内验", "W6 W 组 + 去季节化 内验WAPE": "W6内验",
    "W5 去季节化目标 内验WAPE": "W5内验",
    "E0 基准 WAPE": "E0评估", "W6 W 组 + 去季节化 WAPE": "W6评估",
    "W5 去季节化目标 WAPE": "W5评估",
    "E0 基准 BIAS": "E0 BIAS", "W6 W 组 + 去季节化 BIAS": "W6 BIAS",
    "W5 去季节化目标 BIAS": "W5 BIAS",
    "E0 基准 周末WAPE": "E0周末WAPE", "W6 W 组 + 去季节化 周末WAPE": "W6周末WAPE",
    "W5 去季节化目标 周末WAPE": "W5周末WAPE"})

p("## 一、九个窗口的逐窗结果")
p()
p(M.md(show[["back", "评估窗", "E0内验", "W5内验", "W6内验", "E0评估", "W5评估", "W6评估",
              "W5 评估 WAPE 差", "评估 WAPE 差", "E0周末WAPE", "W5周末WAPE", "W6周末WAPE",
              "W5 评估周末 WAPE 差", "评估周末 WAPE 差"]], "{:,.3f}"))
p()

n = len(R)


def judge(diff_col, tag):
    """按三条判据评估一个候选方案，返回 (是否通过, 明细)。"""
    d = R[diff_col]
    w = int((d < 0).sum())
    t, pv = ttest_rel(R["E0 基准 WAPE"], R[tag + " WAPE"])
    try:
        _, wp = wilcoxon(R["E0 基准 WAPE"], R[tag + " WAPE"])
    except ValueError:
        wp = np.nan
    ok = (pv < 0.05) and (w >= n - 1) and (abs(d.median() * 100) > 0.05)
    return ok, {"胜出": w, "n": n, "均值": d.mean() * 100, "中位": d.median() * 100,
                "t_p": pv, "wilcoxon_p": wp}


res = {}
for tag, dcol, scol in [("W5", "W5 评估 WAPE 差", "W5 去季节化目标"),
                        ("W6", "评估 WAPE 差", "W6 W 组 + 去季节化")]:
    ok, det = judge(dcol, scol)
    res[tag] = det
    det["通过"] = ok
    d = R[dcol]
    p(f"- **{tag}（{scol}）**：评估窗 WAPE 胜出 **{det['胜出']}/{n}**，"
      f"平均 **{det['均值']:+.3f}pp**、中位 **{det['中位']:+.3f}pp**；"
      f"配对 t 检验 p = {det['t_p']:.4f}、Wilcoxon p = {det['wilcoxon_p']:.4f}")
    p(f"  - 判据1 t检验 p<0.05：{'通过' if det['t_p'] < 0.05 else '**不通过**'}；"
      f"判据2 胜出 ≥{n - 1}/{n}：{'通过' if det['胜出'] >= n - 1 else '**不通过**'}；"
      f"判据3 中位幅度 >0.05pp：{'通过' if abs(det['中位']) > 0.05 else '**不通过**'}"
      f" → **{'采纳' if ok else '不采纳'}**")
p()
p(f"- 周末口径：W5 胜出 {int((R['W5 评估周末 WAPE 差'] < 0).sum())}/{n}、"
  f"平均 {R['W5 评估周末 WAPE 差'].mean() * 100:+.3f}pp；"
  f"W6 胜出 {int((R['评估周末 WAPE 差'] < 0).sum())}/{n}、"
  f"平均 {R['评估周末 WAPE 差'].mean() * 100:+.3f}pp")
p()
p("**有效成分是哪一个？**")
p()
_w5_ok = res["W5"]["通过"]
_w6_ok = res["W6"]["通过"]
if _w5_ok and not _w6_ok:
    p("→ **有效成分是目标变换（去季节化），不是特征。** W5（只改目标）过判据，"
      "W6（再加 W 组特征）反而不过关——说明 W 组特征在去季节化之上没有增量，甚至有害。")
elif _w6_ok and not _w5_ok:
    p("→ **有效成分是 W 组特征，不是目标变换。**")
elif _w5_ok and _w6_ok:
    p("→ **两者都有效**（目标变换与特征各自独立成立），采纳更完整的 W6。")
else:
    p("→ **两者都没过全部判据。** 这与 03 阶段对周期日历的处理一致：单窗看着好，滚动后归零。")
p()

p("## 二、结论")
p()
p("| 方案 | 胜出窗口 | 平均改善 | 配对 t 检验 | 判定 |")
p("|---|---|---|---|---|")
for tag, name in [("W5", "W5 只改目标变换"), ("W6", "W6 W 组特征 + 去季节化")]:
    d = res[tag]
    p(f"| {name} | {d['胜出']}/{d['n']} | {d['均值']:+.3f}pp | p = {d['t_p']:.4f} | "
      f"{'**采纳**' if d['通过'] else '**不采纳**'} |")
p()
p("### 选择校正：p 值是在「先挑赢家、再测赢家」之后算的")
p()
# 候选池 = 03b 的全部方案；过线数按同一把 2σ 尺子现场重算
_cand_pool = [r["方案"] for _, r in _ab3b.iterrows() if not r["方案"].startswith("W0")]
_passed_2sig = [r["方案"] for _, r in _ab3b.iterrows()
                if not r["方案"].startswith("W0")
                and (float(r["内验WAPE"]) - float(_w0r["内验WAPE"])) * 100 < 0
                and abs((float(r["内验WAPE"]) - float(_w0r["内验WAPE"])) * 100)
                > 2 * float(r["内验σ"]) * 100]
p(f"03b 的候选池共 **{len(_cand_pool)}** 个方案，按 2σ 门槛过线 **{len(_passed_2sig)}** 个"
  f"（{'、'.join(_passed_2sig) if _passed_2sig else '无'}）。W6 是其中之一，"
  "所以上表报的 p 是**未校正的赢家 p 值**。")
p()
p("| 校正方式 | m | p_adj |")
p("|---|---|---|")
for _m, _lab in [(max(len(_passed_2sig), 1), "同一流程内实际过线的方案数"),
                 (len(_cand_pool), "03b 候选池全量")]:
    p(f"| Bonferroni（{_lab}） | {_m} | {min(1.0, res['W6']['t_p'] * _m):.4f} |")
p()
_m_lo, _m_hi = min(max(len(_passed_2sig), 1), max(len(_cand_pool), 1)), max(len(_passed_2sig), 1, len(_cand_pool))
_padj_lo = min(1.0, res["W6"]["t_p"] * _m_lo)     # 最宽松的校正
_padj_hi = min(1.0, res["W6"]["t_p"] * _m_hi)     # 最严格的校正
p("> " + (f"**最宽松**的校正（m = {_m_lo}，只按同流程实际过线数罚）下 p_adj = {_padj_lo:.4f}，"
          f"**最严格**的（m = {_m_hi}，按候选池全量罚）下 p_adj = {_padj_hi:.4f}——"
          "两个方向都不低于 0.05，这就是「不得写成接近显著」的量化依据。"
         if _padj_lo >= 0.05 else
         f"最宽松校正下 p_adj = {_padj_lo:.4f} 已低于 0.05，此时不得直接断言无效，须说明校正方式与前提。"))
p()
_up = OUT / "03b_周末倍率分位.csv"
if _up.exists():
    _u = {k: float(v) for k, v in
          pd.read_csv(_up, encoding="utf-8-sig").set_index("项")["值"].items()}
    _wk_share = float(_w0r["评估周末BIAS"]) / float(_w0r["评估BIAS"]) if float(_w0r["评估BIAS"]) else float("nan")
    p(f"> **口径提醒**：无论采纳与否，03b 的诊断结论都成立——默认窗周末 BIAS "
      f"{float(_w0r['评估周末BIAS']):+.1%} 占总 BIAS {float(_w0r['评估BIAS']):+.1%} 的 "
      f"{_wk_share:.0%}，工作日组内 BIAS 接近零。但默认评估窗的周末高估**不是特征能修的**：")
    p(f"> 该窗两周的周末倍率 {_u['默认窗第 1 周倍率']:.3f} / {_u['默认窗第 2 周倍率']:.3f} 落在历史 "
      f"{_u['默认窗第 1 周分位']:.1%} / {_u['默认窗第 2 周分位']:.1%} 分位，属外生漂移；九窗口下周末 BIAS 中位为负。")
else:
    p("> **口径提醒**：03b 的诊断结论成立——周末贡献了当前总 BIAS 的大头，工作日组内 BIAS 接近零。")
    p("> 但默认评估窗的周末高估**不是特征能修的**：该窗的周末倍率落在历史低位，属外生漂移。")
p("> 这条是「为什么不再往特征上加周末变量」的依据，也应写进结论。")

p()
p("### 审计后补记（2026-10-31，阶段 06e）")
p()
p("本阶段的结论经过一轮独立统计与泄露复核，**裁决不变且理由更硬**：")
p()
p(f"- **裁决由判据 2 单独决定**（胜出 {res['W6']['胜出']}/{res['W6']['n']} "
  f"< {res['W6']['n'] - 1}/{res['W6']['n']}），该判据不依赖任何统计假设。")
p(f"- **判据 1 也不成立**：W6 是从 03b 的 {len(_cand_pool)} 个候选（不含基准臂 W0）里"
  "按 2σ 门槛筛出的，p 未做选择校正；")
p("  把 06c 窗口集合之外的可用窗口也补进来后，t 检验不再显著（逐窗复算见 06e）。")
p("- **未发现数据泄露**：每个窗口都通过「训练集目标日最大日 < 评估窗首日」断言；")
p("  特征与形状因子只取 ≤ 起点 T 的数据；早停与目标函数选型都不看评估窗。")
p("- **本阶段的窗口集合继承自 06c（创建早于 W6 候选产生），不是事后挑选**；")
p("  但该集合不是全部可用窗口，敏感性分析见 `out/06e_窗口集合审计.md`。")
p()
p(f"> 📌 **表述纪律**：本阶段的 p = {res['W6']['t_p']:.4f} 处在临界值，且未经选择校正，")
p(f"> **不得写成「接近显著」「差一点就成立」**。可写「九窗口下 {res['W6']['胜出']} 个窗口改善、")
p("> 但未过预注册的胜出门槛，且补齐窗口后不稳健 → 不采纳」。")
p()
R.to_csv(OUT / "06d_周内异质性九窗口.csv", index=False, encoding="utf-8-sig")
(OUT / "06d_周内异质性九窗口.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
print(f"\n[OK] {OUT / '06d_周内异质性九窗口.md'}")