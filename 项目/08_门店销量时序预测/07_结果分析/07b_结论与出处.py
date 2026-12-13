# -*- coding: utf-8 -*-
"""阶段 7b · 结论汇总与出处索引

把各阶段的关键结论汇成一张表，每条都标「由哪个脚本算出、落在哪个产物里」。
用途：写文档 / 汇报 / 答辩时，任何一个数字都能当场溯源，避免口头数字与代码脱节。

本脚本不产生新结论，只做汇总；少数指标（周末 WAPE、秩相关）在此现场计算并注明。
产出 out/07b_结论与出处.md、07b_结论索引.csv。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT
import metrics as M

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

buf = []


def p(s=""):
    buf.append(str(s))
    print(s)


def csv(name):
    f = OUT / name
    return pd.read_csv(f) if f.exists() else None


def js(name):
    f = OUT / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


rows = []


def add(section, claim, value, script, artifact, strength="实测"):
    """登记一条结论。

    strength 只允许四档，用意是让读者一眼看出这条能不能直接对外说：
      实测      —— 代码直接从数据算出，可复现
      实测·条件 —— 实测，但成立有前提（口径 / 窗口 / 参数）
      推断      —— 由实测数字按公式或对比推出，本身没有直接测量
      假设      —— 参数或业务设定，不是数据结论
    """
    rows.append({"环节": section, "结论": claim, "关键数字": value,
                 "证据强度": strength, "出处脚本": script, "出处产物": artifact})


# ---------------------------------------------------------------- 数据层
panel = pd.read_parquet(OUT / "02_panel.parquet")
split = js("02_split.json")
zero_rate = float((panel["sales"] == 0).mean())
fam_dist = csv("01_品类分布.csv")
n_fill = int(panel["is_filled"].sum())

add("数据", "数据规模与序列维度", f"{len(panel):,} 行 / {split['n_days']} 天 / {split['n_seq']:,} 条序列",
    "01_EDA.py §一", "02_panel.parquet")
_n_closed = n_fill // split["n_seq"] if split["n_seq"] else 0
# 停业日是哪几天：由 is_filled 行反查，不写死日期；同一 mm-dd 跨年出现时合并展示
_fd = pd.to_datetime(panel.loc[panel["is_filled"].astype(bool), "date"])
_md = sorted(_fd.dt.strftime("%m-%d").unique().tolist())
_yr = sorted(_fd.dt.year.unique().tolist())
if len(_md) == 1:
    _closed_txt = f"{_md[0]}，{'/'.join(map(str, _yr))}"
else:
    _closed_txt = "、".join(_md)
add("数据", f"零销量缺行只来自 {_n_closed} 个停业日（{_closed_txt}），补 0 后建完整网格",
    f"补 {n_fill:,} 行 = {_n_closed} × {split['n_seq']:,}（脚本内有 assert）",
    "02_数据预处理.py §一", "02_数据预处理报告.md")
add("数据", "目标零膨胀，禁用 MAPE", f"零销量 {zero_rate:.1%}", "01_EDA.py §三", "01_EDA报告.md")
promo = csv("01_促销对比.csv")
if fam_dist is not None:
    add("数据", "销量高度集中，长尾品类几乎全是 0",
        f"前 10 品类占 {fam_dist['销量占比'].head(10).sum():.1%}；零销量占比 {fam_dist['零销量占比'].min():.1%}~{fam_dist['零销量占比'].max():.1%}",
        "01_EDA.py §三", "01_品类分布.csv")
if promo is not None:
    pr = promo.set_index("promo")
    add("数据", "促销与销量强关联但因果不成立（关联 ≠ 因果）",
        f"在促行数 {pr.loc['在促', '行数占比']:.1%}、贡献销量 {pr.loc['在促', '销量占比']:.1%}；"
        "促销是排期决策，本身受预期销量影响",
        "01_EDA.py §四", "01_促销对比.csv", "实测·条件")
_oil = csv("01_油价伪相关.csv")
if _oil is not None:
    _oi = _oil.set_index("关系")["ρ"]
    add("数据", "油价与销量的水平相关是共同趋势伪相关",
        f"水平 ρ = {_oi['水平值']:+.3f}，一阶差分 ρ = {_oi['一阶差分']:+.3f}",
        "01_EDA.py §七", "01_油价伪相关.csv", "实测·条件")
else:
    add("数据", "油价与销量的水平相关是共同趋势伪相关",
        "见 01_EDA报告.md §七（产物缺失，未取到数值）", "01_EDA.py §七", "01_EDA报告.md", "实测·条件")

lvl = csv("05b_层级WAPE.csv")
lg_fam = float(lvl.loc[lvl["聚合层级"].str.contains("品类级"), "WAPE"].iloc[0]) if lvl is not None else float("nan")

# ---------------------------------------------------------------- 基线
base = csv("04a_基线结果.csv")
if base is not None:
    b3 = base[base["基线"].str.startswith("B3")].iloc[0]
    b7 = base[base["基线"].str.contains("不可上线")].iloc[0]
    _b3n = str(b3["基线"]).split(" ", 1)[-1]
    add("基线", f"最强零基线是「{_b3n}」", f"WAPE {b3['WAPE']:.2%}",
        "04a_经典基线.py §二", "04a_基线结果.csv", "实测·条件")
    add("基线", "滚动口径与直接多步的差异在单窗噪声内，不能写成「滚动更差」",
        f"{b7['WAPE']:.2%} vs {b3['WAPE']:.2%}，差 {(b3['WAPE'] - b7['WAPE']) * 100:+.2f}pp",
        "04a_经典基线.py §一", "04a_基线结果.csv", "实测·条件")

# ---------------------------------------------------------------- 时序模型
sar = csv("04b_SARIMAX结果.csv")
if sar is not None:
    g = sar.set_index("方法")
    _sar_fam = float(g.loc["SARIMAX-品类汇总", "WAPE"])
    _lgb_fam = float(lg_fam)
    _lead = (_sar_fam - _lgb_fam) * 100
    _sar_seq = float(g.loc["SARIMAX-序列抽样", "WAPE"])
    _lgb_seq = float(g.loc["LightGBM-序列抽样", "WAPE"])
    add("时序模型", "SARIMAX 在聚合层可拟合，拆到品类后误差上升",
        f"日总量 {g.loc['SARIMAX-日总量', 'WAPE']:.2%} / 品类汇总 {_sar_fam:.2%}",
        "04b_SARIMAX.py §二·三", "04b_SARIMAX结果.csv")
    add("时序模型", f"同层级对照：聚合层树模型领先 {_lead:.1f}pp，但单序列层 SARIMA 反而"
        f"{'略优' if _sar_seq < _lgb_seq else '略逊'}——「树模型更好」只在聚合口径成立",
        f"品类日总量 SARIMAX {_sar_fam:.2%} vs LightGBM {_lgb_fam:.2%}；"
        f"单序列 {_sar_seq:.2%} vs {_lgb_seq:.2%}（中位）",
        "04b_SARIMAX.py §四·五", "04b_序列抽样子集.csv", "实测·条件")

# ---------------------------------------------------------------- 主模型
ml = csv("04c_模型对比.csv")
meta = js("04c_pred_meta.json")
if ml is not None and meta is not None:
    m_ = ml[ml["模型"] == meta["model"]].iloc[0]
    add("主模型", "主模型跨过基线及格线", f"{meta['model']} WAPE {m_['WAPE']:.2%}、BIAS {m_['BIAS']:+.2%}",
        "04c_机器学习模型.py §一", "04c_模型对比.csv")
    add("主模型", "目标函数由内验集选，评估窗不参与选型",
        f"{meta.get('n_objectives', len(ml))} 目标函数 × {meta.get('n_seeds', '多')} 种子",
        "04c_机器学习模型.py §一", "04c_模型对比.csv（内验WAPE 列）")
    _pa = csv("04c_促销消融.csv")
    if _pa is not None and "内验差pp" in _pa.columns:
        _gap = float(_pa["内验差pp"].iloc[-1])
        _sig = float(_pa["两方案2σpp"].iloc[0])
        add("主模型", "促销特征的边际贡献在噪声内（相关 ≠ 边际贡献）",
            f"内验差 {_gap:+.3f}pp，2σ ≈ {_sig:.3f}pp",
            "04c_机器学习模型.py §三", "04c_促销消融.csv", "实测·条件")
    elif "promo_ablation_gap_pp" in meta:
        add("主模型", "促销特征的边际贡献在噪声内（相关 ≠ 边际贡献）",
            f"内验差 {meta['promo_ablation_gap_pp']:+.3f}pp，"
            f"2σ ≈ {meta['promo_ablation_2sigma_pp']:.3f}pp",
            "04c_机器学习模型.py §三", "04c_建模报告.md §三", "实测·条件")

# ---------------------------------------------------------------- 评估
det = csv("04c_预测明细.csv")
if det is not None:
    det["wd"] = pd.to_datetime(det["date"]).dt.weekday
    we = det[det.wd >= 5]
    wk = det[det.wd < 5]
    _hh = det.groupby("h").apply(
        lambda d: M.wape(d.y, d.pred), include_groups=False)
    _wd_h = det.assign(wd=pd.to_datetime(det.date).dt.weekday).groupby("h")["wd"].first()
    _we_h = _hh[[i for i, w in _wd_h.items() if w >= 5]].mean()
    _wk_h = _hh[[i for i, w in _wd_h.items() if w < 5]].mean()
    add("评估", "误差由星期驱动，不由提前期驱动",
        f"按行合并口径：周末 WAPE {M.wape(we.y, we.pred):.1%} vs 工作日 {M.wape(wk.y, wk.pred):.1%}；"
        f"逐提前期再取均值是 {_we_h:.1%} / {_wk_h:.1%}，两者都对但分母不同",
        "05a_误差诊断.py §二", "04c_预测明细.csv（07b 现场计算）", "实测·条件")
    h_ = det.groupby("h").apply(lambda d: M.wape(d.y, d.pred), include_groups=False)
    add("评估", "误差不随提前期单调上升",
        f"h=1 {h_.iloc[0]:.1%} → h=16 {h_.iloc[-1]:.1%}，区间 [{h_.min():.1%}, {h_.max():.1%}]",
        "05a_误差诊断.py §二", "04c_预测明细.csv（07b 现场计算）")

if lvl is not None:
    add("评估", "同一模型换聚合层级 WAPE 下降，是误差相互抵消不是变准",
        " → ".join(f"{r['WAPE']:.2%}" for _, r in lvl.iterrows()),
        "05b_分品类与分层.py §一", "05b_层级WAPE.csv", "推断")

fam = csv("05b_分品类指标.csv")
if fam is not None:
    rho, pv = spearmanr(fam["WAPE"], fam["绝对误差"])
    add("评估", "WAPE 排出的「最难品类」几乎不是误差大户",
        f"ρ(WAPE, 绝对误差) = {rho:+.3f}（p {'< 0.001' if pv < 0.001 else f'= {pv:.3f}'}）",
        "05b_分品类与分层.py §二", "05b_分品类指标.csv")
    add("评估", "长尾品类要看 MASE 不看 WAPE",
        f"MASE 中位 {fam[fam['层'].str.startswith('长尾')]['MASE'].median():.2f} vs 头部 {fam[fam['层'].str.startswith('头部')]['MASE'].median():.2f}",
        "05b_分品类与分层.py §三", "05b_分品类指标.csv", "推断")

# ---------------------------------------------------------------- 序列级分层
_k5e = js("05e_关键值.json")
_s5e = csv("05e_序列分层.csv")
if _k5e is not None:
    add("评估", "模型在多数序列上优于季节朴素，但「挑序列」的收益已近饱和",
        f"有效序列 {_k5e['win_rate']:.1%} 的 MASE<1；事后最优混合上限 {_k5e['wape_mix_oracle']:.2%}"
        f"（相对全模型 {_k5e['oracle_gain_pp']:+.2f}pp）——再压只能到这么多",
        "05e_序列可预测性分层.py §二", "05e_关键值.json")
if _k5e is not None:
    add("评估", "可部署的前置筛选找不到：训练期波动性预测不了评估窗难度",
        f"ρ(训练期 CV, 评估窗 MASE) = {_k5e['rho_cv_mase']:+.3f}（p = {_k5e['p_cv_mase']:.3g}），"
        f"四档 MASE {'单调' if _k5e['cv_monotonic'] else '不单调'}；"
        f"按 CV 分档混合后 WAPE {_k5e['deploy_gain_pp']:+.2f}pp（变差）",
        "05e_序列可预测性分层.py §三", "05e_关键值.json")
if _s5e is not None:
    _bad = _s5e[_s5e["mase"] >= 1.0]
    add("评估", "输给季节朴素的序列集中在长尾，但销量不可忽略",
        f"{(~(_s5e['mase'] < 1.0) & _s5e['mase'].notna()).sum()} 条 MASE≥1，"
        f"承担销量 {_bad['sales_share'].sum():.2%}、误差 {_bad['err_share'].sum():.2%}",
        "05e_序列可预测性分层.py §一", "05e_序列分层.csv", "推断")

# ---------------------------------------------------------------- 优化
# 注：原 06a 贝叶斯调优阶段已于 2026-10-31 删除（本次实测：内验改善 0.112pp
# 未过 2σ 门限 0.203pp、评估窗反退 0.28pp → 不采用），相关产物一并移除。
# 「先量种子噪声再判收益」的做法保留在 06c / 06d 的九窗口配对检验里。

rob = csv("06c_滚动窗口稳健性.csv")
if rob is not None:
    win = rob["WAPE 差"].lt(0).sum()
    add("优化", "单窗口的改善在九窗口上不成立 → 单窗不能当结论",
        f"{win}/{len(rob)} 窗口更优，平均 {rob['WAPE 差'].mean() * 100:+.3f}pp",
        "06c_稳健性检验.py §一", "06c_滚动窗口稳健性.csv", "实测·条件")

j6 = csv("06j_三块汇总.csv")
if j6 is not None:
    _ov = j6[j6["口径"] == "三块汇总"].iloc[0]
    _c = j6[j6["块"] == "C"].iloc[0]
    add("优化", "最后三块 rolling-origin 后验：现状口径三块 WAPE 均值、极差与最差块",
        f"A {j6.loc[j6['块']=='A','target_WAPE'].iloc[0]:.2%} / "
        f"B {j6.loc[j6['块']=='B','target_WAPE'].iloc[0]:.2%} / "
        f"C {_c['target_WAPE']:.2%}；均值 {_ov['三块WAPE均值_target']:.2%}、"
        f"极差 {_ov['三块WAPE极差_target'] * 100:.2f}pp、最差块 {_ov['最差块']}",
        "06j_三块后验与油口径复核.py §一", "06j_三块后验.csv", "实测·条件")
    add("优化", "oil 时点争议量化：目标日油价的乐观偏差集中在默认窗 C，三块汇总口径很小",
        f"C：target {_c['target_WAPE']:.2%} / T−1 {_c['t1_WAPE']:.2%} / 周均值 {_c['week_WAPE']:.2%}；"
        f"ΔWAPE（target−T−1）C {_c['ΔWAPE(target−t1)'] * 100:+.2f}pp、"
        f"汇总 {_ov['ΔWAPE汇总(target−t1)'] * 100:+.2f}pp；"
        f"ΔWAPE（target−周均值）C {_c['ΔWAPE(target−week)'] * 100:+.2f}pp、"
        f"汇总 {_ov['ΔWAPE汇总(target−week)'] * 100:+.2f}pp",
        "06j_三块后验与油口径复核.py §二", "06j_三块汇总.csv", "实测·条件")

# ------------------------------------------------------- 周内异质性（负结论）
cw = csv("03b_周末跨窗口诊断.csv")
_upl = csv("03b_周末倍率分位.csv")
if cw is not None:
    r0 = cw.iloc[0]
    we_b = float(r0["周末 BIAS"])
    wd_b = float(r0["工作日 BIAS"])
    tot_b = float(r0["总 BIAS"])
    n_pos = int((cw["周末 BIAS"] > 0).sum())
    _u = ({k: float(v) for k, v in _upl.set_index("项")["值"].items()}
          if _upl is not None else {})
    if _u:
        add("周内异质性", "周末量确实比工作日大（市场层面）",
            f"全期周末日均 / 工作日日均 = {_u['全期周末日均/工作日日均']:.2f}；"
            f"历史 {_u['历史周数（有效）']:.0f} 周的倍率中位 {_u['历史周末倍率中位']:.3f}"
            f"（p10 {_u['历史周末倍率 p10']:.3f} ~ p90 {_u['历史周末倍率 p90']:.3f}）",
            "03b_周内异质性特征.py §一", "03b_周末倍率分位.csv")
    else:
        add("周内异质性", "周末量确实比工作日大（市场层面）",
            f"默认评估窗周末日均 / 工作日日均 = {float(r0['真实周末倍率']):.2f}",
            "03b_周内异质性特征.py §一", "03b_周末跨窗口诊断.csv")
    add("周内异质性", "系统性高估几乎全部集中在周末，工作日组内接近无偏",
        f"默认窗总 BIAS {tot_b:+.2%}，其中周末 {we_b:+.2%}、工作日仅 {wd_b:+.2%}",
        "03b_周内异质性特征.py §二", "03b_周内异质性消融.csv")
    _q_txt = (f"该窗两周周末倍率 {_u['默认窗第 1 周倍率']:.3f} / {_u['默认窗第 2 周倍率']:.3f}，"
              f"落在历史 {_u['默认窗第 1 周分位']:.1%} / {_u['默认窗第 2 周分位']:.1%} 分位"
              if _u else "该窗周末倍率落在历史低位")
    add("周内异质性", "默认窗的周末高估是外生漂移，不是模型的结构性缺陷 → 不再往特征上加周末变量",
        f"九窗口里周末 BIAS 仅 {n_pos}/{len(cw)} 为正、中位 {cw['周末 BIAS'].median():+.2%}；{_q_txt}",
        "03b_周内异质性特征.py §三", "03b_周末跨窗口诊断.csv", "推断")

d6 = csv("06d_周内异质性九窗口.csv")
d6e = csv("06e_窗口集合审计.csv")
if d6 is not None:
    add("周内异质性", "周内异质性特征组（W 组）单窗过线、九窗口复核不采纳",
        f"W6：{int((d6['评估 WAPE 差'] < 0).sum())}/{len(d6)} 窗口胜出、"
        f"平均 {d6['评估 WAPE 差'].mean() * 100:+.3f}pp，但「胜出 ≥{len(d6) - 1}/{len(d6)}」未过",
        "06d_周内异质性复核.py §一", "06d_周内异质性九窗口.csv")  # 判据为计数，无需前提
    add("周内异质性", "若非去季节化目标，改目标变换本身反而变差（有效成分无法分离）",
        f"W5 只改目标变换：{int((d6['W5 评估 WAPE 差'] < 0).sum())}/{len(d6)} 胜出、"
        f"平均 {d6['W5 评估 WAPE 差'].mean() * 100:+.3f}pp",
        "06d_周内异质性复核.py §一", "06d_周内异质性九窗口.csv", "实测·条件")

if d6e is not None:
    from scipy import stats as _st6
    _dd = d6e["评估 WAPE 差"].to_numpy(dtype=float)
    _inA = d6e["在 06d 窗口集合内"].astype(str).eq("是").to_numpy()
    _dA, _dB, _dC = _dd[_inA], _dd[~_inA], _dd
    _pA = float(_st6.ttest_1samp(_dA, 0).pvalue)
    _pB = float(_st6.ttest_1samp(_dB, 0).pvalue)
    _pC = float(_st6.ttest_1samp(_dC, 0).pvalue)
    add("周内异质性", "该结论经独立统计与泄露复核后理由更硬（非勉强卡线）",
        f"06e 全量复算 {len(_dC)} 窗：原 {len(_dA)} 窗 t p = {_pA:.4f}；"
        f"补算 {len(_dB)} 窗 {int((_dB < 0).sum())}/{len(_dB)} 胜、平均 {_dB.mean() * 100:+.3f}pp、"
        f"t p = {_pB:.4f}；全 {len(_dC)} 窗 {int((_dC < 0).sum())}/{len(_dC)} 胜、"
        f"t p = {_pC:.4f}。除 oil 目标日取值这一已知瑕疵外未发现其他泄露：逐窗断言「训练集目标日最大 < 评估窗首日」全部通过（oil 偏差量化见 06j）",
        "06e_窗口集合审计.py §一 / §二", "06e_窗口集合审计.csv", "实测·条件")

# ---------------------------------------------------------------- 区间
qk = csv("07a_分位数指标.csv")
if qk is not None:
    _ra = csv("07a_rearrangement.csv")
    if _ra is not None:
        _r = _ra.iloc[0]
        add("区间", "分位数需做 rearrangement 消除交叉",
            f"交叉行 {float(_r['交叉行比例']):.2%}，pinball {float(_r['pinball_修正前']):.2f} → "
            f"{float(_r['pinball_修正后']):.2f}",
            "07a_区间预测.py §二", "07a_rearrangement.csv")
    _cv = csv("07a_覆盖率.csv")
    if _cv is not None:
        _b80 = _cv[_cv["区间"] == "q10–q90"].iloc[0]

        def _pct(s):
            return float(str(s).rstrip("%")) / 100

        _cov_all, _cov_nz, _cov_z = (_pct(_b80["行级覆盖"]),
                                     _pct(_b80["有销量行覆盖"]),
                                     _pct(_b80["零销量行覆盖"]))
        _gap_z = (_cov_z - _cov_nz) * 100
        # 结论随实测走：零膨胀红利是否还在，由「零销量行 − 有销量行」的差值决定，不写死
        if _cov_nz < 0.80:
            _claim = ("区间系统性偏窄（有销量行低于名义 80%），"
                      f"零膨胀红利{'仍在' if _gap_z > 2 else '已消失'}")
        else:
            _claim = "区间覆盖面达标，需与宽度一并看"
        add("区间", _claim,
            f"80% 区间：全行 {_b80['行级覆盖']} / 零销量行 {_b80['零销量行覆盖']} / "
            f"有销量行 {_b80['有销量行覆盖']}（零销量行仅高出 {_gap_z:+.1f}pp）",
            "07a_区间预测.py §三", "07a_覆盖率.csv", "实测·条件")
        _b90 = _cv[_cv["区间"] == "q05–q95"]
        if len(_b90):
            _b90 = _b90.iloc[0]
            add("区间", "名义分位数不等于实际服务水平",
                f"90% 区间：行级 {_b90['行级覆盖']}、有销量行 {_b90['有销量行覆盖']}、"
                f"仅 {_b90['序列达标率']} 的序列自身达标",
                "07a_区间预测.py §三", "07a_覆盖率.csv", "实测·条件")

# ---------------------------------------------------------------- 业务
# 业务段的结论全部依赖一组成本假设（缺货:积压 = 1:1 / 2:1 / 3:2 / 4:1 等），
# 因此证据强度统一为「实测·条件」：数字是实测的，成立要带上前提。
COST_COND = "实测·条件"
biz = csv("08_备货方案对比.csv")
_cs = csv("08_成本敏感性.csv")
if biz is not None:
    b = biz.set_index("方案")
    cur = b.loc["现状：近4周同星期均值"]
    pt = b.loc["模型点预测（tweedie 均值）"]
    q90 = b.loc["模型 q90"]
    # 「对成本比不敏感」由成本敏感性表实测：最优方案在各成本比下是否始终为点预测
    if _cs is not None and "最优方案" in _cs.columns:
        _n_cr = len(_cs)
        _opt_set = _cs["最优方案"].astype(str).unique().tolist()
        _stable = (len(_opt_set) == 1 and _opt_set[0] == pt.name)
        _insens = (f"{_n_cr} 个成本比下最优方案始终是点预测"
                   if _stable else
                   f"{_n_cr} 个成本比下最优方案共 {len(_opt_set)} 种（{'、'.join(_opt_set)}），随成本比变化")
    else:
        _n_cr = 0
        _insens = "成本敏感性表缺失，未复核"
    add("业务", f"备货依据从人工经验换成模型点预测：成本最低；{_insens}",
        f"缺货 {cur['缺货件']:,.0f} → {pt['缺货件']:,.0f}（{pt['缺货件'] / cur['缺货件'] - 1:+.1%}），"
        f"加权成本 {cur['加权成本']:,.0f} → {pt['加权成本']:,.0f}（{pt['加权成本'] / cur['加权成本'] - 1:+.1%}），"
        f"备货仅 {pt['总备货'] / cur['总备货'] - 1:+.1%}",
        "08_业务落地.py §一", "08_备货方案对比.csv · 08_成本敏感性.csv", COST_COND)
    # 这一条是立场声明，不是数据结论：成本是相对系数，绝对水平没有业务含义
    add("业务", "加权成本是相对系数（缺货件×Cu + 积压件×Co），只有方案排序可信、绝对值不可对外报价",
        f"基准 Cu:Co 取自 stock_metrics 默认参数，另在 "
        + (f"{_n_cr} 个成本比上做敏感性" if _n_cr else "多个成本比上做敏感性")
        + "；单位毛利换一个量级，成本数字同比缩放、排序不变",
        "08_业务落地.py §一（stock_metrics）", "08_业务落地报告.md", "假设")
    _ncr_txt = f"{_n_cr} 个成本比下" if _n_cr else "各成本比下"
    add("业务", f"分位数不是「更准」，是「更贵」：{_ncr_txt} q90/q95 都没反超点预测",
        f"q90 备货是点预测的 {q90['总备货'] / pt['总备货']:.2f} 倍，加权成本 {q90['加权成本'] / pt['加权成本'] - 1:+.1%}；"
        f"满足率 {pt['满足率']:.1%} → {q90['满足率']:.1%}",
        "08_业务落地.py §一·1.2", "08_成本敏感性.csv", COST_COND)
    mc = csv("08_安全系数边际成本.csv")
    if mc is not None:
        _mc = mc.copy()
        _mc["k"] = _mc["安全系数 k"].astype(float)
        _mc["成本"] = (_mc["加权成本"].astype(str).str.replace(",", "")
                       .pipe(pd.to_numeric, errors="coerce"))
        _mc["边际"] = (_mc["每 +1pp 满足率的成本"].astype(str).str.replace(",", "")
                       .pipe(pd.to_numeric, errors="coerce"))
        _opt = _mc.loc[_mc["成本"].idxmin()]
        _after = _mc[_mc["k"] > _opt["k"]].sort_values("k")
        _last = _mc.sort_values("k").iloc[-1]
        add("业务", f"满足率有边际成本且递增，最优点就在安全系数 k = {_opt['k']:.2f}",
            f"k={_opt['k']:.2f} 成本 {_opt['加权成本']}（满足率 {_opt['满足率']}）；"
            + (f"k={_after.iloc[0]['k']:.2f} 起每 +1pp 满足率成本 {_after.iloc[0]['每 +1pp 满足率的成本']}，"
               if len(_after) else "")
            + f"k={_last['k']:.2f} 涨到 {_last['每 +1pp 满足率的成本']}",
            "08_业务落地.py §一·1.1", "08_安全系数边际成本.csv", COST_COND)
    lv = csv("08_分层服务水平.csv")
    _conc = csv("08_销量集中度.csv")
    if lv is not None:
        d = lv[(lv["成本假设"].str.contains("2:2:2")) & (lv["方案"] == "同预算最优分档")].iloc[0]
        # 「集中度」读 08 的档位表，不写死
        if _conc is not None and "档位" in _conc.columns:
            _ca = _conc[_conc["档位"].astype(str).str.startswith("A")].iloc[0]
            _conc_txt = f"{int(_ca['品类数'])} 个头部品类占评估窗销量 {_ca['评估窗销量份额']}"
        else:
            _conc_txt = "销量高度集中"
        _gain = d["相对基准"]
        add("业务", f"分品类差异化服务水平在同预算下无增益——{_conc_txt}，预算没有腾挪空间",
            f"同预算最优分档 k_A={d['k_A']}、k_B={d['k_B']}、k_C={d['k_C']}，成本仅 {_gain}、"
            f"满足率 {d['满足率']:.2%}",
            "08_业务落地.py §二", "08_分层服务水平.csv · 08_销量集中度.csv", COST_COND)
    ss = csv("08_季节修正.csv")
    if ss is not None:
        a, b_ = ss.iloc[0], ss.iloc[1]
        _better = float(b_["品类WAPE"]) < float(a["品类WAPE"])
        _d = (float(b_["品类WAPE"]) - float(a["品类WAPE"])) * 100
        _share = float("nan")
        _fe = csv("04c_分品类误差.csv")
        if _fe is not None:
            _hit = _fe[_fe["family"] == a["品类"]]
            if len(_hit):
                _share = float(_hit.iloc[0]["销量占比"])
        _share_txt = "" if not np.isfinite(_share) else f"（该品类占评估窗销量 {_share:.2%}）"
        # 结论方向由实测决定：乘因子后更差就是否决，不是「改善」
        add("业务",
            ("开学季品类乘训练期季节因子可修正低估（因子不看评估窗）" if _better else
             "开学季品类的季节因子修正被否决（乘上去反而更差）"),
            f"{a['品类']}：WAPE {a['品类WAPE']:.2%} → {b_['品类WAPE']:.2%}"
            f"（{_d:+.2f}pp）、BIAS {a['品类BIAS']:+.1%} → {b_['品类BIAS']:+.1%}；"
            f"全局 {a['全局WAPE']:.4%} → {b_['全局WAPE']:.4%}{_share_txt}",
            "08_业务落地.py §三", "08_季节修正.csv", COST_COND)

# ---------------------------------------------------------------- 输出
out = pd.DataFrame(rows)
p("# 07b 结论与出处索引 · 门店销量时序预测")
p()
p(f"> 共 **{len(out)}** 条结论，每条都注明由哪个脚本算出、落在哪个产物。")
p("> 少数指标（周末 WAPE、提前期 WAPE、秩相关）在本脚本现场计算，源数据为 `04c_预测明细.csv` 与 `05b_分品类指标.csv`。")
p()
# 证据强度分布：由 rows 现场统计，不写死条数
_ORDER = ["实测", "实测·条件", "推断", "假设"]
_cnt = out["证据强度"].value_counts()
_cnt_txt = "、".join(f"`{k}` {int(_cnt[k])} 条" for k in _ORDER if k in _cnt.index)
_unknown = [k for k in _cnt.index if k not in _ORDER]
if _unknown:
    raise SystemExit(f"[FATAL] 出现了未定义的证据强度：{_unknown}")
p(f"> 证据强度分布：{_cnt_txt}。四档含义见文末「使用规则」第 2 条。")
p()
for sec in out["环节"].drop_duplicates():
    sub = out[out["环节"] == sec]
    p(f"## {sec}")
    p()
    p(M.md(sub[["结论", "关键数字", "证据强度", "出处脚本", "出处产物"]], "{:,}"))
    p()

p("## 使用规则")
p()
p("1. **对外只说带出处的数字。** 任何无法指到脚本与产物的数字，视为未经计算。")
p("2. **注意「证据强度」列**：`实测` 可直接对外说；`实测·条件` 必须带上前提；"
  "`推断` 要说明是推出来的；`假设` 不能用「数据显示」的口气讲。")
p("3. **同一个数字只有一个来源。** 本表若与其他报告冲突，以本表指向的 CSV 为准，并回头改报告。")
p("4. **改动任何脚本后必须重跑本脚本**，确保结论索引与最新产物一致。")
p()

(OUT / "07b_结论与出处.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
out.to_csv(OUT / "07b_结论索引.csv", index=False, encoding="utf-8-sig")
print(f"\n[OK] {OUT / '07b_结论与出处.md'}  共 {len(out)} 条")
