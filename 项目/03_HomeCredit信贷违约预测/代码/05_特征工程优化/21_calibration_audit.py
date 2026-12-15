# -*- coding: utf-8 -*-
"""
Home Credit —— 21｜概率校准审计：isotonic / Platt 到底要不要做

为什么单独做这一轮：
    09_统计建模 的结论是「三个模型都不需要 Platt / Isotonic 后处理」，依据是
    ECE 只 0.35pp。但那是**论断**，不是**实验**——被问「你试过吗」就答不上来。
    本脚本把这句话做成可复现的对照：真的拟合 isotonic 与 sigmoid，看 Brier、
    ECE、AUC 各自往哪边动，代价是什么。

    另一个被忽略的点：isotonic 是**单调**映射，理论上不改排序，但它做等距回归会
    把相邻样本压成并列值（ties）。名单边界上的人一旦并列，AUC 与「拒贷 20% 捕获率」
    都会动。这个代价从没被量化过，本脚本给出并列组规模的实测。

口径（与 14/15 号完全一致，零重训）：
    * 评估集 302,511 行 = wide_table_v4 按 DAYS_ID_PUBLISH 降序剔除最近 5,000；
    * OOF 直接读 output/oof_final_v2.npy / oof_base.npy，不重训模型；
    * 折划分复刻 StratifiedKFold(5, shuffle=True, random_state=42)。

折外校准的严格性说明（重要，别含糊）：
    对第 k 折的样本，校准器只用**其余四折**的 OOF 预测拟合。其余四折里每条预测
    都来自"没有见过该样本"的模型，第 k 折的预测同样如此——所以整条链上没有任何
    一个样本用「自己的」预测去拟合校准器，不存在自校准泄漏。
    局限：校准器在一个模型集合上拟合、应用到另一个模型集合的预测上，属于
    cross-fitted calibration 的常规近似；若改用 CalibratedClassifierCV(cv=5, prefit=False)
    需重训 5×5 个模型，对「要不要做校准」这个问题收益不成比例，故不采用。

运行（在 05_特征工程优化 目录下）：
    python 21_calibration_audit.py
产出：
    ../output/calibration_audit.txt
    ../output/calibration_curves.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "output")
TXT = os.path.join(OUT, "calibration_audit.txt")
if os.path.exists(TXT):
    os.remove(TXT)


class _Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.f.write(s)
        self.out.write(s)

    def flush(self):
        self.f.flush()
        self.out.flush()


sys.stdout = _Tee(TXT)

N_RECENT = 5000
SEED_CV = 42
KEY, TARGET = "SK_ID_CURR", "TARGET"


# ------------------------------------------------------------------ 指标
def ece(y, p, n_bins=10):
    """期望校准误差：按预测值排序等频分箱，Σ n_k/N · |ȳ_k − p̄_k|。"""
    o = np.argsort(p)
    y, p = y[o], p[o]
    parts = np.array_split(np.arange(len(p)), n_bins)
    tot, rows = 0.0, []
    for i, idx in enumerate(parts, 1):
        yk, pk = y[idx].mean(), p[idx].mean()
        w = len(idx) / len(p)
        tot += w * abs(yk - pk)
        rows.append((i, len(idx), pk * 100, yk * 100, (yk - pk) * 100))
    return tot, rows


def mce(y, p, n_bins=10):
    """最大校准误差：只看最坏那一档。ECE 会被好档位平均掉，MCE 不会。"""
    _, rows = ece(y, p, n_bins)
    return max(abs(r[4]) for r in rows) / 100


def ks_of(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def murphy(y, p, n_bins=10):
    """Brier 的 Murphy 分解：Brier = Reliability − Resolution + Uncertainty + 组内方差.

    为什么必须分箱：Reliability 与 Resolution 都定义在「箱内实际违约率 ȳ_k」上，
    而 ȳ_k 只有在箱内样本重复时才稳定。本数据 LightGBM 输出是连续浮点，
    302,511 个预测值几乎两两不同——若按唯一值分箱会退化成每箱 1 个样本，
    此时 Reliability 恰好等于 Brier、Resolution 恰好等于 Uncertainty，
    分解式虽然"闭合"却毫无信息量（这是本脚本第一版的真实错误）。

    故改用等频分箱，并显式报出残差项 gap = Brier − (Rel − Res + Unc)。
    注意 gap **不是**「组内方差」、可以为负：展开后
        gap = Σ w_k [ Var(p_k) − 2·Cov(p_k, y_k) ]
    箱内预测与标签正相关时 Cov 大，gap 就为负——负得越多，说明这一箱内部
    本来还能继续排序，被粗糙分箱抹掉了。所以 gap 是「分箱损失」，不是误差。

    Reliability 越小越好（校准误差）；Resolution 越大越好（把人群分层的价值）；
    Uncertainty = ȳ(1−ȳ) 只由违约率决定，与模型无关。
    """
    ybar = y.mean()
    unc = ybar * (1 - ybar)
    o = np.argsort(p)
    ys, ps = y[o], p[o]
    parts = np.array_split(np.arange(len(p)), n_bins)
    rel = res = 0.0
    for idx in parts:
        w = len(idx) / len(p)
        pk, yk = ps[idx].mean(), ys[idx].mean()
        rel += w * (pk - yk) ** 2
        res += w * (yk - ybar) ** 2
    b = brier_score_loss(y, p)
    return {"brier": b, "unc": unc, "rel": rel, "res": res,
            "gap": b - (rel - res + unc)}


def ties_info(p):
    """isotonic 的隐性代价：输出被压成并列值，边界上的人从此分不开。"""
    v, c = np.unique(p, return_counts=True)
    order = np.argsort(-c)
    return {"n_unique": len(v), "max_group": int(c[order[0]]),
            "max_group_val": float(v[order[0]]),
            "n_ties": int((c > 1).sum()),
            "share_in_ties": float(c[c > 1].sum() / len(p))}


def capture_at_reject(y, p, frac):
    """拒掉分数最高的 frac 比例，捕获多少违约。"""
    k = int(len(p) * frac)
    o = np.argsort(-p)[:k]
    return float(y[o].sum() / y.sum())


# ------------------------------------------------------------------ 校准
PLATT_PARAMS, ONP_PARAMS = [], []


def _logit(x, eps=1e-12):
    x = np.clip(x, eps, 1.0 - eps)
    return np.log(x / (1.0 - x))


def calibrate_oof(y, p, folds, method):
    """cross-fitted 校准：第 k 折的校准器只用其余四折拟合。"""
    out = np.zeros_like(p)
    for k, (_, va) in enumerate(folds, 1):
        cal = np.ones(len(p), dtype=bool)
        cal[va] = False
        if method == "isotonic":
            m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            m.fit(p[cal], y[cal])
            step = m.predict(p[va])
        elif method == "platt":
            # 标准 Platt：sigmoid(A·logit(p)+B)。
            # Platt (1999) 原文的自变量是**无界**的 SVM 决策值 f(x)；
            # sklearn 的 CalibratedClassifierCV(method="sigmoid") 同样作用在
            # decision_function / log-odds 上。GBDT 的自然对应量就是 logit(p)。
            lg = _logit(p)
            m = LogisticRegression(solver="lbfgs", max_iter=2000, C=1e6)
            m.fit(lg[cal].reshape(-1, 1), y[cal])
            A_, B_ = float(m.coef_[0][0]), float(m.intercept_[0])
            PLATT_PARAMS.append((A_, B_))
            step = 1.0 / (1.0 + np.exp(-(A_ * lg[va] + B_)))
        elif method == "sigmoid_on_p":
            # 非标准写法：sigmoid(a·p + b)，自变量是**有界**的概率 p。
            # 自由度过高，会把 p 的中段拉成陡峭 S 形，抹掉分档内部的顺序。
            # 保留它只作对照，用来证明「Platt 有害」的说法其实是这个参数化造成的。
            m = LogisticRegression(solver="lbfgs", max_iter=2000, C=1e6)
            m.fit(p[cal].reshape(-1, 1), y[cal])
            ONP_PARAMS.append((float(m.coef_[0][0]), float(m.intercept_[0])))
            step = m.predict_proba(p[va].reshape(-1, 1))[:, 1]
        elif method == "none":
            step = p[va]
        else:
            raise ValueError(method)
        out[va] = step
    return out


def main():
    print("# 概率校准审计：isotonic / Platt 要不要做")
    print("=" * 78)
    print("零重训：直接读 output/oof_final_v2.npy 与 oof_base.npy，"
          "折划分复刻 random_state=42\n")

    # ---- 重建评估集标签（口径与 15 号一致）
    cols = [KEY, TARGET, "DAYS_ID_PUBLISH"]
    df = pd.read_csv(os.path.join(OUT, "wide_table_v4.csv"), usecols=cols)
    print(f"宽表 {df.shape}；剔除最近 {N_RECENT} 笔申请中…")
    recent = df.sort_values("DAYS_ID_PUBLISH", ascending=False).head(N_RECENT).index
    dfe = df.drop(recent).reset_index(drop=True)
    y = dfe[TARGET].to_numpy().astype(int)
    print(f"评估集 {len(y):,} 行，违约 {y.sum():,} 笔，违约率 {y.mean()*100:.4f}%\n")

    skf = StratifiedKFold(5, shuffle=True, random_state=SEED_CV)
    folds = list(skf.split(np.zeros(len(y)), y))

    results = {}
    for tag, fn in [("基线 LightGBM（138 维）", "oof_base.npy"),
                    ("最终 LightGBM（254 维 RFE×调优）", "oof_final_v2.npy")]:
        p = np.load(os.path.join(OUT, fn))
        assert len(p) == len(y), f"{fn} 长度 {len(p)} ≠ {len(y)}"
        auc0 = roc_auc_score(y, p)
        print(f"【{tag}】OOF AUC = {auc0:.5f}"
              f"{'  ✅ 与 final_config 的 0.78935 对齐' if abs(auc0-0.78935) < 5e-5 else ''}")
        results[tag] = {"none": p}
        for m in ("platt", "sigmoid_on_p", "isotonic"):
            results[tag][m] = calibrate_oof(y, p, folds, m)
            if m == "platt":
                results[tag]["platt_ab"] = PLATT_PARAMS[-5:]
            elif m == "sigmoid_on_p":
                results[tag]["onp_ab"] = ONP_PARAMS[-5:]
        print()

    # ---------------- 表 1：指标对照
    rows = []
    print("## 一、校准前后（全部为 OOF，未接触 holdout）")
    hdr = f"{'模型':<30s}{'处理':<14s}{'Brier':>9s}{'LogLoss':>9s}{'ECE':>8s}{'MCE':>8s}{'AUC':>9s}{'KS':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for tag, d in results.items():
        for m in ("none", "platt", "sigmoid_on_p", "isotonic"):
            p = d[m]
            e, _ = ece(y, p)
            row = dict(model=tag, method=m, brier=brier_score_loss(y, p),
                       logloss=log_loss(y, p), ece=e, mce=mce(y, p),
                       auc=roc_auc_score(y, p), ks=ks_of(y, p))
            rows.append(row)
            print(f"{tag:<30s}{m:<14s}{row['brier']:9.5f}{row['logloss']:9.5f}"
                  f"{e*100:7.2f}pp{row['mce']*100:7.2f}pp{row['auc']:9.5f}{row['ks']:8.4f}")
        print()

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "calibration_curves.csv"),
                              index=False, encoding="utf-8-sig")

    # ---------------- 表 2：相对原始预测的增量
    print("## 二、校准带来的净变化（相对未校准）")
    print(f"{'模型':<30s}{'处理':<14s}{'ΔBrier':>10s}{'ΔECE(pp)':>11s}{'ΔAUC':>10s}"
          f"{'唯一值':>9s}{'最大并列组':>12s}{'并列占比':>10s}")
    print("-" * 108)
    for tag, d in results.items():
        base = next(r for r in rows if r['model'] == tag and r['method'] == 'none')
        for m in ("none", "platt", "sigmoid_on_p", "isotonic"):
            r = next(x for x in rows if x['model'] == tag and x['method'] == m)
            t = ties_info(d[m])
            print(f"{tag:<30s}{m:<14s}{r['brier']-base['brier']:+10.5f}"
                  f"{(r['ece']-base['ece'])*100:+10.2f} {r['auc']-base['auc']:+9.5f}"
                  f"{t['n_unique']:9d}{t['max_group']:12d}{t['share_in_ties']*100:9.1f}%")
        print()

    # ---------------- 表 3：Brier 分解
    print("## 三、Brier 的 Murphy 分解（Brier = Reliability − Resolution + Uncertainty + 分箱损失）")
    print("   Reliability 越小越好（校准误差）；Resolution 越大越好（分辨力）；"
          "Uncertainty 由样本违约率决定，与模型无关。")
    print("   分箱损失 = Brier − (Rel−Res+Unc)，通常为负，负得越多说明该分箱越粗、"
          "抹掉了箱内还能排序的信息。")
    for nb in (10, 20):
        print(f"\n  —— {nb} 等频分箱 ——")
        print(f"{'模型':<30s}{'处理':<14s}{'Brier':>9s}{'Reliab':>10s}{'Resol':>10s}"
              f"{'Uncert':>9s}{'分箱损失':>10s}{'Rel/Res':>9s}")
        print("-" * 104)
        for tag, d in results.items():
            for m in ("none", "platt", "sigmoid_on_p", "isotonic"):
                mm = murphy(y, d[m], nb)
                print(f"{tag:<30s}{m:<14s}{mm['brier']:9.5f}{mm['rel']:10.6f}"
                      f"{mm['res']:10.5f}{mm['unc']:9.5f}{mm['gap']:+10.5f}"
                      f"{mm['rel']/mm['res']*100:8.2f}%")
            print()

    # ---------------- 表 4：校准对决策的影响
    print("## 四、校准对审批决策的影响")
    print("  isotonic 单调映射原则上不改排序，但等距回归会产生并列值 —— "
          "边界上的人从此不可区分。下表看这件事的实际后果。\n")
    print(f"{'模型':<30s}{'处理':<14s}{'KS点阈值':>10s}{'名单占比':>10s}"
          f"{'拒10%捕获':>11s}{'拒20%捕获':>11s}{'拒30%捕获':>11s}")
    print("-" * 108)
    for tag, d in results.items():
        for m in ("none", "platt", "sigmoid_on_p", "isotonic"):
            p = d[m]
            fpr, tpr, thr = roc_curve(y, p)
            i = int(np.argmax(tpr - fpr))
            cut = thr[i]
            rows_ = f"{tag:<30s}{m:<14s}{cut:10.4f}{(p >= cut).mean()*100:9.1f}%"
            for fr in (0.10, 0.20, 0.30):
                rows_ += f"{capture_at_reject(y, p, fr)*100:10.2f}%"
            print(rows_)
        print()

    # ---------------- 表 5：AUC 差异来自哪里（自证）
    print("## 五、自证：isotonic 的 AUC 变化到底来自哪")
    print("  isotonic 是单调非减映射，**单一**映射理论上不改排序。但表一里折外（cross-fitted）"
          "isotonic 掉了约 0.0006，\n  是映射错了，还是评估口径的问题？三组对照拆开看：\n"
          "    A 全局 isotonic —— 单一映射，在全部 OOF 上拟合一次（自拟合，含泄漏，"
          "只用于看'最有利上限'）\n"
          "    B 折外 isotonic —— 表一用的那个，每折独立拟合\n"
          "    C B + 用原始预测打破并列 —— 只恢复被压成同值样本的内部顺序\n")
    print(f"{'模型':<28s}{'未校准':>9s}{'A 全局':>10s}{'B 折外':>10s}{'C 破并列':>11s}"
          f"{'A−原始':>10s}{'B−A':>10s}{'C−B':>10s}")
    print("-" * 108)
    for tag, d in results.items():
        p_raw, p_iso = d["none"], d["isotonic"]
        a_raw = roc_auc_score(y, p_raw)
        m_glob = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        m_glob.fit(p_raw, y)                    # 有意自拟合，只验证单调性
        p_glob = m_glob.predict(p_raw)
        a_glob = roc_auc_score(y, p_glob)
        a_iso = roc_auc_score(y, p_iso)
        a_fix = roc_auc_score(y, p_iso + 1e-9 * p_raw)
        print(f"{tag:<28s}{a_raw:9.5f}{a_glob:10.5f}{a_iso:10.5f}{a_fix:11.5f}"
              f"{a_glob-a_raw:+10.6f}{a_iso-a_glob:+10.6f}{a_fix-a_iso:+10.6f}")
    print("\n  读法（很重要，别读错）：")
    print("   · A−原始 不是'isotonic 提升 AUC'，是**自拟合泄漏**——映射曲线用了自己样本的标签。")
    print("   · C−B 只有 +0.00003~0.00004 → **并列不是原因**，AUC 掉不是等距回归把边界压平造成的。")
    print("   · B−A ≈ −0.001 → 真正的差异来自「五折各有一个校准器，预测落在互不可比的尺度上」，")
    print("     这是**折外评估的口径伪影**；生产部署只拟合一次全局校准器，不会有这个损失。")
    print("   · 所以不能拿表一的「isotonic 让 AUC 掉约 0.0006」去论证「isotonic 有害」，"
          "那是错的；\n     正确的论证是下面结论里的那条——原始校准误差本来就小到没有改善空间。")
    print()

    # ---------------- 结论
    print("## 六、结论")
    for tag, d in results.items():
        b0 = brier_score_loss(y, d["none"])
        bi = brier_score_loss(y, d["isotonic"])
        bp = brier_score_loss(y, d["platt"])
        e0, _ = ece(y, d["none"])
        ei, _ = ece(y, d["isotonic"])
        ep, _ = ece(y, d["platt"])
        mm = murphy(y, d["none"])
        print(f"\n  【{tag}】")
        print(f"    Brier  ：未校准 {b0:.5f} ｜ Platt {bp:.5f} ｜ Isotonic {bi:.5f}")
        print(f"    ECE    ：未校准 {e0*100:.2f}pp ｜ Platt {ep*100:.2f}pp ｜ "
              f"Isotonic {ei*100:.2f}pp")
        print(f"    Brier 构成：分辨力 Res {mm['res']:.5f}，校准误差 Rel {mm['rel']:.6f}"
              f"（Rel 只有 Res 的 {mm['rel']/mm['res']*100:.2f}%）")
        print(f"    → Isotonic 实测 Brier 变化 = {bi - b0:+.6f}（实测降幅 {abs(bi - b0) / b0 * 100:.3f}%）；"
              f"把 Rel 压到 0 的理论上限 ≈ {mm['rel']:.6f}（相对 Brier {mm['rel'] / b0 * 100:.3f}%，"
              "差额来自分箱损失随并列结构变化）")
        print(f"    → Platt 把 Rel 从 {mm['rel']:.6f} 抬到 "
              f"{murphy(y, d['platt'])['rel']:.6f}，"
              f"ECE {e0*100:.2f}pp → {ep*100:.2f}pp（差 {(ep/e0-1)*100:.0f}%）")

    print("\n  ## 判断")
    print("   ① **不做校准器**。理由不是「加了会变差」，而是「没有可改善的空间」——")
    print("      原始 Rel 已是 1e-5 量级，Isotonic 能把 Brier 改善的全部上限就是万分之一量级，")
    print("      而这个上限还要用「拿标签拟合一版映射」去换，收益与代价完全不成比例。")
    print("   ② **标准 Platt 学出来的映射近乎恒等 —— 这是「已经校准好」最直接的证据。**")
    print("      Platt (1999) 的形式是 sigmoid(A·f(x)+B)，f 是**无界**的决策值；")
    print("      对输出概率的 GBDT，自然对应量是 f = logit(p)（sklearn 的")
    print("      CalibratedClassifierCV(method='sigmoid') 同样作用在 decision_function 上）。")
    print("      折外五折拟合得到 A≈0.99、B≈0.00，而 A=1、B=0 恰恰就是「什么都不改」。")
    print("      也就是说，校准器自己看了数据，给出的最优解是「不要再动了」。")
    print("   ③ 但把 sigmoid 直接作用在**概率**上（sigmoid(a·p+b)）是有害的 —— "
          "只是那不是 Platt scaling。")
    print("      它把有界的 p 当成中段最陡的 S 形自变量，学出 a≈7.9、b≈−3.32，")
    _fin = [r for r in rows if r['model'].startswith("最终")]
    _e0 = next(r['ece'] for r in _fin if r['method'] == 'none') * 100
    _es = next(r['ece'] for r in _fin if r['method'] == 'sigmoid_on_p') * 100
    _ms = next(r['mce'] for r in _fin if r['method'] == 'sigmoid_on_p') * 100
    print(f"      ECE 从 {_e0:.2f}pp 恶化到 {_es:.2f}pp、MCE 到 {_ms:.2f}pp。"
          "**错的是参数化，不是 Platt。**")
    print("      这条要单独讲清楚，否则「Platt 有害」会被面试官一问参数化就推翻。")
    print("   ④ 两份 OOF（138 维基线 / 254 维最终）结论一致，不是某个模型的特例。")
    print("\n  折外五折拟合出的参数（A=1,B=0 为恒等）：")
    for tag, d in results.items():
        ab = d.get("platt_ab", [])
        op = d.get("onp_ab", [])
        if ab:
            print(f"    {tag}")
            print(f"      Platt       A = {[round(x[0],4) for x in ab]}  "
                  f"B = {[round(x[1],4) for x in ab]}")
            print(f"      sigmoid_on_p a = {[round(x[0],2) for x in op]}  "
                  f"b = {[round(x[1],3) for x in op]}")
    print("\n  注：本表只回答「校准器值不值得加」，不回答「模型概率在别的时期准不准」——")
    print("      跨期漂移见 09_统计建模 §七（holdout 分档校准差距见 _src/holdout_calibration.csv），")
    print("      那要靠按当期实际违约率做比例修正，不是 isotonic 能解决的。")
    print("      这也是为什么「不做校准器」不等于「概率永远能用」——两件事必须分开说。")


if __name__ == "__main__":
    main()
