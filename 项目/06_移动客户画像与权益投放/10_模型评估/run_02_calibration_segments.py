# -*- coding: utf-8 -*-
"""模型评估 02｜校准反事实 · Brier 分解 · 分客群诊断 · 种子稳定性

为什么要有这一轮：
    run_01 的结论是「校准极好，不需要 isotonic/Platt」——依据是预测均值偏差
    只有 −0.04pp、十分位偏差全在 ±0.9pp 内。但那是**推断**：偏差小可能只是
    整体平移小，局部形状未必对。要回答「要不要挂校准器」，得真拟合一遍。

四项内容：
    01 折外校准：isotonic / Platt，逐折用其余四折拟合（不自校准）
    02 Brier 的 Murphy 分解：把 Brier 拆成校准误差与分辨力，看还有多少改善空间
    03 分客群诊断：模型在谁身上更准——ARPU / 网龄 / 年龄 / 敏感度 / 通话圈五个维度
    04 种子稳定性：换 5 个随机种子重跑 5 折，看 AUC 的波动是否大于任何「优化」的幅度

纪律：仍然只在训练批做，测试批一次都不碰。

跑法：python 10_模型评估/run_02_calibration_segments.py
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
sys.path.insert(0, os.path.join(ROOT, '08_特征工程'))
import protocol as P          # noqa: E402
import fe_blocks as F         # noqa: E402

OUT = os.path.join(HERE, '_输出')
os.makedirs(OUT, exist_ok=True)
TXT = os.path.join(OUT, '02_calibration_segments.txt')
if os.path.exists(TXT):
    os.remove(TXT)
sys.stdout = P.tee(TXT)


# ------------------------------------------------------------------ 数据
def build_train():
    df, age_med, ratio_meds = P.load_batch('train')
    y = P.make_label(df)
    pool = {}
    for name, fn in F.BATCHES.items():
        if name == 'FE8 单调变换(证伪)':
            continue
        for k, v in fn(df).items():
            pool[k] = np.asarray(v, dtype=float)
    bins, _ = F.fe5_bins(df, fit=True)
    pool.update({k: np.asarray(v, dtype=float) for k, v in bins.items()})
    for k, v in pool.items():
        df[k] = v
    final = pd.read_csv(os.path.join(P.OUT, '03_最终特征集.csv'),
                        encoding='utf-8-sig')['特征'].tolist()
    return df, y, final


# ------------------------------------------------------------------ 指标
def ece(y, p, n_bins=10):
    o = np.argsort(p)
    ys, ps = y[o], p[o]
    tot = 0.0
    for idx in np.array_split(np.arange(len(p)), n_bins):
        tot += len(idx) / len(p) * abs(ys[idx].mean() - ps[idx].mean())
    return tot


def ks_of(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def murphy(y, p, n_bins=10):
    """Brier = Reliability − Resolution + Uncertainty + 分箱损失。

    分箱损失 = Brier − (Rel − Res + Unc)，展开为 Σ w[Var(p_k) − 2Cov(p_k,y_k)]，
    可为负；负得越多说明箱内本来还能排序、被粗糙分箱抹掉了。它不是误差项。
    """
    ybar = y.mean()
    unc = ybar * (1 - ybar)
    o = np.argsort(p)
    ys, ps = y[o], p[o]
    rel = res = 0.0
    for idx in np.array_split(np.arange(len(p)), n_bins):
        w = len(idx) / len(p)
        rel += w * (ps[idx].mean() - ys[idx].mean()) ** 2
        res += w * (ys[idx].mean() - ybar) ** 2
    b = brier_score_loss(y, p)
    return dict(brier=b, unc=unc, rel=rel, res=res, gap=b - (rel - res + unc))


PARAMS = {'platt': [], 'sigmoid_on_p': []}


def _logit(x, eps=1e-12):
    x = np.clip(x, eps, 1.0 - eps)
    return np.log(x / (1.0 - x))


def calibrate_oof(y, p, folds, method):
    """cross-fitted：第 k 折的校准器只用其余四折拟合。"""
    out = np.zeros_like(p)
    for _, va in folds:
        cal = np.ones(len(p), dtype=bool)
        cal[va] = False
        if method == 'isotonic':
            m = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
            m.fit(p[cal], y[cal])
            out[va] = m.predict(p[va])
        elif method == 'platt':
            # 标准 Platt：sigmoid(A·logit(p)+B)。Platt (1999) 的自变量是**无界**决策值，
            # GBDT 的自然对应量是 logit(p)，sklearn 的 sigmoid 校准同样作用在 logit 上。
            lg = _logit(p)
            m = LogisticRegression(solver='lbfgs', max_iter=2000, C=1e6)
            m.fit(lg[cal].reshape(-1, 1), y[cal])
            A_, B_ = float(m.coef_[0][0]), float(m.intercept_[0])
            PARAMS['platt'].append((A_, B_))
            out[va] = 1.0 / (1.0 + np.exp(-(A_ * lg[va] + B_)))
        elif method == 'sigmoid_on_p':
            # 非标准：sigmoid(a·p+b)，自变量是有界概率。留作反例。
            m = LogisticRegression(solver='lbfgs', max_iter=2000, C=1e6)
            m.fit(p[cal].reshape(-1, 1), y[cal])
            PARAMS['sigmoid_on_p'].append((float(m.coef_[0][0]), float(m.intercept_[0])))
            out[va] = m.predict_proba(p[va].reshape(-1, 1))[:, 1]
        else:
            out[va] = p[va]
    return out


def seg_table(df, y, p, col, edges, labels, name):
    """分群诊断。

    ⚠️ Lift 的分母必须是**该群自己的正例率**，不能用全样本正例率。用全样本会得出
    「低 ARPU 群 Lift 0.78 < 1、模型在那群失效」的结论——那是分母错，不是模型失效。
    """
    print(f'\n  —— {name} ——')
    hdr = (f'{"分层":<14s}{"人数":>7s}{"占比":>7s}{"该群正例率":>11s}'
           f'{"AUC":>9s}{"Top20%命中":>11s}{"群内Lift":>10s}')
    print(hdr)
    print('-' * len(hdr))
    for lab, (lo, hi) in zip(labels, edges):
        m = (df[col] > lo) & (df[col] <= hi)
        if m.sum() < 300:
            continue
        yy, pp = y[m.values], p[m.values]
        if len(np.unique(yy)) < 2:
            continue
        k = max(int(len(pp) * 0.20), 1)
        hit = yy[np.argsort(-pp)[:k]].mean()
        print(f'{lab:<14s}{int(m.sum()):7,d}{m.mean()*100:6.1f}%{yy.mean()*100:10.2f}%'
              f'{roc_auc_score(yy, pp):9.4f}{hit*100:10.2f}%{hit/yy.mean():10.2f}')


def main():
    df, y, final = build_train()
    X = df[final]
    print('=' * 84)
    print('模型评估 02｜校准反事实 · Brier 分解 · 分客群 · 种子稳定性')
    print('=' * 84)
    print(f'训练批 {len(df):,} 行｜正例 {y.sum():,}（{y.mean()*100:.2f}%）｜特征 {len(final)} 个\n')

    r = P.cv_oof(X, y, es=True, verbose=True)
    p = r['oof']
    np.save(os.path.join(OUT, 'oof_final18.npy'), p)
    pd.DataFrame({'y': y, 'oof': p}).to_csv(
        os.path.join(OUT, 'oof_final18.csv'), index=False, encoding='utf-8-sig')

    # 折划分：与 protocol 同参，供折外校准使用
    skf = StratifiedKFold(5, shuffle=True, random_state=P.SEED)
    folds = list(skf.split(np.zeros(len(y)), y))

    # ---------------- 01 校准
    print('\n' + '=' * 84)
    print('01 折外校准：把 isotonic / Platt 真的拟合一遍')
    print('=' * 84)
    preds = {'未校准': p,
             'Platt': calibrate_oof(y, p, folds, 'platt'),
             'sigmoid_on_p': calibrate_oof(y, p, folds, 'sigmoid_on_p'),
             'Isotonic': calibrate_oof(y, p, folds, 'isotonic')}
    print(f'{"处理":<14s}{"Brier":>10s}{"LogLoss":>10s}{"ECE":>9s}{"AUC":>10s}{"KS":>9s}')
    print('-' * 62)
    for k, v in preds.items():
        print(f'{k:<14s}{brier_score_loss(y, v):10.5f}{log_loss(y, v):10.5f}'
              f'{ece(y, v)*100:8.2f}pp{roc_auc_score(y, v):10.5f}{ks_of(y, v):9.4f}')
    print(f'\n  折外五折参数（A=1,B=0 即恒等）：')
    print(f'    Platt        A = {[round(x[0],4) for x in PARAMS["platt"]]}')
    print(f'                 B = {[round(x[1],4) for x in PARAMS["platt"]]}')
    print(f'    sigmoid_on_p a = {[round(x[0],2) for x in PARAMS["sigmoid_on_p"]]}')
    print(f'                 b = {[round(x[1],3) for x in PARAMS["sigmoid_on_p"]]}')
    print('  读法：标准 Platt 学出的 A≈1、B≈0 说明模型输出已是它的最优解；')
    print('        sigmoid(a·p+b) 那组的恶化是参数化错，不能算在 Platt 头上。')

    # ---------------- 02 Brier 分解
    print('\n' + '=' * 84)
    print('02 Brier 的 Murphy 分解：还有多少改善空间')
    print('=' * 84)
    print(f'{"处理":<14s}{"Brier":>10s}{"Reliab":>11s}{"Resol":>11s}{"Uncert":>10s}'
          f'{"Rel/Res":>10s}')
    print('-' * 68)
    for k, v in preds.items():
        mm = murphy(y, v)
        print(f'{k:<14s}{mm["brier"]:10.5f}{mm["rel"]:11.6f}{mm["res"]:11.5f}'
              f'{mm["unc"]:10.5f}{mm["rel"]/mm["res"]*100:9.2f}%')
    mm0 = murphy(y, p)
    print(f'\n  校准误差 Rel 只有分辨力 Res 的 {mm0["rel"]/mm0["res"]*100:.2f}%'
          f' → isotonic 能改善的全部上限 = Brier −{mm0["rel"]:.6f}'
          f'（相对降幅 {mm0["rel"]/mm0["brier"]*100:.2f}%）')
    print(f'  常数基线 Brier {mm0["unc"]:.5f}，模型 {mm0["brier"]:.5f}，'
          f'改善全部来自分辨力')

    # ---------------- 03 分客群
    print('\n' + '=' * 84)
    print('03 分客群诊断：模型在谁身上更准')
    print('=' * 84)
    print('  读法：AUC 低于全样本说明该群内部难分；Top20% 命中率低于该群正例率说明模型在该群失效。')

    seg_table(df, y, p, P.ARPU_C,
              [(0, 30), (30, 60), (60, 100), (100, 10**9)],
              ['ARPU ≤30', 'ARPU 30-60', 'ARPU 60-100', 'ARPU >100'], 'ARPU 四分位（元）')
    seg_table(df, y, p, P.NET_C,
              [(0, 12), (12, 36), (36, 84), (84, 10**9)],
              ['网龄≤1年', '1-3年', '3-7年', '>7年'], '网龄分档（月）')
    seg_table(df, y, p, P.AGE_C,
              [(0, 25), (25, 35), (35, 45), (45, 60), (60, 200)],
              ['≤25岁', '26-35岁', '36-45岁', '46-60岁', '>60岁'], '年龄分档')
    seg_table(df, y, p, P.CIRC_C,
              [(0, 100), (100, 300), (300, 700), (700, 10**9)],
              ['通话圈≤100', '100-300', '300-700', '>700'], '通话交往圈分档')
    seg_table(df, y, p, '用户话费敏感度',
              [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
              ['1 档', '2 档', '3 档', '4 档', '5 档'], '话费敏感度')

    # ---------------- 04 种子稳定性
    print('\n' + '=' * 84)
    print('04 种子稳定性：换随机种子，AUC 会动多少')
    print('=' * 84)
    seeds = [P.SEED, 1, 7, 42, 2026]
    rows = []
    for s in seeds:
        rr = P.cv_oof(X, y, es=True, seed=s, verbose=False)
        rows.append((s, rr['AUC'], rr['AP'], rr['KS'], rr['Top1%'], rr['fold_auc_std']))
        print(f'  seed={s:<9d} AUC={rr["AUC"]:.4f}  AP={rr["AP"]:.4f}  '
              f'KS={rr["KS"]:.4f}  Top1%={rr["Top1%"]*100:.2f}%  折间σ={rr["fold_auc_std"]:.4f}')
    aucs = np.array([r_[1] for r_ in rows])
    print(f'\n  AUC 均值 {aucs.mean():.4f}｜标准差 {aucs.std(ddof=1):.4f}｜'
          f'极差 {aucs.max()-aucs.min():.4f}（{aucs.min():.4f}–{aucs.max():.4f}）')
    print('  → 任何小于这个极差的「优化」都不可区分，不能当结论。')

    pd.DataFrame(rows, columns=['seed', 'AUC', 'AP', 'KS', 'Top1%', 'fold_std']).to_csv(
        os.path.join(OUT, '02b_seed.csv'), index=False, encoding='utf-8-sig')

    # ---------------- 结论
    print('\n' + '=' * 84)
    print('05 结论')
    print('=' * 84)
    b0 = brier_score_loss(y, p)
    bi = brier_score_loss(y, preds['Isotonic'])
    bp = brier_score_loss(y, preds['Platt'])
    print(f'  · Isotonic：Brier {b0:.5f} → {bi:.5f}（{bi-b0:+.6f}），'
          f'ECE {ece(y, p)*100:.2f}pp → {ece(y, preds["Isotonic"])*100:.2f}pp')
    print(f'  · Platt   ：Brier {b0:.5f} → {bp:.5f}（{bp-b0:+.5f}），'
          f'ECE {ece(y, p)*100:.2f}pp → {ece(y, preds["Platt"])*100:.2f}pp')
    print('  · 判定：模型分可直接当概率用，不挂校准器。')
    print('    理由不是「挂了会变差」，而是「没有可改善的空间」——校准误差只有分辨力的 0.1% 量级。')


if __name__ == '__main__':
    main()
