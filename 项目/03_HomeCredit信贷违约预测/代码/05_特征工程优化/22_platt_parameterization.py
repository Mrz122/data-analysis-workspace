# -*- coding: utf-8 -*-
"""项目3 补测：Platt 的两种参数化。

背景：21_calibration_audit.py 里 Platt 用 LogisticRegression().fit(p, y)，
即 p_cal = sigmoid(a·p + b) —— 直接在**概率**上套 sigmoid。
但 Platt (1999) 原文是 sigmoid(A·f(x)+B)，f(x) 是 SVM 的无界决策值；
sklearn 的 CalibratedClassifierCV(method='sigmoid') 也是对 logit/decision_function 做 sigmoid。

对输出概率的模型，自然移植是 f = logit(p)。两者不是同一族映射，结论必须分开报。

零重训，读已存档 OOF。
"""
import os
import pathlib
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

sys.stdout.reconfigure(encoding='utf-8')
# 路径以本文件为基准：项目/03_HomeCredit信贷违约预测/代码/05_特征工程优化/
PROJ = pathlib.Path(__file__).resolve().parents[2]
OUT = str(PROJ.parent / '90_其他分析项目' / '算法研究' / '03_复现_HomeCredit' / 'output')
KEY, TARGET = 'SK_ID_CURR', 'TARGET'
N_RECENT, SEED_CV, NF = 5000, 42, 5


def ece(y, p, n_bins=10):
    o = np.argsort(p); y, p = y[o], p[o]
    tot = 0.0
    for idx in np.array_split(np.arange(len(p)), n_bins):
        tot += len(idx) / len(p) * abs(y[idx].mean() - p[idx].mean())
    return tot


def murphy(y, p, n_bins=10):
    ybar = y.mean(); unc = ybar * (1 - ybar)
    o = np.argsort(p); ys, ps = y[o], p[o]
    rel = res = 0.0
    for idx in np.array_split(np.arange(len(p)), n_bins):
        w = len(idx) / len(p)
        rel += w * (ps[idx].mean() - ys[idx].mean()) ** 2
        res += w * (ys[idx].mean() - ybar) ** 2
    return rel, res, unc


def logit(p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_sigmoid_on(x, y):
    m = LogisticRegression(solver='lbfgs', max_iter=2000, C=1e6)
    m.fit(x.reshape(-1, 1), y)
    return float(m.coef_[0][0]), float(m.intercept_[0]), m


def main():
    df = pd.read_csv(os.path.join(OUT, 'wide_table_v4.csv'), usecols=[KEY, TARGET, 'DAYS_ID_PUBLISH'])
    # 必须用 drop(index) 而不是 sort 后 iloc —— 后者会改变行序，OOF 就对不上了
    recent = df.sort_values('DAYS_ID_PUBLISH', ascending=False).head(N_RECENT).index
    df = df.drop(recent).reset_index(drop=True)
    y = df[TARGET].to_numpy().astype(int)

    res = {}
    for tag, fn in [('最终 LightGBM', 'oof_final_v2.npy'), ('基线 LightGBM', 'oof_base.npy')]:
        p = np.load(os.path.join(OUT, fn))
        assert len(p) == len(y), (len(p), len(y))
        skf = StratifiedKFold(n_splits=NF, shuffle=True, random_state=SEED_CV)
        folds = list(skf.split(np.zeros(len(y)), y))

        out = {m: np.zeros_like(p) for m in ('p_on_p', 'p_on_logit', 'iso')}
        coef = {'p_on_p': [], 'p_on_logit': []}
        for tr, va in folds:
            a, b, m = fit_sigmoid_on(p[tr], y[tr])                   # sigmoid(a·p+b)
            out['p_on_p'][va] = m.predict_proba(p[va].reshape(-1, 1))[:, 1]
            coef['p_on_p'].append((a, b))

            A, B, m2 = fit_sigmoid_on(logit(p[tr]), y[tr])           # sigmoid(A·logit(p)+B)
            out['p_on_logit'][va] = 1 / (1 + np.exp(-(A * logit(p[va]) + B)))
            coef['p_on_logit'].append((A, B))

            iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
            iso.fit(p[tr], y[tr])
            out['iso'][va] = iso.predict(p[va])

        print('=' * 92)
        print(f'【{tag}】n={len(y):,}  正例率={y.mean()*100:.3f}%  OOF 均值={p.mean()*100:.3f}%')
        print('=' * 92)
        print(f'{"处理":<34s}{"Brier":>10s}{"ECE":>9s}{"AUC":>10s}{"预测均值":>10s}')
        print('-' * 92)
        rows = []
        for name, arr, extra in [
            ('未校准', p, ''),
            ('Platt-A  sigmoid(a·p+b)  [现脚本]', out['p_on_p'], ''),
            ('Platt-B  sigmoid(A·logit(p)+B)  [标准]', out['p_on_logit'], ''),
            ('Isotonic  折外', out['iso'], ''),
        ]:
            r = (name, brier_score_loss(y, arr), ece(y, arr), roc_auc_score(y, arr), arr.mean(), extra)
            rows.append(r)
            print(f'{name:<34s}{r[1]:10.5f}{r[2]*100:8.2f}pp{r[3]:10.5f}{r[4]*100:9.3f}%')

        print(f'\n  折外拟合出的参数（5 折）：')
        print(f'    A 版 sigmoid(a·p+b)      : a = {[round(x[0],3) for x in coef["p_on_p"]]}')
        print(f'                               b = {[round(x[1],3) for x in coef["p_on_p"]]}')
        print(f'    B 版 sigmoid(A·logit+B)  : A = {[round(x[0],4) for x in coef["p_on_logit"]]}')
        print(f'                               B = {[round(x[1],3) for x in coef["p_on_logit"]]}')

        # 全局拟合（诊断用，含自拟合）
        A_g, B_g, _ = fit_sigmoid_on(logit(p), y)
        p_g = 1 / (1 + np.exp(-(A_g * logit(p) + B_g)))
        rel, res_m, unc = murphy(y, p)
        print(f'\n  全局 A 版（自拟合诊断）：A={A_g:.5f}  B={B_g:.4f}  '
              f'→ 输出区间 [{p_g.min()*100:.2f}%, {p_g.max()*100:.2f}%]')
        print(f'  该输出的 Brier={brier_score_loss(y, p_g):.5f}  常数基线={unc:.5f}  '
              f'AUC={roc_auc_score(y, p_g):.4f}')
        print(f'  未校准 Murphy：Rel={rel:.7f}  Res={res_m:.5f}  Unc={unc:.5f}  '
              f'Rel/Res={rel/res_m*100:.3f}%')
        res[tag] = dict(rows=rows, p=p, y=y, rel=rel, res_m=res_m, unc=unc,
                        Ag=A_g, Bg=B_g, p_g=p_g)
        print()

    # 交叉验证：A 版是不是「单调但不改变排序」
    print('=' * 92)
    print('单调性核验：A 版 sigmoid(a·p+b) 是否真的保序')
    print('=' * 92)
    for tag, d in res.items():
        p, yy = d['p'], d['y']
        a_rows = d['rows'][1][3]
        # 用单折参数在全体上映射，看 Spearman
        a, b, _ = fit_sigmoid_on(p, yy)
        mapped = 1 / (1 + np.exp(-(a * p + b)))
        from scipy.stats import spearmanr
        rho = spearmanr(p, mapped).statistic
        print(f'  {tag:<20s} a={a:6.3f} b={b:7.3f}  Spearman={rho:.8f}  '
              f'AUC {roc_auc_score(yy,p):.5f} → {roc_auc_score(yy,mapped):.5f}')

    print('\n结论见文末说明。')


if __name__ == '__main__':
    main()
