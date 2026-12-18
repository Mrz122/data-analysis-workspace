# -*- coding: utf-8 -*-
"""Step2 Top1 方案解剖：复现可信度验证 + 特征价值量化。

四个问题，全部用同一套 5 折切分（KFold shuffle=True, random_state=2019）
和同一套「祖传参数」回答，只改特征集合，保证可比。

  Q1 基准锚点：36 列（原始 28 + 8 衍生）能否复现 14.6627？
  Q2 8 个衍生特征总共值多少？→ 只用原始 28 列做对照
  Q3 8 个衍生特征各自值多少？→ 逐个 leave-one-out
  Q4 作者写的 get_features()（20 多列乘积/离散化）+ base_process（截断+log1p）
     到底有没有用？→ 作者本意版，分「含 mode bug」与「修正 mode」两种

结论只报数字与方向，不做因果断言——单次 5 折的 ±0.02 属于版本噪声，
低于这个幅度的差异一律记作「无差别」。
"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1_repro import LGB_PARAM_L1, build_frame, OUT, ROOT  # noqa: E402

P = dict(LGB_PARAM_L1, verbose=-1)   # 只压日志，不动任何超参
NOISE = 0.02                          # 版本/切分噪声带
DERIVED = ['话费稳定', '相比稳定', '缴费稳定', '当月是否去过豪华商场',
           '应用总使用次数', '缴费方式', '信用资格', '敏度占比']


def run_cv(X, y, tag):
    t0 = time.time()
    kf = KFold(n_splits=5, shuffle=True, random_state=2019)
    oof = np.full(len(y), np.nan)
    l1s, iters, gains = [], [], []
    for tr_idx, va_idx in kf.split(X, y):
        dtr = lgb.Dataset(X.iloc[tr_idx], y.iloc[tr_idx])
        dva = lgb.Dataset(X.iloc[va_idx], y.iloc[va_idx], reference=dtr)
        m = lgb.train(P, dtr, num_boost_round=6000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False),
                                 lgb.log_evaluation(0)])
        oof[va_idx] = m.predict(X.iloc[va_idx], num_iteration=m.best_iteration)
        l1s.append(m.best_score['valid_0']['l1'])
        iters.append(m.best_iteration)
        gains.append(m.feature_importance('gain'))
    oof_mae = float(np.abs(oof - y.values).mean())
    print(f'  {tag:34s} 列{len(X.columns):3d}  l1均值 {np.mean(l1s):8.4f}  '
          f'OOF {oof_mae:8.4f}  迭代中位 {int(np.median(iters)):5d}  '
          f'{time.time() - t0:5.1f}s')
    return {'tag': tag, 'n_feat': int(len(X.columns)),
            'mean_l1': round(float(np.mean(l1s)), 4),
            'oof_mae': round(oof_mae, 4),
            'fold_l1': [round(float(v), 4) for v in l1s],
            'iters': [int(v) for v in iters],
            'gain': pd.Series(np.mean(gains, axis=0), index=X.columns)}


def main():
    os.makedirs(OUT, exist_ok=True)
    df, n_drop, mode_sens = build_frame(False)
    lab = '信用分'
    X36 = df.loc[df[lab].notna(), (df.columns != lab) & (df.columns != '用户编码')]
    y = df.loc[df[lab].notna()][lab]

    rows, gains = [], {}

    print('=' * 84)
    print('Q1 基准锚点')
    print('=' * 84)
    r = run_cv(X36, y, 'Q1 基准 36 列')
    rows.append(r); gains['base36'] = r['gain']

    print('\n' + '=' * 84)
    print('Q2 只用原始 28 列（去掉全部 8 个衍生）')
    print('=' * 84)
    raw = [c for c in X36.columns if c not in DERIVED]
    r = run_cv(X36[raw], y, 'Q2 原始 28 列')
    rows.append(r)

    print('\n' + '=' * 84)
    print('Q3 逐个移除一个衍生特征（leave-one-out）')
    print('=' * 84)
    for c in DERIVED:
        cols = [x for x in X36.columns if x != c]
        r = run_cv(X36[cols], y, f'Q3 去掉「{c}」')
        rows.append(r)

    print('\n' + '=' * 84)
    print('Q4 作者本意版：get_features() + base_process() 全开')
    print('=' * 84)
    for tag, fix in [('Q4a 本意版·含 mode bug', False), ('Q4b 本意版·修正 mode', True)]:
        d2, _, _ = build_frame(True, fix_mode=fix)
        X2 = d2.loc[d2[lab].notna(), (d2.columns != lab) & (d2.columns != '用户编码')]
        y2 = d2.loc[d2[lab].notna()][lab]
        r = run_cv(X2, y2, tag)
        r['n_train'] = int(len(y2))
        rows.append(r)

    # ---------------- 汇总 ----------------
    base = rows[0]
    print('\n' + '=' * 84)
    print('汇总（正数 = 比基准差；负数 = 比基准好）')
    print('=' * 84)
    print(f'{"方案":34s} {"列数":>4s} {"l1均值":>9s} {"Δ vs 基准":>10s} {"判定":>10s}')
    for r in rows:
        d = r['mean_l1'] - base['mean_l1']
        verdict = '无差别' if abs(d) < NOISE else ('变差' if d > 0 else '变好')
        print(f'{r["tag"]:34s} {r["n_feat"]:4d} {r["mean_l1"]:9.4f} '
              f'{d:+10.4f} {verdict:>10s}')

    print('\n' + '=' * 84)
    print('基准模型特征重要性 top 15（gain，5 折平均）')
    print('=' * 84)
    g = gains['base36'].sort_values(ascending=False)
    tot = g.sum()
    for i, (k, v) in enumerate(g.head(15).items(), 1):
        flag = ' ★衍生' if k in DERIVED else ''
        print(f'{i:2d}. {k:30s} {v:12.1f}  {v / tot * 100:5.2f}%{flag}')
    zero = [k for k, v in g.items() if v == 0]
    print(f'\n零 gain 特征：{len(zero)} 个 {zero if zero else ""}')

    out = {
        'noise_band': NOISE,
        'runs': [{k: v for k, v in r.items() if k != 'gain'} for r in rows],
        'gain_base36': {k: round(float(v), 1) for k, v in g.items()},
    }
    with open(f'{OUT}/step2_ablation.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f'\n结果已存 {OUT}/step2_ablation.json')


if __name__ == '__main__':
    main()
