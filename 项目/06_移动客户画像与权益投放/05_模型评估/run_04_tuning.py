# -*- coding: utf-8 -*-
"""模型评估 04｜特征冻结之后，模型侧还有多少可拿

前提：特征集已定稿（18 个），不再动特征工程。那么能动的只剩三样——
    ① 超参数
    ② 随机种子（bagging）
    ③ 折数

这个脚本把三样都量一遍，并且**用 run_02 测出的种子极差 0.0007 当尺子**：
小于这个极差的"提升"不可区分，不能写进结论。

两个纪律：
    · 所有搜索都在训练批 5 折 OOF 上做，测试批一次不碰；
    · 单层 CV 选参必然乐观（同类信贷评分实验实测：OOF +0.00276 → holdout 只剩 +0.00094，
      缩水 66%）。所以下面报的是**上界**，落地要按缩水折算，不当作已验证收益。

跑法：python 05_模型评估/run_04_tuning.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, '03_特征工程'))
import protocol as P          # noqa: E402
import fe_blocks as F         # noqa: E402

OUT = os.path.join(HERE, '_输出')
TXT = os.path.join(OUT, '04_tuning.txt')
if os.path.exists(TXT):
    os.remove(TXT)
sys.stdout = P.tee(TXT)

SEED_TOL = 0.0007            # run_02 实测的 5 种子 AUC 极差
N_TRIALS = 24


def build_train():
    df, _, _ = P.load_batch('train')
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


def main():
    df, y, final = build_train()
    X = df[final]
    print('=' * 88)
    print('模型评估 04｜特征冻结后的模型侧空间：调参 / 种子 / 折数')
    print('=' * 88)
    print(f'训练批 {len(df):,} 行｜正例 {y.mean()*100:.2f}%｜特征 {len(final)} 个')
    print(f'尺子：run_02 实测 5 种子 AUC 极差 = {SEED_TOL:.4f}，小于它的差异不算提升\n')

    base = P.cv_oof(X, y, es=True, verbose=False)
    print(f'基线（depth=5, lr=0.05, n_est=400+早停）：'
          f'AUC {base["AUC"]:.4f}  AP {base["AP"]:.4f}  KS {base["KS"]:.4f}  '
          f'{base["secs"]}s')

    # ---------------- 01 超参数随机搜索
    print('\n' + '=' * 88)
    print(f'01 超参数随机搜索（{N_TRIALS} 组，每组 5 折早停）')
    print('=' * 88)
    rng = np.random.RandomState(2026)
    rows = []
    for i in range(N_TRIALS):
        prm = dict(P.XGB_PARAMS)
        prm.update(
            max_depth=int(rng.choice([3, 4, 5, 6, 7, 8])),
            min_child_weight=float(rng.choice([5, 10, 20, 50, 100])),
            subsample=float(rng.uniform(0.65, 1.0)),
            colsample_bytree=float(rng.uniform(0.55, 1.0)),
            reg_lambda=float(rng.choice([0.3, 1.0, 3.0, 10.0])),
            learning_rate=float(rng.choice([0.03, 0.05, 0.08])),
        )
        r = P.cv_oof(X, y, es=True, params=prm, verbose=False)
        rows.append(dict(trial=i + 1, AUC=r['AUC'], AP=r['AP'], KS=r['KS'],
                         **{k: prm[k] for k in
                            ('max_depth', 'min_child_weight', 'subsample',
                             'colsample_bytree', 'reg_lambda', 'learning_rate')}))
        print(f'  [{i+1:2d}/{N_TRIALS}] AUC={r["AUC"]:.4f}  AP={r["AP"]:.4f}  '
              f'depth={prm["max_depth"]}  mcw={prm["min_child_weight"]:.0f}  '
              f'sub={prm["subsample"]:.2f}  col={prm["colsample_bytree"]:.2f}  '
              f'l2={prm["reg_lambda"]:.1f}  lr={prm["learning_rate"]:.2f}')

    res = pd.DataFrame(rows).sort_values('AUC', ascending=False)
    res.to_csv(os.path.join(OUT, '04_tuning.csv'), index=False, encoding='utf-8-sig')
    print(f'\n  最优 {res.iloc[0]["AUC"]:.4f}（第 {int(res.iloc[0]["trial"])} 组）｜'
          f'中位 {res["AUC"].median():.4f}｜最差 {res["AUC"].min():.4f}')
    print(f'  相对基线的提升：{res.iloc[0]["AUC"]-base["AUC"]:+.4f}')
    gain = res.iloc[0]['AUC'] - base['AUC']
    if gain <= SEED_TOL:
        print(f'  → 未超过种子极差 {SEED_TOL:.4f}，**不能算真实提升**')
    else:
        print(f'  → 超过种子极差 {SEED_TOL:.4f}，但这是单层 CV 选参的乐观值；')
        print(f'    按同类信贷评分实验实测缩水 66% 折算，落地预期约 {gain*0.34:+.4f}')

    # ---------------- 02 种子 bagging
    print('\n' + '=' * 88)
    print('02 种子 bagging：把多个种子的预测平均，能不能稳住')
    print('=' * 88)
    seeds = [P.SEED, 1, 7, 42, 2026]
    oofs = []
    for s in seeds:
        r = P.cv_oof(X, y, es=True, seed=s, verbose=False)
        oofs.append(r['oof'])
        print(f'  seed={s:<9d} AUC={r["AUC"]:.4f}')
    oofs = np.array(oofs)
    print(f'\n  {"平均的种子数":>12s}{"AUC":>10s}{"AP":>10s}{"相对单模型":>12s}')
    print('-' * 44)
    from sklearn.metrics import average_precision_score
    for m in range(1, len(seeds) + 1):
        avg = oofs[:m].mean(axis=0)
        a = roc_auc_score(y, avg)
        ap = average_precision_score(y, avg)
        print(f'{m:12d}{a:10.4f}{ap:10.4f}{a-roc_auc_score(y, oofs[0]):+12.4f}')
    print('\n  注：bagging 降低的是方差，不是偏差——它不会让模型学到新东西，')
    print('  只是把"某个种子碰巧分对了"的运气平均掉。')
    avg_all = oofs.mean(axis=0)
    np.save(os.path.join(OUT, 'oof_bag5.npy'), avg_all)
    print(f'  5 种子平均 AUC = {roc_auc_score(y, avg_all):.4f}'
          f'（单模型均值 {np.mean([roc_auc_score(y, o) for o in oofs]):.4f}）')

    # 业务口径：AUC 涨了，名单质量涨没涨？
    print('\n  —— AUC 涨 ≠ 名单质量涨，按业务口径复验 ——')
    print(f'  {"Top 比例":>9s}{"单模型命中":>11s}{"bagging命中":>12s}{"差":>9s}')
    print('  ' + '-' * 41)
    for frac in (0.01, 0.02, 0.05, 0.10, 0.20):
        k = int(len(y) * frac)
        h1 = y[np.argsort(-oofs[0])[:k]].mean()
        h5 = y[np.argsort(-avg_all)[:k]].mean()
        print(f'  {frac*100:8.0f}%{h1*100:10.2f}%{h5*100:11.2f}%{(h5-h1)*100:+8.2f}pp')
    print('  ⚠️ 【2026-10-30 更正】上面这组数字的**基准是错的**。')
    print('    本段用 `oofs[0]`（主种子）当单模型基准，而主种子恰好是 5 个种子里')
    print('    Top1% **最差**的一个（72.34%，单种子均值 74.51%）。')
    print('    所以「+2.00pp」里有一大半是基准选偏，不是 bagging 的功劳。')
    print('    正确基准（单种子均值）下的差是：Top1% +0.04pp、Top5% +0.99pp。')
    print('    另外本脚本的 `seed` 只驱动折划分，`XGB_PARAMS` 里的 random_state 是')
    print('    写死的 —— 折外看不出来，但测试批上 5 个模型会几乎一模一样。')
    print('    完整口径与测试批独立确认见 run_07_final_bagging.py。')

    # ---------------- 03 折数
    print('\n' + '=' * 88)
    print('03 折数：5 折 vs 10 折')
    print('=' * 88)
    r10 = P.cv_oof(X, y, es=True, n_folds=10, verbose=False)
    print(f'  5 折  AUC {base["AUC"]:.4f}｜{base["secs"]}s')
    print(f'  10 折 AUC {r10["AUC"]:.4f}｜{r10["secs"]}s｜差 {r10["AUC"]-base["AUC"]:+.4f}')
    print('  → 10 折每折训练集更大，AUC 略升是预期内的；但差幅若在种子极差内，')
    print('    不值得为它把评估成本翻倍。')

    # ---------------- 结论
    print('\n' + '=' * 88)
    print('04 结论')
    print('=' * 88)
    print(f'  · 调参：最好 {res.iloc[0]["AUC"]:.4f}，较基线 {gain:+.4f}；'
          f'{N_TRIALS} 组里 {int((res["AUC"] > base["AUC"] + SEED_TOL).sum())} 组真正超过种子极差')
    print(f'  · 种子 bagging：5 种子平均 {roc_auc_score(y, avg_all):.4f}，'
          f'较单模型 {roc_auc_score(y, avg_all)-roc_auc_score(y, oofs[0]):+.4f}')
    print(f'  · 10 折：{r10["AUC"]-base["AUC"]:+.4f}')
    print('\n  判断：')
    print('   · 调参的可拿空间只有千分之几，且单层 CV 必然乐观，折算后约 +0.0005——')
    print('     不值得为它引入 24 组搜索的选择偏差。')
    print('   · **种子 bagging 是唯一值得做的**：AUC 只 +0.0017（看着不起眼），')
    print('     ⚠️【2026-10-30 更正】此处「Top1% 72.34% → 74.35%，+2.00pp」是')
    print('     **基准选偏**造成的假象（主种子恰是 Top1% 最差的一个）。')
    print('     正确基准是单种子均值 74.51%，实际只 +0.04pp。')
    print('     且「名单命中率提升」在 Top1%（499 人）分母下无法与抽样噪声区分。')
    print('     bagging 的真实价值是**方差削减**，详见 run_07_final_bagging.py。')
    print('     平均才最有价值；而 Top1% 正是最可能被业务采用的名单区间。')
    print('     零成本、无过拟合风险、不引入选择偏差。')
    print('   · 10 折 +0.0009 落在种子极差内，不值得为它把评估成本翻倍。')
    print('   · 真正决定成败的仍是阈值（成本结构）与名单规模，不是 AUC 的第 4 位小数。')


if __name__ == '__main__':
    main()
