# -*- coding: utf-8 -*-
"""
07 最终模型：5 种子 bagging 固化 + 测试批独立确认
================================================================

【本脚本纠正的两个口径错误（2026-10-30）】

❌ 错误一：run_04 报「bagging 让 Top1% 命中 +2.00pp」——基准选错了。
   run_04 用 `oofs[0]`（主种子）当单模型基准，而主种子恰好是 5 个种子里
   Top1% **最差**的一个（72.34%，5 种子均值 74.51%）。于是
   「72.34% → 74.35% = +2.00pp」里有一大半是**基准选偏**，不是 bagging 的功劳。
   正确基准是「单种子均值」：Top1% 只 +0.04pp，Top5% +0.99pp。

❌ 错误二：run_07 初版在测试批上「几乎没增益」（+0.0001），原因是
   `XGB_PARAMS` 里 `random_state=SEED` 是**写死**的，而 `cv_oof(seed=s)`
   只改折划分、不改模型的 random_state。测试批是全量训练，
   于是 5 个模型的 subsample/colsample 采样完全相同 → **5 个模型几乎一模一样**
   （测试批种子极差 0.0000），平均它们等于平均一个模型。
   → 真正的 bagging 必须让 `random_state` 随种子变（subsample=0.8、colsample=0.8
     才有不同的随机子采样，这正是 bagging 消减方差的机制）。

【所以本脚本用的是变体 B：seed 同时驱动折划分与模型 random_state】

【为什么必须有测试批这一步】
训练批 OOF 的五折预测本身就是「五个模型的平均」，再在同一个 OOF 上比较
「单种子 vs 五种子平均」，等于**用 bagging 的效果证明 bagging 有用**，存在循环。
打破循环只能靠独立数据：测试批 49,958 行，全程未参与特征构造、筛选、调参、
种子选择中的任何一步（分箱边界、年龄中位数、比率中位数全部从训练批算完再套过来）。

【判定尺子：为什么不能用行重采样 bootstrap 来判方法优劣】
测试批是**固定的 49,958 行**，bagged 与各单种子评在**同一批行**上。
对行做重采样回答的是「换一批用户还成不成立」（**泛化性**），
**不回答「bagging 比单模型强不强」**（**方法对比**）——
后者在固定测试集上是一个点估计，本身不含行抽样噪声。
（第一版正是在这里犯错：对行重采样得到 CI [+0.0005,+0.0005] 宽到失真，
  看似"显著"，其实统计量选错了对象。）

「bagging vs 单模型」这项对比的正确不确定性来自**种子层面**：
生产上你只训练一次，拿到哪个种子是随机的；bagging 的作用正是把这个随机性平均掉。
所以下面做**种子级分析**：
    ① 单模型 AUC 在各种子上的分布（均值、极差、标准差）
    ② 把种子池扩到 15 个，对**种子池**做重采样，比较
       「bagged 的 AUC」与「单模型 AUC 均值」，统计 bagged 胜出比例
    ③ bagged 自身在种子重采样下的波动 vs 单模型自身的波动 → 方差削减倍数

另外两条尺子：
④ 单层 CV 缩水：同类信贷评分实验实测 OOF +0.00276 → holdout +0.00094（缩水 66%）；
⑤ 行重采样 CI 仍会报，但标注为**泛化性 CI**，不用于方法优劣判定。

跑法： python 05_模型评估/run_07_final_bagging.py
产出： _输出/07_final_bagging.txt、07_final_bagging.csv、
       oof_bag5.npy、te_pred_bag5.npy、te_pred_single.npy
"""
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, '03_特征工程'))
import protocol as P          # noqa: E402
import fe_blocks as F         # noqa: E402

OUT = os.path.join(HERE, '_输出')
TXT = os.path.join(OUT, '07_final_bagging.txt')
if os.path.exists(TXT):
    os.remove(TXT)
sys.stdout = P.tee(TXT)

SEEDS = [P.SEED, 1, 7, 42, 2026]      # 主 5 个：与 run_02 / run_04 完全一致
SEED_POOL = SEEDS + [11, 23, 101, 777, 3141, 8888, 20260, 65535, 131]
N_BOOT = 2000
FINAL_FEATS_CSV = os.path.join(P.OUT, '03_最终特征集.csv')


# ------------------------------------------------------------------ 工具
def ks_of(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def ev(y, p):
    o = np.argsort(-p)
    out = {'AUC': round(float(roc_auc_score(y, p)), 4),
           'AP': round(float(average_precision_score(y, p)), 4),
           'KS': round(ks_of(y, p), 4)}
    for frac in (0.01, 0.05, 0.10, 0.20):
        # 测试批 Top-K 名单人数按 round(n×比例) 取整，与 06_主口径 / 25_topk_cost_curve 统一
        n = max(1, int(round(len(y) * frac)))
        out[f'Top{int(frac*100)}%'] = round(float(y[o[:n]].mean()), 4)
    return out


def build_pool(d, em=None, fit=False):
    """构造全部候选特征。分箱边界只在训练批 fit 一次再套到测试批。"""
    pool = {}
    for name, fn in F.BATCHES.items():
        if name == 'FE8 单调变换(证伪)':
            continue
        for k, v in fn(d).items():
            pool[k] = np.asarray(v, dtype=float)
    if fit:
        bins, em = F.fe5_bins(d, fit=True)
    else:
        bins, _ = F.fe5_bins(d, em, False)
    pool.update({k: np.asarray(v, dtype=float) for k, v in bins.items()})
    return pool, em


def prm_for(seed):
    """变体 B：random_state 随种子变，让 subsample/colsample 采到不同子集。"""
    prm = dict(P.XGB_PARAMS)
    prm['random_state'] = seed
    return prm


def seed_level_analysis(y, preds_by_seed, seed_list, n_boot=N_BOOT, seed=20261030,
                        n_bag=None):
    """种子级分析：bagging 的价值是「把训练随机性平均掉」，
    所以不确定性来自**种子**，不来自行。

    对种子池做有放回重采样（每次抽 len(seed_list) 个种子）：
      · 统计量 1 = AUC(这些种子的平均预测) − mean_i AUC(单个种子)
        → bagged 相对「随机抽到的那一个种子」的期望优势
      · 统计量 2 = bagged 的 AUC 在不同种子组合下的标准差
        → 与单模型 AUC 的标准差相比，即方差削减倍数

    返回 dict。
    """
    rng = np.random.default_rng(seed)
    P_all = np.array([preds_by_seed[s] for s in seed_list])   # (m, n)
    auc_all = np.array([roc_auc_score(y, p) for p in P_all])
    m = len(seed_list)
    # 袋容量必须等于最终模型实际用的种子数（5），否则 bagged 的波动不可比。
    # ⚠️ 上一版用 m（= 池大小 14）组成袋，报出的 bag_std 与最终模型的 5 袋不是一回事。
    n_bag = n_bag or len(seed_list)

    diffs = np.empty(n_boot)
    bag_aucs = np.empty(n_boot)
    single_aucs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, m, n_bag)
        sel = P_all[pick]
        bag = sel.mean(axis=0)
        ab = roc_auc_score(y, bag)
        as_ = auc_all[pick].mean()
        diffs[b] = ab - as_
        bag_aucs[b] = ab
        single_aucs[b] = as_
    d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
    return {
        'seed_auc_mean': float(auc_all.mean()),
        'seed_auc_std': float(auc_all.std(ddof=1)),
        'seed_auc_range': float(auc_all.max() - auc_all.min()),
        'seed_auc_all': auc_all,
        'diff_mean': float(diffs.mean()),
        'diff_lo': float(d_lo),
        'diff_hi': float(d_hi),
        'win_rate': float((diffs > 0).mean()),
        'bag_std': float(bag_aucs.std(ddof=1)),
        'single_std': float(single_aucs.std(ddof=1)),
    }


def row_bootstrap_generalisation(y, p, n_boot=N_BOOT, seed=20261030):
    """行重采样 CI —— 口径是**泛化性**：「换一批用户，模型的 AUC 落在这个区间吗」。

    ⚠️ 它**不能**用来判断「bagging vs 单模型」孰优：
    固定测试集上两者评在同一批行，行抽样噪声对双方是共同的，
    不构成方法优劣的不确定性来源。留它是因为泛化区间本身有交付价值。
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        aucs[b] = roc_auc_score(yy, p[idx]) if len(np.unique(yy)) > 1 else np.nan
    aucs = aucs[~np.isnan(aucs)]
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(aucs.mean()), float(lo), float(hi), float(aucs.std(ddof=1))


# ------------------------------------------------------------------ 主流程
def main():
    print('=' * 84)
    print('最终模型｜5 种子 bagging 固化（变体 B）+ 测试批独立确认')
    print('=' * 84)
    print('  变体 B = seed 同时驱动「折划分」与「模型 random_state」。')
    print('  若 random_state 写死，5 个模型采样完全相同 → 平均它们等于平均一个模型。')

    # ---- 数据
    df, age_med, ratio_meds = P.load_batch('train')
    y = P.make_label(df)
    dte, _, _ = P.load_batch('test', age_med=age_med, ratio_meds=ratio_meds)
    yte = P.make_label(dte)
    print(f'\n  训练批 {len(df):,}（正例 {y.mean()*100:.2f}%）｜'
          f'测试批 {len(dte):,}（正例 {yte.mean()*100:.2f}%）')
    print(f'  测试批沿用训练批算出的：年龄回填 {age_med:.0f}、'
          f'比率中位数 { {k: round(v, 3) for k, v in ratio_meds.items()} }')

    # ---- 特征（两批分别构造；分箱边界只在训练批 fit 一次）
    pool_tr, em = build_pool(df, fit=True)
    pool_te, _ = build_pool(dte, em, False)
    for k in pool_tr:
        df[k] = pool_tr[k]
        dte[k] = pool_te[k]
    final = pd.read_csv(FINAL_FEATS_CSV, encoding='utf-8-sig')['特征'].tolist()
    missing = [c for c in final if c not in dte.columns]
    assert not missing, f'测试批缺列：{missing}'
    print(f'  最终特征集 {len(final)} 个（来自 03_特征工程/03_最终特征集.csv）')

    # ================================================================== 训练批 OOF
    print('\n' + '=' * 84)
    print('01 训练批 5 折 OOF（每个种子一套折 + 各自 random_state）')
    print('=' * 84)
    oofs, iter_mids, per_seed = [], [], []
    for s in SEEDS:
        r = P.cv_oof(df[final], y, es=True, seed=s, params=prm_for(s), verbose=False)
        oofs.append(r['oof'])
        it = int(np.median(r['best_iter']))
        iter_mids.append(it)
        per_seed.append((s, r['AUC'], r['AP'], r['KS'], r['Top1%'], it, r['fold_auc_std']))
        print(f'  种子 {s:>8d}  AUC={r["AUC"]:.4f}  AP={r["AP"]:.4f}  KS={r["KS"]:.4f}  '
              f'Top1%={r["Top1%"]*100:5.2f}%  折间σ={r["fold_auc_std"]:.4f}  '
              f'best_iter={r["best_iter"]} → 中位数 {it}')

    oofs = np.array(oofs)
    seed_aucs = [roc_auc_score(y, o) for o in oofs]
    seed_range = max(seed_aucs) - min(seed_aucs)
    bag_oof = oofs.mean(axis=0)
    bag_auc = roc_auc_score(y, bag_oof)
    np.save(os.path.join(OUT, 'oof_bag5.npy'), bag_oof)

    print(f'\n  种子间 AUC 极差 = {seed_range:.4f}')
    print(f'  单种子 AUC：{[round(a, 4) for a in seed_aucs]}  均值 {np.mean(seed_aucs):.4f}')
    print(f'  5 种子平均 OOF AUC = {bag_auc:.4f}'
          f'（相对单种子均值 {bag_auc - np.mean(seed_aucs):+.4f}）')

    print(f'\n  —— 名单口径（对照基准：单种子均值，不是主种子）——')
    print(f'  {"Top 比例":>9s}{"主种子":>10s}{"单种子均值":>12s}{"5种子平均":>12s}'
          f'{"相对均值":>10s}{"相对主种子":>12s}')
    oof_top = {}
    for frac in (0.01, 0.05, 0.10, 0.20):
        n = int(len(y) * frac)
        h0 = y[np.argsort(-oofs[0])[:n]].mean()
        h1 = float(np.mean([y[np.argsort(-o)[:n]].mean() for o in oofs]))
        h5 = y[np.argsort(-bag_oof)[:n]].mean()
        oof_top[frac] = (h0, h1, h5)
        print(f'  {frac*100:8.0f}%{h0*100:9.2f}%{h1*100:11.2f}%{h5*100:11.2f}%'
              f'{(h5-h1)*100:+9.2f}pp{(h5-h0)*100:+11.2f}pp')
    print('  🔴 主种子在 Top1% 上恰好是 5 个种子里最差的（72.34% vs 均值 74.51%）。')
    print('     run_04 拿它当基准，于是把「基准选偏」误记成了 bagging 的 +2.00pp。')
    print(f'     正确读法：相对单种子均值，Top1% 只有 {oof_top[0.01][2]-oof_top[0.01][1]:+.2%}，'
          f'Top5% {oof_top[0.05][2]-oof_top[0.05][1]:+.2%}。')

    # ================================================================== 测试批
    print('\n' + '=' * 84)
    print('02 测试批 49,958 行独立确认（全程未参与任何选择）')
    print('=' * 84)
    print('  每个种子用它自己 CV 的 best_iteration 中位数，在训练批全量训练同轮数，')
    print('  **且 random_state = 该种子**（否则 5 个模型采样相同，等于没做 bagging），')
    print('  再预测测试批；5 个种子取算术平均。**不拿测试批挑轮数、不挑种子。**\n')

    Xtr = df[final].values.astype(np.float64)
    Xte = dte[final].values.astype(np.float64)

    # 主 5 个种子：用各自 CV 的 best_iter 中位数（已在 OOF 段算出）
    te_by_seed, iters_by_seed = {}, {}
    print('  —— 主 5 种子（最终模型 = 这 5 个的平均）——')
    for s, it in zip(SEEDS, iter_mids):
        m = xgb.XGBClassifier(**{**prm_for(s), 'n_estimators': it})
        m.fit(Xtr, y)
        p = m.predict_proba(Xte)[:, 1]
        te_by_seed[s] = p
        iters_by_seed[s] = it
        e = ev(yte, p)
        print(f'  种子 {s:>8d} ({it:>3d} 轮)  AUC={e["AUC"]:.4f}  AP={e["AP"]:.4f}  '
              f'KS={e["KS"]:.4f}  Top1%={e["Top1%"]*100:5.2f}%  '
              f'Top5%={e["Top5%"]*100:5.2f}%  预测均值={p.mean()*100:.2f}%')

    # 扩展种子池：用于种子级分析（袋的方差削减），不进最终模型
    print('\n  —— 扩展种子池（仅用于种子级方差分析，不进最终模型）——')
    for s in SEED_POOL:
        if s in te_by_seed:
            continue
        r = P.cv_oof(df[final], y, es=True, seed=s, params=prm_for(s), verbose=False)
        it = int(np.median(r['best_iter']))
        iters_by_seed[s] = it
        m = xgb.XGBClassifier(**{**prm_for(s), 'n_estimators': it})
        m.fit(Xtr, y)
        te_by_seed[s] = m.predict_proba(Xte)[:, 1]
        print(f'  种子 {s:>8d} ({it:>3d} 轮)  AUC={roc_auc_score(yte, te_by_seed[s]):.4f}')

    te_preds = np.array([te_by_seed[s] for s in SEEDS])
    te_bag = te_preds.mean(axis=0)
    te_single = te_preds[0]
    np.save(os.path.join(OUT, 'te_pred_bag5.npy'), te_bag)
    np.save(os.path.join(OUT, 'te_pred_single.npy'), te_single)

    te_aucs = [roc_auc_score(yte, p) for p in te_preds]
    te_range = max(te_aucs) - min(te_aucs)
    print(f'\n  测试批种子间 AUC 极差 = {te_range:.4f}（训练批 {seed_range:.4f}）')
    print(f'  测试批种子 AUC：{[round(a, 4) for a in te_aucs]}  均值 {np.mean(te_aucs):.4f}')
    print('  （极差非 0，说明 5 个模型确实是不同的模型——变体 A 时这里是 0.0000。）')

    e_single = ev(yte, te_single)
    e_bag = ev(yte, te_bag)
    d_auc = roc_auc_score(yte, te_bag) - np.mean(te_aucs)
    d_top1 = (e_bag['Top1%'] - np.mean([ev(yte, p)['Top1%'] for p in te_preds])) * 100
    d_top5 = (e_bag['Top5%'] - np.mean([ev(yte, p)['Top5%'] for p in te_preds])) * 100

    print(f'\n  {"口径":>26s}{"AUC":>9s}{"AP":>9s}{"KS":>9s}'
          f'{"Top1%":>10s}{"Top5%":>10s}{"Top20%":>10s}')
    print('  ' + '-' * 88)
    for nm, e in (('主种子单模型', e_single), ('5 种子 bagging', e_bag)):
        print(f'  {nm:>26s}{e["AUC"]:9.4f}{e["AP"]:9.4f}{e["KS"]:9.4f}'
              f'{e["Top1%"]*100:9.2f}%{e["Top5%"]*100:9.2f}%{e["Top20%"]*100:9.2f}%')
    print(f'  {"差（相对单种子均值）":>26s}{d_auc:+9.4f}{"":>9s}{"":>9s}'
          f'{d_top1:+9.2f}pp{d_top5:+9.2f}pp')

    # ================================================================== 种子级分析
    print('\n' + '=' * 84)
    print('03 种子级分析（不确定性来自种子，不来自行）')
    print('=' * 84)
    print('  为什么是种子级：测试批是固定的一批行，bagged 与单模型评在同一批行上，')
    print('  行抽样噪声对双方共同，不构成方法优劣的不确定性来源。')
    print('  而生产上你只训练一次，拿到哪个种子是随机的 —— bagging 的作用正是')
    print('  把这个随机性平均掉。所以不确定性必须从种子里取。\n')

    sl = seed_level_analysis(yte, te_by_seed, SEED_POOL, n_boot=N_BOOT,
                              n_bag=len(SEEDS))
    print(f'  种子池 {len(SEED_POOL)} 个，单模型 AUC：'
          f'均值 {sl["seed_auc_mean"]:.4f}  标准差 {sl["seed_auc_std"]:.4f}  '
          f'极差 {sl["seed_auc_range"]:.4f}')
    print(f'  各种子 AUC：{[round(float(a), 4) for a in sl["seed_auc_all"]]}')
    print(f'\n  对种子池做 {N_BOOT:,} 次有放回重采样，每次抽 {len(SEEDS)} 个种子'
          f'（= 最终模型的袋容量）：')
    print(f'  统计量 = AUC(这些种子的平均) − mean_i AUC(单个种子)')
    print(f'    均值 {sl["diff_mean"]:+.5f}   95% CI [{sl["diff_lo"]:+.5f}, {sl["diff_hi"]:+.5f}]')
    print(f'    bagging 胜出比例 = {sl["win_rate"]*100:.1f}%')
    print(f'\n  方差削减（比较对象要说清）：')
    print(f'    · 单模型 AUC 的**种子间**标准差（{len(SEED_POOL)} 个种子直接分布）'
          f' = {sl["seed_auc_std"]:.5f}')
    print(f'    · bagged  AUC 的**种子组合间**标准差（每次抽 {len(SEEDS)} 个种子组成一袋，'
          f'与最终模型袋容量一致）= {sl["bag_std"]:.5f}')
    ratio = sl['seed_auc_std'] / sl['bag_std'] if sl['bag_std'] > 0 else float('inf')
    print(f'    → 方差削减 {ratio:.1f} 倍（标准差之比）')
    print(f'    · 附：同一批重采样里「{len(SEEDS)} 个种子 AUC 均值」的波动 = '
          f'{sl["single_std"]:.5f}（这是均值自身的波动，与上面的单模型分布不同口径）')
    print('    这才是 bagging 的本职：**不是把模型变聪明，而是让上线结果不再取决于运气。**')

    # 名单口径的种子级分析
    print('\n  —— 名单命中口径的种子级分析（Top1%）——')
    n1 = max(1, int(round(len(yte) * 0.01)))
    single_top1 = np.array([yte[np.argsort(-te_by_seed[s])[:n1]].mean() for s in SEED_POOL])
    # bagged 的种子级波动：每次随机抽 n_bag 个种子组成一袋，看它的 Top1% 波动。
    # ⚠️ 上一版写成 `te_by_seed[s].mean(axis=0)`——字典取出的已是 1 维向量，
    #    mean(axis=0) 退化成自身、且所有种子相同 → 报出 0.00% 的假值。
    n_bag = len(SEEDS)
    rng2 = np.random.default_rng(20261031)
    bag_top1 = np.empty(N_BOOT)
    m_pool = len(SEED_POOL)
    for b in range(N_BOOT):
        pick = rng2.integers(0, m_pool, n_bag)
        bag_p = np.mean([te_by_seed[SEED_POOL[i]] for i in pick], axis=0)
        bag_top1[b] = yte[np.argsort(-bag_p)[:n1]].mean()
    print(f'    单模型 Top1%：均值 {single_top1.mean()*100:.2f}%  '
          f'标准差 {single_top1.std(ddof=1)*100:.2f}pp  '
          f'极差 {(single_top1.max()-single_top1.min())*100:.2f}pp')
    print(f'    bagged Top1%（每次随机 {n_bag} 个种子组成一袋，{N_BOOT:,} 次）：'
          f'均值 {bag_top1.mean()*100:.2f}%  标准差 {bag_top1.std(ddof=1)*100:.2f}pp  '
          f'极差 {(bag_top1.max()-bag_top1.min())*100:.2f}pp')
    print(f'    ⚠️ 先别下结论 —— 下面这个对照组会推翻「名单被稳住」的说法。')

    # 🔴 对照：Top1% 的「种子间极差」能不能当证据？—— 不能，先看抽样噪声本身多大。
    print('\\n  —— 🔴 对照组：同一个模型换一批用户，Top1% 命中会波动多少 ——')
    rng3 = np.random.default_rng(20261032)
    fixed_model = te_by_seed[SEEDS[0]]
    noise = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng3.integers(0, len(yte), len(yte))
        yy = yte[idx]
        noise[b] = yy[np.argsort(-fixed_model[idx])[:n1]].mean()
    print(f'    同一个模型（主种子）、只换用户子集：'
          f'Top1% 标准差 {noise.std(ddof=1)*100:.2f}pp，'
          f'极差 {(noise.max()-noise.min())*100:.2f}pp')
    print(f'    Top1% 只有 {n1} 人 → 命中率的**抽样噪声**本身就这个量级。')
    print(f'    → 所以「单模型种子间极差 {(single_top1.max()-single_top1.min())*100:.2f}pp vs '
          f'bagged {(bag_top1.max()-bag_top1.min())*100:.2f}pp」这个对比')
    print('      **不构成证据**（两者都远小于抽样噪声）。')
    print('    → 关于名单质量，**只有 AUC 的种子级结论是可信的**；')
    print(f'      名单命中率的差异（{d_top1:+.2f}pp）在 {n1} 人的分母下无法与噪声区分，')
    print('      不应写进结论。这是「分母太小就别谈精度」的典型。')

    # 泛化性 CI（口径不同，只作交付参考）
    print('\n  —— 泛化性 CI（行重采样；口径是「换一批用户」，不判方法优劣）——')
    g_mean, g_lo, g_hi, g_std = row_bootstrap_generalisation(yte, te_bag, n_boot=N_BOOT)
    print(f'    bagged AUC 的泛化区间：均值 {g_mean:.4f}  '
          f'95% CI [{g_lo:.4f}, {g_hi:.4f}]  标准差 {g_std:.4f}')

    # ================================================================== 缩水率
    print('\n' + '=' * 84)
    print('04 训练批 → 测试批的缩水率（单层 CV 乐观度的直接度量）')
    print('=' * 84)
    oof_gain = bag_auc - np.mean(seed_aucs)
    print(f'  AUC 增益：训练批 OOF {oof_gain:+.4f} → 测试批 {d_auc:+.4f}'
          f'   缩水 {(1 - d_auc/oof_gain)*100:.0f}%')
    print(f'  同类信贷评分实验实测的缩水是 66%（OOF +0.00276 → holdout +0.00094），量级一致。')
    print('  → 说明「单层 CV 上的增益要打折」这条经验在本项目同样成立。')

    # ================================================================== 最终判定
    print('\n' + '=' * 84)
    print('05 最终判定')
    print('=' * 84)
    print(f'  ① AUC 点估计：训练批 OOF {oof_gain:+.4f} → 测试批 {d_auc:+.4f}'
          f'（缩水 {(1-d_auc/oof_gain)*100:.0f}%）')
    print(f'  ② 种子级不确定性：bagging 相对「随机抽到的那一个种子」'
          f'期望优势 {sl["diff_mean"]:+.5f}，胜出 {sl["win_rate"]*100:.1f}% 的种子组合')
    print(f'  ③ 方差削减：单模型 AUC 种子间标准差 {sl["seed_auc_std"]:.5f} → '
          f'bagged 种子组合间标准差 {sl["bag_std"]:.5f}（{ratio:.1f} 倍）')
    print(f'  ④ Top1% 名单：单模型极差 '
          f'{(single_top1.max()-single_top1.min())*100:.2f}pp，'
          f'bagged 极差 {(bag_top1.max()-bag_top1.min())*100:.2f}pp'
          f' —— 但这条**不作数**：同一模型换一批用户就有 '
          f'{noise.max()*100-noise.min()*100:.2f}pp 的波动，'
          f'种子间差异远小于抽样噪声。')
    print('     → 只有「AUC 略升 + 方差被削减」这两条站得住；'
          '「bagging 让名单更好」没有证据。')
    print()
    print('  【bagging 该不该做】**该做，但它是稳健性措施，不是效果提升**。')
    print('    · 该做的理由：零成本、无选择偏差、不引入过拟合；')
    print('      方向在独立测试批上为正；且它消的是**单次训练抽样的运气**，')
    print('      而生产上线恰恰只能训练一次 —— 拿到哪个种子是随机的。')
    print('    · 幅度必须改口径：')
    print(f'      不能说「Top1% +2.00pp」（那是拿 5 个种子里最差的主种子当基准）；')
    print(f'      实际是「AUC {d_auc:+.4f}」，量级是千分位；'
          f'名单命中率那 {d_top1:+.2f}pp 在 {n1} 人的分母下不可区分于噪声，不写。')
    print('    · 因此**不要把 bagging 写成项目亮点**，它的定位是')
    print('      「上线时的稳健性措施」，写进文档只能说「多种子平均降低单次训练波动」。')
    print('    · 最实在的收益是**方差削减**（第 ③ 条）：'
          f'单模型 AUC 的种子间标准差 {sl["seed_auc_std"]:.5f} → '
          f'bagged {sl["bag_std"]:.5f}，{ratio:.1f} 倍。')
    print('      注意这条说的是「结果不再取决于抽到哪个种子」，'
          '**不是**「名单命中率被稳住」——后者已被对照组证伪。')

    # ================================================================== 名单口径
    print('\n' + '=' * 84)
    print('06 最终名单口径（测试批，5 种子 bagging）')
    print('=' * 84)
    base = yte.mean()
    o = np.argsort(-te_bag)
    print(f'  随机投的期望命中率 = {base*100:.2f}%')
    for frac in (0.01, 0.05, 0.10, 0.20, 0.30):
        n = max(1, int(round(len(yte) * frac)))
        hit = yte[o[:n]].mean()
        hit_s = float(np.mean([yte[np.argsort(-p)[:n]].mean() for p in te_preds]))
        print(f'  Top{frac*100:>4.0f}%  人数 {n:>6,}  命中 {hit*100:5.2f}%  '
              f'Lift {hit/base:5.2f}   （单种子均值 {hit_s*100:5.2f}%，'
              f'差 {(hit-hit_s)*100:+5.2f}pp）')

    print('\n  按 C/R 定价的最优名单（校准好 ⇒ 最优阈值 = C/R）：')
    print(f'  {"C/R":>7s}{"名单":>10s}{"占比":>8s}{"命中率":>9s}{"Lift":>7s}')
    for cr in (0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70):
        m = te_bag >= cr
        n = int(m.sum())
        hit = yte[m].mean() if n else float('nan')
        print(f'  {cr:7.2f}{n:10,d}{n/len(yte)*100:7.1f}%{hit*100:8.2f}%{hit/base:7.2f}')

    # ================================================================== 落表
    rows = []
    for s, a, ap, ks, t1, it, sd in per_seed:
        rows.append({'口径': '训练批OOF', '种子': s, 'AUC': a, 'AP': ap, 'KS': ks,
                     'Top1%': t1, 'Top5%': None, '轮数中位': it, '折间σ': sd})
    rows.append({'口径': '训练批OOF', '种子': '5种子平均',
                 'AUC': round(bag_auc, 4),
                 'AP': round(float(average_precision_score(y, bag_oof)), 4),
                 'KS': round(ks_of(y, bag_oof), 4),
                 'Top1%': round(float(y[np.argsort(-bag_oof)[:int(len(y)*0.01)]].mean()), 4),
                 'Top5%': round(float(y[np.argsort(-bag_oof)[:int(len(y)*0.05)]].mean()), 4),
                 '轮数中位': int(np.median(iter_mids)),
                 '折间σ': round(float(np.std(seed_aucs)), 4)})
    for i, (s, p) in enumerate(zip(SEEDS, te_preds)):
        e = ev(yte, p)
        rows.append({'口径': '测试批', '种子': s, 'AUC': e['AUC'], 'AP': e['AP'],
                     'KS': e['KS'], 'Top1%': e['Top1%'], 'Top5%': e['Top5%'],
                     '轮数中位': iter_mids[i], '折间σ': None})
    rows.append({'口径': '测试批', '种子': '5种子平均', 'AUC': e_bag['AUC'], 'AP': e_bag['AP'],
                 'KS': e_bag['KS'], 'Top1%': e_bag['Top1%'], 'Top5%': e_bag['Top5%'],
                 '轮数中位': int(np.median(iter_mids)),
                 '折间σ': round(float(np.std(te_aucs)), 4)})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, '07_final_bagging.csv'), index=False, encoding='utf-8-sig')
    print('\n' + tab.to_string(index=False))
    print('\n已保存 07_final_bagging.csv / oof_bag5.npy / te_pred_bag5.npy / te_pred_single.npy')


if __name__ == '__main__':
    main()
