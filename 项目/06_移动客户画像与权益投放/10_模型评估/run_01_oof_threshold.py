# -*- coding: utf-8 -*-
"""模型评估 01｜阈值体系 · 混淆矩阵 · 概率校准（全部只在训练批 OOF 上做）

一条纪律先写在最前面：
    **阈值只能在训练批的 OOF 预测上选，绝不能看测试批。**
    测试批（49,958 行）在 run_04 里只做了一次"最终确认"，它一旦被用来挑阈值，
    就不再是 holdout，前面那套「落差 +0.0001」的结论也跟着作废。

为什么阈值比 AUC 更重要：
    AUC 只回答"排序对不对"，业务要回答"线画在哪、名单多长、错杀多少"。
    同一个 AUC 0.7435 的模型，阈值从 0.3 挪到 0.6，名单能从 3 万人缩到 5 千人，
    命中率从 38% 涨到 68% —— 而 AUC 一动不动。所以 AUC 只是入场券。

本脚本产出四块：
  01 校准诊断：模型分是不是"概率"？能不能直接拿去做成本计算？
  02 阈值扫描：0.05–0.95 全扫，每点给 TP/FP/FN/TN 与 precision/recall/F1/Lift
  03 关键阈值：最大 KS / 最大 F1 / 命中率优先 / 召回优先 / 名单规模 五种口径
  04 分档增益：decile 命中率与累计 Lift

跑法：python 10_模型评估/run_01_oof_threshold.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, '08_特征工程'))
import protocol as P        # noqa: E402
import fe_blocks as F       # noqa: E402

OUT = os.path.join(HERE, '_输出')
os.makedirs(OUT, exist_ok=True)
TXT = os.path.join(OUT, '01_oof_threshold.txt')
if os.path.exists(TXT):
    os.remove(TXT)
sys.stdout = P.tee(TXT)


def build_train():
    df, _, _ = P.load_batch('train')
    y = P.make_label(df)
    pool = {}
    for name, fn in F.BATCHES.items():
        if name == 'FE8 单调变换(证伪)':
            continue            # FE8 是证伪实验，不进最终特征池
        for k, v in fn(df).items():
            pool[k] = np.asarray(v, dtype=float)
    bins, _ = F.fe5_bins(df, fit=True)
    for k, v in bins.items():
        pool[k] = np.asarray(v, dtype=float)
    for k, v in pool.items():
        df[k] = v
    return df, y


def main():
    df, y = build_train()
    final = pd.read_csv(os.path.join(ROOT, '08_特征工程', '_输出', '03_最终特征集.csv'),
                        encoding='utf-8-sig')['特征'].tolist()
    X = df[final]
    n, pos = len(y), int(y.sum())
    base = pos / n
    print('=' * 80)
    print('模型评估 01｜阈值 · 混淆矩阵 · 校准（训练批 OOF，测试批不参与）')
    print('=' * 80)
    print(f'训练批 {n:,} 行｜正例 {pos:,}（{base*100:.2f}%）｜特征 {len(final)} 个')

    r = P.cv_oof(X, y, es=True, standardize=False, verbose=False)
    oof = r['oof']
    print(f'5 折 OOF：AUC {r["AUC"]:.4f}｜AP {r["AP"]:.4f}｜KS {r["KS"]:.4f}｜'
          f'折间σ {r["fold_auc_std"]:.4f}｜best_iter {r["best_iter"]}｜{r["secs"]}s')
    np.save(os.path.join(OUT, 'oof.npy'), oof)
    pd.DataFrame({'y': y, 'oof': oof}).to_csv(os.path.join(OUT, 'oof.csv'), index=False)

    # ---------------- 01 校准 ----------------
    print('\n' + '=' * 80)
    print('01 校准诊断：模型分能不能当概率用')
    print('=' * 80)
    br = brier_score_loss(y, oof)
    ll = log_loss(y, oof)
    print(f'Brier {br:.5f}（常数基线 {base*(1-base):.5f}）｜LogLoss {ll:.5f}'
          f'（常数基线 {-(base*np.log(base)+(1-base)*np.log(1-base)):.5f}）')
    print(f'预测均值 {oof.mean():.4f} vs 实际正例率 {base:.4f}　'
          f'→ 平均偏差 {(oof.mean()-base)*100:+.2f}pp')
    print()
    q = pd.qcut(oof, 10, labels=False, duplicates='drop')
    cal = pd.DataFrame({'q': q, 'p': oof, 'y': y}).groupby('q').agg(
        人数=('p', 'size'), 预测均值=('p', 'mean'), 实际正例率=('y', 'mean'))
    cal['偏差pp'] = (cal['预测均值'] - cal['实际正例率']) * 100
    print('十分位校准表（预测均值 vs 实际正例率）')
    print(cal.to_string(float_format=lambda v: f'{v:.4f}'))
    cal.to_csv(os.path.join(OUT, '01_校准表.csv'), encoding='utf-8-sig')
    ratio = (cal['预测均值'] / cal['实际正例率'])
    print(f'\n预测/实际 比值范围 {ratio.min():.2f}–{ratio.max():.2f}；'
          f'{"偏保守（低估）" if ratio.max()<1.05 else ("偏激进（高估）" if ratio.min()>0.95 else "两端都不稳")}')

    # ---------------- 02 阈值扫描 ----------------
    ths = np.round(np.arange(0.05, 0.951, 0.005), 3)
    rows = []
    for t in ths:
        pred = oof >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        tn = int((~pred & (y == 0)).sum())
        pr = tp / (tp + fp) if tp + fp else np.nan
        rc = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * pr * rc / (pr + rc) if pr and rc else np.nan
        rows.append(dict(阈值=t, 名单人数=tp + fp, 名单占比=(tp + fp) / n,
                         TP=tp, FP=fp, FN=fn, TN=tn, 精确率=pr, 召回率=rc, F1=f1,
                         Lift=pr / base if pr == pr else np.nan,
                         TPR=rc, FPR=fp / (fp + tn) if fp + tn else np.nan,
                         KS=rc - fp / (fp + tn) if fp + tn else np.nan))
    sw = pd.DataFrame(rows)
    sw.to_csv(os.path.join(OUT, '02_阈值扫描.csv'), index=False, encoding='utf-8-sig')
    print(f'\n阈值扫描 {len(sw)} 个点已存 02_阈值扫描.csv')

    # ---------------- 03 关键阈值 ----------------
    print('\n' + '=' * 80)
    print('03 关键阈值（五种业务口径，全部来自训练批 OOF）')
    print('=' * 80)
    picks = []
    picks.append(('最大 KS（区分度最强）', sw.loc[sw['KS'].idxmax()]))
    picks.append(('最大 F1（平衡点）', sw.loc[sw['F1'].idxmax()]))
    for tgt in (0.50, 0.60, 0.70):
        sub = sw[sw['精确率'] >= tgt]
        if len(sub):
            picks.append((f'命中率≥{tgt:.0%} 的最大召回', sub.loc[sub['召回率'].idxmax()]))
    for tgt in (0.50, 0.60, 0.70):
        sub = sw[sw['召回率'] >= tgt]
        if len(sub):
            picks.append((f'召回≥{tgt:.0%} 时命中率最高', sub.loc[sub['精确率'].idxmax()]))

    head = (f'{"口径":26s}{"阈值":>7s}{"名单":>8s}{"占比":>7s}{"命中率":>8s}'
            f'{"召回":>7s}{"F1":>7s}{"Lift":>7s}{"KS":>7s}')
    print(head)
    print('-' * len(head))
    for name, row in picks:
        print(f'{name:26s}{row["阈值"]:7.3f}{int(row["名单人数"]):8,}'
              f'{row["名单占比"]*100:6.1f}%{row["精确率"]*100:7.2f}%'
              f'{row["召回率"]*100:6.2f}%{row["F1"]:7.3f}{row["Lift"]:7.2f}{row["KS"]:7.3f}')

    print('\n三种"名单规模"口径（运营按预算/产能定名单长度时用）：')
    print(head.replace('口径', '名单规模').replace('阈值', '最低分'))
    print('-' * len(head))
    for frac in (0.02, 0.05, 0.10, 0.20, 0.30):
        k = int(n * frac)
        thr = np.sort(oof)[::-1][k - 1]
        m = oof >= thr
        tp = int((m & (y == 1)).sum())
        pr = tp / m.sum()
        print(f'Top {frac*100:>4.0f}%{"":<16}{thr:7.3f}{int(m.sum()):8,}'
              f'{frac*100:6.1f}%{pr*100:7.2f}%{(tp/pos)*100:6.2f}%'
              f'{2*pr*(tp/pos)/(pr+tp/pos):7.3f}{pr/base:7.2f}'
              f'{tp/pos - (m.sum()-tp)/(n-pos):7.3f}')

    # 混淆矩阵明细（取最大 KS 点）
    ks_row = sw.loc[sw['KS'].idxmax()]
    t = ks_row['阈值']
    m = oof >= t
    tp = int((m & (y == 1)).sum()); fp = int((m & (y == 0)).sum())
    fn = int((~m & (y == 1)).sum()); tn = int((~m & (y == 0)).sum())
    print('\n' + '=' * 80)
    print(f'混淆矩阵｜阈值 = {t:.3f}（最大 KS 口径）')
    print('=' * 80)
    print(f'{"":14s}{"预测=1":>12s}{"预测=0":>12s}{"合计":>12s}')
    print(f'{"实际=1":14s}{tp:>12,}{fn:>12,}{tp+fn:>12,}')
    print(f'{"实际=0":14s}{fp:>12,}{tn:>12,}{fp+tn:>12,}')
    print(f'{"合计":14s}{tp+fp:>12,}{fn+tn:>12,}{n:>12,}')
    print(f'\n准确率 {(tp+tn)/n*100:.2f}%｜精确率 {tp/(tp+fp)*100:.2f}%'
          f'（基线 {base*100:.2f}%，Lift {tp/(tp+fp)/base:.2f}）'
          f'｜召回率 {tp/(tp+fn)*100:.2f}%')
    print(f'名单 {tp+fp:,} 人（占全量 {(tp+fp)/n*100:.1f}%）里，真目标客 {tp:,} 人、误伤 {fp:,} 人')
    print(f'漏掉 {fn:,} 人（占真实目标客 {fn/(tp+fn)*100:.1f}%）')

    # ---------------- 04 分档增益 ----------------
    print('\n' + '=' * 80)
    print('04 十分位增益（按 OOF 分数从高到低切 10 档）')
    print('=' * 80)
    dec = pd.qcut(-oof, 10, labels=False) + 1
    d = pd.DataFrame({'dec': dec, 'y': y, 'p': oof}).groupby('dec').agg(
        人数=('y', 'size'), 命中率=('y', 'mean'), 最低分=('p', 'min'), 最高分=('p', 'max'))
    d['Lift'] = d['命中率'] / base
    d['累计人数'] = d['人数'].cumsum()
    d['累计捕获'] = (d['命中率'] * d['人数']).cumsum() / pos
    print(d.to_string(float_format=lambda v: f'{v:.4f}'))
    d.to_csv(os.path.join(OUT, '04_分档.csv'), encoding='utf-8-sig')

    # 单调性检查——分档若不单调，说明分数在某段不可用
    mono = bool((d['命中率'].diff().dropna() <= 0).all())
    print(f'\n命中率是否严格单调递减：{"是" if mono else "否 ← 需检查"}')
    print(f'\n结果已存 {OUT}')


if __name__ == '__main__':
    main()
