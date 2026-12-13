# -*- coding: utf-8 -*-
"""Step1 严格复现 DCIC2019「消费者人群画像-信用智能评分」Top1 公开方案。

复现依据：AnTi-anti/Credit-Intelligence-Assessment（自称 A 榜 Top1 / B 榜首次提交 Top1）

⚠️ 复现路径的判定（本脚本最关键的判断，有硬证据）
  该 notebook 是 checkpoint，执行状态与其源码文本不一致：
  * cell 36 `get_features()` 与 cell 37 `base_process()` 写在前面，但 cell 91 的
    `df_data.head()` 输出里**既没有** get_features 造的乘积列/离散化列，**也没有**
    base_process 的 log1p 痕迹（用户账单当月总费用 仍是 159.20 而不是 log1p 后的 5.08）。
  * cell 61 的 `drop(当月通话交往圈人数 > 1750)` 恰好删 1 行，drop 后 train 段
    有标签样本数 = **49999**，与 notebook 打印的 `len(y) = 49999` 完全一致。
  两条证据交叉，唯一自洽的解释是：作者后来重跑了 cell 9 重置数据，然后按
  61 → 71 → 77 → 81 → 85 → 89 → 93 的顺序重跑到最终模型，跳过了 36/37。
  因此**进入最终模型的 X 是 36 列**（原始 28 + 8 个衍生），不是 get_features 的那 50 多列。

  原版报出的 5 折 valid l1（cell 97 markdown 里逐个抄下来的）：
      14.4686 / 14.5579 / 14.7135 / 14.8283 / 14.7555   均值 14.6648
  本脚本以这串数字为对齐目标。

pandas 兼容性说明（不影响语义）
  原版 `df_data[col].replace(0, np.nan, inplace=True)` 依赖 Series 视图写回，
  在 pandas 2.x 上会触发 SettingWithCopyWarning 且行为不保证。
  本脚本改写为 `df[col] = df[col].replace(0, np.nan)`，语义等价、行为确定。
"""
import json
import os
import pathlib
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.stdout.reconfigure(encoding='utf-8')

ROOT = str(pathlib.Path(__file__).resolve().parents[1])   # 项目/06_移动客户画像与权益投放
OUT = f'{ROOT}/09_TOP1复现/_输出'
SEP = '=' * 78

# 原版 cell 97 记录的目标分数
ORIG_L1 = [14.4686427, 14.55785788, 14.71346416, 14.82828992, 14.75547104]
ORIG_ITER = [4434, 3791, 3255, 5165, 2943]

# 原版 cell 93 / 100 的「祖传参数」，一字未改
LGB_PARAM_L1 = {
    'learning_rate': 0.01,
    'boosting_type': 'gbdt',
    'objective': 'regression_l1',
    'metric': 'mae',
    'min_child_samples': 46,
    'min_child_weight': 0.01,
    'feature_fraction': 0.6,
    'bagging_fraction': 0.8,
    'bagging_freq': 2,
    'num_leaves': 31,
    'max_depth': 5,
    'lambda_l2': 1,
    'lambda_l1': 0,
    'n_jobs': -1,
    'seed': 4590,
}


def build_frame(with_get_features=False, fix_mode=False):
    """还原 cell 9 → 61 → 71 → 77 → 81 → 85 的数据状态。

    with_get_features=True 时额外执行 cell 36/37（作者的"本意"版本），
    用于 step2 的消融对照。
    fix_mode=True 时把 `= .mode()` 修正为 `= .mode().iloc[0]`（取标量）。
    """
    tr = pd.read_csv(f'{ROOT}/00_数据/mobile_fujian_train.csv', encoding='utf-8-sig')
    te = pd.read_csv(f'{ROOT}/00_数据/mobile_fujian_test.csv', encoding='utf-8-sig')
    df = pd.concat([tr, te], ignore_index=True)          # cell 9
    n0 = len(df)

    if with_get_features:                                 # cell 36 + 37
        if fix_mode:
            df.loc[df['用户年龄'] == 0, '用户年龄'] = df['用户年龄'].mode().iloc[0]
        else:
            df.loc[df['用户年龄'] == 0, '用户年龄'] = df['用户年龄'].mode()
        df['缴费金额是否能覆盖当月账单'] = df['缴费用户最近一次缴费金额（元）'] - df['用户账单当月总费用（元）']
        df['最近一次交费是否超过平均消费额'] = df['缴费用户最近一次缴费金额（元）'] - df['用户近6个月平均消费值（元）']
        df['当月账单是否超过平均消费额'] = df['用户账单当月总费用（元）'] - df['用户近6个月平均消费值（元）']
        df['是否去过高档商场'] = (df['当月是否逛过福州仓山万达'] +
                                 df['当月是否到过福州山姆会员店']).map(lambda x: 1 if x >= 1 else 0)
        # 两两乘积 / 三三乘积 / 四重乘积，逐条照抄原版
        df['是否_商场_电影'] = df['是否去过高档商场'] * df['当月是否看电影']
        df['是否_商场_旅游'] = df['是否去过高档商场'] * df['当月是否景点游览']
        df['是否_商场_体育馆'] = df['是否去过高档商场'] * df['当月是否体育场馆消费']
        df['是否_电影_体育馆'] = df['当月是否看电影'] * df['当月是否体育场馆消费']
        df['是否_电影_旅游'] = df['当月是否看电影'] * df['当月是否景点游览']
        df['是否_旅游_体育馆'] = df['当月是否景点游览'] * df['当月是否体育场馆消费']
        df['是否_商场_旅游_体育馆'] = df['是否去过高档商场'] * df['当月是否景点游览'] * df['当月是否体育场馆消费']
        df['是否_商场_电影_体育馆'] = df['是否去过高档商场'] * df['当月是否看电影'] * df['当月是否体育场馆消费']
        df['是否_商场_电影_旅游'] = df['是否去过高档商场'] * df['当月是否看电影'] * df['当月是否景点游览']
        df['是否_体育馆_电影_旅游'] = df['当月是否体育场馆消费'] * df['当月是否看电影'] * df['当月是否景点游览']
        df['是否_商场_体育馆_电影_旅游'] = (df['是否去过高档商场'] * df['当月是否体育场馆消费'] *
                                        df['当月是否看电影'] * df['当月是否景点游览'])
        df['交通类应用使用次数'] = df['当月飞机类应用使用次数'] + df['当月火车类应用使用次数']

        def _bin(x):
            if x == 0:
                return 0
            if x <= 5:
                return 1
            if x <= 15:
                return 2
            if x <= 50:
                return 3
            if x <= 100:
                return 4
            return 5

        for c in ['交通类应用使用次数', '当月物流快递类应用使用次数', '当月飞机类应用使用次数',
                  '当月火车类应用使用次数', '当月旅游资讯类应用使用次数']:
            df[c] = df[c].map(_bin)

        # cell 37 base_process：分位截断 + log1p
        tv = ['用户年龄', '用户网龄（月）', '当月通话交往圈人数', '最近一次交费是否超过平均消费额',
              '近三个月月均商场出现次数', '当月网购类应用使用次数', '当月物流快递类应用使用次数',
              '当月账单是否超过平均消费额', '当月金融理财类应用使用总次数', '当月视频播放类应用使用次数',
              '当月飞机类应用使用次数', '当月火车类应用使用次数', '当月旅游资讯类应用使用次数']
        ub = ['缴费用户最近一次缴费金额（元）', '用户近6个月平均消费值（元）',
              '用户账单当月总费用（元）', '用户当月账户余额（元）']
        lg = ['当月网购类应用使用次数', '当月金融理财类应用使用总次数', '当月视频播放类应用使用次数']
        for c in tv + ub + lg:
            hi = np.percentile(df[c].values, 99.9)
            lo = np.percentile(df[c].values, 0.1)
            df.loc[df[c] > hi, c] = hi
            df.loc[df[c] < lo, c] = lo
        for c in ub + lg:
            df[c] = df[c].map(lambda x: np.log1p(x))

    # ---- cell 61：删拖尾 + 0 还原成缺失 ----
    df = df[df['当月通话交往圈人数'] <= 1750].reset_index(drop=True)
    n_drop = n0 - len(df)
    for c in ['用户年龄', '缴费用户最近一次缴费金额（元）',
              '用户近6个月平均消费值（元）', '用户账单当月总费用（元）']:
        df[c] = df[c].replace(0, np.nan)
    mode_sens = df['用户话费敏感度'].mode()[0]
    df['用户话费敏感度'] = df['用户话费敏感度'].replace(0, mode_sens)

    # ---- cell 71：三个稳定性比值 + 豪华商场 + 应用总次数 ----
    df['话费稳定'] = df['用户账单当月总费用（元）'] / (df['用户当月账户余额（元）'] + 1)
    df['相比稳定'] = df['用户账单当月总费用（元）'] / (df['用户近6个月平均消费值（元）'] + 1)
    df['缴费稳定'] = df['缴费用户最近一次缴费金额（元）'] / (df['用户近6个月平均消费值（元）'] + 1)
    df['当月是否去过豪华商场'] = (df['当月是否逛过福州仓山万达'] +
                                 df['当月是否到过福州山姆会员店']).map(lambda x: 1 if x > 0 else 0)
    df['应用总使用次数'] = sum(df[c] for c in [
        '当月网购类应用使用次数', '当月物流快递类应用使用次数', '当月金融理财类应用使用总次数',
        '当月视频播放类应用使用次数', '当月飞机类应用使用次数', '当月火车类应用使用次数',
        '当月旅游资讯类应用使用次数'])

    # ---- cell 77 / 81 / 85：三个业务解读特征 ----
    df['缴费方式'] = 0
    pay = df['缴费用户最近一次缴费金额（元）']
    df.loc[(pay != 0) & (pay % 10 == 0), '缴费方式'] = 1
    df.loc[(pay != 0) & (pay % 10 > 0), '缴费方式'] = 2
    df['信用资格'] = df['用户网龄（月）'].apply(lambda x: 1 if x > 12 else 0)
    df['敏度占比'] = df['用户话费敏感度'].map({1: 1, 2: 3, 3: 3, 4: 4, 5: 8})

    return df, n_drop, mode_sens


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    df, n_drop, mode_sens = build_frame(with_get_features=False)
    print(f'{SEP}\n【数据还原】\n{SEP}')
    print(f'合并后 100000 行 → 删「当月通话交往圈人数 > 1750」{n_drop} 行 → {len(df)} 行')
    print(f'话费敏感度 0 值填众数 = {mode_sens}')

    lab = '信用分'
    X = df.loc[df[lab].notna(), (df.columns != lab) & (df.columns != '用户编码')]
    y = df.loc[df[lab].notna()][lab]
    X_pred = df.loc[df[lab].isna(), (df.columns != lab) & (df.columns != '用户编码')]

    print(f'X {X.shape}   y {y.shape}   X_pred {X_pred.shape}')
    assert len(y) == 49999, f'样本数应为 49999（与原版 len(y) 对齐），实为 {len(y)}'
    assert X.shape[1] == 36, f'特征数应为 36，实为 {X.shape[1]}'
    print(f'→ 与原版对齐：len(y)=49999 ✓  特征 {X.shape[1]} 列 ✓')

    print(f'\n特征清单（{X.shape[1]} 列）：')
    for i, c in enumerate(X.columns, 1):
        na = X[c].isna().sum()
        print(f'  {i:2d}. {c:32s} 缺失 {na:6d} ({na / len(X) * 100:5.2f}%)')

    print(f'\n{SEP}\n【5 折 CV 复现】\n{SEP}')
    print(f'KFold(n_splits=5, shuffle=True, random_state=2019)  '
          f'num_boost_round=6000  early_stopping=100')

    kf = KFold(n_splits=5, shuffle=True, random_state=2019)
    oof = np.full(len(y), np.nan)
    fold_l1, fold_iter, fold_mae_round = [], [], []

    for i, (tr_idx, va_idx) in enumerate(kf.split(X, y)):
        dtr = lgb.Dataset(X.iloc[tr_idx], y.iloc[tr_idx])
        dva = lgb.Dataset(X.iloc[va_idx], y.iloc[va_idx], reference=dtr)
        m = lgb.train(LGB_PARAM_L1, dtr, num_boost_round=6000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False),
                                 lgb.log_evaluation(0)])
        p = m.predict(X.iloc[va_idx], num_iteration=m.best_iteration)
        oof[va_idx] = p
        l1 = m.best_score['valid_0']['l1']
        fold_l1.append(l1)
        fold_iter.append(m.best_iteration)
        fold_mae_round.append(float(np.abs(np.round(p) - y.iloc[va_idx].values).mean()))
        print(f'  折 {i + 1}: best_iter {m.best_iteration:5d}   valid l1 {l1:8.4f}'
              f'   （原版 {ORIG_L1[i]:8.4f} / {ORIG_ITER[i]:5d} 轮）')

    oof_mae = float(np.abs(oof - y.values).mean())
    mean_l1 = float(np.mean(fold_l1))
    orig_mean = float(np.mean(ORIG_L1))
    print(f'\n本机 5 折 l1 均值 : {mean_l1:.4f}   （std {np.std(fold_l1):.4f}）')
    print(f'原版 5 折 l1 均值 : {orig_mean:.4f}   （std {np.std(ORIG_L1):.4f}）')
    print(f'差值              : {mean_l1 - orig_mean:+.4f}')
    print(f'本机 OOF 整体 MAE : {oof_mae:.4f}')
    print(f'对应竞赛 Score    : 1/(1+MAE) = {1 / (1 + oof_mae):.6f}  （原版 {1 / (1 + orig_mean):.6f}）')

    base_mae = float((y - y.mean()).abs().mean())
    print(f'\n常数基线（全猜均值 {y.mean():.2f}）MAE = {base_mae:.4f}')
    print(f'模型相对常数基线的 MAE 降幅 = {(1 - oof_mae / base_mae) * 100:.2f}%')

    # 预测无标签测试批，做分布合理性检查
    dtr = lgb.Dataset(X, y)
    m_full = lgb.train(LGB_PARAM_L1, dtr, num_boost_round=int(np.mean(fold_iter)))
    pred_test = m_full.predict(X_pred)
    print(f'\n【测试批预测 sanity check】n={len(pred_test)}')
    print(f'  pred  mean {pred_test.mean():.2f}  std {pred_test.std():.2f}  '
          f'min {pred_test.min():.2f}  max {pred_test.max():.2f}')
    print(f'  train 配 mean {y.mean():.2f}  std {y.std():.2f}  min {y.min()}  max {y.max()}')

    res = {
        'repo': 'AnTi-anti/Credit-Intelligence-Assessment',
        'n_train': int(len(y)), 'n_features': int(X.shape[1]),
        'features': list(X.columns),
        'dropped_rows': int(n_drop), 'sens_mode': int(mode_sens),
        'fold_l1': [round(v, 4) for v in fold_l1],
        'fold_best_iter': [int(v) for v in fold_iter],
        'mean_l1': round(mean_l1, 4),
        'orig_fold_l1': ORIG_L1, 'orig_mean_l1': round(orig_mean, 4),
        'diff': round(mean_l1 - orig_mean, 4),
        'oof_mae': round(oof_mae, 4),
        'score': round(1 / (1 + oof_mae), 6),
        'const_baseline_mae': round(base_mae, 4),
        'mae_drop_vs_baseline_pct': round((1 - oof_mae / base_mae) * 100, 2),
        'pred_test_stats': {'mean': round(float(pred_test.mean()), 2),
                            'std': round(float(pred_test.std()), 2),
                            'min': round(float(pred_test.min()), 2),
                            'max': round(float(pred_test.max()), 2)},
        'elapsed_sec': round(time.time() - t0, 1),
    }
    with open(f'{OUT}/step1_repro.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    np.save(f'{OUT}/oof_l1.npy', oof)
    print(f'\n结果已存 {OUT}/step1_repro.json   耗时 {res["elapsed_sec"]}s')


if __name__ == '__main__':
    main()
