# -*- coding: utf-8 -*-
"""
最终 holdout 确认 —— 测试批 49,958 行，全程未参与任何选择

为什么这一步不可省：训练批上的 5 折 OOF 再干净，也是"同一批数据的五个切片"。
测试批是**独立文件、独立读数**，且从未参与特征构造、筛选、调参中的任何一步
（分箱边界、年龄中位数、比率中位数全部从训练批算完再套过来）。

三个评估对象：
  A  B0 基线 24 特征（旧口径）
  B  最终筛选特征集（K* 个）
  C  全部候选特征（不筛选）
三者在**同一测试批**上比较，才能回答"筛选到底值不值"。

轮数口径：用训练批 5 折折内早停得到的 best_iteration 中位数，
在训练批全量上训练同样轮数，再预测测试批。不拿测试批挑轮数。

跑法： python run_04_holdout.py
产出： _输出/04_holdout.txt、04_holdout.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P
import fe_blocks as F

OUT_TXT = os.path.join(P.OUT, '04_holdout.txt')
if os.path.exists(OUT_TXT):
    os.remove(OUT_TXT)
sys.stdout = P.tee(OUT_TXT)

print('=' * 78)
print('最终 holdout｜测试批 49,958 行（全程未参与任何选择）')
print('=' * 78)

# ---- 训练批
df, age_med, ratio_meds = P.load_batch('train')
y = P.make_label(df)
# ---- 测试批：复用训练批算出的年龄中位数、比率中位数、分箱边界
dte, _, _ = P.load_batch('test', age_med=age_med, ratio_meds=ratio_meds)
yte = P.make_label(dte)
print(f'训练批 {len(df):,} 行（正例 {y.mean()*100:.2f}%）｜'
      f'测试批 {len(dte):,} 行（正例 {yte.mean()*100:.2f}%）')
print('测试批沿用训练批的：年龄回填值 %.0f、三个比率中位数 %s' % (
    age_med, {k: round(v, 3) for k, v in ratio_meds.items()}))

# ---- 构造全部候选特征（两批分别构造，绝不混用；分箱边界只用训练批算一次）
def build_pool(d):
    out = {}
    for name, fn in F.BATCHES.items():
        if name == 'FE8 单调变换(证伪)':
            continue
        for k, v in fn(d).items():
            out[k] = np.asarray(v, dtype=float)
    return out


pool_tr = build_pool(df)
pool_te = build_pool(dte)
bins_tr, edges_map = F.fe5_bins(df, fit=True)
bins_te, _ = F.fe5_bins(dte, edges_map=edges_map, fit=False)
for k in bins_tr:
    pool_tr[k] = np.asarray(bins_tr[k], dtype=float)
    pool_te[k] = np.asarray(bins_te[k], dtype=float)
for k in pool_tr:
    df[k] = pool_tr[k]
    dte[k] = pool_te[k]
ALL = P.B0 + list(pool_tr)
print(f'\n候选特征 {len(ALL)} 个（两批分别构造，分箱边界复用训练批）')

# ---- 最终特征集
fp = os.path.join(P.OUT, '03_最终特征集.csv')
if os.path.exists(fp):
    final = pd.read_csv(fp, encoding='utf-8-sig')['特征'].tolist()
    print(f'\n读取筛选结果：最终 {len(final)} 个特征')
else:
    final = ALL
    print(f'\n⚠️ 未找到 03_最终特征集.csv，退化为全部 {len(ALL)} 个')

# 最终特征集里可能有部分来自 pool，两批都要有
missing_te = [c for c in final if c not in dte.columns]
assert not missing_te, f'测试批缺列：{missing_te}'

# ---- 轮数：用训练批 CV 的 best_iteration 中位数
r_cv = P.cv_oof(df[final], y, es=True, verbose=False)
N_ITER = int(np.median(r_cv['best_iter']))
print(f'训练批 CV：AUC {r_cv["AUC"]:.4f}｜每折 best_iter {r_cv["best_iter"]} → 取中位数 {N_ITER} 轮')


def fit_predict(cols):
    m = xgb.XGBClassifier(**{**P.XGB_PARAMS, 'n_estimators': N_ITER})
    m.fit(df[cols].values.astype(np.float64), y)
    return m.predict_proba(dte[cols].values.astype(np.float64))[:, 1]


def ks_of(yy, pp):
    fpr, tpr, _ = roc_curve(yy, pp)
    return float(np.max(tpr - fpr))


def ev(yy, pp):
    o = np.argsort(-pp)
    out = {'AUC': round(float(roc_auc_score(yy, pp)), 4),
           'AP': round(float(average_precision_score(yy, pp)), 4),
           'KS': round(ks_of(yy, pp), 4)}
    for frac in (0.01, 0.05, 0.10):
        # 名单人数按 round(n×比例) 取整，与 25_topk_cost_curve.py / 06_主口径 统一
        n = max(1, int(round(len(yy) * frac)))
        out[f'Top{int(frac*100)}%'] = round(float(yy[o[:n]].mean()), 4)
    return out


sets = [('A B0 基线(24)', P.B0), ('B 最终筛选集', final), ('C 全部候选', ALL)]
rows, preds = [], {}
print('\n' + '-' * 78)
print('测试批结果')
print('-' * 78)
for name, cols in sets:
    p = fit_predict(cols)
    preds[name] = p
    e = ev(yte, p)
    rows.append({'特征集': name, '特征数': len(cols), **e})
    print(f'  {name:<16}{len(cols):>3} 特征  AUC={e["AUC"]:.4f}  AP={e["AP"]:.4f}  '
          f'KS={e["KS"]:.4f}  Top1%={e["Top1%"]*100:5.2f}%  Top5%={e["Top5%"]*100:5.2f}%')

tab = pd.DataFrame(rows)
print('\n' + tab.to_string(index=False))
tab.to_csv(os.path.join(P.OUT, '04_holdout.csv'), index=False, encoding='utf-8-sig')

# ---- 训练批 CV 与测试批的落差（过拟合/分布漂移体检）
print('\n' + '-' * 78)
print('训练批 CV vs 测试批（同一特征集的落差）')
print('-' * 78)
print(f'  最终特征集：CV {r_cv["AUC"]:.4f} → holdout {tab.loc[1, "AUC"]:.4f}  '
      f'落差 {tab.loc[1, "AUC"] - r_cv["AUC"]:+.4f}')
print('  落差接近 0 说明：① 没有过拟合；② 训练/测试是同分布随机切分（PSI 0.0006 早已提示这点），'
      '\n  所以这个 holdout 证明的是"同分布下的泛化"，**证明不了"下个月还准"**。')

# ---- 名单口径
print('\n' + '-' * 78)
print('名单可用性（测试批，最终特征集）')
print('-' * 78)
p = preds['B 最终筛选集']
o = np.argsort(-p)
base_rate = yte.mean()
print(f'  随机投的期望命中率 = {base_rate*100:.2f}%')
for frac in (0.01, 0.05, 0.10, 0.20):
    n = max(1, int(round(len(yte) * frac)))
    hit = yte[o[:n]].mean()
    print(f'  Top{int(frac*100):>2}%  人数 {n:>6,}  命中 {hit*100:5.2f}%  Lift {hit/base_rate:5.2f}')

np.save(os.path.join(P.OUT, 'te_pred_final.npy'), p)
print('\n已保存 04_holdout.csv / te_pred_final.npy')
