# -*- coding: utf-8 -*-
"""
项目6 —— 特征工程统一评估协议（单一事实源）

为什么单独一个文件：特征工程的每个批次都必须用**完全相同的折划分、完全相同的模型参数、
完全相同的指标口径**，否则"加了这批特征涨了 0.003"这种话没有任何意义。

协议要点（三条，都有文献依据，见 00_文献与依据.md）：

  1. **折内早停**：5 折 CV 里，每个训练折内部再切 10% 作早停集；验证折全程只用于预测，
     绝不参与迭代数选择。否则就是"用考卷调答案"（Hastie et al., ESL §7.10.2）。
  2. **折内筛选**：任何特征筛选器（相关性、重要性、RFE、L1）都只在训练折的 90% 上拟合，
     映射到验证折时复用同一套规则。全量筛选再 CV 会产生**选择偏差**——
     Ambroise & McLachlan (2002, PNAS) 在纯噪声数据上实测：全量筛选 + 内部 CV 报误差≈0，
     折内筛选的外部 CV 报 0.40~0.45（即随机水平）。
  3. **零填充、零标准化**：XGBoost 用 sparsity-aware split 在分裂时学缺失值的默认方向
     （Chen & Guestrin 2016），所以不填中位数；树的分裂点只依赖特征值的**排序**，
     对单调变换不变，所以不标准化。这两条不是"省事"，是用 FE8/FE7 两个对照实验验证过的。

数据侧口径（年龄三段式、ARPU<1 置空等）与 pipeline.py 完全一致，不在此重复实现，
而是**直接复用 pipeline 里的规则常量**，避免两处口径漂移。
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, '00_数据', 'mobile_fujian_train.csv')
DATA_TE = os.path.join(ROOT, '00_数据', 'mobile_fujian_test.csv')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_输出')
os.makedirs(OUT, exist_ok=True)

SEED = 20261029
N_FOLDS = 5
ES_FRAC = 0.10          # 训练折内部再切 10% 做早停集
AGE_LO, AGE_HI = 16, 90
LABEL_TH = 3            # 线下广度 >= 3

# 五个模型对照里 XGBoost 那一组参数，一字不改；只把早停加在协议层
# ⚠️ 不要加 n_jobs。实测：n_jobs=4 得 AUC 0.7389、用默认（全部核）得 0.7392，
#   数据逐列一致、种子一致，差异**只来自 hist 算法并行归约顺序改变了分箱边界**。
#   0.0003 看着小，但它会让人误以为复现失败——所以线程数必须跟历史口径保持一致。
XGB_PARAMS = dict(n_estimators=400, learning_rate=0.05, max_depth=5,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, eval_metric='logloss', verbosity=0)

# ---------------------------------------------------------------- 字段分组（与 pipeline 一致）
OFFLINE = ['是否经常逛商场的人', '当月是否逛过福州仓山万达', '当月是否到过福州山姆会员店',
           '当月是否看电影', '当月是否景点游览', '当月是否体育场馆消费']
IDENT = ['用户实名制是否通过核实', '用户年龄', '是否大学生客户', '是否黑名单客户',
         '是否4G不健康客户', '用户网龄（月）']
PAY = ['用户最近一次缴费距今时长（月）', '缴费用户当前是否欠费缴费', '用户话费敏感度']
SOCIAL = ['当月通话交往圈人数']
APP = ['当月网购类应用使用次数', '当月物流快递类应用使用次数', '当月金融理财类应用使用总次数',
       '当月视频播放类应用使用次数', '当月飞机类应用使用次数', '当月火车类应用使用次数',
       '当月旅游资讯类应用使用次数']

ARPU_C = '用户近6个月平均消费值（元）'
BILL_C = '用户账单当月总费用（元）'
BAL_C = '用户当月账户余额（元）'
PAYAMT_C = '缴费用户最近一次缴费金额（元）'
NET_C = '用户网龄（月）'
CIRC_C = '当月通话交往圈人数'
AGE_C = '用户年龄'


def _age_fix(d, med=None):
    """年龄三段式：0 岁 + 1–15 岁 → 置空 + 标记，用 16–90 中位数回填。"""
    d = d.copy()
    d['年龄异常'] = (d[AGE_C] < AGE_LO).astype(int)
    d['年龄_修正'] = d[AGE_C].where(d[AGE_C].between(AGE_LO, AGE_HI), np.nan)
    m = float(d['年龄_修正'].median()) if med is None else med
    d['年龄_修正'] = d['年龄_修正'].fillna(m)
    return d, m


def _ratios(d, fill_median=True, meds=None):
    """三个以 ARPU 为分母的比率。ARPU<1 时无定义 → NaN；fill_median 决定是否填中位数。"""
    d = d.copy()
    a = d[ARPU_C]
    ok = a >= 1
    pairs = {
        '消费波动': np.where(ok, d[BILL_C] / a.where(ok), np.nan),
        '余额可撑月数': np.where(ok, d[BAL_C] / a.where(ok), np.nan),
        '缴费覆盖比': np.where(ok, d[PAYAMT_C] / a.where(ok), np.nan),
    }
    for k, v in pairs.items():
        d[k] = v
        if fill_median:
            m = d[k].median() if meds is None else meds[k]
            d[k] = d[k].fillna(m)
    return d


def load_batch(which='train', age_med=None, ratio_meds=None, fill_ratio_median=True):
    """读一批数据并做与 pipeline 完全一致的清洗。返回 (df, age_med, ratio_meds)。"""
    p = DATA if which == 'train' else DATA_TE
    d = pd.read_csv(p, encoding='utf-8')
    d = d[d[AGE_C] <= AGE_HI].reset_index(drop=True)      # ≥91 整行剔除
    d, am = _age_fix(d, age_med)
    d = _ratios(d, fill_median=fill_ratio_median, meds=ratio_meds)
    d['APP总次数'] = np.log1p(d[APP].sum(axis=1))
    d['APP广度'] = (d[APP] > 0).sum(axis=1)
    d['社交密度'] = d[CIRC_C] / (d[NET_C] + 1)
    meds = {c: float(d[c].median()) for c in ('消费波动', '余额可撑月数', '缴费覆盖比')}
    return d, am, meds


TELECOM_FEAT = ['年龄_修正', '年龄异常'] + [c for c in IDENT + PAY + SOCIAL if c != AGE_C]
DERIVED_BASE = ['消费波动', '余额可撑月数', '缴费覆盖比', 'APP总次数', 'APP广度', '社交密度']
B0 = TELECOM_FEAT + APP + DERIVED_BASE          # 基线 24 特征


def make_label(d, th=LABEL_TH):
    """标签：六个线下场景求和 ≥ th。注意这六个字段永不入模（它们是标签的原料）。"""
    return (d[OFFLINE].sum(axis=1) >= th).astype(int).values


# ---------------------------------------------------------------- 评估
def ks_of(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p):
    o = np.argsort(-p)
    out = {'AUC': round(float(roc_auc_score(y, p)), 4),
           'AP': round(float(average_precision_score(y, p)), 4),
           'KS': round(ks_of(y, p), 4)}
    for frac in (0.01, 0.05, 0.10):
        n = int(len(y) * frac)
        out[f'Top{int(frac*100)}%'] = round(float(y[o[:n]].mean()), 4)
    return out


def cv_oof(X: pd.DataFrame, y, *, es=True, standardize=False, params=None,
           n_folds=N_FOLDS, seed=SEED, verbose=False):
    """5 折 OOF。折内早停 + 折内标准化（若开启），验证折不参与任何选择。

    返回 dict：oof 概率、指标、每折 AUC、每折 best_iteration、耗时。
    """
    prm = dict(XGB_PARAMS if params is None else params)
    # float64：pipeline 用的是 astype(float)。早期版本这里图快用 float32，
    # 结果基线 AUC 0.7389 与 pipeline 的 0.7392 差 0.0003——不是口径问题，是精度问题。
    Xv = np.asarray(X, dtype=np.float64)
    oof = np.zeros(len(y), dtype=float)
    fold_auc, best_iters = [], []
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    t0 = time.time()
    for tr, va in skf.split(Xv, y):
        if es:
            tr2, esi = train_test_split(tr, test_size=ES_FRAC, stratify=y[tr], random_state=seed)
            fit_idx, es_idx = tr2, esi
        else:
            fit_idx, es_idx = tr, None
        # 标准化器只在**真正的训练段**上 fit，早停集与验证折都只 transform。
        # 曾经的 bug：训练用 tr2 的均值方差、验证用 tr 的均值方差，两边不在同一尺度，
        # 导致 AUC 凭空掉 0.0092——被误读成"标准化有害"。正确写法是全程只用一个 scaler。
        if standardize:
            from sklearn.preprocessing import StandardScaler
            sc = StandardScaler().fit(Xv[fit_idx])
            Xf, Xp = sc.transform(Xv[fit_idx]), sc.transform(Xv[va])
            Xe = sc.transform(Xv[es_idx]) if es_idx is not None else None
        else:
            Xf, Xp = Xv[fit_idx], Xv[va]
            Xe = Xv[es_idx] if es_idx is not None else None
        if es:
            m = xgb.XGBClassifier(**prm, early_stopping_rounds=50)
            m.fit(Xf, y[fit_idx], eval_set=[(Xe, y[es_idx])], verbose=False)
            best_iters.append(int(m.best_iteration))
        else:
            m = xgb.XGBClassifier(**prm)
            m.fit(Xf, y[fit_idx])
        oof[va] = m.predict_proba(Xp)[:, 1]
        fold_auc.append(round(float(roc_auc_score(y[va], oof[va])), 4))
    res = metrics(y, oof)
    res.update({'oof': oof, 'fold_auc': fold_auc,
                'fold_auc_std': round(float(np.std(fold_auc)), 4),
                'best_iter': best_iters if best_iters else None,
                'secs': round(time.time() - t0, 1)})
    if verbose:
        print('  AUC={AUC}  AP={AP}  KS={KS}  Top1%={Top1%}  Top5%={Top5%}  '
              '折间σ={fold_auc_std}  {secs}s'.format(**res))
    return res


def fmt_row(name, n, r):
    return (f'{name:<26}{n:>4}  AUC={r["AUC"]:.4f}  AP={r["AP"]:.4f}  KS={r["KS"]:.4f}  '
            f'Top1%={r["Top1%"]*100:5.2f}%  Top5%={r["Top5%"]*100:5.2f}%')


_seen = set()


def log(msg=''):
    print(msg, flush=True)


def tee(path):
    """把 stdout 同时写进文件，省得每次重定向。"""
    class T:
        def __init__(self, p):
            self.f = open(p, 'a', encoding='utf-8')
            self.stdout = sys.stdout

        def write(self, s):
            self.stdout.write(s)
            self.f.write(s)
            self.f.flush()          # 每条都刷盘，脚本中途崩了也留得住日志

        def flush(self):
            self.stdout.flush()
            self.f.flush()          # 文件也刷，否则脚本崩了日志就是空的
    return T(path)
