# -*- coding: utf-8 -*-
"""
项目6 探针：先验证「用通信行为推断线下消费倾向」这件事到底成不成立。
不写报告、不出图，只回答三个问题：
  Q1 线下消费广度这个标签分布能不能用（不能太偏也不能太散）
  Q2 只用通信侧特征（剔掉消费金额）能到多高的 AUC
  Q3 加上消费金额能涨多少——决定「行为数据有没有独立信息」这个结论能不能立
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, 'data', 'mobile_fujian_train.csv')
SEED = 20261029

df = pd.read_csv(DATA)
print(f'原始 {df.shape[0]:,} 行 × {df.shape[1]} 列')

# ---------- 线下消费六场景 ----------
OFFLINE = ['是否经常逛商场的人', '当月是否逛过福州仓山万达', '当月是否到过福州山姆会员店',
           '当月是否看电影', '当月是否景点游览', '当月是否体育场馆消费']
breadth = df[OFFLINE].sum(axis=1)
print('\n=== Q1 线下消费广度分布 ===')
print(breadth.value_counts().sort_index().to_string())
share = (breadth >= 3).mean()
print(f'\n广度>=3 占比 {share*100:.2f}%   >=2 占比 {(breadth>=2).mean()*100:.2f}%   >=1 占比 {(breadth>=1).mean()*100:.2f}%')

y = (breadth >= 3).astype(int).values

# ---------- 特征分组 ----------
TELECOM_BEHAV = ['用户实名制是否通过核实', '用户年龄', '是否大学生客户', '是否黑名单客户',
                 '是否4G不健康客户', '用户网龄（月）', '用户最近一次缴费距今时长（月）',
                 '缴费用户最近一次缴费金额（元）', '用户当月账户余额（元）',
                 '缴费用户当前是否欠费缴费', '用户话费敏感度', '当月通话交往圈人数']
APP_BEHAV = ['当月网购类应用使用次数', '当月物流快递类应用使用次数',
             '当月金融理财类应用使用总次数', '当月视频播放类应用使用次数',
             '当月飞机类应用使用次数', '当月火车类应用使用次数',
             '当月旅游资讯类应用使用次数']
MONEY = ['用户近6个月平均消费值（元）', '用户账单当月总费用（元）']

sets = {
    '仅APP行为(7)': APP_BEHAV,
    '仅通信侧(12)': TELECOM_BEHAV,
    '通信+APP(19)': TELECOM_BEHAV + APP_BEHAV,
    '通信+APP+消费金额(21)': TELECOM_BEHAV + APP_BEHAV + MONEY,
}

print('\n=== Q2/Q3 五折交叉验证 AUC ===')
for name, cols in sets.items():
    X = df[cols].values.astype(float)
    oof = np.zeros(len(df))
    for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                               min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
                               reg_lambda=1.0, random_state=SEED, verbose=-1)
        m.fit(X[tr_i], y[tr_i])
        oof[va_i] = m.predict_proba(X[va_i])[:, 1]
    print(f'  {name:24s} AUC={roc_auc_score(y, oof):.4f}  AP={average_precision_score(y, oof):.4f}')

print('\n=== 单变量 AUC（看有没有天然强因子）===')
y_all = y
rows = []
for c in TELECOM_BEHAV + APP_BEHAV + MONEY:
    a = roc_auc_score(y_all, df[c].values)
    rows.append((c, max(a, 1 - a), a))
for c, a, raw in sorted(rows, key=lambda r: -r[1])[:12]:
    print(f'  {c:28s} AUC={a:.4f} (原始 {raw:.4f})')
