# -*- coding: utf-8 -*-
import sqlite3, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent.parent.parent
BASE = ROOT
con = sqlite3.connect(BASE / '1_sql' / 'olist.db')
sql = '''
SELECT o.order_id, o.order_purchase_timestamp, o.order_estimated_delivery_date, o.order_delivered_customer_date
FROM orders o
WHERE o.order_status='delivered' AND o.order_delivered_customer_date IS NOT NULL AND o.order_estimated_delivery_date IS NOT NULL
'''
df = pd.read_sql(sql, con, parse_dates=['order_purchase_timestamp','order_estimated_delivery_date','order_delivered_customer_date'])
df = df[df['order_purchase_timestamp'].dt.year >= 2017]
df['y'] = (df['order_delivered_customer_date'] > df['order_estimated_delivery_date']).astype(int)
df['estimated_days'] = (df['order_estimated_delivery_date'] - df['order_purchase_timestamp']).dt.total_seconds() / 86400
tr = df[df['order_purchase_timestamp'].dt.year == 2017]
te = df[df['order_purchase_timestamp'].dt.year == 2018]
print('单特征AUC（estimated_days，负号方向=承诺越短越易延迟）:')
print('  训练集:', round(roc_auc_score(tr['y'], -tr['estimated_days']), 4))
print('  测试集:', round(roc_auc_score(te['y'], -te['estimated_days']), 4))
print()
print('预估天数均值: 训练', round(tr['estimated_days'].mean(), 1), '| 测试', round(te['estimated_days'].mean(), 1))
print('标签率: 训练 {:.2%} | 测试 {:.2%}'.format(tr['y'].mean(), te['y'].mean()))
print('承诺天数与延迟率关系（测试集，按承诺天数分箱）:')
te2 = te.copy()
te2['bin'] = pd.cut(te2['estimated_days'], [0, 10, 15, 20, 25, 30, 100])
print(te2.groupby('bin', observed=True)['y'].agg(['mean', 'count']).round(4).to_string())
