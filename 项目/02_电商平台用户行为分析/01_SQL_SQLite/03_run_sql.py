# -*- coding: utf-8 -*-
"""执行 02_queries.sql 中的查询块, 结果落csv; 并导出BI看板数据集"""
import os
import re
import sqlite3
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DB = os.path.join(HERE, 'ecom_user.db')
OUT = os.path.join(HERE, 'output')
BI_DATA = os.path.join(ROOT, '03_BI看板', 'dataset')
os.makedirs(OUT, exist_ok=True)
os.makedirs(BI_DATA, exist_ok=True)

QNAME = {
    'Q1': 'funnel_overview', 'Q2': 'conv_by_source', 'Q3': 'conv_by_newuser',
    'Q4': 'conv_by_device_os', 'Q5': 'conv_by_agegroup', 'Q6': 'heavy_unconverted',
    'Q7': 'activity_tier', 'Q8': 'shopping_category', 'Q9': 'shopping_profile',
}

with open(os.path.join(HERE, '02_queries.sql'), encoding='utf-8') as f:
    sql_text = f.read()

# 按 "-- Qn:" 标记拆分查询块
blocks = re.split(r"-- (Q\d+):[^\n]*\n", sql_text)
# blocks: [前言, qid1, sql1, qid2, sql2, ...]
conn = sqlite3.connect(DB)
results = {}
for i in range(1, len(blocks) - 1, 2):
    qid, sql = blocks[i], blocks[i + 1]
    df = pd.read_sql_query(sql, conn)
    results[qid] = df
    fname = QNAME.get(qid, qid) + '.csv'
    df.to_csv(os.path.join(OUT, fname), index=False, encoding='utf-8-sig')
    print(f"[{qid}] {fname}: {len(df)} 行")
    print(df.to_string(index=False))
    print()

# 导出BI数据集: 全量明细(仅剔 age>100), 不做整行去重
fact = pd.read_sql_query("SELECT * FROM sessions_clean", conn)
fact.to_csv(os.path.join(BI_DATA, 'fact_sessions_clean.csv'), index=False, encoding='utf-8-sig')
print(f"BI明细表: fact_sessions_clean.csv ({len(fact):,} 行)")

# 对账基准: 漏斗 + 分渠道(SQL口径), 供Power BI度量值核对
benchmark = results['Q2'].copy()
benchmark.insert(0, 'metric', 'conv_by_source')
benchmark.to_csv(os.path.join(BI_DATA, 'benchmark_by_source.csv'), index=False, encoding='utf-8-sig')
results['Q1'].to_csv(os.path.join(BI_DATA, 'benchmark_funnel.csv'), index=False, encoding='utf-8-sig')
print("对账基准: benchmark_funnel.csv / benchmark_by_source.csv")
conn.close()
print("全部完成.")
