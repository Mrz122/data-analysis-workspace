# -*- coding: utf-8 -*-
"""构建 SQLite 分析库: 原始表 -> SQL 清洗(判重/剔异常/占位值修复) -> 干净分析表"""
import os
import sqlite3
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CORE = os.path.join(ROOT, '02_Python分析')
DATA = os.path.join(ROOT, '00_数据与图表')
DB = os.path.join(HERE, 'ecom_user.db')

# 1) 读取两个原始数据源
conv = pd.read_csv(os.path.join(CORE, '用户行为分析.csv'))
shop = pd.read_csv(os.path.join(DATA, 'shopping_behavior_updated (1).csv'))
print(f"原始会话数据: {len(conv):,} 行 | 原始购物数据: {len(shop):,} 行")

if os.path.exists(DB):
    os.remove(DB)
conn = sqlite3.connect(DB)
cur = conn.cursor()

# 2) 落库原始表
conv.to_sql('raw_sessions', conn, index=False)
shop.to_sql('raw_shopping', conn, index=False)

# 3) SQL清洗: 仅剔除年龄异常(age>100)，不做整行判重
#    口径依据: 13 个低基数字段的组合不足以唯一标识会话，全字段 DISTINCT 等价于按组合稀有度抽样，
#    会把转化率从 2.40% 推到 3.78%（见 04_结论与建议/02_判重复核报告）。
cur.execute("DROP TABLE IF EXISTS sessions_clean")
cur.execute("""
CREATE TABLE sessions_clean AS
SELECT * FROM raw_sessions
WHERE age <= 100
""")

# 4) '0' 占位值保留为「未知」类别，不填众数（填众数会把未知断言成多数派，且先判重后填值会回灌重复）

# 5) 购物数据无缺失无重复, 判重后建干净表
cur.execute("DROP TABLE IF EXISTS shopping_clean")
cur.execute("CREATE TABLE shopping_clean AS SELECT DISTINCT * FROM raw_shopping")

conn.commit()
for t in ['raw_sessions', 'sessions_clean', 'raw_shopping', 'shopping_clean']:
    n = cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    print(f"  {t}: {n:,} 行")
conn.close()
print(f"数据库已建立: {DB}")
