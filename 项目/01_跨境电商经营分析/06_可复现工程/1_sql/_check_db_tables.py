import sqlite3

db = sqlite3.connect(r'c:\Users\feng\OneDrive\桌面\文档\数据分析\data\实战项目_跨境电商经营分析\1_sql\olist.db')
cur = db.cursor()
cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = [r[0] for r in cur.fetchall()]
print('表清单:', tables)
for t in ['order_items', 'products', 'product_category_name_translation']:
    if t in tables:
        cur.execute(f'SELECT * FROM {t} LIMIT 2')
        cols = [d[0] for d in cur.description]
        print(f'{t}: {cols}')
        cur.execute(f'SELECT COUNT(*) FROM {t}')
        print(f'  行数: {cur.fetchone()[0]}')
