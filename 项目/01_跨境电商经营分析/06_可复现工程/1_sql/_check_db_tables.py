import sqlite3

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent.parent

db = sqlite3.connect(str(ROOT / "1_sql/olist.db"))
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
