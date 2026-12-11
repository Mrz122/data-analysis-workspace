# -*- coding: utf-8 -*-
import sqlite3

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent.parent.parent
con = sqlite3.connect(str(ROOT / "1_sql/olist.db"))
cur = con.cursor()
cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
print([r[0] for r in cur.fetchall()])
for t in ["geolocations", "geolocation"]:
    try:
        cur.execute(f"SELECT * FROM {t} LIMIT 2")
        print(t, [d[0] for d in cur.description])
        for r in cur.fetchall():
            print(" ", r)
        cur.execute(f"SELECT COUNT(*) FROM {t}")
        print(t, "rows:", cur.fetchone()[0])
    except Exception as e:
        print(t, "->", e)
