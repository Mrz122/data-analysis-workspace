# -*- coding: utf-8 -*-
import sqlite3
con = sqlite3.connect(r"C:\Users\feng\OneDrive\桌面\文档\数据分析\data\实战项目_跨境电商经营分析\1_sql\olist.db")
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
