import pandas as pd, sqlite3

base = r'c:\Users\feng\OneDrive\桌面\文档\数据分析\data\实战项目_跨境电商经营分析'

kpi = pd.read_csv(base + r'\2_metrics\output\monthly_kpi.csv')
print('角度1 月度KPI表:', len(kpi), '行, GMV合计 =', round(kpi['gmv'].sum(), 2))
print('     月份覆盖:', kpi['ym'].min(), '->', kpi['ym'].max())

fact = pd.read_csv(base + r'\2_metrics\output\fact_orders.csv')
print('角度2 事实表:', len(fact), '行, GMV合计 =', round(fact['order_gmv'].sum(), 2))

conn = sqlite3.connect(base + r'\1_sql\olist.db')
n = pd.read_sql("SELECT COUNT(*) AS n FROM orders WHERE order_status='delivered'", conn)['n'][0]
conn.close()
print('角度3 数据库 delivered 订单数 =', n)
print()
print('一致性 | GMV两表差 =', round(abs(kpi['gmv'].sum() - fact['order_gmv'].sum()), 4),
      '| 事实表行数 vs delivered =', len(fact) - n)
