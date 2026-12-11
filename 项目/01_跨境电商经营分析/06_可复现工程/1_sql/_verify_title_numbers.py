import pandas as pd

m = pd.read_csv(r'c:\Users\feng\OneDrive\桌面\文档\数据分析\data\实战项目_跨境电商经营分析\2_metrics\output\monthly_kpi.csv')
m = m[m.ym >= '2017-01']
print('月份范围:', m.ym.min(), '->', m.ym.max(), '=', len(m), '个月')
first = m.iloc[0]
peak = m.loc[m.gmv.idxmax()]
print('首月', first.ym, f'GMV={first.gmv:,.0f}')
print('峰值月', peak.ym, f'GMV={peak.gmv:,.0f}', f'= 首月的{peak.gmv/first.gmv:.1f}倍')
last = m.iloc[-1]
print('末月', last.ym, f'GMV={last.gmv:,.0f}', f'= 首月的{last.gmv/first.gmv:.1f}倍')
