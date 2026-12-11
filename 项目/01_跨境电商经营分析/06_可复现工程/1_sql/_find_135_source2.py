import pandas as pd

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(str(ROOT / "2_metrics/output/fact_orders.csv"))
df['month'] = df.purchase_month

def kpi(d, label):
    if len(d) == 0:
        return None
    bad = (d.review_score <= 2).sum()
    scored = d.review_score.notna().sum()
    return dict(差评率=f'{bad/scored:.2%}', 准时率=f'{1-d.is_delayed.mean():.2%}',
                配送=f'{d.delivery_days.mean():.1f}', 评分=f'{d.review_score.mean():.2f}')

print('=== 月度四指标：找"差评率≈13.5% 且 其余≈全量"的月份 ===')
print(f'{"月份":<9}{"差评率":<9}{"准时率":<9}{"配送":<7}{"评分":<6}{"订单":<8}')
rows = []
for m, g in df.groupby('month'):
    if m < '2017-01':
        continue
    bad = (g.review_score <= 2).sum() / g.review_score.notna().sum()
    ot = 1 - g.is_delayed.mean()
    rows.append((m, bad, ot, g.delivery_days.mean(), g.review_score.mean(), g.order_id.nunique()))
    print(f'{m:<9}{bad:<9.2%}{ot:<9.2%}{g.delivery_days.mean():<7.1f}{g.review_score.mean():<6.2f}{g.order_id.nunique():<8,}')

print()
print('命中条件：差评率13.3%-13.7% 且 准时率91.5%-92.3%')
for m, bad, ot, dd, rs, n in rows:
    if 0.133 <= bad <= 0.137 and 0.915 <= ot <= 0.923:
        print(f'  命中: {m} 差评率={bad:.2%} 准时率={ot:.2%} 配送={dd:.1f} 评分={rs:.2f} 订单={n:,}')

print()
print('=== 连续月份组合扫描（2-6个月窗口，差评率13.45%-13.55% 且 准时率91.7%-92.0%） ===')
ms = sorted(set(m for m, *_ in rows))
g2 = df[df.month >= '2017-01']
for i in range(len(ms)):
    for j in range(i+1, min(i+7, len(ms)+1)):
        sub = g2[(g2.month >= ms[i]) & (g2.month <= ms[j-1])]
        bad = (sub.review_score <= 2).sum() / sub.review_score.notna().sum()
        ot = 1 - sub.is_delayed.mean()
        if 0.1345 <= bad <= 0.1355 and 0.915 <= ot <= 0.923:
            print(f'  {ms[i]}~{ms[j-1]}: 差评率={bad:.2%} 准时率={ot:.2%} 配送={sub.delivery_days.mean():.1f} 评分={sub.review_score.mean():.2f}')
