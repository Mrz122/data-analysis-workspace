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
    'Q10': 'conv_by_source_x_newuser',
}

# Wilson 95% 置信区间(无 statsmodels 依赖, 按标准公式手工计算)
WILSON_Z = 1.959963984540054


def wilson_interval(k, n, z=WILSON_Z):
    """返回 (下限, 上限), 均为比例值; n=0 时退回 (nan, nan)"""
    if n is None or n <= 0:
        return float('nan'), float('nan')
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return center - half, center + half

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

# Q10 后处理: 补 Wilson 95% 区间与分段倍数对比, 覆盖落盘交叉表
if 'Q10' in results:
    ct = results['Q10'].copy()
    ct['sessions'] = ct['sessions'].astype(int)
    ct['converted'] = ct['converted'].astype(int)
    ct['conv_rate'] = ct['converted'] / ct['sessions']
    wilson = ct.apply(lambda r: wilson_interval(r['converted'], r['sessions']), axis=1)
    ct['wilson_low'] = [w[0] for w in wilson]
    ct['wilson_high'] = [w[1] for w in wilson]
    ct['conv_rate_pct'] = (ct['conv_rate'] * 100).round(4)
    ct['wilson_low_pct'] = (ct['wilson_low'] * 100).round(4)
    ct['wilson_high_pct'] = (ct['wilson_high'] * 100).round(4)
    ct['user_type'] = ct['new_user'].map({1: '新用户', 0: '老用户'})
    ct = ct[['source', 'new_user', 'user_type', 'sessions', 'converted', 'conv_rate',
             'conv_rate_pct', 'wilson_low', 'wilson_high', 'wilson_low_pct', 'wilson_high_pct']]
    ct.to_csv(os.path.join(OUT, 'conv_by_source_x_newuser.csv'), index=False, encoding='utf-8-sig')

    # 分段倍数: 老/新客段内 Direct 相对 Ads 的转化率倍数
    summary_rows = []
    for label, nu in [('老用户段', 0), ('新用户段', 1)]:
        seg = ct[ct['new_user'] == nu].set_index('source')
        if 'Direct' in seg.index and 'Ads' in seg.index:
            d, a = seg.loc['Direct'], seg.loc['Ads']
            summary_rows.append({
                'segment': label,
                'reference_source': 'Direct', 'reference_rate': round(d['conv_rate'], 6),
                'reference_rate_pct': d['conv_rate_pct'],
                'comparison_source': 'Ads', 'comparison_rate': round(a['conv_rate'], 6),
                'comparison_rate_pct': a['conv_rate_pct'],
                'rate_ratio_Direct_over_Ads': round(d['conv_rate'] / a['conv_rate'], 4),
                'reference_wilson_pct': f"[{d['wilson_low_pct']}, {d['wilson_high_pct']}]",
                'comparison_wilson_pct': f"[{a['wilson_low_pct']}, {a['wilson_high_pct']}]",
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(OUT, 'conv_by_source_x_newuser_summary.csv'),
                   index=False, encoding='utf-8-sig')
    print("[Q10] conv_by_source_x_newuser.csv (含 Wilson 95% 区间) 与分段倍数 summary 已落盘")
    print(ct.to_string(index=False))
    print(summary.to_string(index=False))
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
