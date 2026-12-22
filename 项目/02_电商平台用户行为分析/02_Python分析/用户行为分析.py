import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


HERE = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(HERE, '用户行为分析.csv'))

df_clean = df[df['age'] <= 100].copy()

df_clean['converted'] = df_clean['confirmation_page']
df_clean['reached_payment'] = df_clean['payment_page']
df_clean['reached_product'] = df_clean['product_page']

print(f"清洗后数据: {df_clean.shape[0]} 条, 转化率: {df_clean['converted'].mean():.2%}")


stages = {
    'Home': len(df_clean),
    'Listing': df_clean['listing_page'].sum(),
    'Product': df_clean['product_page'].sum(),
    'Payment': df_clean['payment_page'].sum(),
    'Confirmation': df_clean['confirmation_page'].sum()
}

for stage, count in stages.items():
    rate = count / len(df_clean) * 100
    print(f"{stage}: {count:,} ({rate:.1f}%)")

print(f"产品页→支付页流失: {(1 - stages['Payment']/stages['Product'])*100:.1f}%")
print(f"支付页→确认页流失: {(1 - stages['Confirmation']/stages['Payment'])*100:.1f}%")


fig, ax = plt.subplots(figsize=(12, 8))

colors = sns.color_palette("Blues_r", n_colors=len(stages))

max_width = 10
counts = list(stages.values())
max_count = max(counts)
n_total = stages['Home']

for i, (stage, count) in enumerate(stages.items()):
    current_width = max_width * (count / max_count)

    if i < len(stages) - 1:
        next_count = list(stages.values())[i + 1]
        next_width = max_width * (next_count / max_count)
    else:
        next_width = current_width * 0.75

    y_top = -i * 1.7
    y_bottom = -(i + 1) * 1.7 + 0.2
    half_cw, half_nw = current_width / 2, next_width / 2

    polygon = plt.Polygon([
        [-half_cw, y_top], [half_cw, y_top],
        [half_nw, y_bottom], [-half_nw, y_bottom]
    ], facecolor=colors[i], edgecolor='white', linewidth=3, alpha=0.92)
    ax.add_patch(polygon)

    rate = count / n_total * 100


    ax.text(0, y_top - 0.55, stage, ha='center', va='center',
            fontsize=15, fontweight='heavy', color='white', fontname='SimHei')
    ax.text(0, y_top - 0.95, f'{count:,} ({rate:.1f}%)', ha='center', va='center',
            fontsize=12, color='white', alpha=0.95, fontname='SimHei')

    if i < len(stages) - 1:
        drop_rate = (1 - list(stages.values())[i + 1] / count) * 100
        ax.text(max_width / 2 + 1.0, y_top - 0.75,
                f'▼ 流失 {drop_rate:.1f}%',
                ha='left', va='center', fontsize=11, color='#be123c', fontweight='heavy',
                fontname='SimHei',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#fff1f2',
                         edgecolor='#fecdd3', alpha=0.9))


ax.set_title('用户转化漏斗分析', fontsize=20, fontweight='heavy', pad=20, color='#1e293b', fontname='SimHei')


final_rate = list(stages.values())[-1] / n_total * 100
ax.text(0, -9, f"总访问量: {n_total:,}  |  最终转化: {final_rate:.1f}%",
        ha='center', va='center', fontsize=12, color='#475569', fontweight='heavy',
        fontname='SimHei',
        bbox=dict(boxstyle='round,pad=0.6', facecolor='#f8fafc',
                 edgecolor='#cbd5e1', linewidth=1.5))

ax.set_xlim(-7, 10)
ax.set_ylim(-10, 1)
ax.set_aspect('equal')
ax.axis('off')

plt.tight_layout()
plt.show()



for col in ['source', 'device', 'new_user', 'sex', 'market', 'operative_system']:
    print(f"\n{col}:")
    print(df_clean.groupby(col)['converted'].agg(['mean','count']))



df_clean['age_group'] = pd.cut(df_clean['age'], bins=[16,20,25,30,35,100],
                               labels=['17-20','21-25','26-30','31-35','36+'])
print(df_clean.groupby('age_group')['converted'].mean())


for threshold in [5, 10, 15, 20, 25]:
    subset = df_clean[df_clean['total_pages_visited'] >= threshold]
    print(f">={threshold}页: {len(subset):,}人, 转化率 {subset['converted'].mean():.2%}")



product_users = df_clean[df_clean['product_page'] == 1].copy()
print(f"产品页用户: {len(product_users):,}, 转化率: {product_users['converted'].mean():.2%}")

for dim in ['source', 'device', 'new_user', 'sex', 'market']:
    print(f"\n{dim}:")
    print(product_users.groupby(dim)['converted'].agg(['mean','count']))



golden = df_clean[(df_clean['new_user']==0) & (df_clean['sex']=='Female') &
                  (df_clean['device']=='desktop') & (df_clean['source']=='Direct') &
                  (df_clean['age']<=30)]
print(f"黄金用户: {len(golden):,}人, 转化率: {golden['converted'].mean():.2%}")



heavy_non_converted = df_clean[(df_clean['total_pages_visited']>=15) & (df_clean['converted']==0)]
normal_users = df_clean[~((df_clean['total_pages_visited']>=15) & (df_clean['converted']==0))]

print(f"异常用户(>=15页未转化): {len(heavy_non_converted):,} ({len(heavy_non_converted)/len(df_clean):.1f}%)")

for col in ['source', 'device', 'operative_system', 'market', 'new_user']:
    contingency = pd.crosstab(df_clean[col],
        ((df_clean['total_pages_visited']>=15) & (df_clean['converted']==0)).astype(int))
    chi2, p, _, _ = chi2_contingency(contingency)
    print(f"{col} 卡方p值: {p:.2e}")



cross = df_clean.groupby(['device', 'operative_system'])['converted'].agg(['mean','count']).reset_index()
cross = cross[cross['count'] >= 100]
print(cross.sort_values('mean', ascending=False))



market_profile = df_clean.groupby('market').agg({
    'converted': 'mean',
    'new_user': 'mean',
    'age': 'mean',
    'total_pages_visited': 'mean',
    'sex': lambda x: (x=='Female').mean(),
    'device': lambda x: (x=='mobile').mean(),
    'source': lambda x: pd.Series.mode(x)[0] if len(pd.Series.mode(x))>0 else x.iloc[0]
}).reset_index()
print(market_profile)
