










import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (classification_report, roc_auc_score, roc_curve, 
                             precision_recall_curve, confusion_matrix)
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







le_sex = LabelEncoder(); le_device = LabelEncoder(); le_os = LabelEncoder(); le_source = LabelEncoder()
df_clean['sex_enc'] = le_sex.fit_transform(df_clean['sex'])
df_clean['device_enc'] = le_device.fit_transform(df_clean['device'])
df_clean['os_enc'] = le_os.fit_transform(df_clean['operative_system'])
df_clean['source_enc'] = le_source.fit_transform(df_clean['source'])


feature_cols = ['new_user', 'age', 'sex_enc', 'market', 'device_enc', 'os_enc', 'source_enc', 
                'total_pages_visited', 'home_page', 'listing_page', 'product_page']
X = df_clean[feature_cols]
y = df_clean['converted']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    'RandomForest': RandomForestClassifier(n_estimators=300, max_depth=12, class_weight='balanced', random_state=42, n_jobs=-1),
    'GradientBoosting': GradientBoostingClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    print(f"{name} AUC: {auc:.4f}")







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








product_users = df_clean[df_clean['product_page'] == 1].copy()


product_users['treatment'] = (product_users['total_pages_visited'] > 10).astype(int)


le_sex = LabelEncoder(); le_device = LabelEncoder(); le_source = LabelEncoder()
product_users['sex_enc'] = le_sex.fit_transform(product_users['sex'])
product_users['device_enc'] = le_device.fit_transform(product_users['device'])
product_users['source_enc'] = le_source.fit_transform(product_users['source'])


covariates = ['age', 'sex_enc', 'device_enc', 'source_enc', 'market', 'new_user']
X = product_users[covariates]
T = product_users['treatment']


ps_model = LogisticRegression(max_iter=1000)
ps_model.fit(X, T)
product_users['propensity_score'] = ps_model.predict_proba(X)[:, 1]


treated = product_users[product_users['treatment'] == 1].copy().reset_index(drop=True)
control = product_users[product_users['treatment'] == 0].copy().reset_index(drop=True)

print(f"处理组(>10页): {len(treated):,}人, 转化率: {treated['converted'].mean():.2%}")
print(f"对照组(<=10页): {len(control):,}人, 转化率: {control['converted'].mean():.2%}")


nbrs = NearestNeighbors(n_neighbors=1).fit(control[['propensity_score']])
distances, indices = nbrs.kneighbors(treated[['propensity_score']])

matched_control = control.iloc[indices.flatten()].copy().reset_index(drop=True)


att = treated['converted'].mean() - matched_control['converted'].mean()
print(f"\nPSM-ATT (平均因果效应): {att:.2%}")


print(f"\n匹配质量:")
print(f"处理组平均倾向得分: {treated['propensity_score'].mean():.3f}")
print(f"匹配对照组平均倾向得分: {matched_control['propensity_score'].mean():.3f}")

for cov in covariates:
    t_mean = treated[cov].mean()
    c_mean = matched_control[cov].mean()
    std_diff = abs(t_mean - c_mean) / product_users[cov].std()
    print(f"  {cov}: 标准化差异={std_diff:.3f} {'✓' if std_diff < 0.1 else '✗'}")


product_users['device_mobile'] = (product_users['device'] == 'mobile').astype(int)
stage1 = LinearRegression()
stage1.fit(product_users[['device_mobile', 'age', 'sex_enc', 'new_user']], 
           product_users['total_pages_visited'])
product_users['predicted_pages'] = stage1.predict(
    product_users[['device_mobile', 'age', 'sex_enc', 'new_user']])

stage2 = LogisticRegression(max_iter=1000)
stage2.fit(product_users[['predicted_pages']], product_users['converted'])
iv_effect = stage2.coef_[0][0]
print(f"\n工具变量法因果效应: {iv_effect:.4f} (页面深度每+1页，转化概率变化)")







product_users = df_clean[df_clean['product_page'] == 1].copy()
product_users['will_churn'] = 1 - product_users['converted']

le_sex = LabelEncoder(); le_device = LabelEncoder(); le_os = LabelEncoder(); le_source = LabelEncoder()
product_users['sex_enc'] = le_sex.fit_transform(product_users['sex'])
product_users['device_enc'] = le_device.fit_transform(product_users['device'])
product_users['os_enc'] = le_os.fit_transform(product_users['operative_system'])
product_users['source_enc'] = le_source.fit_transform(product_users['source'])

feature_cols = ['new_user', 'age', 'sex_enc', 'market', 'device_enc', 'os_enc', 'source_enc', 
                'total_pages_visited', 'home_page', 'listing_page']
X = product_users[feature_cols]
y = product_users['will_churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf = RandomForestClassifier(n_estimators=300, max_depth=12, class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_prob = rf.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_prob)
print(f"\n流失预警模型 AUC: {auc:.4f}")


product_users['churn_prob'] = rf.predict_proba(X)[:, 1]

def risk_tier(prob):
    if prob >= 0.95: return '极高风险'
    elif prob >= 0.85: return '高风险'
    elif prob >= 0.70: return '中风险'
    elif prob >= 0.50: return '低风险'
    else: return '极低风险'

product_users['risk_tier'] = product_users['churn_prob'].apply(risk_tier)
print(product_users.groupby('risk_tier')['will_churn'].agg(['count','mean']))
















product_users = df_clean[df_clean['product_page'] == 1].copy()
product_users['will_churn'] = 1 - product_users['converted']


feature_cols = ['new_user', 'age', 'sex_enc', 'market', 'device_enc', 'os_enc', 'source_enc', 
                'total_pages_visited', 'home_page', 'listing_page']
X = product_users[feature_cols]
y = product_users['will_churn']


rf = RandomForestClassifier(n_estimators=300, max_depth=12, class_weight='balanced')
rf.fit(X_train, y_train)
y_prob = rf.predict_proba(X_test)[:, 1]
















def risk_tier(prob):
    if prob >= 0.95: return '极高风险'
    elif prob >= 0.85: return '高风险'
    elif prob >= 0.70: return '中风险'
    elif prob >= 0.50: return '低风险'
    else: return '极低风险'
product_users['churn_prob'] = rf.predict_proba(X)[:, 1]
product_users['risk_tier'] = product_users['churn_prob'].apply(risk_tier)


high_risk_users = product_users[product_users['risk_tier'].isin(['极高风险', '高风险'])]
intervention_cost_per_user = 5
revenue_per_conversion = 50
saved_users = high_risk_users['will_churn'].sum() * 0.3
roi = (saved_users * revenue_per_conversion - len(high_risk_users)*5) / (len(high_risk_users)*5) * 100



















