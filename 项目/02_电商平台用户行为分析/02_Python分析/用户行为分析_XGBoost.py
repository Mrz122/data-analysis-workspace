import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind, norm
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, GridSearchCV)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (roc_auc_score, roc_curve, average_precision_score,
                             precision_recall_curve, classification_report)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.inspection import permutation_importance, partial_dependence
import warnings
warnings.filterwarnings('ignore')
from xgboost import XGBClassifier

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))


df = pd.read_csv(os.path.join(HERE, '用户行为分析.csv'))
print(f"原始数据: {len(df):,} 条, 字段: {list(df.columns)}")

df_clean = df[df['age'] <= 100].copy()
print(f"仅剔除 age>100 后: {len(df_clean):,} 条（不做整行去重）")
# '0' 占位值保留为「未知」类别，不填众数（见 01_build_db.py 口径说明）

logical_errors = df_clean[
    ((df_clean['confirmation_page']==1) & (df_clean['payment_page']==0)) |
    ((df_clean['payment_page']==1) & (df_clean['product_page']==0))
]
print(f"  页面跳转逻辑错误: {len(logical_errors)} 条")

df_clean['converted'] = df_clean['confirmation_page']
print(f"清洗后: {len(df_clean):,} 条 | 转化率: {df_clean['converted'].mean():.2%}")






le_dict = {}
for col in ['sex', 'device', 'operative_system', 'source']:
    le = LabelEncoder()
    df_clean[col+'_enc'] = le.fit_transform(df_clean[col])
    le_dict[col] = le

df_clean['is_mobile'] = (df_clean['device'] == 'mobile').astype(int)
df_clean['is_ios'] = (df_clean['operative_system'] == 'iOS').astype(int)
df_clean['is_direct'] = (df_clean['source'] == 'Direct').astype(int)
df_clean['is_female'] = (df_clean['sex'] == 'Female').astype(int)

df_clean['page_depth_ratio'] = df_clean['total_pages_visited'] / (
    df_clean[['home_page','listing_page','product_page','payment_page','confirmation_page']].sum(axis=1) + 1
)
df_clean['engagement_score'] = df_clean['total_pages_visited'] * (
    1 + df_clean['product_page'] + df_clean['payment_page']
)

df_clean['device_os'] = df_clean['device'] + '_' + df_clean['operative_system']
df_clean['device_os_enc'] = LabelEncoder().fit_transform(df_clean['device_os'])

market_stats = df_clean.groupby('market')['converted'].agg(['mean','count'])
global_mean = df_clean['converted'].mean()
alpha = 10
df_clean['market_target_enc'] = df_clean['market'].map(
    lambda x: (market_stats.loc[x, 'mean']*market_stats.loc[x, 'count'] + global_mean*alpha)
               / (market_stats.loc[x, 'count'] + alpha)
)

print("新增特征: is_mobile, is_ios, is_direct, is_female, page_depth_ratio,")
print("          engagement_score, device_os_enc, market_target_enc")





print("\n" + "="*60)
print("【3】数据泄漏诊断 + 无泄漏特征）")
print("="*60)

print("⚠️  原始代码使用 product_page/payment_page 预测 confirmation_page")
print("    存在数据泄漏，AUC虚高至1.0，模型无法落地！\n")

no_leak_features = [
    'new_user', 'age', 'sex_enc', 'market', 'device_enc',
    'operative_system_enc', 'source_enc', 'is_mobile', 'is_ios',
    'is_direct', 'is_female', 'device_os_enc', 'market_target_enc',
    'total_pages_visited'
]
X = df_clean[no_leak_features]
y = df_clean['converted']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print(f"无泄漏特征数: {len(no_leak_features)}")
print(f"训练集: {len(X_train):,} | 测试集: {len(X_test):,}")





print("\n" + "="*60)
print("【4】XGBoost模型 + 5折StratifiedKFold交叉验证")
print("="*60)


neg, pos = y_train.value_counts()
scale_pos_weight = neg / pos
print(f"类别不平衡: 负样本 {neg:,} | 正样本 {pos:,} | scale_pos_weight={scale_pos_weight:.1f}")

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    eval_metric='logloss',
)


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
auc_cv = cross_val_score(xgb, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
print(f"5折CV AUC: {auc_cv.mean():.4f} (+/- {auc_cv.std():.4f})")


xgb.fit(X_train, y_train)
y_prob = xgb.predict_proba(X_test)[:, 1]
y_pred = xgb.predict(X_test)

auc = roc_auc_score(y_test, y_prob)
ap = average_precision_score(y_test, y_prob)
print(f"\n测试集 AUC: {auc:.4f}")
print(f"测试集 AP:  {ap:.4f}")
print("\n分类报告:")
print(classification_report(y_test, y_pred, target_names=['未转化','转化']))


fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fpr, tpr, _ = roc_curve(y_test, y_prob)
precision, recall, _ = precision_recall_curve(y_test, y_prob)

axes[0].plot(fpr, tpr, color='#2ca02c', linewidth=2, label=f'XGBoost (AUC={auc:.4f})')
axes[0].plot([0,1], [0,1], 'k--', alpha=0.3)
axes[0].set_title('ROC Curve'); axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR')
axes[0].legend(loc='lower right')

axes[1].plot(recall, precision, color='#2ca02c', linewidth=2, label=f'XGBoost (AP={ap:.4f})')
axes[1].set_title('PR Curve'); axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
axes[1].legend(loc='lower left')

plt.tight_layout()
plt.savefig(os.path.join(HERE, '01_XGBoost_ROC_PR.png'), dpi=150, bbox_inches='tight')
plt.show()
print("图表已保存: 01_XGBoost_ROC_PR.png")





print("\n" + "="*60)
print("【5】可解释性分析（XGBoost原生 + Permutation + PDP）")
print("="*60)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))


importance = xgb.get_booster().get_score(importance_type='gain')
imp_df = pd.DataFrame([(k, v) for k, v in importance.items()], columns=['feature','gain'])
imp_df = imp_df.sort_values('gain', ascending=True).tail(10)
axes[0].barh(imp_df['feature'], imp_df['gain'], color='steelblue')
axes[0].set_title('XGBoost Feature Importance (gain)')


perm_imp = permutation_importance(xgb, X_test, y_test, n_repeats=10,
                                   random_state=42, n_jobs=-1, scoring='roc_auc')
perm_df = pd.DataFrame({
    'feature': no_leak_features,
    'importance_mean': perm_imp.importances_mean,
    'importance_std': perm_imp.importances_std
}).sort_values('importance_mean', ascending=True)
axes[1].barh(perm_df['feature'], perm_df['importance_mean'],
             xerr=perm_df['importance_std'], color='coral')
axes[1].set_title('Permutation Importance')


pd_result = partial_dependence(xgb, X_test, features=['total_pages_visited'], kind='average')
axes[2].plot(pd_result['grid_values'][0], pd_result['average'][0], color='darkgreen', linewidth=2)
axes[2].set_title('PDP: total_pages_visited')
axes[2].set_xlabel('Pages Visited')

plt.tight_layout()
plt.savefig(os.path.join(HERE, '02_可解释性分析.png'), dpi=150, bbox_inches='tight')
plt.show()
print("图表已保存: 02_可解释性分析.png")





print("\n" + "="*60)
print("【6】用户聚类（KMeans + PCA可视化）")
print("="*60)

X_cluster = df_clean[no_leak_features].copy()
X_cluster_s = StandardScaler().fit_transform(X_cluster)

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_clean['cluster'] = kmeans.fit_predict(X_cluster_s)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_cluster_s)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
scatter = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=df_clean['cluster'],
                            cmap='viridis', alpha=0.3, s=5)
axes[0].set_title('User Clustering (PCA 2D)')
plt.colorbar(scatter, ax=axes[0])

cluster_profile = df_clean.groupby('cluster').agg({
    'converted': 'mean',
    'age': 'mean',
    'total_pages_visited': 'mean',
    'new_user': 'mean',
    'is_mobile': 'mean',
    'is_female': 'mean'
}).round(3)
cluster_profile['size'] = df_clean['cluster'].value_counts().sort_index()

axes[1].bar(cluster_profile.index.astype(str), cluster_profile['converted'], color='coral')
axes[1].set_title('Conversion Rate by Cluster')
for i, v in enumerate(cluster_profile['converted']):
    axes[1].text(i, v+0.001, f'{v:.2%}', ha='center')

plt.tight_layout()
plt.savefig(os.path.join(HERE, '03_用户聚类.png'), dpi=150, bbox_inches='tight')
plt.show()
print(cluster_profile)
print("图表已保存: 03_用户聚类.png")





print("\n" + "="*60)
print("【7】异常流量检测（Isolation Forest）")
print("="*60)

iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
df_clean['anomaly'] = iso.fit_predict(X_cluster_s)
df_clean['anomaly'] = df_clean['anomaly'].map({1: 0, -1: 1})

anomaly_stats = df_clean.groupby('anomaly').agg({
    'converted': 'mean',
    'total_pages_visited': 'mean',
    'age': 'mean'
})
print("异常用户 vs 正常用户:")
print(anomaly_stats)

fig, ax = plt.subplots(figsize=(8, 5))
df_clean['anomaly_label'] = df_clean['anomaly'].map({0: 'Normal', 1: 'Anomaly'})
sns.boxplot(data=df_clean, x='anomaly_label', y='total_pages_visited', ax=ax)
ax.set_title('Normal vs Anomaly')
plt.tight_layout()
plt.savefig(os.path.join(HERE, '04_异常检测.png'), dpi=150, bbox_inches='tight')
plt.show()
print("图表已保存: 04_异常检测.png")





print("\n" + "="*60)
print("【8】渠道转化差异检验（两独立比例z检验）+ 实验样本量设计")
print("="*60)
# 说明: 数据为 observational 截面, 无实验分组, 不能做AB测试结论;
# 此处对真实渠道数据做两独立比例z检验, 并为后续真实实验给出样本量设计


def two_prop_ztest(s1, n1, s2, n2):
    p1, p2 = s1 / n1, s2 / n2
    p_pool = (s1 + s2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se
    p_value = 2 * (1 - norm.cdf(abs(z)))
    return z, p_value, p1, p2


def sample_size_power(p1, p2, alpha=0.05, power=0.8):
    z_alpha = norm.ppf(1 - alpha / 2)
    z_beta = norm.ppf(power)
    pooled_p = (p1 + p2) / 2
    n = ((z_alpha + z_beta)**2 * 2 * pooled_p * (1 - pooled_p)) / (p1 - p2)**2
    return int(np.ceil(n))


# Direct(最高) vs Ads(最低) 的可优化渠道对比
direct = df_clean[df_clean['source'] == 'Direct']['converted']
ads = df_clean[df_clean['source'] == 'Ads']['converted']
z_stat, p_val, r_direct, r_ads = two_prop_ztest(direct.sum(), len(direct),
                                                ads.sum(), len(ads))
diff = r_direct - r_ads
se_diff = np.sqrt(r_direct*(1-r_direct)/len(direct) + r_ads*(1-r_ads)/len(ads))
print(f"Direct: {r_direct:.2%} (n={len(direct):,}) | Ads: {r_ads:.2%} (n={len(ads):,})")
print(f"差异: {diff:.2%} | 95% CI [{diff-1.96*se_diff:.2%}, {diff+1.96*se_diff:.2%}]"
      f" | z={z_stat:.2f}, p={p_val:.2e} | {'显著' if p_val < 0.05 else '不显著'}")

# 全渠道两两对比
src_list = [s for s in df_clean['source'].unique() if s != '0']
for i in range(len(src_list)):
    for j in range(i + 1, len(src_list)):
        a = df_clean[df_clean['source'] == src_list[i]]['converted']
        b = df_clean[df_clean['source'] == src_list[j]]['converted']
        z2, p2, ra, rb = two_prop_ztest(a.sum(), len(a), b.sum(), len(b))
        print(f"  {src_list[i]} vs {src_list[j]}: {ra:.2%} vs {rb:.2%}"
              f", p={p2:.2e} {'显著' if p2 < 0.05 else '不显著'}")

# 实验设计: 以Ads为对照, 检测提升到Direct水平所需样本量
n_req = sample_size_power(r_ads, r_direct)
print(f"实验设计: 若将Ads渠道转化提升至Direct水平({r_ads:.2%}→{r_direct:.2%}), "
      f"alpha=0.05/power=0.8, 每组需 {n_req:,} 人")

# 图: 渠道转化率 + 95%CI 误差条(真实数据)
fig, ax = plt.subplots(figsize=(8, 5))
labels, rates, errs = [], [], []
for s in ['Direct', 'Seo', 'Ads']:
    sub = df_clean[df_clean['source'] == s]['converted']
    r = sub.mean()
    e = 1.96 * np.sqrt(r * (1 - r) / len(sub))
    labels.append(s); rates.append(r); errs.append(e)
ax.bar(labels, rates, yerr=errs, capsize=6, color=['steelblue', 'seagreen', 'coral'])
ax.set_title('Conversion Rate by Source (95% CI)')
ax.set_ylabel('Conversion Rate')
for i, v in enumerate(rates):
    ax.text(i, v + errs[i] + 0.0005, f'{v:.2%}', ha='center')
plt.tight_layout()
plt.savefig(os.path.join(HERE, '05_渠道差异检验.png'), dpi=150, bbox_inches='tight')
plt.show()
print("图表已保存: 05_渠道差异检验.png")





print("\n" + "="*60)
print("【9】Pipeline工程化（ColumnTransformer + SelectKBest）")
print("="*60)

numeric_features = ['age', 'total_pages_visited', 'market_target_enc', 'engagement_score']
categorical_features = ['sex', 'device', 'operative_system', 'source', 'market']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])
preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('selector', SelectKBest(mutual_info_classif, k=15)),
    ('classifier', XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42, n_jobs=-1, eval_metric='logloss'
    ))
])

X_pipe = df_clean[numeric_features + categorical_features]
y_pipe = df_clean['converted']
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X_pipe, y_pipe, test_size=0.2, random_state=42, stratify=y_pipe)

pipeline.fit(X_train_p, y_train_p)
y_prob_p = pipeline.predict_proba(X_test_p)[:, 1]
auc_p = roc_auc_score(y_test_p, y_prob_p)
print(f"XGBoost Pipeline AUC: {auc_p:.4f}")
# ⚠️ 此AUC(≈0.99)含半泄漏特征engagement_score(由product_page/payment_page参与计算),
#    仅演示Pipeline工程用法, 不可作为模型效果结论; 现行口径见 _verify_13dim.py 落盘的 model_cv_verify.txt
#    (14 维 CV 0.9457 / 13 维 CV 0.6775, 2026-12-11 全量 99,998 行重跑)

selector = pipeline.named_steps['selector']
ohe = pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
feature_names = numeric_features + list(ohe.get_feature_names_out(categorical_features))
selected = [f for f, m in zip(feature_names, selector.get_support()) if m]
print(f"选中特征 ({len(selected)}个): {selected[:5]}...")





print("\n" + "="*60)
print("【10】超参数调优（GridSearchCV 代码）")
print("="*60)

print("""
# GridSearchCV 参数网格（数据量大时建议用RandomizedSearchCV）
param_grid = {
    'selector__k': [10, 15, 20],
    'classifier__n_estimators': [100, 300],
    'classifier__max_depth': [4, 6, 8],
    'classifier__learning_rate': [0.05, 0.1],
    'classifier__subsample': [0.8, 1.0],
}

grid_search = GridSearchCV(
    pipeline, param_grid, cv=3, scoring='roc_auc',
    n_jobs=-1, verbose=1
)
grid_search.fit(X_train_p, y_train_p)
print(f"最优参数: {grid_search.best_params_}")
print(f"最优CV AUC: {grid_search.best_score_:.4f}")
""")





print("\n" + "="*60)
print("【11】规则分层与运营价值估算（参数为演示假设, 可视化由Power BI看板承担）")
print("="*60)
# 说明: 数据无金额字段, ARPU/ROI依赖假设客单价, 仅作方法论演示, 不写入结论


def risk_tier(row):
    """规则分层(非模型): 按经验权重打分, 用于圈定优先干预人群"""
    score = 0
    if row['new_user'] == 1: score += 30
    if row['is_mobile'] == 1: score += 20
    if row['total_pages_visited'] < 5: score += 25
    if row['age'] > 35: score += 15
    if row['market_target_enc'] < df_clean['market_target_enc'].median(): score += 10
    if score >= 70: return '极高风险'
    elif score >= 50: return '高风险'
    elif score >= 30: return '中风险'
    else: return '低风险'


product_users = df_clean[df_clean['product_page'] == 1].copy()
product_users['risk_tier'] = product_users.apply(risk_tier, axis=1)
tier_stat = product_users.groupby('risk_tier')['converted'].agg(['count', 'mean'])
print("规则分层人群规模与真实转化率:")
print(tier_stat.round(4))

high_risk = product_users[product_users['risk_tier'].isin(['极高风险', '高风险'])]
# 演示假设: 客单价150元, 干预成本5元/人, 挽回率30%
avg_order_value, intervention_cost, save_rate = 150, 5, 0.3
saved = len(high_risk) * (1 - high_risk['converted'].mean()) * save_rate
roi = (saved * avg_order_value - len(high_risk)*intervention_cost) / (len(high_risk)*intervention_cost)
print(f"\n高风险用户: {len(high_risk):,} | 演示参数下预计挽回: {saved:.0f}人, ROI: {roi:.1f}%")
print("(注: 客单价/挽回率为演示假设, 实际需业务确认)")





print("\n" + "="*60)
print("【12】模型监控：PSI漂移检测")
print("="*60)

def calculate_psi(expected, actual, buckets=10):
    def scale_range(input, min_val, max_val):
        return (input - min_val) / (max_val - min_val + 1e-10)
    breakpoints = np.linspace(0, 1, buckets + 1)
    breakpoints[0] = -0.001; breakpoints[-1] = 1.001
    e_p = np.histogram(scale_range(expected, expected.min(), expected.max()), breakpoints)[0] / len(expected)
    a_p = np.histogram(scale_range(actual, actual.min(), actual.max()), breakpoints)[0] / len(actual)
    return np.sum((a_p - e_p) * np.log((a_p + 1e-10) / (e_p + 1e-10)))

psi_age = calculate_psi(df_clean.loc[X_train.index, 'age'].values,
                          df_clean.loc[X_test.index, 'age'].values)
psi_pages = calculate_psi(df_clean.loc[X_train.index, 'total_pages_visited'].values,
                          df_clean.loc[X_test.index, 'total_pages_visited'].values)
print(f"PSI(age): {psi_age:.4f} {'✅稳定' if psi_age < 0.1 else '⚠️漂移'}")
print(f"PSI(pages): {psi_pages:.4f} {'✅稳定' if psi_pages < 0.1 else '⚠️漂移'}")





print("\n" + "="*60)
print("【13】活跃度分层：会话浏览深度分组的转化差异")
print("="*60)
# 边界说明: 数据为单次会话截面, 无用户ID与时间戳, 无法计算跨期留存/同期群;
# 以"会话内浏览深度分层"替代, 用于定位高浏览低转化群体

df_clean['activity_level'] = pd.cut(df_clean['total_pages_visited'],
                                     bins=[0, 3, 8, 15, 50],
                                     labels=['低活跃(1-3页)', '中活跃(4-8页)',
                                             '高活跃(9-15页)', '核心(16页+)'])
tier_stats = df_clean.groupby('activity_level').agg(
    sessions=('converted', 'count'),
    conv_rate=('converted', 'mean'),
    avg_pages=('total_pages_visited', 'mean')
).round(4)
tier_stats['user_pct'] = (tier_stats['sessions'] / len(df_clean)).round(4)
print(tier_stats)

# 高浏览未转化群体: 意图强但未成交, 是支付环节优化的目标人群
heavy_low = df_clean[(df_clean['total_pages_visited'] >= 15) & (df_clean['converted'] == 0)]
heavy_total = int((df_clean['total_pages_visited'] >= 15).sum())
print(f"\n高浏览(>=15页)用户: {heavy_total:,}人, 其中未转化 {len(heavy_low):,}人"
      f" ({len(heavy_low)/heavy_total:.1%})")

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(tier_stats.index.astype(str), tier_stats['conv_rate'], color='#2563eb')
ax.set_title('Conversion Rate by Activity Tier')
ax.set_ylabel('Conversion Rate')
for i, v in enumerate(tier_stats['conv_rate']):
    ax.text(i, v + 0.001, f'{v:.1%}', ha='center')
plt.xticks(rotation=10)
plt.tight_layout()
plt.savefig(os.path.join(HERE, '07_活跃度分层.png'), dpi=150, bbox_inches='tight')
plt.show()
print("图表已保存: 07_活跃度分层.png")
