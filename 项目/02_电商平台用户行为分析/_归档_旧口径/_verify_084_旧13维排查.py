

"""排查 AUC 0.84 的可能出处: 平滑版13维XGB / 13维Logistic / 13维+engagement"""
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, '用户行为分析.csv'))
df_clean = df[df['age'] <= 100].copy()
df_clean['converted'] = df_clean['confirmation_page']

le_dict = {}
for col in ['sex', 'device', 'operative_system', 'source']:
    le = LabelEncoder()
    df_clean[col + '_enc'] = le.fit_transform(df_clean[col])
    le_dict[col] = le
df_clean['is_mobile'] = (df_clean['device'] == 'mobile').astype(int)
df_clean['is_ios'] = (df_clean['operative_system'] == 'iOS').astype(int)
df_clean['is_direct'] = (df_clean['source'] == 'Direct').astype(int)
df_clean['is_female'] = (df_clean['sex'] == 'Female').astype(int)
df_clean['device_os'] = df_clean['device'] + '_' + df_clean['operative_system']
df_clean['device_os_enc'] = LabelEncoder().fit_transform(df_clean['device_os'])

market_stats = df_clean.groupby('market')['converted'].agg(['mean', 'count'])
global_mean = df_clean['converted'].mean()
alpha = 10
df_clean['market_target_enc'] = df_clean['market'].map(
    lambda x: (market_stats.loc[x, 'mean'] * market_stats.loc[x, 'count'] + global_mean * alpha)
    / (market_stats.loc[x, 'count'] + alpha))
df_clean['engagement_score'] = df_clean['total_pages_visited'] * (
    1 + df_clean['product_page'] + df_clean['payment_page'])

y = df_clean['converted']

base13 = ['new_user', 'age', 'sex_enc', 'market', 'device_enc', 'operative_system_enc',
          'source_enc', 'is_mobile', 'is_ios', 'is_direct', 'is_female',
          'device_os_enc', 'market_target_enc']

def run(X, tag, model='xgb'):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    if model == 'xgb':
        m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                          subsample=0.8, colsample_bytree=0.8,
                          scale_pos_weight=spw, random_state=42, n_jobs=-1,
                          eval_metric='logloss')
    else:
        sc = StandardScaler().fit(X_tr)
        X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)
        m = LogisticRegression(max_iter=1000)
    m.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])
    print(f"[{tag}] 维数={X.shape[1]} | 测试集AUC={auc:.4f}")

run(df_clean[base13], "13维平滑版-XGB")
run(df_clean[base13], "13维平滑版-Logistic", model='lr')
run(df_clean[base13 + ['engagement_score']], "14维(13+engagement半泄漏)-XGB")