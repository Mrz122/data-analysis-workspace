

"""验证评审手册口径: 13维保守特征(去掉total_pages_visited)的AUC是否≈0.84"""
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, '用户行为分析.csv'))
df_clean = df[df['age'] <= 100].copy()
df_clean['converted'] = df_clean['confirmation_page']


le = LabelEncoder()
df_clean['sex_enc'] = le.fit_transform(df_clean['sex'])
df_clean['device_enc'] = le.fit_transform(df_clean['device'])
df_clean['os_enc'] = le.fit_transform(df_clean['operative_system'])
df_clean['source_enc'] = le.fit_transform(df_clean['source'])
df_clean['is_mobile'] = (df_clean['device'] == 'mobile').astype(int)
df_clean['is_ios'] = (df_clean['operative_system'] == 'iOS').astype(int)
df_clean['is_direct'] = (df_clean['source'] == 'Direct').astype(int)
df_clean['is_female'] = (df_clean['sex'] == 'Female').astype(int)
df_clean['device_os_enc'] = df_clean['device_enc'] * 10 + df_clean['os_enc']
df_clean['market_target_enc'] = df_clean.groupby('market')['converted'].transform('mean')

y = df_clean['converted']

def run(X, tag):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                      subsample=0.8, colsample_bytree=0.8,
                      scale_pos_weight=spw, random_state=42, n_jobs=-1,
                      eval_metric='logloss')
    m.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_cv = cross_val_score(XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                              random_state=42, n_jobs=-1, eval_metric='logloss'),
                              X, y, cv=cv, scoring='roc_auc')
    print(f"[{tag}] 维数={X.shape[1]} | 测试集AUC={auc:.4f} | 5折CV AUC={auc_cv.mean():.4f} (±{auc_cv.std():.4f})")

base13 = ['new_user', 'age', 'sex_enc', 'market', 'device_enc', 'os_enc',
          'source_enc', 'is_mobile', 'is_ios', 'is_direct', 'is_female',
          'device_os_enc', 'market_target_enc']
base14 = base13 + ['total_pages_visited']

run(df_clean[base13], "13维(保守口径·无页面深度)")
run(df_clean[base14], "14维(优化口径·含页面深度)")