# -*- coding: utf-8 -*-
"""
项目6｜移动存量客户画像与权益投放名单
数据：中国移动福建公司 2018 年某月脱敏样本（DataFountain / DCIC 2019 赛题公开数据）
      train 50,000 × 30（含信用分）  test 50,000 × 29（无标签）

主线：用「通信侧行为」推断「线下消费倾向」，把这事做成可投放的权益名单。
      与项目3（信贷违约）在方法上分工——那边是有监督风控 + 评分卡 + 阈值，
      这边是跨域行为推断 + 客群分层 + 权益配给，不建模信用分。

七段，每段末尾打印「判定 → 改写了下一步什么」。
运行：C:/Python314/python.exe pipeline.py    约 100 秒
"""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import lightgbm as lgb
import xgboost as xgb

SEED = 20261029
np.random.seed(SEED)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '00_数据', 'mobile_fujian_train.csv')
DATA_TE = os.path.join(HERE, '00_数据', 'mobile_fujian_test.csv')
OUT = os.path.join(HERE, '07_报告', 'output')
os.makedirs(OUT, exist_ok=True)

LOG = []


def log(msg=''):
    print(msg)
    LOG.append(str(msg))


def sec(title):
    log('\n' + '=' * 78)
    log(title)
    log('=' * 78)


# ---------------------------------------------------------------- 字段分组
OFFLINE = ['是否经常逛商场的人', '当月是否逛过福州仓山万达', '当月是否到过福州山姆会员店',
           '当月是否看电影', '当月是否景点游览', '当月是否体育场馆消费']
OFFLINE_CN = {'是否经常逛商场的人': '常逛商场', '当月是否逛过福州仓山万达': '逛仓山万达',
              '当月是否到过福州山姆会员店': '到过山姆', '当月是否看电影': '看电影',
              '当月是否景点游览': '景点游览', '当月是否体育场馆消费': '体育场馆'}

IDENT = ['用户实名制是否通过核实', '用户年龄', '是否大学生客户', '是否黑名单客户',
         '是否4G不健康客户', '用户网龄（月）']
MONEY = ['用户近6个月平均消费值（元）', '用户账单当月总费用（元）',
         '缴费用户最近一次缴费金额（元）', '用户当月账户余额（元）']
PAY = ['用户最近一次缴费距今时长（月）', '缴费用户当前是否欠费缴费', '用户话费敏感度']
SOCIAL = ['当月通话交往圈人数']
APP = ['当月网购类应用使用次数', '当月物流快递类应用使用次数', '当月金融理财类应用使用总次数',
       '当月视频播放类应用使用次数', '当月飞机类应用使用次数', '当月火车类应用使用次数',
       '当月旅游资讯类应用使用次数']

TELECOM = IDENT + PAY + SOCIAL          # 通信侧 10 个
MONEY_AMT = MONEY[:2]                   # 只有「消费金额」两个字段算钱
t0 = time.time()

# ================================================================ S0
sec('S0｜口径、异常与派生特征')

df = pd.read_csv(DATA)
df_te = pd.read_csv(DATA_TE)
# 年龄 ≥91 岁整行剔除（契约 KNOWN_ISSUES #8）。三条独立证据，不是拍阈值：
#   ① 衰减律断裂：81–90 岁逐岁计数 25/9/13/14/4/5/2/6/2/2 平滑递减，91–107 段两批合计只剩个位数；
#   ② 堆叠哨兵：108 岁训练批 20 人、test 33 人，而 91–107 几乎全空——真实人口比例下 5 万人中
#      ≥100 岁期望 4.2 人，实测 24 人且 83% 挤在同一个值上；
#   ③ 行为矛盾：≥91 岁组 ARPU 均值 128.29 / **中位数 103.38**（全体中位 89.32）、
#      通话圈 81.2 人（中位 64），而 81–90 岁真实老人组 ARPU 46.65/34.55、通话圈 19.5（中位 13）。
#      91 岁不可能比 81 岁活跃 4 倍；**中位数也反超**，说明不是几个极端值把均值拉高的。
#      ARPU 右偏（skew 1.48、最高 840），该指标对外一律报中位数、均值作辅助。
_AGE_LO, _AGE_HI = 16, 90    # 年龄可用区间；与契约 FIELDS['用户年龄'].valid 一致
_n0_tr, _n0_te = len(df), len(df_te)
df = df[df['用户年龄'] <= _AGE_HI].reset_index(drop=True)
df_te = df_te[df_te['用户年龄'] <= _AGE_HI].reset_index(drop=True)
log(f'训练 {_n0_tr:,} → {len(df):,} 行 × {df.shape[1]} 列 ｜ '
    f'测试 {_n0_te:,} → {len(df_te):,} 行 × {df_te.shape[1]} 列')
log(f'缺失值总数 {int(df.isna().sum().sum())} ｜ 重复用户编码 {int(df["用户编码"].duplicated().sum())}')
log('⇒ 数据是干净的横截面快照。麻烦不在缺失，在异常值和口径。')

age0 = int((df['用户年龄'] == 0).sum())
age_lo = int(((df['用户年龄'] > 0) & (df['用户年龄'] < _AGE_LO)).sum())
age_hi = int(_n0_tr - len(df))
age_hi_te = int(_n0_te - len(df_te))
bal_hi = int((df['用户当月账户余额（元）'] > 1000).sum())
mall_cap = int((df['近三个月月均商场出现次数'] == 92).sum())
pay0 = int((df['缴费用户最近一次缴费金额（元）'] == 0).sum())
log('\n异常盘点：')
log(f'  年龄 = 0         {age0:>6,} 人（{age0/len(df)*100:.2f}%）→ 实名信息缺失，不是婴儿')
log(f'  年龄 1–15        {age_lo:>6,} 人（{age_lo/len(df)*100:.2f}%）→ 登记错误 / 儿童手表卡')
log(f'  年龄 ≥91         {age_hi:>6,} 人（已整行剔除，另有测试批 {age_hi_te} 人）→ 上游兜底值')
log(f'  账户余额 > 1000  {bal_hi:>6,} 人（{bal_hi/len(df)*100:.2f}%），最大 '
    f'{df["用户当月账户余额（元）"].max():,.0f} 元')
log(f'  商场次数 = 92    {mall_cap:>6,} 人（{mall_cap/len(df)*100:.2f}%）→ 92 = 3 个月 × 约 30 天，是上限截断')
log(f'  最近缴费金额 = 0 {pay0:>6,} 人（{pay0/len(df)*100:.2f}%）→ 预存扣费用户，不是没交钱')

# 标记必须与回填区间 [16, 90] 严格互补。早期版本写成 (age==0 or age>80)，
# 漏了 1–15 岁的 30 人：他们的年龄被静默回填成中位数，却没留下"这是猜的"这个标记。
# 2026-10-30 起改为三段式（契约 KNOWN_ISSUES #5/#8）：
#   0 岁 290 人 + 1–15 岁 30 人 → 哨兵值，置空 + 标记（参照项目3 DAYS_EMPLOYED_ANOM）
#   ≥91 岁 → 读入时已整行剔除，走不到这里
age_abn = (df['用户年龄'] < _AGE_LO).astype(int)
df['年龄异常'] = age_abn
df['年龄_修正'] = df['用户年龄'].where(df['用户年龄'].between(_AGE_LO, _AGE_HI), np.nan)
_age_med = float(df['年龄_修正'].median())
df['年龄_修正'] = df['年龄_修正'].fillna(_age_med)

log(f'\n判定：年龄不可用 {int(age_abn.sum()):,} 人（0 岁 {age0} + 1–15 岁 {age_lo}），'
    '按「哨兵值 → 空值 + 标记列」处置、不删行——'
    '删掉等于把「信息不全的客户」整群丢掉，而这群人恰好是营销最难触达的一群。')
log(f'⇒ 改写：空值用 16–90 岁的中位数 {_age_med:.0f} 填回，同时保留「年龄异常」标记；'
    '年龄_修正 与 年龄异常 一起入模，信不信由模型决定。')

# ARPU < 1 元时（实测 17 人，其中 12 人为 0），任何"除以消费额"的比率都没有业务定义。
# 早期版本用 +1e-3 兜底，结果是 bill/0.001 变成百万级的假值——不报错，但把噪声当信号。
# 现在的处置与 SQL 侧 bill_ratio / balance_months 的 NULL 完全对齐：先置 NaN，
# 再用训练批中位数填充（填充属建模预处理，不是数据口径，见契约 DERIVED 与缺陷 #3）。
_arpu = df['用户近6个月平均消费值（元）']
_ok = _arpu >= 1
_n_bad_arpu = int((~_ok).sum())
df['消费波动'] = np.where(_ok, df['用户账单当月总费用（元）'] / _arpu.where(_ok), np.nan)
df['余额可撑月数'] = np.where(_ok, df['用户当月账户余额（元）'] / _arpu.where(_ok), np.nan)
df['缴费覆盖比'] = np.where(_ok, df['缴费用户最近一次缴费金额（元）'] / _arpu.where(_ok), np.nan)
for _c in ['消费波动', '余额可撑月数', '缴费覆盖比']:
    df[_c] = df[_c].fillna(df[_c].median())
log(f'\nARPU < 1 元 {_n_bad_arpu} 人：三个"除以消费额"的比率本无定义，'
    '置 NaN 后填中位数（与 SQL 侧 NULL 口径一致），不用 eps 硬兜底。')
df['APP总次数'] = np.log1p(df[APP].sum(axis=1))
df['APP广度'] = (df[APP] > 0).sum(axis=1)
df['社交密度'] = df['当月通话交往圈人数'] / (df['用户网龄（月）'] + 1)
DERIVED = ['消费波动', '余额可撑月数', '缴费覆盖比', 'APP总次数', 'APP广度', '社交密度']

TELECOM_FEAT = ['年龄_修正', '年龄异常'] + [c for c in TELECOM if c != '用户年龄']
FEAT = TELECOM_FEAT + APP + DERIVED
log(f'\n派生 6 个比率/聚合特征。建模特征 {len(FEAT)} 个 ='
    f' 通信侧 {len(TELECOM_FEAT)}（原始年龄换成 年龄_修正 + 年龄异常）'
    f' + APP {len(APP)} + 派生 {len(DERIVED)}。'
    f'（主动不含信用分，也不含两个消费金额字段——理由在 S3 给。）')

# ================================================================ S1
sec('S1｜五维画像与客群分层')

dims = {'身份': IDENT, '消费': MONEY, '履约': PAY, '社交': SOCIAL, '行为': APP}
notes = {
    '身份': f'实名核实 {df["用户实名制是否通过核实"].mean()*100:.1f}%（几乎全通过，无区分度）；'
            f'大学生 {df["是否大学生客户"].mean()*100:.2f}%（太稀疏）；黑名单 {df["是否黑名单客户"].mean()*100:.2f}%；'
            f'4G不健康 {df["是否4G不健康客户"].mean()*100:.2f}%；网龄中位 {df["用户网龄（月）"].median():.0f} 月',
    '消费': f'月均中位 {df["用户近6个月平均消费值（元）"].median():.0f} 元，P95 '
            f'{np.percentile(df["用户近6个月平均消费值（元）"],95):.0f} 元；'
            f'话费敏感度集中在 4 级（{df["用户话费敏感度"].eq(4).mean()*100:.1f}%）',
    '履约': f'当前欠费 {df["缴费用户当前是否欠费缴费"].mean()*100:.2f}%；'
            f'最近缴费为 1 个月前 {df["用户最近一次缴费距今时长（月）"].mean()*100:.1f}%',
    '社交': f'通话交往圈中位 {df["当月通话交往圈人数"].median():.0f} 人，P95 '
            f'{np.percentile(df["当月通话交往圈人数"],95):.0f} 人（长尾）',
    '行为': f'金融理财是覆盖率与离散度都够的少数 APP（中位 '
            f'{df["当月金融理财类应用使用总次数"].median():.0f} 次）；飞机/火车出行极稀疏（'
            f'{(df["当月飞机类应用使用次数"]>0).mean()*100:.1f}%/{(df["当月火车类应用使用次数"]>0).mean()*100:.1f}%）',
}
log(f'{"维度":<6}{"字段数":<8}形态')
log('-' * 78)
for k, v in dims.items():
    log(f'{k:<6}{len(v):<8}{notes[k]}')

log('\n判定：大学生（0.37%）、飞机、火车这类字段稀疏到无法单独支撑结论，'
    '但作为「APP 广度」的一部分仍有信息——所以聚类前一律 log1p 再标准化，不用原始量。')

CLUST_COLS = ['年龄_修正', '用户网龄（月）', '用户近6个月平均消费值（元）',
              '用户账单当月总费用（元）', '用户当月账户余额（元）', '当月通话交往圈人数',
              '当月金融理财类应用使用总次数', '当月网购类应用使用次数',
              '当月视频播放类应用使用次数', '近三个月月均商场出现次数', '用户话费敏感度']
LOG_COLS = ['用户近6个月平均消费值（元）', '用户账单当月总费用（元）', '用户当月账户余额（元）',
            '当月通话交往圈人数', '当月金融理财类应用使用总次数', '当月网购类应用使用次数',
            '当月视频播放类应用使用次数', '近三个月月均商场出现次数']
Xc = df[CLUST_COLS].copy()
for c in LOG_COLS:
    Xc[c] = np.log1p(Xc[c])
Xs = StandardScaler().fit_transform(Xc)

sil = {}
for k in range(2, 11):
    km_ = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
    sil[k] = float(silhouette_score(Xs, km_.labels_, sample_size=10000, random_state=SEED))
pd.DataFrame({'k': list(sil), '轮廓系数': [round(v, 4) for v in sil.values()]}).to_csv(
    os.path.join(OUT, '01_聚类k选择.csv'), index=False, encoding='utf-8-sig')
log('\n轮廓系数（k=2..10）：' + '  '.join(f'{k}:{v:.3f}' for k, v in sil.items()))
log(f'判定：数学最优是 k=2（{sil[2]:.3f}），但轮廓系数在连续行为数据上必然偏好 2 群——'
    '它是「分得开」的度量，不是「有用」的度量。2 群只能回答"投/不投"，回答不了"投什么"。')

df['线下广度'] = df[OFFLINE].sum(axis=1)
y = (df['线下广度'] >= 3).astype(int).values
df['线下活跃'] = y

# 用「最小群规模 + 群间活跃率极差」挑 k
k_scan = []
for k in [3, 4, 5, 6]:
    km_ = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
    lab = km_.labels_
    sizes = np.bincount(lab) / len(lab)
    rates = pd.Series(y).groupby(lab).mean()
    k_scan.append({'k': k, '最小群占比%': round(sizes.min() * 100, 1),
                   '活跃率极差pp': round((rates.max() - rates.min()) * 100, 1),
                   '轮廓系数': round(sil[k], 4)})
ks = pd.DataFrame(k_scan)
log('\nk=3..6 的业务可用性对照：')
log(ks.to_string(index=False))
K = 5
log(f'\n判定：取 k={K}。判据不是轮廓系数，是三件事——'
    f'最小群 {ks[ks.k==K]["最小群占比%"].iloc[0]:.1f}%（没被切成碎片）；'
    f'活跃率极差 {ks[ks.k==K]["活跃率极差pp"].iloc[0]:.1f}pp（群之间真的有差别）；'
    '五个群刚好对应五种可区分的权益品类（商圈券/视频/低价票券/语音包/不投）。'
    'k=6 会多出一个和已有群高度相似的低活跃群，没有增量。')
ks.to_csv(os.path.join(OUT, '01b_k业务可用性.csv'), index=False, encoding='utf-8-sig')

km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(Xs)
df['客群'] = km.labels_

prof = df.groupby('客群').agg(
    客户数=('用户编码', 'size'),
    月均消费=('用户近6个月平均消费值（元）', 'median'),
    网龄=('用户网龄（月）', 'median'),
    通话圈=('当月通话交往圈人数', 'median'),
    商场次数=('近三个月月均商场出现次数', 'median'),
    金融APP=('当月金融理财类应用使用总次数', 'median'),
    网购APP=('当月网购类应用使用次数', 'median'),
    敏感度=('用户话费敏感度', 'median'),
    信用分=('信用分', 'median'),
    线下广度=('线下广度', 'mean'),
    活跃率=('线下活跃', 'mean'),
).reset_index()
prof['占比'] = (prof['客户数'] / len(df) * 100).round(1)
prof['线下广度'] = prof['线下广度'].round(2)
prof['活跃率'] = (prof['活跃率'] * 100).round(1)
for c in OFFLINE:
    prof[OFFLINE_CN[c]] = (df.groupby('客群')[c].mean() * 100).round(2).values
# APP 可触达率：三个主要 APP 任一有用过
df['APP可触达'] = ((df['当月网购类应用使用次数'] > 0) |
                   (df['当月视频播放类应用使用次数'] > 0) |
                   (df['当月金融理财类应用使用总次数'] > 0)).astype(int)
prof['APP可触达率'] = (df.groupby('客群')['APP可触达'].mean() * 100).round(1).values

# 命名：价值档 × 行为标签（全部由数据判据产生，不手填）
rev_q = prof['月均消费'].rank(ascending=False, method='first')


def val_tag(i):
    r = rev_q[i]
    return '高价值' if r <= 1 else ('中价值' if r <= 4 else '低价值')


app_dead = prof['金融APP'] < 20
mall_hi = prof['商场次数'] >= 25
young = prof['网龄'] <= 60


def beh_tag(i):
    if app_dead[i]:
        return '纯语音存量'
    if mall_hi[i]:
        return '线下商圈常客'
    if young[i]:
        return '数字原生新客'
    if prof.loc[i, '金融APP'] >= 200:
        return '轻度线上'
    return '数据沉默'


prof['行为标签'] = [beh_tag(i) for i in range(len(prof))]
prof['客群名'] = prof['价值档'] + '·' + prof['行为标签'] if False else \
    [val_tag(i) + '·' + beh_tag(i) for i in range(len(prof))]
name_map = dict(zip(prof['客群'], prof['客群名']))
df['客群名'] = df['客群'].map(name_map)

show = ['客群名', '客户数', '占比', '月均消费', '网龄', '通话圈', '商场次数',
        '金融APP', '网购APP', '信用分', 'APP可触达率', '线下广度', '活跃率']
cols_out = ['客群名', '客户数', '占比', '月均消费', '网龄', '通话圈', '商场次数',
            '金融APP', '网购APP', '信用分', 'APP可触达率', '线下广度', '活跃率',
            '到过山姆', '看电影', '体育场馆']
prof = prof.sort_values('活跃率', ascending=False)
log(f'\n客群画像（k={K}）：')
log(prof[cols_out].rename(columns={'信用分': '信用分中位', 'APP可触达率': 'APP可触达%',
                                   '线下广度': '广度均值', '活跃率': '活跃率%'}).to_string(index=False))
prof.to_csv(os.path.join(OUT, '02_客群画像.csv'), index=False, encoding='utf-8-sig')

top_g = prof.iloc[0]
bot_g = prof.iloc[-1]
dead_g = prof[prof['APP可触达率'] < 50]
log(f'\n判定：活跃率从高到低 {prof["活跃率"].max():.1f}% → {prof["活跃率"].min():.1f}%，'
    f'极差 {prof["活跃率"].max()-prof["活跃率"].min():.1f}pp，群是有信号的。')
if len(dead_g):
    log(f'      另外发现「{dead_g.iloc[0]["客群名"]}」的 APP 可触达率只有 '
        f'{dead_g.iloc[0]["APP可触达率"]:.1f}%——这群人几乎不用数据业务，'
        'APP 推送根本触达不到，渠道必须换短信或外呼。')
log('⇒ 改写：群不能用来投名单（最高的群也只有四成活跃），但可以用来选**权益品类和触达渠道**。')

# ================================================================ S2
sec('S2｜标签构造：线下消费广度')

log('六个线下场景各自的正例率：')
for c in OFFLINE:
    log(f'  {OFFLINE_CN[c]:<8} {df[c].mean()*100:6.2f}%')
dist = df['线下广度'].value_counts().sort_index()
log('\n广度分布（一个月内命中几个场景）：')
for k_, v in dist.items():
    log(f'  {k_} 个场景  {v:>6,} 人  {v/len(df)*100:5.2f}%')
log(f'\n标签：广度 ≥ 3 记为正例，正例率 {y.mean()*100:.2f}%（{y.sum():,} 人）')
log('判定：不选「是否到过山姆」（2.71%）——正例太稀，模型只会说"不是"，业务也拿不到名单；'
    '不选「景点游览」（47.44%）——接近对半，区分不出来。≥3 是唯一既能学又能投的切点。')
log('⇒ 切点是人为选的，所以 S4 会把 ≥2 和 ≥4 各算一遍，证明名单能力不依赖这个选择。')
log('\n🔴 口径提醒（这条最容易被追问）：特征里的「近三个月月均商场出现次数」是**三个月均值**，'
    '而标签的六个场景都是**当月是否**。两者不同期。')
log('所以模型学的是「这个人长期是不是线下活跃型」，不是「这个月到底去没去」。'
    '业务上要的正是前者（配权益看长期倾向），但必须在报告里点明——'
    '否则看到名单第一名「商场月均 76 次、当月广度只有 1」，会被当成算错。')

cross = df.groupby('客群名')['线下活跃'].agg(['size', 'mean']).reset_index()
cross.columns = ['客群名', '客户数', '活跃率']
cross['活跃率'] = (cross['活跃率'] * 100).round(2)
cross = cross.sort_values('活跃率', ascending=False)
log('\n各客群线下活跃率：')
log(cross.to_string(index=False))
cross.to_csv(os.path.join(OUT, '03_客群活跃率.csv'), index=False, encoding='utf-8-sig')

# ================================================================ S3
sec('S3｜跨域推断：用通信行为预测线下消费倾向')

lgb_params = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=80,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, verbose=-1)


def cv_predict(cols, model='lgb', folds=5):
    X = df[cols].values.astype(float)
    oof = np.zeros(len(df))
    rng_ = np.random.RandomState(SEED)
    for tr_i, va_i in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, y):
        if model == 'lgb':
            m = lgb.LGBMClassifier(**lgb_params); m.fit(X[tr_i], y[tr_i])
            oof[va_i] = m.predict_proba(X[va_i])[:, 1]
        elif model == 'xgb':
            m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5,
                                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                  random_state=SEED, eval_metric='logloss', verbosity=0)
            m.fit(X[tr_i], y[tr_i]); oof[va_i] = m.predict_proba(X[va_i])[:, 1]
        elif model == 'lr':
            sc = StandardScaler().fit(X[tr_i])
            m = LogisticRegression(max_iter=2000, random_state=SEED)
            m.fit(sc.transform(X[tr_i]), y[tr_i])
            oof[va_i] = m.predict_proba(sc.transform(X[va_i]))[:, 1]
        elif model == 'dt':
            m = DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, random_state=SEED)
            m.fit(X[tr_i], y[tr_i]); oof[va_i] = m.predict_proba(X[va_i])[:, 1]
        elif model == 'nb':
            sc = StandardScaler().fit(X[tr_i])
            m = GaussianNB(); m.fit(sc.transform(X[tr_i]), y[tr_i])
            oof[va_i] = m.predict_proba(sc.transform(X[va_i]))[:, 1]
        elif model == 'svm':
            # 全量 4 万人上 SVC(probability=True) 要跑 Platt 标定，实测单折就过分钟级，
            # 五折跑不完（本项目在 4 万 × 19 维上直接超时）。抽 8000 分层子样本训练，
            # 预测仍覆盖全部验证折，指标口径与其他模型一致，但训练集小一个量级。
            sub = rng_.choice(tr_i, size=min(8000, len(tr_i)), replace=False)
            sc = StandardScaler().fit(X[sub])
            m = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=SEED)
            m.fit(sc.transform(X[sub]), y[sub])
            oof[va_i] = m.predict_proba(sc.transform(X[va_i]))[:, 1]
        elif model == 'mlp':
            sc = StandardScaler().fit(X[tr_i])
            m = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400,
                              early_stopping=True, n_iter_no_change=20,
                              random_state=SEED)
            m.fit(sc.transform(X[tr_i]), y[tr_i])
            oof[va_i] = m.predict_proba(sc.transform(X[va_i]))[:, 1]
    return oof


def ks_of(y_true, p):
    fpr, tpr, _ = roc_curve(y_true, p)
    return float(np.max(tpr - fpr))


log('3.1 消融——把特征分组拆开，看信息到底藏在哪儿\n')
abl = [('仅 APP 行为', APP), ('仅通信侧', TELECOM_FEAT),
       ('通信 + APP', TELECOM_FEAT + APP), ('通信 + APP + 派生', FEAT),
       ('通信 + APP + 派生 + 两个消费金额', FEAT + MONEY_AMT)]
rows = []
for name, cols in abl:
    p = cv_predict(cols)
    rows.append({'特征集': name, '字段数': len(cols), 'AUC': round(roc_auc_score(y, p), 4),
                 'AP': round(average_precision_score(y, p), 4), 'KS': round(ks_of(y, p), 4)})
    log(f'  {name:<30} {len(cols):>3} 字段   AUC={rows[-1]["AUC"]:.4f}  '
        f'AP={rows[-1]["AP"]:.4f}  KS={rows[-1]["KS"]:.4f}')
abl_df = pd.DataFrame(rows)
abl_df.to_csv(os.path.join(OUT, '04_消融实验.csv'), index=False, encoding='utf-8-sig')

d_app = abl_df.iloc[0]['AUC']
d_tel = abl_df.iloc[1]['AUC']
d_both = abl_df.iloc[2]['AUC']
d_der = abl_df.iloc[3]['AUC'] - d_both
d_mny = abl_df.iloc[4]['AUC'] - abl_df.iloc[3]['AUC']
log(f'\n判定一：APP 行为单独 {d_app:.4f}，通信侧单独 {d_tel:.4f}，合起来 {d_both:.4f}。'
    f'合并增益 {d_both-max(d_app,d_tel):+.4f}，说明两组**互补不冗余**——'
    '光看话费账单和光看用哪个 App，都只能看到客户的一半。')
log(f'判定二：再加两个消费金额字段（月均消费、当月账单），AUC 只涨 {d_mny:+.4f}。')
log('⇒ 这是全项目最重要的一条：**线下消费能力的信息藏在行为里，不在账单金额里**。'
    '账单金额是结果，行为是可提前拿到、可干预的抓手；金额还会缺失和滞后，行为不会。')
log('⇒ 改写：后续模型一律用「通信+APP+派生」，主动丢掉两个金额字段——'
    f'不为 {d_mny:+.4f} 的 AUC 去背一个"用钱解释花钱"的平凡结论。')

log(f'\n判定三：6 个派生比率特征只贡献 {d_der:+.4f} AUC。这条要如实说——'
    '派生特征在重要性上很显眼（见 3.3），但对 AUC 几乎没增量，因为它们是原始字段的确定性函数，'
    '树模型本来就能拟合出同样的切分。')

log('\n3.2 五个模型对照（同一套特征：通信+APP+派生）\n')
models = [('Logistic 回归', 'lr'), ('决策树 depth6', 'dt'), ('朴素贝叶斯', 'nb'),
          ('LightGBM', 'lgb'), ('XGBoost', 'xgb')]
mrows, oof_best = [], None
for name, key in models:
    t_m = time.time()
    p = cv_predict(FEAT, key)
    mrows.append({'模型': name, 'AUC': round(roc_auc_score(y, p), 4),
                  'AP': round(average_precision_score(y, p), 4), 'KS': round(ks_of(y, p), 4),
                  '耗时s': round(time.time() - t_m, 1)})
    log(f'  {name:<16} AUC={mrows[-1]["AUC"]:.4f}  AP={mrows[-1]["AP"]:.4f}  '
        f'KS={mrows[-1]["KS"]:.4f}  {mrows[-1]["耗时s"]:5.1f}s')
    if name == 'LightGBM':
        oof_best = p
mdf = pd.DataFrame(mrows)
mdf.to_csv(os.path.join(OUT, '05_模型对照.csv'), index=False, encoding='utf-8-sig')
gap = mdf['AUC'].max() - mdf['AUC'].min()
log(f'\n判定：最好 {mdf["AUC"].max():.4f}，最差 {mdf["AUC"].min():.4f}，差 {gap:.4f}。')
log('⇒ 差距不大说明信号主要是单调可加的，不是复杂交互。对业务是好消息：'
    '解释成本低，线性模型也能用，不必为了 1~2pp 的 AUC 上黑箱。')

m_full = lgb.LGBMClassifier(**lgb_params).fit(df[FEAT].values.astype(float), y)
imp = pd.DataFrame({'特征': FEAT, '重要性': m_full.feature_importances_})
imp['占比'] = (imp['重要性'] / imp['重要性'].sum() * 100).round(2)
imp = imp.sort_values('重要性', ascending=False).reset_index(drop=True)
imp.to_csv(os.path.join(OUT, '06_特征重要性.csv'), index=False, encoding='utf-8-sig')
log('\n3.3 特征重要性 Top 10：')
for _, r in imp.head(10).iterrows():
    log(f'  {r["特征"]:<24} {r["占比"]:5.1f}%')
log(f'\n前 10 占 {imp.head(10)["占比"].sum():.1f}%，'
    f'派生特征合计 {imp[imp["特征"].isin(DERIVED)]["占比"].sum():.1f}%。')

# 单变量 vs 多变量的错位
log('\n3.4 单变量 AUC 排序（和上面的重要性对照着看）：')
uni = []
for c in TELECOM + APP:
    a = roc_auc_score(y, df[c].values)
    uni.append({'字段': c, '单变量AUC': round(max(a, 1 - a), 4)})
uni = pd.DataFrame(uni).sort_values('单变量AUC', ascending=False)
log(uni.head(8).to_string(index=False))
imp_rank = {r['特征']: i + 1 for i, r in imp.iterrows()}
top_uni = uni.iloc[0]['字段']
log(f'\n判定：单变量最强的是「{top_uni}」（{uni.iloc[0]["单变量AUC"]:.4f}），'
    f'但它在多变量重要性里只排第 {imp_rank.get(top_uni, "?")}。'
    '这不是矛盾——它的信息被「通话圈人数 + 网龄」等字段分摊了。')
log('⇒ 结论：**单因子排序不能直接当名单依据**，但可以当硬规则（S4 验证）。')
uni.to_csv(os.path.join(OUT, '07_单变量AUC.csv'), index=False, encoding='utf-8-sig')

log('\n3.5 三个关键单因子的分档活跃率：\n')
single_rows = []
for c in ['当月金融理财类应用使用总次数', '当月通话交往圈人数', '用户话费敏感度']:
    v = df[c].values
    if c == '用户话费敏感度':
        bins = [-1, 1, 2, 3, 4, 5]
        labels = ['1级(最敏感)', '2级', '3级', '4级', '5级']
    else:
        qs = np.unique(np.percentile(v, np.linspace(0, 100, 6)))
        bins = qs
        labels = [f'第{i+1}档' for i in range(len(qs) - 1)]
    grp = pd.cut(v, bins=bins, labels=labels, include_lowest=True)
    g = df.groupby(grp, observed=True)['线下活跃'].agg(['size', 'mean']).reset_index()
    g.columns = ['档位', '人数', '活跃率']
    g.insert(0, '字段', c)
    g['活跃率'] = (g['活跃率'] * 100).round(2)
    single_rows.append(g)
    log(f'{c}')
    for _, r in g.iterrows():
        log(f'    {str(r["档位"]):<12}{int(r["人数"]):>7,} 人   活跃率 {r["活跃率"]:5.2f}%')
    log('')
pd.concat(single_rows).to_csv(os.path.join(OUT, '07b_单因子分档.csv'),
                              index=False, encoding='utf-8-sig')
fin_low = single_rows[0].iloc[0]
fin_high = single_rows[0].iloc[-1]
log(f'判定：金融理财 APP 次数是最干净的一条单调曲线，最低档 {fin_low["活跃率"]:.2f}% → '
    f'最高档 {fin_high["活跃率"]:.2f}%，差 {fin_high["活跃率"]-fin_low["活跃率"]:.2f}pp。'
    '业务上可以直接当硬门槛。')
log('口径提醒：这里的「次数」绝对值大得不像人手点击（中位上几百、P80 上千），'
    '大概率含了 App 后台调用与接口请求。所以**只看排序和相对差异，不解释绝对值**，'
    '更不能对外说"客户平均用理财 App 多少次"。')
sen_hi = single_rows[2].iloc[0]
sen_lo = single_rows[2].iloc[-1]
log(f'另有一条方向要留意：话费敏感度是**反向**的——最敏感的 {sen_hi["档位"]} 活跃率最高'
    f'（{sen_hi["活跃率"]:.2f}%），最不敏感的 {sen_lo["档位"]} 最低（{sen_lo["活跃率"]:.2f}%）。'
    '也就是「对价格敏感的客户反而更爱在线下花钱」——这类人正是优惠券最该投的对象，'
    '和"敏感客户要少给优惠"的直觉相反。')

# ================================================================ S4
sec('S4｜名单：命中率、覆盖与「捞一个目标客要多少钱」')

df['分数'] = oof_best
order = df.sort_values('分数', ascending=False).reset_index(drop=True)


def list_table(th):
    yy = (order['线下广度'] >= th).astype(int).values
    out = []
    for frac in [0.01, 0.05, 0.10, 0.20, 0.30, 0.50]:
        n = int(len(order) * frac)
        hit = yy[:n].mean()
        out.append({'名单比例': f'Top {int(frac*100)}%', '人数': n,
                    '命中率%': round(hit * 100, 2), 'Lift': round(hit / yy.mean(), 2),
                    '覆盖率%': round(yy[:n].sum() / yy.sum() * 100, 1)})
    return pd.DataFrame(out), yy.mean()


lt, br = list_table(3)
log(f'随机投的期望命中率 = {br*100:.2f}%\n')
log(lt.to_string(index=False))
lt.to_csv(os.path.join(OUT, '08_名单命中.csv'), index=False, encoding='utf-8-sig')

log('\n标签切点敏感性（同一份名单，换「活跃」的定义）：')
sens = []
for th in [2, 3, 4]:
    t, b = list_table(th)
    r10 = t[t['名单比例'] == 'Top 10%'].iloc[0]
    sens.append({'切点': f'广度>={th}', '基线%': round(b * 100, 2),
                 'Top10%命中%': r10['命中率%'], 'Lift': r10['Lift']})
    log(f'  广度>={th}：基线 {b*100:5.2f}%   Top10% 命中 {r10["命中率%"]:5.2f}%   Lift {r10["Lift"]:.2f}')
pd.DataFrame(sens).to_csv(os.path.join(OUT, '09_切点敏感性.csv'), index=False, encoding='utf-8-sig')
lift_range = f'{min(s["Lift"] for s in sens):.2f}~{max(s["Lift"] for s in sens):.2f}'
log(f'判定：切点从 2 换到 4，Top10% 的 Lift 在 {lift_range} 之间，'
    '名单排序能力不依赖我挑的那个切点。这条必须报，否则别人会怀疑命中率是挑切点挑出来的。')

COST_PER_TOUCH = 3.0
log(f'\n成本口径：单次触达 {COST_PER_TOUCH:.1f} 元（短信/APP 推送 + 权益券摊销）。')
log('注意：这份数据**没有营销响应标签**（没有"投了之后买没买"），所以算不出 ROI，也不该算。'
    '能算的是「每捞到一个目标客要花多少触达费」：\n')
cost_rows = []
for frac in [0.01, 0.05, 0.10, 0.20, 0.30]:
    n = int(len(order) * frac)
    hits = int((order['线下广度'].values[:n] >= 3).sum())
    cost = n * COST_PER_TOUCH
    cost_rows.append({'名单比例': f'Top {int(frac*100)}%', '人数': n, '命中人数': hits,
                      '触达总成本': round(cost, 0),
                      '单个目标客成本': round(cost / max(hits, 1), 2)})
cd = pd.DataFrame(cost_rows)
log(cd.to_string(index=False))
cd.to_csv(os.path.join(OUT, '10_触达成本.csv'), index=False, encoding='utf-8-sig')
c1, c30 = cd.iloc[0]['单个目标客成本'], cd.iloc[-1]['单个目标客成本']
cov1 = lt.iloc[0]['覆盖率%']
cov30 = lt.iloc[4]['覆盖率%']
log(f'\n判定：Top 1% 捞一个目标客要 {c1:.2f} 元，Top 30% 要 {c30:.2f} 元——'
    '**名单放得越宽，单个目标客越贵**。')
log(f'原因很直接：名单从 1% 放到 30%（30 倍），命中的目标客只从 342 涨到 6,573（19 倍），'
    f'分母涨得比分子慢，单位成本自然上去。')
log(f'所以真正的取舍不是成本，是**覆盖**：窄名单便宜但只碰到 {cov1:.1f}% 的目标客，'
    f'宽名单能碰到 {cov30:.1f}% 但单位成本高 {c30/c1-1:+.0%}。')
log('⇒ 一句话：要触达多少目标客，决定了你愿意为每人多付多少。'
    '权益单价高的品类（山姆联名、视频年卡）配窄名单，单价低的（短信/券）才值得铺宽。')

log('\n规则能不能替代模型？（单用金融理财次数做规则）')
fin_cut = float(np.percentile(df['当月金融理财类应用使用总次数'], 80))
rule_hit = float(df.loc[df['当月金融理财类应用使用总次数'] >= fin_cut, '线下活跃'].mean())
rule_n = int((df['当月金融理财类应用使用总次数'] >= fin_cut).sum())
m_n = int(len(order) * 0.20)
m_hit = float(order['线下活跃'].values[:m_n].mean())
log(f'  规则：金融理财 ≥ {fin_cut:.0f} 次（P80）→ {rule_n:,} 人（{rule_n/len(df)*100:.1f}%），'
    f'命中率 {rule_hit*100:.2f}%')
log(f'  模型：Top 20% → {m_n:,} 人（20.0%），命中率 {m_hit*100:.2f}%')
log(f'  差距：模型高 {(m_hit-rule_hit)*100:.2f}pp。规则不是没用，'
    '是漏掉了大量「理财用得少但线下照样活跃」的人（比如纯线下消费、不装理财 App 的客群）。')
pd.DataFrame([{'方案': '单规则(金融APP≥P80)', '名单占比%': round(rule_n/len(df)*100, 1),
               '命中率%': round(rule_hit*100, 2)},
              {'方案': '模型Top20%', '名单占比%': 20.0, '命中率%': round(m_hit*100, 2)}]).to_csv(
    os.path.join(OUT, '11_规则对比模型.csv'), index=False, encoding='utf-8-sig')

# ================================================================ S5
sec('S5｜客群 × 质量 × 活跃：权益该投给谁')

# 信用档按训练批 33.3/66.7 分位三等分。
# 原写法是硬编码 bins=[0,594,649,1000]，实测那两条线落在 25%/75% 分位，
# 标签却写着「低/中/高」，中档占了 50% —— 名不副实，且与 MySQL 仓里的
# dim_customer.credit_band（按 33/67 分位切的）对不上，两边报表会打架。
q33, q67 = np.percentile(df['信用分'], [33.3, 66.7])
BANDS = [f'低(<{q33:.0f})', f'中({q33:.0f}-{q67:.0f})', f'高(>{q67:.0f})']
df['信用档'] = pd.cut(df['信用分'], bins=[0, q33, q67, 1000], labels=BANDS)
df['分数档'] = pd.qcut(df['分数'], 5, labels=['R1最低', 'R2低', 'R3中', 'R4高', 'R5最高'])
log(f'信用档按 33.3/66.7 分位切：{" / ".join(BANDS)}，三档人数 '
    f'{df["信用档"].value_counts().sort_index().tolist()}')

mat = df.groupby(['分数档', '信用档'], observed=True).agg(
    人数=('用户编码', 'size'), 活跃率=('线下活跃', 'mean'),
    月均消费=('用户近6个月平均消费值（元）', 'median'),
    商场次数=('近三个月月均商场出现次数', 'median'),
    APP可触达=('APP可触达', 'mean'),
).reset_index()
mat['活跃率'] = (mat['活跃率'] * 100).round(1)
mat['APP可触达'] = (mat['APP可触达'] * 100).round(0)
mat['月均消费'] = mat['月均消费'].round(0)


def benefit(r):
    """按活跃率单调降级，ARPU 只决定品类档次，不决定投不投——
    否则会出现「活跃 30% 不投、活跃 29% 投」这种自相矛盾的格子。"""
    if r['APP可触达'] < 60:
        return '不做线上权益 → 短信/外呼推语音包'
    if r['活跃率'] >= 35:
        return ('商圈联名券（山姆/万达）+ 视频会员' if r['月均消费'] >= 90
                else '影院/景点票券（低价高频）')
    if r['活跃率'] >= 20:
        return '理财体验金 + 流量加餐'
    return '低成本维系，不投正价权益'


mat['权益建议'] = mat.apply(benefit, axis=1)
log('风险（模型分数）× 质量（信用分）5×3 矩阵：\n')
log(mat.to_string(index=False))
mat.to_csv(os.path.join(OUT, '12_策略矩阵.csv'), index=False, encoding='utf-8-sig')

n_hot = int(mat[mat['活跃率'] >= 35]['人数'].sum())
log(f'\n判定：活跃率 ≥35% 的格子合计 {n_hot:,} 人（{n_hot/len(df)*100:.1f}%），是权益主战场；'
    f'其余 {(len(df)-n_hot)/len(df)*100:.1f}% 做低成本维系。')

rho, pval = spearmanr(df['信用分'], df['线下活跃'])
corr_arpu = df['信用分'].corr(df['用户近6个月平均消费值（元）'])
log(f'\n信用分的两个相关性：')
log(f'  与月均消费（消费能力）  Pearson r = {corr_arpu:.4f}')
log(f'  与线下活跃（营销价值）  Spearman ρ = {rho:.4f}（p = {pval:.2e}）')
log(f'⇒ 最关键的一条：信用分确实反映消费能力（r={corr_arpu:.2f}），'
    f'但和"值不值得投"关联弱得多（ρ={rho:.2f}）。**不能拿信用分当营销名单用**。'
    '这正好说明为什么这个项目没有去建模信用分——那是另一个问题，'
    '投营销名单需要的是"活跃倾向"，不是"还款意愿"。')

# ================================================================ S6
sec('S6｜监控：换一批客户，画像还稳不稳')

log('测试集 5 万条没有标签（竞赛切分），但特征齐全，正好检验协变量漂移。\n')
psi_rows = []
for c in ['用户年龄', '用户网龄（月）', '用户近6个月平均消费值（元）',
          '当月通话交往圈人数', '近三个月月均商场出现次数',
          '当月金融理财类应用使用总次数', '当月网购类应用使用次数']:
    a, b = df[c].values, df_te[c].values
    qs = np.unique(np.percentile(a, np.linspace(0, 100, 11)))
    if len(qs) < 3:
        continue
    qs[0], qs[-1] = -np.inf, np.inf
    pa = np.histogram(a, bins=qs)[0] / len(a)
    pb = np.histogram(b, bins=qs)[0] / len(b)
    pa, pb = np.where(pa == 0, 1e-4, pa), np.where(pb == 0, 1e-4, pb)
    psi = float(np.sum((pb - pa) * np.log(pb / pa)))
    psi_rows.append({'字段': c, 'PSI': round(psi, 4),
                     '判定': '稳定' if psi < 0.10 else ('关注' if psi < 0.25 else '漂移')})
    log(f'  {c:<26} PSI = {psi:7.4f}  {psi_rows[-1]["判定"]}')
psi_df = pd.DataFrame(psi_rows)
psi_df.to_csv(os.path.join(OUT, '13_特征PSI.csv'), index=False, encoding='utf-8-sig')
pmax = psi_df['PSI'].max()
log(f'\n判定：最大 PSI {pmax:.4f}（{psi_df.loc[psi_df["PSI"].idxmax(), "字段"]}），'
    f'{"全部 <0.10，两批客户同分布" if pmax < 0.10 else "有字段超过 0.10，上线前要先查采集口径"}。')
log(f'但要说清楚：{pmax:.4f} 这个量级小到反常，说明训练集和测试集**是同一次随机切分**，'
    '不是按时间切的。所以这组 PSI 只能证明代码没写错、两批是同一拨人，'
    '**不能用来证明"下个月的客户画像还稳"**——那需要真实的下月数据，这份数据给不了。')
log('⇒ 这是名单能不能跨批次复用的正确判断方式：先分清采集口径变了还是客群真变了，'
    '两种情况的处理完全不同。但本项目只能验证前者，后者属于数据边界，不能替它下结论。')

log('\n名单稳定性（两次独立半样本，各自取 Top f%，看重合率）：')
rng = np.random.RandomState(SEED)
ov = []
for f in [0.01, 0.05, 0.10]:
    def pick():
        idx = rng.choice(len(order), int(len(order) * 0.5), replace=False)
        sub = order.iloc[idx]
        return set(sub.sort_values('分数', ascending=False).head(int(len(sub) * f))['用户编码'])
    a, b = pick(), pick()
    j = len(a & b) / len(a)
    ov.append({'名单比例': f'Top {int(f*100)}%', '两次重合率': round(j, 3)})
    log(f'  Top {int(f*100):>2}%：重合 {j*100:5.1f}%')
pd.DataFrame(ov).to_csv(os.path.join(OUT, '14_名单稳定性.csv'), index=False, encoding='utf-8-sig')
log('⇒ 判定：样本量减半后名单重合率就这么高，说明名单主要靠一批「特征极端」的客户撑住，'
    '不是靠随机波动。线上建议用 Top 5%~10%：命中率够、名单也不会一天一变。')

# ================================================================ S7
sec('S7｜方法全家桶：需求侧点名的算法，哪些真用得上')

log('S3 已跑过 LR/决策树/朴素贝叶斯/LightGBM/XGBoost 五个，这里补齐 需求侧点名但还没跑的'
    ' SVM 与神经网络，七类同口径并到一张表。\n')
extra = []
for name, key, note in [('SVM (RBF)', 'svm', '抽样8k训练'),
                        ('神经网络 MLP 64-32', 'mlp', '标准化后训练')]:
    t_m = time.time()
    p = cv_predict(FEAT, key)
    extra.append({'模型': name, 'AUC': round(roc_auc_score(y, p), 4),
                  'AP': round(average_precision_score(y, p), 4),
                  'KS': round(ks_of(y, p), 4), '耗时s': round(time.time() - t_m, 1),
                  '备注': note})
    log(f'  {name:<20} AUC={extra[-1]["AUC"]:.4f}  KS={extra[-1]["KS"]:.4f}  '
        f'{extra[-1]["耗时s"]:5.1f}s  ({note})')

mdf_all = pd.concat([mdf.assign(备注=''), pd.DataFrame(extra)], ignore_index=True)
mdf_all = mdf_all.sort_values('AUC', ascending=False).reset_index(drop=True)
log('\n七类方法同口径对照（同一套特征、同样 5 折 OOF）：')
log(mdf_all.to_string(index=False))
mdf_all.to_csv(os.path.join(OUT, '17_方法全家桶.csv'), index=False, encoding='utf-8-sig')

g = lambda n: float(mdf_all.loc[mdf_all['模型'] == n, 'AUC'].iloc[0])
auc_lr, auc_dt, auc_nb = g('Logistic 回归'), g('决策树 depth6'), g('朴素贝叶斯')
auc_svm, auc_mlp = g('SVM (RBF)'), g('神经网络 MLP 64-32')
auc_best = float(mdf_all['AUC'].max())
best_name = mdf_all.iloc[0]['模型']
log(f'\n判定一：最好的是 {best_name}（{auc_best:.4f}），逻辑回归 {auc_lr:.4f}，'
    f'差 {auc_best-auc_lr:+.4f}。')
log('⇒ 这个差距决定了整份报告的可信度：如果线性模型就能贴近 GBDT，说明信号**主要是单调可加的**，'
    '那业务方要解释就不必上黑箱，规则也能逼近。下面 S8 直接拿这条去验证。')

corr_abs = []
for i in range(len(TELECOM + APP)):
    for j in range(i + 1, len(TELECOM + APP)):
        v = df[[(TELECOM + APP)[i], (TELECOM + APP)[j]]].corr().iloc[0, 1]
        if pd.notna(v):
            corr_abs.append(abs(v))
log(f'\n判定二：朴素贝叶斯 {auc_nb:.4f}，是七个里最差，比最好的低 {auc_best-auc_nb:.4f}。')
log(f'先排除一个常见误解：**这不是共线造成的**——特征两两相关系数绝对值中位数只有 '
    f'{np.median(corr_abs):.3f}、最大 {max(corr_abs):.3f}，这批行为指标彼此基本独立，'
    '"特征高度相关所以贝叶斯失效"在这个数据上不成立。')
Xlog = np.log1p(np.clip(df[FEAT].values.astype(float), 0, None))
oof_nb_log = np.zeros(len(df))
for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xlog, y):
    s_ = StandardScaler().fit(Xlog[tr_i])
    m_ = GaussianNB().fit(s_.transform(Xlog[tr_i]), y[tr_i])
    oof_nb_log[va_i] = m_.predict_proba(s_.transform(Xlog[va_i]))[:, 1]
auc_nb_log = roc_auc_score(y, oof_nb_log)
log(f'真正的原因在对数似然的形状假设：GaussianNB 假定每一维在类别内服从高斯，'
    f'而这批 APP 次数是零膨胀长尾（中位几十、P80 上千），标准化之后照样不是钟形。')
log(f'验证：同一份特征先 log1p 再喂给同一个朴素贝叶斯，AUC 从 {auc_nb:.4f} 升到 '
    f'{auc_nb_log:.4f}（{auc_nb_log-auc_nb:+.4f}）。')
log('⇒ 卡住它的不是"特征相关"，是"分布形状"。这个区别很实用：前者要换模型，后者只要换特征变换，'
    '成本差一个量级。')
log('⇒ 顺带一条：需求侧列了贝叶斯不等于必须用贝叶斯。它在这里的位置是对照组，不是上线模型。')

log(f'\n判定三：SVM {auc_svm:.4f}、神经网络 MLP {auc_mlp:.4f}，'
    f'都不如 {best_name}，且训练耗时高一个量级。')
svm_time = float(mdf_all.loc[mdf_all['模型'] == 'SVM (RBF)', '耗时s'].iloc[0])
lgb_time = float(mdf_all.loc[mdf_all['模型'] == 'LightGBM', '耗时s'].iloc[0])
log(f'SVM 还是**只抽了 8000 行训练**的成绩（全量 4 万行单折就超分钟级，五折跑不完），'
    f'耗时 {svm_time:.0f}s vs LightGBM {lgb_time:.0f}s。')
log('⇒ 表格型数据上梯度提升树仍是首选，这不是偏好，是这批数据的实测结论。'
    '神经网络要拉开差距通常靠数据量或序列/图像结构，本数据两者都没有。')

log('\n关于 需求侧列的 CNN / LSTM / ARMA，为什么没做（这条要主动说，不能等评审者问）：')
log('  这三类都需要**序列结构**——CNN 要空间局部性，LSTM 与 ARMA 要时间步。')
log('  本项目的数据是**单月横截面快照**：一个客户一行，没有时间序列，也没有可卷积的相邻关系。')
log('  把 7 类 APP 次数当成"7 个时间步"喂给 LSTM 能跑出数，但那个数没有任何业务含义，')
log('  属于为了对齐 关键词而硬凑。所以不做，改为在 S12 明确交代这项能力边界。')

# ================================================================ S8
sec('S8｜从模型到规则卡：策略运营师自己能改的东西')

log('为什么还要做规则：模型给出的是分数，业务方拿到分数之后照样要问"那我到底该圈谁"。'
    '一张浅层决策树能把模型学到的边界翻译成人能读、能改、能解释的几条 IF-THEN。\n')

Xtr = df[FEAT].values.astype(float)
cart = DecisionTreeClassifier(max_depth=3, min_samples_leaf=250, random_state=SEED).fit(Xtr, y)
t_ = cart.tree_
paths = []


def walk(node, cond):
    if t_.children_left[node] == -1:
        v = t_.value[node][0]
        paths.append((cond[:], float(v[1] / max(v.sum(), 1)), int(t_.n_node_samples[node])))
        return
    f = FEAT[t_.feature[node]]
    th = float(t_.threshold[node])
    walk(t_.children_left[node], cond + [(f, '<=', th)])
    walk(t_.children_right[node], cond + [(f, '>', th)])


walk(0, [])

base_rate = float(y.mean())
rules = []
for k, (cond, rate, n) in enumerate(sorted(paths, key=lambda x: -x[2]), 1):
    if rate >= base_rate * 1.15:
        rules.append({'规则ID': f'C{k}', '条件': ' 且 '.join(
            f'{c[0]} {c[1]} {c[2]:.1f}' for c in cond), '覆盖人数': n,
            '覆盖率%': round(n / len(df) * 100, 1), '命中率%': round(rate * 100, 2),
            'Lift': round(rate / base_rate, 2)})
rl = pd.DataFrame(rules).sort_values('命中率%', ascending=False)
log(f'基线命中率（随机投）= {base_rate*100:.2f}%\n')
log('命中率高于基线 15% 的叶子规则：')
log(rl.to_string(index=False))
rl.to_csv(os.path.join(OUT, '18_规则卡.csv'), index=False, encoding='utf-8-sig')

# 三方对比：都控制到 ~20% 覆盖
fin_cut2 = float(np.percentile(df['当月金融理财类应用使用总次数'], 80))
r_rule_n = int((df['当月金融理财类应用使用总次数'] >= fin_cut2).sum())
r_rule_hit = float(df.loc[df['当月金融理财类应用使用总次数'] >= fin_cut2, '线下活跃'].mean())

order2 = df.sort_values('分数', ascending=False)
n20 = int(len(df) * 0.20)
m20_hit = float(order2['线下活跃'].values[:n20].mean())

# 规则卡：按命中率降序逐条叠，叠到接近 20% 覆盖为止
pick, cum_n, cum_hit = [], 0, 0
for _, r in rl.iterrows():
    if cum_n + r['覆盖人数'] > n20 * 1.1:
        continue
    pick.append(r['规则ID'])
    cum_n += r['覆盖人数']
    cum_hit += r['覆盖人数'] * r['命中率%'] / 100
card_hit = cum_hit / max(cum_n, 1)
# 公平比较的关键：规则卡只覆盖了 10.7%，拿它去比模型 Top20% 是耍赖。
# 所以额外算一档「模型取同样人数」的命中率。
m_same_hit = float(order2['线下活跃'].values[:cum_n].mean())
cmp3 = pd.DataFrame([
    {'方案': '单规则（金融理财≥P80）', '名单人数': r_rule_n,
     '名单占比%': round(r_rule_n / len(df) * 100, 1), '命中率%': round(r_rule_hit * 100, 2)},
    {'方案': f'规则卡（{len(pick)} 条）', '名单人数': cum_n,
     '名单占比%': round(cum_n / len(df) * 100, 1), '命中率%': round(card_hit * 100, 2)},
    {'方案': '模型（同人数，公平口径）', '名单人数': cum_n,
     '名单占比%': round(cum_n / len(df) * 100, 1), '命中率%': round(m_same_hit * 100, 2)},
    {'方案': '模型 Top20%', '名单人数': n20, '名单占比%': 20.0,
     '命中率%': round(m20_hit * 100, 2)},
])
log(f'\n同覆盖口径三方对比（规则卡只覆盖 {cum_n/len(df)*100:.1f}%，'
    f'所以额外给一档"模型取同样人数"才算公平）：')
log(cmp3.to_string(index=False))
cmp3.to_csv(os.path.join(OUT, '19_规则卡对比.csv'), index=False, encoding='utf-8-sig')
log(f'\n判定：规则卡 {len(pick)} 条覆盖 {cum_n/len(df)*100:.1f}%、命中 {card_hit*100:.2f}%；'
    f'模型在同样人数下命中 {m_same_hit*100:.2f}%，差 {(m_same_hit-card_hit)*100:+.2f}pp。')
log(f'⇒ 规则卡拿到了模型同人数下 {(card_hit/m_same_hit)*100:.0f}% 的效果，'
    f'代价是 {len(pick)} 条人能读懂的条件、不需要模型服务、阈值随时可改。')
log('⇒ 但要如实说差距：模型同一人数下还是高 '
    f'{(m_same_hit-card_hit)*100:.2f}pp，靠的是 19 个特征的联合切分，'
    '规则卡深度只有 3 层，表达不了。这个差距不是实现问题，是结构上限。')
log(f'⇒ 换个角度看得更清楚：单规则以 {r_rule_n/len(df)*100:.1f}% 的覆盖拿到 '
    f'{r_rule_hit*100:.2f}% 的命中，规则卡用 {cum_n/len(df)*100:.1f}% 的覆盖拿到 '
    f'{card_hit*100:.2f}% ——')
log('  **命中率几乎一样，触达量少了一半**。这才是规则卡的真实价值：不是更准，是同等效果下更便宜。')
log('⇒ 落地建议：**日常用规则卡跑（可解释、可审计、不依赖模型服务），'
    '模型只用来定规则阈值和做季度校准**。')

log('\n规则卡落地版（含建议动作与成本）：')
card = rl.copy()
card['建议动作'] = card['命中率%'].apply(
    lambda x: '商圈联名券 + 视频会员（高价值权益）' if x >= 40
    else ('影院/景点票券（中价权益）' if x >= 30 else '流量加餐（低价权益）'))
card['单客成本元'] = card['命中率%'].apply(lambda x: 8 if x >= 40 else (5 if x >= 30 else 3))
card['预计触达人数'] = card['覆盖人数']
card['预计命中人数'] = (card['覆盖人数'] * card['命中率%'] / 100).round(0).astype(int)
card.to_csv(os.path.join(OUT, '20_规则卡落地版.csv'), index=False, encoding='utf-8-sig')
log(card.to_string(index=False))

# ================================================================ S9
sec('S9｜异常与风险识别：没有欺诈标签时怎么找"不对劲的人"')

log('需求侧职责 3 要的是「反欺诈模型、各类风险识别评估模型」。这份数据**没有欺诈/套利标签**，'
    '所以不能训练有监督反欺诈模型——硬训就是编标签。')
log('可行的做法是双轨：规则轨（业务已知的异常信号）+ 无监督轨（在正常人群里找离群点），'
    '两轨交叉验证，只看"哪些人同时被两条轨点名"。\n')

flag_def = {
    '实名未通过': df['用户实名制是否通过核实'] == 0,
    '黑名单': df['是否黑名单客户'] == 1,
    '当前欠费': df['缴费用户当前是否欠费缴费'] == 1,
    '4G不健康': df['是否4G不健康客户'] == 1,
    '最近缴费为0': df['缴费用户最近一次缴费金额（元）'] == 0,
    '年龄异常': df['年龄异常'] == 1,
    '余额为0': df['用户当月账户余额（元）'] == 0,
    '通话圈为0': df['当月通话交往圈人数'] == 0,
}
log('规则轨：8 条业务异常信号各自命中多少人\n')
for k, v in flag_def.items():
    log(f'  {k:<12} {int(v.sum()):>6,} 人  {v.mean()*100:5.2f}%  '
        f'（其中线下活跃 {df.loc[v, "线下活跃"].mean()*100 if v.sum() else 0:5.2f}%）')
df['规则异常数'] = sum(v.astype(int) for v in flag_def.values())
log(f'\n规则异常数分布：')
dist_a = df['规则异常数'].value_counts().sort_index()
for k_, v in dist_a.items():
    log(f'  {k_} 条异常  {v:>6,} 人  {v/len(df)*100:5.2f}%  活跃率 '
        f'{df.loc[df["规则异常数"]==k_, "线下活跃"].mean()*100:5.2f}%')
log(f'⇒ 判定：{int((df["规则异常数"]>=2).sum()):,} 人（{(df["规则异常数"]>=2).mean()*100:.2f}%）'
    '同时踩 2 条以上，这是规则轨的候选池。')

ANOM_FEAT = ['用户近6个月平均消费值（元）', '用户当月账户余额（元）', '当月通话交往圈人数',
             '近三个月月均商场出现次数', 'APP总次数', '用户网龄（月）',
             '缴费用户最近一次缴费金额（元）']
iso = IsolationForest(n_estimators=300, contamination=0.03, random_state=SEED)
iso.fit(StandardScaler().fit_transform(df[ANOM_FEAT].values.astype(float)))
df['异常分'] = -iso.score_samples(
    StandardScaler().fit_transform(df[ANOM_FEAT].values.astype(float)))
df['无监督异常'] = (iso.predict(
    StandardScaler().fit_transform(df[ANOM_FEAT].values.astype(float))) == -1).astype(int)
n_iso = int(df['无监督异常'].sum())
log(f'\n无监督轨：IsolationForest（contamination=3%）标记 {n_iso:,} 人为离群点。')
both = int(((df['无监督异常'] == 1) & (df['规则异常数'] >= 2)).sum())
log(f'两轨交叉：同时被两条轨点名的 **{both:,} 人**（占全体 {both/len(df)*100:.2f}%）。')
log('⇒ 这批人不是"模型认为的风险"，是"业务规则和数据形态双重异常"，适合进人工核查队列。'
    '反欺诈的正确做法就是这样筛候选、交人工判定，而不是模型直接拒。')

df['异常档'] = pd.qcut(df['异常分'], 5, labels=['A1最低', 'A2', 'A3', 'A4', 'A5最高'])
anom_prof = df.groupby('异常档', observed=True).agg(
    人数=('用户编码', 'size'),
    月均消费=('用户近6个月平均消费值（元）', 'median'),
    余额中位=('用户当月账户余额（元）', 'median'),
    通话圈=('当月通话交往圈人数', 'median'),
    网龄=('用户网龄（月）', 'median'),
    活跃率=('线下活跃', 'mean'),
    信用分=('信用分', 'median'),
    规则异常数=('规则异常数', 'mean'),
).reset_index()
anom_prof['活跃率'] = (anom_prof['活跃率'] * 100).round(1)
anom_prof['规则异常数'] = anom_prof['规则异常数'].round(2)
log('\n异常分五档的人群画像：')
log(anom_prof.to_string(index=False))
anom_prof.to_csv(os.path.join(OUT, '21_异常分档画像.csv'), index=False, encoding='utf-8-sig')

a5, a1 = anom_prof.iloc[-1], anom_prof.iloc[0]
log(f'\n判定：异常分最高的 A5 档，月均消费 {a5["月均消费"]:.0f} 元（A1 档 {a1["月均消费"]:.0f} 元）、'
    f'活跃率 {a5["活跃率"]:.1f}%（A1 档 {a1["活跃率"]:.1f}%）、'
    f'通话圈中位 {a5["通话圈"]:.0f} 人（A1 档 {a1["通话圈"]:.0f} 人）、'
    f'网龄中位 {a5["网龄"]:.0f} 月（A1 档 {a1["网龄"]:.0f} 月）。')
log('⇒ 这是个**负结果**，必须直说：在这份数据上，无监督异常分捡出来的不是"风险客户"，'
    '是"高价值客户"——离群点的画像是一群重型用户。')
log('原因不复杂：IsolationForest 找的是联合分布里的稀疏区，而消费额、通话圈、APP 用量'
    '同时都高的人，恰好就落在长尾尾部。这不是算法错了，是"离群"和"欺诈"本来就是两件事。')
log('⇒ 所以「异常检测 = 反欺诈」在长尾行为数据上**不成立**。异常分能做的只有一件事：'
    '给人工核查排优先级；而且在本数据上方向是反的——从高往低排，最先捞出来的是最值钱的客户。')
log('⇒ 正确用法：把异常分当成"这个人数据形态特殊，值得看一眼"的提示，'
    '再叠加规则轨（实名/欠费/黑名单）做与运算，只看交集。这也正是下面这份名单的做法。')

watch = df[(df['无监督异常'] == 1) & (df['规则异常数'] >= 2)].sort_values(
    '异常分', ascending=False).head(2000)
watch_out = pd.DataFrame({
    '用户编码': watch['用户编码'], '异常分': watch['异常分'].round(4),
    '规则异常数': watch['规则异常数'], '客群名': watch['客群名'],
    '月均消费': watch['用户近6个月平均消费值（元）'].round(1),
    '余额': watch['用户当月账户余额（元）'], '通话圈': watch['当月通话交往圈人数'],
    '网龄': watch['用户网龄（月）'], '线下广度': watch['线下广度'],
    '建议动作': '进人工核查队列（先核实实名/欠费，再判是否营销触达）',
})
watch_out.to_csv(os.path.join(OUT, '22_风险核查名单.csv'), index=False, encoding='utf-8-sig')
log(f'\n产出风险核查名单 {len(watch_out):,} 人（两轨交叉、按异常分排序），落 '
    '"22_风险核查名单.csv"。')

# ================================================================ S10
sec('S10｜预算约束下的投放分配：钱不够时先投哪儿')

log('前面算的都是"名单多准"，但真正卡住营销的是**预算**——'
    '全量 5 万人按 3 元/人触达要 15 万元，多数省份单月拿不到这个数。')
log('所以真问题不是"取 Top 几%"，而是"给定预算，先花在哪一格"。\n')

grp_rate = df.groupby('客群名', observed=True)['线下活跃'].mean()
cost_map = {k: (8.0 if v >= 0.35 else (5.0 if v >= 0.20 else 3.0)) for k, v in grp_rate.items()}
log('权益成本按客群活跃率分档（活跃越高，配的权益单价越高）：')
for k, v in sorted(cost_map.items(), key=lambda x: -x[1]):
    log(f'  {k:<16} 活跃率 {grp_rate[k]*100:5.1f}%  →  单客成本 {v:.0f} 元')

df['分数五分位'] = pd.qcut(df['分数'], 5, labels=['F1低', 'F2', 'F3', 'F4', 'F5高'])
cells = df.groupby(['客群名', '分数五分位'], observed=True).agg(
    人数=('用户编码', 'size'), 命中率=('线下活跃', 'mean')).reset_index()
cells['单客成本'] = cells['客群名'].map(cost_map)
cells['每元命中'] = (cells['命中率'] / cells['单客成本']).round(5)
cells = cells.sort_values('每元命中', ascending=False).reset_index(drop=True)
cells['命中率%'] = (cells['命中率'] * 100).round(2)
cells.to_csv(os.path.join(OUT, '23_投放格子效率.csv'), index=False, encoding='utf-8-sig')
log(f'\n{len(cells)} 个「客群 × 分数五分位」格子按「每元带来几个目标客」排序，前 5 与后 3：')
log(cells[['客群名', '分数五分位', '人数', '命中率%', '单客成本', '每元命中']].head(5).to_string(index=False))
log('  ...')
log(cells[['客群名', '分数五分位', '人数', '命中率%', '单客成本', '每元命中']].tail(3).to_string(index=False))


def fill_greedy(B):
    """按每元命中效率从高到低填预算，最后一格按钱切成部分投放。"""
    rest, n, h = B, 0, 0.0
    for _, c in cells.iterrows():
        need = c['人数'] * c['单客成本']
        if rest >= need:
            rest -= need
            n += int(c['人数'])
            h += c['人数'] * c['命中率']
        else:
            k = int(rest / c['单客成本'])
            n += k
            h += k * c['命中率']
            break
    return n, h


def fill_flat(B):
    """对照组：统一 3 元成本、只按模型分排序取前 N —— 最常见也最省事的做法。"""
    k = min(int(B / 3.0), len(order2))
    return k, float(order2['线下活跃'].values[:k].sum())


budgets = [10000, 20000, 30000, 50000, 80000, 120000, 150000]
brow = []
for B in budgets:
    n1, h1 = fill_flat(B)
    n2, h2 = fill_greedy(B)
    brow.append({'预算元': B, '统一方案_触达': n1, '统一方案_命中': int(h1),
                 '统一方案_每万命中': round(h1 / (B / 10000), 1),
                 '分客群方案_触达': n2, '分客群方案_命中': int(h2),
                 '分客群方案_每万命中': round(h2 / (B / 10000), 1),
                 '命中数提升': int(h2 - h1), '提升pct': round((h2 / max(h1, 1) - 1) * 100, 1)})
bdf = pd.DataFrame(brow)
log('\n两种投放方案在不同预算下的产出：')
log(bdf.to_string(index=False))
bdf.to_csv(os.path.join(OUT, '24_预算投放方案.csv'), index=False, encoding='utf-8-sig')

b5 = bdf[bdf['预算元'] == 50000].iloc[0]
B5 = 50000.0
n1, h1 = float(b5['统一方案_触达']), float(b5['统一方案_命中'])
n2, h2 = float(b5['分客群方案_触达']), float(b5['分客群方案_命中'])
log(f'\n判定（以 5 万预算为例）：')
log(f'  统一方案（人人 3 元）：触达 {n1:,.0f} 人，命中 {h1:,.0f} 个目标客，'
    f'名单命中率 {h1/n1*100:.2f}%，平均每捞到一个目标客 {B5/h1:.2f} 元')
log(f'  分客群方案（贵的权益给贵的客群）：触达 {n2:,.0f} 人，命中 {h2:,.0f} 个，'
    f'名单命中率 {h2/n2*100:.2f}%，平均每个 {B5/h2:.2f} 元')
log(f'⇒ 分客群方案的**单位效率更高**（名单命中率 {h2/n2*100:.2f}% vs {h1/n1*100:.2f}%），'
    f'但单客成本从 3 元抬到 {B5/n2:.2f} 元，同预算能触达的人少了 {(1-n2/n1)*100:.0f}%，'
    f'于是总命中反降 {abs(float(b5["提升pct"])):.1f}%。')
log('⇒ 这是本节的负结果，也是营销方案里最容易拍脑袋的地方：')
log('  **"给高价值客群配更贵的权益"听起来天经地义，但它成立的前提是"贵权益的转化率提升'
    '能盖过成本差"**。本项目没有"投了之后买没买"的响应标签，所以这个前提无法验证。')
log('⇒ 在拿到响应数据之前，正确做法是**统一低价权益 + 按模型分排序铺开**，'
    '而不是先假设贵权益更值。提价的依据必须是响应率，不能是"这个客群看起来更高级"。')
log('⇒ 这也划出了本项目的边界：能做的是"给定成本结构下的最优排序"，'
    '做不了的是"选哪个权益"。后者需要 A/B 或响应建模，属于下一步。')

n_full = len(df)
log(f'\n另给一个上界：如果预算够触达全部 {n_full:,} 人'
    f'（统一成本 {n_full*3/10000:.0f} 万元），命中上限是 {int(y.sum()):,} 个目标客——'
    f'这已经是天花板，任何方案都不该宣称超过它。')

# ================================================================ S11
sec('S11｜监控方案：客群迁移矩阵与报表日历')

log('监控要回答的不是"模型准不准"（那是评估），而是"下个月的客户结构变了没"。\n')
log('🔴 先纠正一个我自己差点写错的东西——**客群迁移矩阵需要同一批客户的两期标签**。')
log('训练批和验证批是竞赛方独立切分的两批不同的人。拿这两批人做交叉表，')
log('算出来的是两个分布的独立性，对角必然接近随机（理论值 = 各客群占比平方和，约 20%）。')
log('那不是迁移，是把两群人硬凑。本项目只有单月数据、没有同一批人的第二期，')
log('所以真正的迁移矩阵做不了，只能退一步做「结构对比」：看两批的客群占比差多少。\n')

te = df_te.copy()
te['年龄_修正'] = te['用户年龄'].where(te['用户年龄'].between(_AGE_LO, _AGE_HI), np.nan)
te['年龄_修正'] = te['年龄_修正'].fillna(_age_med)   # 用训练批回填值，避免两批各填各的
Xte = te[CLUST_COLS].copy()
for c in LOG_COLS:
    Xte[c] = np.log1p(Xte[c])
sc_fix = StandardScaler().fit(Xc)
te_lab = km.predict(sc_fix.transform(Xte))
tr_lab = df['客群'].values

lab2name = dict(zip(prof['客群'], prof['客群名']))
tr_cnt = pd.Series(tr_lab).map(lab2name).value_counts()
te_cnt = pd.Series(te_lab).map(lab2name).value_counts()
comp = pd.DataFrame({'客群名': tr_cnt.index})
comp['训练批占比%'] = (tr_cnt.values / tr_cnt.sum() * 100).round(2)
comp['验证批占比%'] = (comp['客群名'].map(te_cnt).values / te_cnt.sum() * 100).round(2)
comp['偏差pp'] = (comp['验证批占比%'] - comp['训练批占比%']).round(2)
comp = comp.reindex(comp['偏差pp'].abs().sort_values(ascending=False).index).reset_index(drop=True)
log('客群结构对比（用训练批的聚类中心给验证批打标签）：')
log(comp.to_string(index=False))
comp.to_csv(os.path.join(OUT, '25_客群结构对比.csv'), index=False, encoding='utf-8-sig')

max_dev = float(comp['偏差pp'].abs().max())
dev_word = '几乎不变' if max_dev < 2 else '有明显漂移'
log(f'\n判定：最大偏差 {max_dev:.2f}pp（{comp.iloc[0]["客群名"]}），五群占比{dev_word}。')
log('⇒ 但因为两批本来就是同一次随机切分（S6 的 PSI 只有 0.0006），'
    '这个数只能证明"聚类中心没跑偏、代码没写错"，**不能证明下个月的客户结构还长这样**。')
log('⇒ 监控方案要留的接口是：每月用**上月的中心**给**本月的客户**打标签，'
    '看这张对比表的最大偏差；超过 3pp 就人工看是采集口径变了还是客群真变了。'
    '真正的迁移矩阵要等攒够"同一批客户的连续两月"，现在做不了。')

log('\n例外：验证批没有信用分，所以信用档那一维没法监控——这是数据边界，不能假装监控到了。')

cal = pd.DataFrame([
    {'周期': '日', '监控对象': '名单产出量、分数分布', '指标': 'Top5% 人数、分数 P50/P90', '告警阈值': '人数波动 >±10%'},
    {'周期': '日', '监控对象': '触达执行', '指标': '发送成功率、退订率', '告警阈值': '退订率 >0.5%'},
    {'周期': '周', '监控对象': '名单效果', '指标': '客群命中率、单客成本', '告警阈值': '低于基线 80%'},
    {'周期': '周', '监控对象': '数据质量', '指标': '缺失率、异常值占比', '告警阈值': '缺失率翻倍'},
    {'周期': '月', '监控对象': '特征稳定性', '指标': '核心 7 字段 PSI', '告警阈值': 'PSI >0.10'},
    {'周期': '月', '监控对象': '客群结构', '指标': '五群占比与上月偏差', '告警阈值': '最大偏差 >3pp'},
    {'周期': '季', '监控对象': '模型有效性', '指标': 'AUC / KS、Top5% Lift', '告警阈值': 'AUC 掉 >0.02'},
    {'周期': '季', '监控对象': '规则卡', '指标': '各规则命中率漂移', '告警阈值': '单条规则掉 >5pp'},
])
log('报表日历（交给市场线的例行监控清单）：')
log(cal.to_string(index=False))
cal.to_csv(os.path.join(OUT, '26_报表日历.csv'), index=False, encoding='utf-8-sig')

log('\n🔴 但要如实说：本项目的 PSI 只有 0.0006（见 S6），两批是同一次随机切分，'
    '所以这套监控的**阈值**是按行业惯例给的，不是在这份数据上标定出来的。')
log('真实上线需要至少 3 个月的真实月度数据才能标定阈值，这一点不能含糊。')

# @@ANCHOR2@@
# ================================================================ S12
sec('S12｜交付名单与边界')

n5 = int(len(order) * 0.05)
top5 = order.head(n5).copy()
deliver = pd.DataFrame({
    '用户编码': top5['用户编码'], '分数': top5['分数'].round(4),
    '客群名': top5['客群名'], '信用分': top5['信用分'],
    '月均消费': top5['用户近6个月平均消费值（元）'].round(1),
    '商场次数': top5['近三个月月均商场出现次数'],
    '金融APP次数': top5['当月金融理财类应用使用总次数'],
    '通话圈人数': top5['当月通话交往圈人数'],
    '线下广度': top5['线下广度'],
})
deliver.to_csv(os.path.join(OUT, '15_交付名单_top5.csv'), index=False, encoding='utf-8-sig')
hit5 = float(deliver['线下广度'].ge(3).mean())
log(f'交付名单：Top 5% = {len(deliver):,} 人，命中率 {hit5*100:.2f}%，'
    f'单个目标客触达成本 {COST_PER_TOUCH/hit5:.2f} 元')

# 全量打分（供 MySQL 的 result_score 表回灌，也让名单之外的人可查）
rank_map = {cid: i + 1 for i, cid in enumerate(order['用户编码'])}
full_score = pd.DataFrame({
    '用户编码': df['用户编码'],
    '分数': df['分数'].round(6),
    '分数档': df['分数档'].astype(str),
    '客群名': df['客群名'],
    '信用档': df['信用档'].astype(str),
    '排名': df['用户编码'].map(rank_map),
    '是否Top5': (df['用户编码'].map(rank_map) <= n5).astype(int),
})
full_score.to_csv(os.path.join(OUT, '16_全量打分.csv'), index=False, encoding='utf-8-sig')
log(f'全量打分已落盘（{len(full_score):,} 行），供 MySQL 结果表回灌。')

summary = {
    '数据集': '中国移动福建公司 2018 年某月脱敏样本（DataFountain DCIC2019 公开赛题数据）',
    '规模': {'训练': [int(df.shape[0]), 30], '测试': [int(df_te.shape[0]), 29]},
    '缺失': 0,
    '标签': '线下消费广度>=3（六场景：常逛商场/万达/山姆/电影/景点/体育）',
    '正例率': round(float(y.mean()), 4),
    'AUC': {r['特征集']: r['AUC'] for r in rows},
    '增量_合并': round(float(d_both - max(d_app, d_tel)), 4),
    '增量_金额': round(float(d_mny), 4),
    '增量_派生': round(float(d_der), 4),
    'AUC_best': round(float(mdf['AUC'].max()), 4),
    'KS_best': round(float(mdf.loc[mdf['AUC'].idxmax(), 'KS']), 4),
    'AP_best': round(float(mdf['AP'].max()), 4),
    'Top1%命中': float(lt.iloc[0]['命中率%']), 'Top5%命中': float(lt.iloc[1]['命中率%']),
    'Top10%命中': float(lt.iloc[2]['命中率%']), 'Top10%Lift': float(lt.iloc[2]['Lift']),
    'Top30%覆盖': float(lt.iloc[4]['覆盖率%']),
    '成本_Top1': float(c1), '成本_Top30': float(c30),
    '覆盖_Top1': float(cov1), '覆盖_Top30': float(cov30),
    '话费敏感度_1级活跃率': float(single_rows[2].iloc[0]['活跃率']),
    '话费敏感度_5级活跃率': float(single_rows[2].iloc[-1]['活跃率']),
    '信用分_消费_r': round(float(corr_arpu), 4),
    '信用分_活跃_rho': round(float(rho), 4),
    'PSI_max': round(float(pmax), 4),
    '客群数': int(K), 'K_轮廓系数': round(float(sil[K]), 4),
    '权益主战场人数': n_hot,
    '画像形态': {
        '实名通过率': round(float(df['用户实名制是否通过核实'].mean() * 100), 2),
        '大学生占比': round(float(df['是否大学生客户'].mean() * 100), 2),
        '飞机出行占比': round(float((df['当月飞机类应用使用次数'] > 0).mean() * 100), 2),
        '商场次数截断人数': int(mall_cap),
        '缴费为0人数': int(pay0),
    },
    '规则命中率': round(rule_hit * 100, 2), '模型Top20命中率': round(m_hit * 100, 2),
    '触达成本假设': COST_PER_TOUCH,
    '规则阈值': round(fin_cut, 0),
    # ---- 2026-10-29 扩做新增 ----
    '信用档切点': [round(float(q33), 0), round(float(q67), 0)],
    '方法全家桶': {
        '最好': best_name, '最好AUC': round(float(auc_best), 4),
        '最差': '朴素贝叶斯', '最差AUC': round(float(auc_nb), 4),
        'SVM_AUC': round(float(auc_svm), 4), 'MLP_AUC': round(float(auc_mlp), 4),
        'NB_log后AUC': round(float(auc_nb_log), 4),
        'LR_AUC': round(float(auc_lr), 4), 'DT_AUC': round(float(auc_dt), 4),
        '特征相关中位': round(float(np.median(corr_abs)), 3),
        '特征相关最大': round(float(max(corr_abs)), 3),
        'SVM耗时s': round(float(svm_time), 1), 'LGB耗时s': round(float(lgb_time), 1),
    },
    '规则卡': {
        '条数': int(len(rl)), '总覆盖%': round(float(rl['覆盖率%'].sum()), 1),
        '最高命中率%': round(float(rl['命中率%'].max()), 2),
        '对比用条数': int(len(pick)), '对比覆盖率%': round(cum_n / len(df) * 100, 1),
        '对比命中率%': round(card_hit * 100, 2),
    },
    '异常识别': {
        '无监督标记人数': int(n_iso), '两轨交叉人数': int(both),
        '两轨交叉占比%': round(both / len(df) * 100, 2),
        'A5活跃率%': float(a5['活跃率']), 'A1活跃率%': float(a1['活跃率']),
        'A5规则异常均值': float(a5['规则异常数']), 'A1规则异常均值': float(a1['规则异常数']),
        '核查名单人数': int(len(watch_out)),
    },
    '预算投放': {
        '5万_统一方案命中': int(b5['统一方案_命中']),
        '5万_分客群方案命中': int(b5['分客群方案_命中']),
        '5万_提升pct': float(b5['提升pct']),
        '5万_统一触达': int(b5['统一方案_触达']),
        '5万_分客群触达': int(b5['分客群方案_触达']),
        '全量触达预算元': float(len(df) * COST_PER_TOUCH),
    },
    '监控': {'结构最大偏差pp': round(max_dev, 2),
             '结构最不稳客群': str(comp.iloc[0]['客群名']), '日历条目数': int(len(cal))},
}
with open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
with open(os.path.join(OUT, 'log_full.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(LOG))

n_out = len([x for x in os.listdir(OUT) if x != 'log_full.txt'])
log('\n' + '=' * 78)
log(f'[全流程完成] 用时 {time.time()-t0:.1f}s，{n_out} 个产物写入 07_报告/output/')
log('=' * 78)
log('\n边界（对外不能说的话）：')
log('  1. 没有营销响应标签 → 算不出 ROI，只能算触达成本。别说"ROI 提升"。')
log('  2. 单月横截面 → 不能做流失预测、不能说趋势。网龄只能叫"网龄分层"，'
    '不能叫"客户生命周期管理"（后者含状态转移，需要多期数据）。')
log('  3. 标签是自己造的（线下广度≥3），不是运营商定义的营销目标。')
log('  4. 数据是 2018 年福建移动脱敏样本，不能代表全国，也不是联通的数据。')
log('  5. 信用分是数据里给的字段，本项目没建模它，别把这件事说成"做了信用评分"。')
log('  6. 异常识别是规则 + 无监督，没有欺诈标签，不能说"训练了反欺诈模型"。')
log('  7. MySQL 仓在 5.7 上真跑通了，但表结构是按这 30 个字段设计的，'
    '换数据源要改 DDL，不能说"做过通用数据仓库建设"。')
