# -*- coding: utf-8 -*-
"""
特征筛选 —— 四道闸门，按「成本从低到高」排序

方法论 §10 的原文规定两条纪律：
  ① 「相关性去冗余」前置于其他方法（最便宜、且不用标签）；
  ② 筛选集与评估集必须分离，更严格的是**折内筛选**。

第 ② 条不是洁癖。Ambroise & McLachlan (2002, PNAS) 做过决定性实验：
在**标签被随机置换**（完全没有信号）的微阵列数据上，
「先全量选基因、再内部交叉验证」报出的误差接近 0，
「每折重新选基因、再外部交叉验证」报出 0.40~0.45（≈ 随机）。
也就是全量筛选 + CV 能凭空造出 0.86 的准确率。

四道闸门：
  G1 缺失率      > 60% 删（80% 法则的常用收紧版，业界惯例非定理）
  G2 近常量      单值占比 > 98% 删（哨兵标记列豁免）
  G3 相关性去冗余 |r| > 0.95 的对里留重要性高的
  G4 折内重要性   每折只用训练段算 gain 排序取 top-K；K* 用 one-SE 规则定

每道闸门之后都**实测代价**，不依赖固定阈值一刀切——规则删完 AUC 若掉超过 1σ，就该回滚。

跑法： python run_03_selection.py
产出： _输出/03_筛选.txt、03_取舍表.csv、03_相关性对.csv、03_折内K曲线.csv、03_最终特征集.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P
import fe_blocks as F

OUT_TXT = os.path.join(P.OUT, '03_筛选.txt')
if os.path.exists(OUT_TXT):
    os.remove(OUT_TXT)
sys.stdout = P.tee(OUT_TXT)

MISS_THR = 0.60
DOMINANT_THR = 0.98
CORR_THR = 0.95

# 哨兵 / 缺失标记列：**稀疏是它的本职工作，不是缺点**，任何"近常量"规则都不许动它。
# 参考公开信贷数据的经验：DAYS_EMPLOYED_ANOM 只有 1.6% 为 1，若按近常量删掉，
# "这个值是假的"这条信息就彻底消失，模型会把回填值当成真值。
SENTINEL_KEEP = {'年龄异常'}

print('=' * 78)
print('特征筛选｜四道闸门 + 折内 vs 全量对照')
print('=' * 78)

df, _, _ = P.load_batch('train')
y = P.make_label(df)

# ---- 候选池 = B0 + 全部新造特征（FE8 不进池：它是用来证明单调不变性的，不是候选）
pool = {}
for name, fn in F.BATCHES.items():
    if name == 'FE8 单调变换(证伪)':
        continue
    pool.update(fn(df))
bins, edges_map = F.fe5_bins(df, fit=True)
pool.update(bins)
for k, v in pool.items():
    df[k] = np.asarray(v, dtype=float)

ALL = P.B0 + list(pool)
print(f'候选池 {len(ALL)} 个 = B0 {len(P.B0)} + 新造 {len(pool)}\n')
trace = {c: {'特征': c, '状态': '保留', '删除闸门': '', '理由': ''} for c in ALL}

r_all = P.cv_oof(df[ALL], y, es=True, verbose=False)
SIG = r_all['fold_auc_std']
print(f'全池基线：{len(ALL)} 个特征 AUC {r_all["AUC"]:.4f}（折间 σ {SIG:.4f}）\n')

# ================================================================ G1
print('-' * 78)
print(f'G1｜缺失率 > {MISS_THR:.0%} 删')
print('-' * 78)
miss = df[ALL].isna().mean().sort_values(ascending=False)
print('缺失率 Top 8：')
for c, v in miss.head(8).items():
    print(f'  {c:<24} {v:7.2%}')
g1 = [c for c in ALL if miss[c] > MISS_THR]
for c in g1:
    trace[c].update({'状态': '删除', '删除闸门': 'G1 缺失率',
                     '理由': f'缺失 {miss[c]:.1%} > {MISS_THR:.0%}'})
print(f'\n删除 {len(g1)} 个：{g1 if g1 else "（无）"}')
print('说明：原始 30 列**没有任何缺失**，缺失只出现在"分母为 0 的比率"上。'
      '\n      最高一列也远低于 60%，所以这道闸门在本项目空转——但流程必须留着，'
      '\n      换数据源时它是第一道拦截线。')

# ================================================================ G2
print('\n' + '-' * 78)
print(f'G2｜近常量（单值占比 > {DOMINANT_THR:.0%}）删')
print('-' * 78)
dom = df[ALL].apply(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0])
g2 = []
for c in ALL:
    if c in g1 or c in SENTINEL_KEEP:
        continue
    if dom[c] > DOMINANT_THR:
        g2.append(c)
        trace[c].update({'状态': '删除', '删除闸门': 'G2 近常量',
                         '理由': f'主取值占 {dom[c]:.2%}，方差近 0'})
        print(f'  {c:<24} 主取值占 {dom[c]:7.2%} ← 删')
print(f'删除 {len(g2)} 个')
for c in ALL:
    if c in SENTINEL_KEEP:
        print(f'  豁免 {c}：哨兵标记（0 岁 / 1–15 岁 = 1，占 {1-dom[c]:.2%}），'
              '\n        近常量正是它的设计。删掉等于让模型把回填的 36 岁当成真实年龄。')

alive12 = [c for c in ALL if c not in g1 + g2]
r_g2 = P.cv_oof(df[alive12], y, es=True, verbose=False)
print(f'\n代价实测：{len(ALL)} 个 AUC {r_all["AUC"]:.4f} → {len(alive12)} 个 AUC {r_g2["AUC"]:.4f}'
      f'（Δ {r_g2["AUC"]-r_all["AUC"]:+.4f}，删掉 {len(g1)+len(g2)} 个的总代价）')
print('若这个 Δ 小于 −1σ，说明规则删错了东西，要回滚。')

# ================================================================ G3
print('\n' + '-' * 78)
print(f'G3｜相关性去冗余（|r| > {CORR_THR}）')
print('-' * 78)
alive = alive12
corr = df[alive].corr().abs()
pairs = []
for i, a in enumerate(alive):
    for b in alive[i + 1:]:
        if corr.loc[a, b] > CORR_THR:
            pairs.append((a, b, float(corr.loc[a, b])))
pairs.sort(key=lambda t: -t[2])
print(f'|r| > {CORR_THR} 的对：{len(pairs)} 组')

gain = dict(zip(alive, xgb.XGBClassifier(**P.XGB_PARAMS)
                .fit(df[alive].values.astype(np.float64), y)
                .feature_importances_.astype(float)))

# 保留规则（三档，按优先级）：
#   ① |r| > 0.999 —— 两者是精确线性等价（如 APP广度 = 7 − APP零用量），留**原始字段**，
#      因为派生可以随时从原始重建，反过来不行，而且原始字段更可解释；
#   ② 派生 gain > 原始 gain × 1.5 —— 派生确实提供了原始拿不到的分辨率，留派生；
#   ③ 其余情况 —— 留 gain 高的。
FF_PREFIX = ('APP零用量', 'APP广度')
PRIMITIVE = set(P.B0)


def _pick(a, b, r):
    if r > 0.999:
        if a in PRIMITIVE and b not in PRIMITIVE:
            return a, b
        if b in PRIMITIVE and a not in PRIMITIVE:
            return b, a
        return (a, b) if gain[a] >= gain[b] else (b, a)
    if (a in PRIMITIVE) != (b in PRIMITIVE):
        prim, deriv = (a, b) if a in PRIMITIVE else (b, a)
        return (deriv, prim) if gain[deriv] > 1.5 * gain[prim] else (prim, deriv)
    return (a, b) if gain[a] >= gain[b] else (b, a)


g3 = set()
for a, b, r in pairs:
    keep, drop = _pick(a, b, r)
    if drop in g3:
        continue
    g3.add(drop)
    rule = ('精确等价 → 留原始' if r > 0.999
            else ('派生未达 1.5× → 留原始'
                  if keep in PRIMITIVE and drop not in PRIMITIVE
                  else ('派生 >1.5× → 留派生' if drop in PRIMITIVE
                        else '留重要性高的')))
    trace[drop].update({'状态': '删除', '删除闸门': 'G3 相关性',
                        '理由': f'与 {keep} 的 r={r:.3f}（{rule}），保留 {keep}'})
    print(f'  {a:<20} ↔ {b:<20} r={r:.4f}  → 留 {keep}（gain {gain[keep]:.4f}），'
          f'删 {drop}（gain {gain[drop]:.4f}）  [{rule}]')
print(f'删除 {len(g3)} 个')
print('依据：树模型对共线性在**精度**上稳健（"collinearity does not degrade the accuracy of'
      '\n      tree ensembles, it merely distributes variable importance among correlated'
      '\n      predictors"），但共线特征过多会稀释基模型多样性、让重要性排序不可解释。'
      '\n      所以删它的理由是"可解释"，不是"提分"——这一点必须说清楚。')

alive2 = [c for c in alive if c not in g3]
r_g3 = P.cv_oof(df[alive2], y, es=True, verbose=False)
print(f'\n代价实测：{len(alive)} 个 AUC {r_g2["AUC"]:.4f} → {len(alive2)} 个 AUC {r_g3["AUC"]:.4f}'
      f'（Δ {r_g3["AUC"]-r_g2["AUC"]:+.4f}）')

# ================================================================ G4 折内
print('\n' + '-' * 78)
print('G4｜折内重要性筛选（每折只用训练段算 gain 排序）')
print('-' * 78)
print(f'进入 G4：{len(alive2)} 个')
KS = sorted({5, 8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 32, 36, 40, len(alive2)})
KS = [k for k in KS if k <= len(alive2)]
skf = StratifiedKFold(P.N_FOLDS, shuffle=True, random_state=P.SEED)
Xall = df[alive2].values.astype(np.float64)
# 贪心去冗余要靠相关矩阵。相关系数只用特征分布、不用标签，全训练批算一次即可。
_corr2 = df[alive2].corr().abs()
REDUNDANT_THR = 0.90

k_curves = {k: [] for k in KS}
picked = {k: [] for k in KS}
KMAX = max(KS)
for fi, (tr, va) in enumerate(skf.split(Xall, y)):
    tr2, esi = train_test_split(tr, test_size=P.ES_FRAC, stratify=y[tr], random_state=P.SEED)
    ms = xgb.XGBClassifier(**P.XGB_PARAMS, early_stopping_rounds=50)
    ms.fit(Xall[tr2], y[tr2], eval_set=[(Xall[esi], y[esi])], verbose=False)
    # 关键：top-K 不是"按 gain 取前 K 个"，而是**带去冗余约束的贪心**。
    # 纯按 gain 排会选出 4 个分箱 + 1 个副本，因为它们彼此高度共线、各自都"看起来重要"。
    order = [alive2[i] for i in np.argsort(-ms.feature_importances_)]
    red = []
    for c in order:
        if all(_corr2.loc[c, s] <= REDUNDANT_THR for s in red):
            red.append(c)
        if len(red) >= KMAX:
            break
    rank = red
    for k in KS:
        sel = rank[:k]
        picked[k].append(tuple(sel))
        sub = [alive2.index(c) for c in sel]
        mdl = xgb.XGBClassifier(**P.XGB_PARAMS, early_stopping_rounds=50)
        mdl.fit(Xall[tr2][:, sub], y[tr2], eval_set=[(Xall[esi][:, sub], y[esi])], verbose=False)
        k_curves[k].append(roc_auc_score(y[va], mdl.predict_proba(Xall[va][:, sub])[:, 1]))
    print(f'  折 {fi+1}：去冗余后 top1 = {rank[0]}，可用 {len(red)} 个')

curve = pd.DataFrame([{'K': k, 'AUC均值': round(float(np.mean(v)), 4),
                       '折间σ': round(float(np.std(v)), 4),
                       '稳定度': round(float(np.mean(
                           [len(set(p) & set(picked[k][0])) / k for p in picked[k]])), 3)}
                      for k, v in k_curves.items()]).sort_values('K').reset_index(drop=True)
print('\n折内 top-K 曲线（同一 5 折上的 OOF）')
print(curve.to_string(index=False))

full_k = len(alive2)
best_row = curve.loc[curve['AUC均值'].idxmax()]
best_k, best_auc = int(best_row['K']), float(best_row['AUC均值'])
sd = float(curve[curve['K'] == full_k]['折间σ'].iloc[0])
# one-SE 规则里的 "SE" 是**估计量的标准误**，不是折间标准差。
# 折间 σ 衡量"单折之间的差异"，而我们比较的是 5 折平均的 OOF AUC，
# 它的标准误是 σ/√5。用 σ 当 SE 会把容差放大 √5 倍（0.0048 vs 0.0021），
# 结果是 K* 被压到 12 个、AUC 白掉 0.005——这不是"简化"，是砍过头。
SE = sd / np.sqrt(P.N_FOLDS)
K_STAR = int(curve[curve['AUC均值'] >= best_auc - SE]['K'].min())
K_STRICT = int(curve[curve['AUC均值'] >= best_auc - sd]['K'].min())
print(f'\n最优 K={best_k}（AUC {best_auc:.4f}）；折间 σ={sd:.4f} → 均值的标准误 SE={SE:.4f}')
print(f'标准 one-SE 规则：AUC ≥ {best_auc:.4f} − {SE:.4f} = {best_auc-SE:.4f} 的最小 K → **K* = {K_STAR}**')
print(f'（若错用 σ 当 SE，会得到 K={K_STRICT}，AUC 要白掉 '
      f'{best_auc - float(curve.loc[curve["K"]==K_STRICT, "AUC均值"].iloc[0]):.4f}——这是常见误用）')
print(f'用 {K_STAR}/{full_k} 个特征（缩 {(1-K_STAR/full_k)*100:.0f}%）'
      f'换 {best_auc - float(curve.loc[curve["K"]==K_STAR, "AUC均值"].iloc[0]):.4f} 的 AUC。')

from collections import Counter
cnt = Counter()
for p in picked[K_STAR]:
    cnt.update(p)
stab = sum(1 for c, n in cnt.items() if n == len(picked[K_STAR]))
print(f'\n跨折稳定性：{stab}/{K_STAR} 个特征在 5 折里全部被选中（{stab/K_STAR:.0%}）')
low = [f'{c}({n}/5)' for c, n in cnt.most_common() if n < len(picked[K_STAR])]
print('  未满 5 折的：', low or '无')

# ================================================================ 折内 vs 全量
print('\n' + '-' * 78)
print('折内筛选 vs 全量筛选（同一 5 折上的对照）')
print('-' * 78)
_m_full = xgb.XGBClassifier(**P.XGB_PARAMS).fit(Xall, y)
order_full = [alive2[i] for i in np.argsort(-_m_full.feature_importances_)]
sel_full = []
for c in order_full:                       # 全量版本同样带去冗余，否则两边不可比
    if all(_corr2.loc[c, s] <= REDUNDANT_THR for s in sel_full):
        sel_full.append(c)
    if len(sel_full) >= K_STAR:
        break
rank_full = order_full
r_full = P.cv_oof(df[sel_full], y, es=True, verbose=False)
auc_at_k = float(curve.loc[curve['K'] == K_STAR, 'AUC均值'].iloc[0])
print(f'折内筛选（每折各自选 {K_STAR} 个）：      AUC {auc_at_k:.4f}')
print(f'全量筛选（全批排一次、固定 {K_STAR} 个）：AUC {r_full["AUC"]:.4f}')
print(f'不筛选（全 {full_k} 个）：              AUC {r_g3["AUC"]:.4f}')
print(f'\n两者差 {r_full["AUC"]-auc_at_k:+.4f}。**这不是"选择偏差"，别误读**：')
print('  折内版本每折用自己的 top-K，相当于「5 个选特征方案取平均」；'
      '\n  全量版本是固定子集，在部分折上本就不是最优。'
      '\n真正的选择偏差得拿**独立测试集**当真值才能量化，见 run_04。')
print('为什么本项目偏差注定不大（远不到 Ambroise 那篇的 +0.36）：'
      '\n  ① 候选只有几十个、样本 4.99 万，p≪n，偶然相关本来就少；'
      '\n  ② 各特征增量都在 0.003 量级，选与不选影响有限。'
      '\n  但流程仍必须折内——2000 个候选 × 62 个样本的场景，同一个错误会放大百倍。')

# ================================================================ L1
print('\n' + '-' * 78)
print('L1（Lasso 逻辑回归）—— 演示"标准化该用在哪"，以及树与线性的分野')
print('-' * 78)
print('注意：L1 不接受 NaN（sklearn：LogisticRegression does not accept missing values'
      '\n      encoded as NaN natively）。所以线性模型必须**先填补**：'
      '\n      这里用训练折的中位数填，折内 fit、折内 transform，同样不碰验证折。')
for C_ in (0.3, 1.0, 3.0):
    nz, aucs = [], []
    try:
        for tr, va in skf.split(Xall, y):
            med = np.nanmedian(Xall[tr], axis=0)
            Xtr = np.where(np.isnan(Xall[tr]), med, Xall[tr])
            Xva = np.where(np.isnan(Xall[va]), med, Xall[va])
            sc = StandardScaler().fit(Xtr)             # 折内 fit，绝不看验证折
            lr = LogisticRegression(penalty='l1', solver='liblinear', C=C_, max_iter=3000,
                                    random_state=P.SEED)
            lr.fit(sc.transform(Xtr), y[tr])
            nz.append(int((np.abs(lr.coef_[0]) > 1e-6).sum()))
            aucs.append(roc_auc_score(y[va], lr.predict_proba(sc.transform(Xva))[:, 1]))
        print(f'  C={C_:4.1f}  非零系数 {np.mean(nz):5.1f}/{full_k}  '
              f'L1 自身 AUC {np.mean(aucs):.4f}（线性模型，比树低正常）')
    except Exception as e:
        print(f'  C={C_:4.1f}  失败：{type(e).__name__}: {e}  ← 跳过')
print('要点：'
      '\n  · L1 需要两件 XGBoost 完全不需要的东西——**填补 + 标准化**。'
      '\n    这正好说明"要不要标准化"取决于模型，不是流程里必须有的一步。'
      '\n  · L1 的标准化器只在训练折上 fit。若在全量上 fit，虽不致命，但没理由这么做。'
      '\n  · L1 非零系数个数可以直接告诉我们"线性视角下几个特征就够"；'
      '\n    与 G4 的 K* 对照，如果两者接近，说明本项目的信号确实是稀疏的。')

# ================================================================ 落盘
tr_df = pd.DataFrame(list(trace.values()))
tr_df['最终入模'] = tr_df['特征'].isin(sel_full)
tr_df.to_csv(os.path.join(P.OUT, '03_取舍表.csv'), index=False, encoding='utf-8-sig')
if pairs:
    pd.DataFrame(pairs, columns=['特征A', '特征B', 'r']).to_csv(
        os.path.join(P.OUT, '03_相关性对.csv'), index=False, encoding='utf-8-sig')
curve.to_csv(os.path.join(P.OUT, '03_折内K曲线.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame({'特征': sel_full, '全量gain排名': [rank_full.index(c) + 1 for c in sel_full]}
             ).to_csv(os.path.join(P.OUT, '03_最终特征集.csv'), index=False, encoding='utf-8-sig')

print('\n' + '=' * 78)
print(f'最终特征集：{len(sel_full)} 个（候选 {len(ALL)} → 缩 {100*(1-len(sel_full)/len(ALL)):.0f}%）')
print('=' * 78)
print('\n'.join(f'  {i+1:2d}. {c}' for i, c in enumerate(sel_full)))
print('\n已保存 03_取舍表.csv / 03_相关性对.csv / 03_折内K曲线.csv / 03_最终特征集.csv')
