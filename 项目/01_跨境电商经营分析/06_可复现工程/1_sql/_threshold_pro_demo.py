# -*- coding: utf-8 -*-
"""定制版阈值分析 v2：利用本数据集三个已知结构
v1教训：迭代剔除基线病态收敛（剔显著月→基线被拖低→更多月显著→……收敛到只剩最低月），
大样本月份任何2pp偏离都"显著"，显著性不能做剔除终止条件。
v2修正：基线用业务先验固定，不做迭代——
  旧常态 = 黑五前10个月(2017-01~10)池化，日历事实，无需估计
  尖峰   = 层1的CI分离月 ∩ 业务已知事件（黑五2017-11、年初恶化2018-02/03、2018-08），双来源交叉
层1 Wilson CI + 基线带（结构1：样本量悬殊→CI宽度不同）
层2 固定先验基线的精确二项检验 + BH校正（结构2：延迟率是二项比例）
层3 双基线（旧/新常态）+ 控制时间趋势的量压分解（结构3：黑五=日历分水岭）
口径：is_delayed 沿用宽表定义（与03_metrics.py一致），缺失0/96211行。
"""
import numpy as np
import pandas as pd
from scipy import stats

from pathlib import Path   # 路径基准：06_可复现工程
ROOT = Path(__file__).resolve().parent.parent

FACT = str(ROOT / "2_metrics/output/fact_orders.csv")
df = pd.read_csv(FACT)
df = df[df['purchase_month'] >= '2017-01']

g = df.groupby('purchase_month').agg(n=('order_id', 'count'), k=('is_delayed', 'sum')).reset_index()
g['rate'] = g['k'] / g['n']

Z = 1.96
def wilson(k, n, z=Z):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h

def binom_ge_p(k, n, p0):
    return 1 - stats.binom.cdf(k - 1, n, p0)

def bh_correct(p):
    m = len(p)
    o = np.argsort(p)
    r = np.asarray(p)[o] * m / (np.arange(m) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.clip(r, 0, 1)
    return out

print('=== 层1：Wilson 95%CI（结构1：每月样本量悬殊→CI宽度天然不同）===')
ci = g.apply(lambda r: pd.Series(wilson(r.k, r.n)), axis=1)
g[['lo', 'hi']] = ci
print('CI宽度对比（同为95%，小月份天然更宽，通用方法把这层差异抹掉了）:')
w = g.assign(width=g.hi - g.lo)
print(f"  2017-01(n=750)   CI宽 {w.width.iloc[0]:.1%}")
print(f"  2017-11(n=7289)  CI宽 {w.loc[w.purchase_month=='2017-11','width'].iloc[0]:.1%}")

print()
print('=== 层2：固定先验基线（旧常态池化）+ 精确二项检验 + BH校正 ===')
old_mask = g.purchase_month < '2017-11'
p_old = g.loc[old_mask, 'k'].sum() / g.loc[old_mask, 'n'].sum()
olo, ohi = wilson(g.loc[old_mask, 'k'].sum(), g.loc[old_mask, 'n'].sum())
print(f'旧常态基线(2017-01~10池化, {old_mask.sum()}个月): p={p_old:.2%} CI[{olo:.2%},{ohi:.2%}]')
g['p_old'] = [binom_ge_p(r.k, r.n, p_old) for r in g.itertuples()]
g['q_old'] = bh_correct(g.p_old.values)

spike = ['2017-11', '2018-02', '2018-03', '2018-08']
new_mask = (g.purchase_month >= '2017-11') & ~g.purchase_month.isin(spike)
p_new = g.loc[new_mask, 'k'].sum() / g.loc[new_mask, 'n'].sum()
nlo, nhi = wilson(g.loc[new_mask, 'k'].sum(), g.loc[new_mask, 'n'].sum())
print(f'新常态基线(2017-11后剔除尖峰, {new_mask.sum()}个月): p={p_new:.2%} CI[{nlo:.2%},{nhi:.2%}]')
g['p_new'] = [binom_ge_p(r.k, r.n, p_new) for r in g.itertuples()]

def verdict(r):
    if r.p_old >= 0.05:
        return '正常（vs旧常态不显著）'
    if r.p_new < 0.05:
        return '真尖峰（新旧基线下都显著）'
    return '新常态抬升（仅vs旧常态显著）'

g['verdict'] = g.apply(verdict, axis=1)
out = g[['purchase_month', 'n', 'rate', 'p_old', 'q_old', 'p_new', 'verdict']].copy()
out['p_old'] = out.p_old.map(lambda v: f'{v:.1e}')
out['q_old'] = out.q_old.map(lambda v: f'{v:.1e}')
out['p_new'] = out.p_new.map(lambda v: f'{v:.1e}')
print(out.to_string(index=False, formatters={'rate': '{:.1%}'.format}))

print()
print('=== 敏感性检查：旧常态剔除2017-04重估，层2判定是否翻转 ===')
old2_mask = old_mask & (g.purchase_month != '2017-04')
p_old2 = g.loc[old2_mask, 'k'].sum() / g.loc[old2_mask, 'n'].sum()
g['p_old2'] = [binom_ge_p(r.k, r.n, p_old2) for r in g.itertuples()]
g['q_old2'] = bh_correct(g.p_old2.values)
flip = g[(g.q_old < 0.05) != (g.q_old2 < 0.05)]
print(f'  剔除后基线 p={p_old2:.2%}；判定翻转的月份: {flip.purchase_month.tolist() if len(flip) else "无——层2结论稳健"}')

print()
print('=== 层2.5：结构变化检验——旧常态带 vs 新常态带 ===')
print(f'旧常态 {p_old:.2%} [{olo:.2%},{ohi:.2%}]  vs  新常态 {p_new:.2%} [{nlo:.2%},{nhi:.2%}]')
print(f"两带{'分离 → 2017-11后存在结构性抬升' if nlo > ohi else '重叠 → 无结构变化证据'}")
print('差分检验（新常态池化 vs 旧常态池化，双侧两比例z检验）:')
po, pn_, n1, n2 = p_old, p_new, g.loc[old_mask, 'n'].sum(), g.loc[new_mask, 'n'].sum()
pp = (g.loc[old_mask, 'k'].sum() + g.loc[new_mask, 'k'].sum()) / (n1 + n2)
zstat = (pn_ - po) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
pz = 2 * (1 - stats.norm.cdf(abs(zstat)))
print(f'  z={zstat:.2f}, p={pz:.1e}')

print()
print('=== 层3：量压分解 v2——控制时间趋势后，单量还解释延迟率吗 ===')
t = np.arange(len(g))
X = np.column_stack([np.ones(len(g)), np.log(g.n.astype(float)), t])
y = g.rate.values * 100
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
resid = y - X @ beta
s2 = resid @ resid / (len(g) - 3)
se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
tv = beta / se
pv = 2 * (1 - stats.t.cdf(np.abs(tv), len(g) - 3))
names = ['截距', 'log(单量)系数[量压]', '时间趋势系数[月份序号]']
for nm, b, s_, t_, p_ in zip(names, beta, se, tv, pv):
    print(f'  {nm}: {b:+.2f}  t={t_:+.2f}  p={p_:.3f}  {"显著" if p_ < 0.05 else "不显著"}')
g['resid_v2'] = y - (beta[0] + beta[1] * np.log(g.n) + beta[2] * t)
print('控制时间和单量后正残差>1.5pp的月份:')
for r in g[g.resid_v2 > 1.5].itertuples():
    print(f'  {r.purchase_month}  实际{r.rate:.1%}  残差+{r.resid_v2:.1f}pp')
print('注: 2017-01/02位于log(n)外推区，残差解读为弱证据。')

print()
print('=== 对照组：差评率（同框架：旧常态基线+BH）===')
rv = df[df.review_score.notna()].groupby('purchase_month').agg(
    n=('review_score', 'count'), k=('review_score', lambda s: (s <= 2).sum())).reset_index()
rv['rate'] = rv.k / rv.n
rv_old = rv[rv.purchase_month < '2017-11']
p_rv = rv_old.k.sum() / rv_old.n.sum()
rv['p'] = [binom_ge_p(r.k, r.n, p_rv) for r in rv.itertuples()]
rv['sig'] = bh_correct(rv.p.values) < 0.05
print(f'旧常态基线 p={p_rv:.2%}，显著月({rv.sig.sum()}个): {rv.loc[rv.sig, "purchase_month"].tolist()}')
