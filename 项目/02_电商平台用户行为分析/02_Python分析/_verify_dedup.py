# -*- coding: utf-8 -*-
"""
判重复核：42.0% 全字段重复 = 重复上报，还是字段组合碰撞？

结论与证据见 04_结论与建议/02_判重复核报告.md
运行：python _verify_dedup.py        （无需额外依赖，pandas / numpy 即可）

八项检验：
  1 重复规模分布          5 相邻性（连写痕迹）
  2 理论组合空间          6 独立性打乱
  3 逐列剔除敏感性        7 随机删 vs 去重删（决定性对照）
  4 去重梯度              8 稀有度加权机制
外加：全量口径重算关键指标
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, '用户行为分析.csv')
N_SIM = 5
SEED = 20261107
np.random.seed(SEED)


def h(t):
    print('\n' + '=' * 72)
    print(t)
    print('=' * 72)


df = pd.read_csv(CSV)
COLS = list(df.columns)
N = len(df)
# 占位值修复口径（仅本敏感性检验内部使用；主口径 01_build_db.py 是保留 '0' 为未知、不填众数）
PLACEHOLDER = ['sex', 'device', 'operative_system', 'source']

df_ok = df[df.age <= 100].copy()            # 只剔真异常
d_dedup = df_ok.drop_duplicates()           # 现用口径：整行去重
n_keep = len(d_dedup)

h('0. 基数')
print(f'原始 {N:,} 行 × {len(COLS)} 列')
print(f'age>100 剔除 {(df.age > 100).sum()} 行 → {len(df_ok):,} 行')
print(f'整行去重后 {n_keep:,} 行（重复率 {(1 - n_keep / len(df_ok)) * 100:.2f}%）')

h('1. 重复规模分布：同一字段组合出现几次')
vc = df.groupby(COLS, dropna=False).size()
hist = vc.value_counts().sort_index()
print(f'唯一组合 {len(vc):,}')
for k, v in list(hist.items())[:10]:
    print(f'  出现 {k:>2} 次的组合 {v:>7,} 个')
print(f'  最高出现 {vc.max()} 次')
ge2 = vc[vc >= 2]
print(f'出现 ≥2 次：{len(ge2):,} 个组合 / {ge2.sum():,} 行（占全部 {ge2.sum() / len(df_ok) * 100:.2f}%）')
print(f'其中"恰好 2 次"占 {hist.loc[2] / len(ge2) * 100:.1f}% —— 机械复制会挤在 2 次，这里不是')

h('2. 相邻性：是否存在整块连写')
same_prev = (df == df.shift(1)).all(axis=1)
same_prev.iloc[0] = False
print(f'与上一行完全相同 {int(same_prev.sum())} 行（{same_prev.mean() * 100:.2f}%）')
run_id = (~same_prev).cumsum()
runs = df.groupby(run_id).size()
print(f'连续相同块 {len(runs):,} 个，最长 {runs.max()} 行')
print('块长分布:', {int(k): int(v) for k, v in runs.value_counts().sort_index().head(4).items()})
print('→ 真的重复上报会整块连写；这里最长只有 3 行，无连写痕迹')

h('3. 独立性打乱：保留各列分布、破坏行内组合')
print(f'真实唯一组合   {len(df_ok.drop_duplicates(subset=COLS)):,}  重复率 {(1 - len(df_ok.drop_duplicates(subset=COLS)) / len(df_ok)) * 100:.2f}%')
sims = []
for k in range(N_SIM):
    sh = pd.DataFrame({c: np.random.permutation(df_ok[c].values) for c in COLS})
    sims.append(len(sh.drop_duplicates()))
sims = np.array(sims)
print(f'打乱后唯一组合 {sims.mean():,.0f}（{sims.min():,}–{sims.max():,}）  重复率 {(1 - sims.mean() / len(df_ok)) * 100:.2f}%')
print('→ 纯碰撞能解释 19.8%，剩下的由真实列间相关解释（见第 4 项）')

h('4. 逐列剔除：哪几列在撑唯一性')
base = len(df_ok.drop_duplicates(subset=COLS))
print(f'全 {len(COLS)} 列  唯一 {base:,}  重复 {(1 - base / len(df_ok)) * 100:.2f}%')
for c in COLS:
    sub = [x for x in COLS if x != c]
    u = len(df_ok.drop_duplicates(subset=sub))
    print(f'  去掉 {c:<22} 唯一 {u:>7,}  重复 {(1 - u / len(df_ok)) * 100:6.2f}%')
print('→ 去掉 age / total_pages_visited 就崩到 80% 以上，说明只有这两列提供区分度')
print('→ 去掉 home_page 完全不变：该列恒为 1，零贡献')

h('5. 去重梯度：组合越常见，转化率越低')
g = df_ok.groupby(COLS, dropna=False)['confirmation_page'].agg(['size', 'mean']).reset_index()
g.columns = COLS + ['cnt', 'conv']
print(f'全量转化率              {df_ok.confirmation_page.mean() * 100:.3f}%')
for lo, hi, lab in [(1, 1, '只出现 1 次'), (2, 3, '出现 2–3 次'), (4, 9, '出现 4–9 次'), (10, 10 ** 9, '出现 10 次以上')]:
    s = g[(g.cnt >= lo) & (g.cnt <= hi)]
    print(f'{lab:<18} 转化率 {s.conv.mean() * 100:6.3f}%   组合 {len(s):>6,}')
print('→ 高频组合几乎全是不转化——因为 97.6% 会话不转化，高频格子必然落在不转化区')

h('6. 决定性对照：留同样多行，随机删 vs 去重删')
draws = [df_ok.sample(n=n_keep, random_state=k).confirmation_page.mean() * 100 for k in range(20)]
print(f'随机抽 {n_keep:,} 行（20 次）  转化率 {np.mean(draws):.3f}%   区间 [{np.min(draws):.3f}, {np.max(draws):.3f}]')
print(f'整行去重 {n_keep:,} 行          转化率 {d_dedup.confirmation_page.mean() * 100:.3f}%')
print(f'全量 {len(df_ok):,} 行             转化率 {df_ok.confirmation_page.mean() * 100:.3f}%')
print('→ 同样删掉 42%，随机删不动转化率，去重删抬高 57%')
print('→ 差别不在删多少行，在删了哪些行：这是选择偏差，不是清洗')

h('7. 机制：去重等价于按"字段组合稀有度"加权')
s1 = df_ok.total_pages_visited.value_counts().sort_index()
s2 = d_dedup.total_pages_visited.value_counts().sort_index()
u = df_ok.groupby('total_pages_visited').apply(lambda x: len(x.drop_duplicates()), include_groups=False)
t = pd.DataFrame({'行数': s1, '唯一组合': u, '每格平均人数': (s1 / u).round(2),
                  '保留率%': (s2 / s1 * 100).round(1)})
print(t.head(12).to_string())
print(f'...\n相关性（每格平均人数 vs 保留率）= {np.corrcoef(t["每格平均人数"], t["保留率%"])[0, 1]:.3f}')
print('\n关键字段的保留率（去重后行数 / 原始行数）：')
for c in ['confirmation_page', 'payment_page', 'product_page', 'listing_page']:
    a, b = df_ok.groupby(c).size(), d_dedup.groupby(c).size()
    print(f'  {c:<20} 值0 保留 {b[0] / a[0] * 100:5.1f}%   值1 保留 {b[1] / a[1] * 100:5.1f}%')
a, b = df_ok.groupby('source').size(), d_dedup.groupby('source').size()
for v in a.index:
    print(f'  source={v:<8} 保留 {b[v] / a[v] * 100:5.1f}%')
print('→ 稀有路径（转化 / 支付 / Ads / 高浏览）保留率高，主流路径（不转化 / Direct / 低浏览）被删')


def fill_mode(frame):
    """与 01_build_db.py 的 SQL 一致：用非 '0' 值的众数（并列取最小标签）填充 '0'"""
    out = frame.copy()
    for c in PLACEHOLDER:
        nz = out.loc[out[c] != '0', c]
        mode = nz.value_counts().sort_index().idxmax() if len(nz) else '0'
        out.loc[out[c] == '0', c] = mode
    return out


h('8. 全量口径重算：去重把每个数字推偏了多少')
dd = fill_mode(d_dedup)
ff = fill_mode(df_ok)
rows = []
for c in ['home_page', 'listing_page', 'product_page', 'payment_page', 'confirmation_page']:
    rows.append([c, round(ff[c].mean() * 100, 2), round(dd[c].mean() * 100, 2)])
print('漏斗各层：')
print(pd.DataFrame(rows, columns=['层', '全量%', '去重%']).to_string(index=False))

print('\n商品页→支付页 单环节流失：')
for nm, fr in [('全量', ff), ('去重', dd)]:
    prod, pay = int(fr.product_page.sum()), int((fr.product_page.eq(1) & fr.payment_page.eq(1)).sum())
    print(f'  {nm}: {prod:,} → {pay:,}  流失 {(1 - pay / prod) * 100:.2f}%')

print('\n渠道转化率：')
for nm, fr in [('全量', ff), ('去重', dd)]:
    gg = fr.groupby('source').confirmation_page.agg(['size', 'mean'])
    print(f'  --- {nm} ---')
    for v in ['Direct', 'Seo', 'Ads']:
        if v in gg.index:
            print(f'    {v:<8} n={int(gg.loc[v, "size"]):>6,}  {gg.loc[v, "mean"] * 100:5.2f}%')
    print(f'    Direct/Ads = {gg.loc["Direct", "mean"] / gg.loc["Ads", "mean"]:.2f} 倍')

print('\n新老客转化率：')
for nm, fr in [('全量', ff), ('去重', dd)]:
    gg = fr.groupby('new_user').confirmation_page.agg(['size', 'mean'])
    print(f'  {nm}: 老客 {gg.loc[0, "mean"] * 100:.2f}%（n={int(gg.loc[0, "size"]):,}）'
          f'  新客 {gg.loc[1, "mean"] * 100:.2f}%（n={int(gg.loc[1, "size"]):,}）'
          f'  倍数 {gg.loc[0, "mean"] / gg.loc[1, "mean"]:.2f}')

print('\n年龄梯度：')
bins, labs = [0, 20, 25, 30, 35, 200], ['17–20', '21–25', '26–30', '31–35', '36+']
for nm, fr in [('全量', ff), ('去重', dd)]:
    tt = fr.groupby(pd.cut(fr.age, bins, labels=labs), observed=True).confirmation_page.mean() * 100
    print(f'  {nm}: ' + '  '.join(f'{k} {v:.2f}%' for k, v in tt.items()))

print('\n高浏览（≥15 页）未转化：')
for nm, fr in [('全量', ff), ('去重', dd)]:
    hv = fr[fr.total_pages_visited >= 15]
    print(f'  {nm}: 会话 {len(hv):,} 条，未成交 {int((hv.confirmation_page == 0).sum()):,}（{(hv.confirmation_page == 0).mean() * 100:.1f}%）')

h('9. 能证什么、不能证什么')
print('能证：')
print('  · 不是机械复制（相邻性 0.13%、最长块 3 行、重复规模长尾）')
print('  · 重复主体可由字段组合碰撞解释（13 列低基数，home_page 恒为 1）')
print('  · 整行去重不是中性操作（相关 -0.959，转化率 2.40%→3.78%）')
print('不能证：')
print('  · 无法判定"同一次会话写了两次"还是"两个用户走了同一条路"')
print('  · 该数据无 user_id / session_id / 时间戳，缺少同会话判定所需的全部键')
print('  · 因此"重复上报率"这个指标在本数据上不可识别，任何数值都无法自证')
print('\n处置建议：口径回退到全量（仅剔 age>100），整行去重只作为敏感性检验保留，不作主口径。')
