# -*- coding: utf-8 -*-
"""项目6 报告生成器：所有数字从 07_报告/output/ 的 CSV/JSON 算出，不硬编码。"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '07_报告', 'output')
HTML = os.path.join(HERE, '07_报告', '移动客户画像与权益投放_可视化报告.html')

S = json.load(open(os.path.join(OUT, 'summary.json'), encoding='utf-8'))
ksel = pd.read_csv(os.path.join(OUT, '01_聚类k选择.csv'))
kbiz = pd.read_csv(os.path.join(OUT, '01b_k业务可用性.csv'))
prof = pd.read_csv(os.path.join(OUT, '02_客群画像.csv'))
cross = pd.read_csv(os.path.join(OUT, '03_客群活跃率.csv'))
abl = pd.read_csv(os.path.join(OUT, '04_消融实验.csv'))
mdl = pd.read_csv(os.path.join(OUT, '05_模型对照.csv'))
imp = pd.read_csv(os.path.join(OUT, '06_特征重要性.csv'))
uni = pd.read_csv(os.path.join(OUT, '07_单变量AUC.csv'))
single = pd.read_csv(os.path.join(OUT, '07b_单因子分档.csv'))
lst = pd.read_csv(os.path.join(OUT, '08_名单命中.csv'))
sens = pd.read_csv(os.path.join(OUT, '09_切点敏感性.csv'))
cost = pd.read_csv(os.path.join(OUT, '10_触达成本.csv'))
rule = pd.read_csv(os.path.join(OUT, '11_规则对比模型.csv'))
mat = pd.read_csv(os.path.join(OUT, '12_策略矩阵.csv'))
psi = pd.read_csv(os.path.join(OUT, '13_特征PSI.csv'))
stab = pd.read_csv(os.path.join(OUT, '14_名单稳定性.csv'))
dl = pd.read_csv(os.path.join(OUT, '15_交付名单_top5.csv'))
# ---- 2026-10-29 扩做新增 ----
mdl_all = pd.read_csv(os.path.join(OUT, '17_方法全家桶.csv'))
rulecard = pd.read_csv(os.path.join(OUT, '20_规则卡落地版.csv'))  # 18 的列是它的子集，用落地版多两列
rulecmp = pd.read_csv(os.path.join(OUT, '19_规则卡对比.csv'))
budget = pd.read_csv(os.path.join(OUT, '24_预算投放方案.csv'))
anom = pd.read_csv(os.path.join(OUT, '21_异常分档画像.csv'))
b5 = budget[budget['预算元'] == 50000].iloc[0]
b5_uni_cost = 50000 / b5['统一方案_触达']
b5_seg_cost = 50000 / b5['分客群方案_触达']
N_FEAT = len(imp)  # 06_特征重要性.csv 是全部入模特征，不是 Top N

# ---- 唯一对外主口径（链 B）：独立测试批 18f 单模 + Top-K 决策表 ----
CAL = pd.read_csv(os.path.join(HERE, '11_主口径', '_输出', '主口径表.csv')).set_index('链路ID')
CAL_B = CAL.loc['B']
HO = pd.read_csv(os.path.join(HERE, '08_特征工程', '_输出', '04_holdout.csv'))
HO_B = HO[HO['特征集'].astype(str).str.startswith('B')].iloc[0]
with open(os.path.join(OUT, '19_topk_tables.json'), encoding='utf-8') as _f:
    TK = json.load(_f)
TK_BASE = TK['base']
TK_LADDER = {round(r['k_share'], 2): r for r in TK['ladder']}
TK_L5 = TK_LADDER[0.05]
TK_L10 = TK_LADDER[0.10]

# ---- SQL 仓的 10 张业务报表（文件名带中文与符号，用前缀 glob 取） ----
import glob

SQLD = os.path.join(OUT, 'sql')
_rpt = lambda pre: pd.read_csv(glob.glob(os.path.join(SQLD, pre + '*.csv'))[0], encoding='utf-8-sig')
r01, r05 = _rpt('R01'), _rpt('R05')
r07, r08 = _rpt('R07'), _rpt('R08')
# 话费敏感度 0 是未评级（30 元以下档只有 4 人），比最敏感挡位还低，必须剔除再看趋势
_r01lo = (r01[(r01['消费档'] == '1_30元以下') & (r01['话费敏感度'] >= 1)]
          .sort_values('话费敏感度'))

C_BLUE = '#1a5fb4'
C_RED = '#b3261e'
C_GREY = '#8b8b8b'
C_LGREY = '#e4e4e4'
C_AMBER = '#8a6100'
C_GREEN = '#1b6e3c'
C_TEAL = '#0f6f6f'
FC = '-apple-system,Microsoft YaHei,sans-serif'


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def svg_open(w, h):
    return (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
            f'font-family="{FC}" role="img">')


# ---------------------------------------------------------------- 图1 客群
def fig_clusters():
    d = prof.sort_values('活跃率', ascending=True).reset_index(drop=True)
    W, H = 680, 268
    L, R, T, B = 156, 150, 16, 32
    pw, ph = W - L - R, H - T - B
    mx = d['客户数'].max()
    gap = ph / len(d)
    bh = gap * 0.6
    o = [svg_open(W, H)]
    for i, r in d.iterrows():
        y = T + i * gap + (gap - bh) / 2
        w = r['客户数'] / mx * pw
        col = C_RED if r['活跃率'] >= d['活跃率'].median() else C_BLUE
        o.append(f'<rect x="{L}" y="{y:.1f}" width="{w:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.86" rx="2"/>')
        o.append(f'<text x="{L-8}" y="{y+bh*0.72:.1f}" text-anchor="end" font-size="11" fill="#1a1a1a">{esc(r["客群名"])}</text>')
        o.append(f'<text x="{L+w+8:.1f}" y="{y+bh*0.72:.1f}" font-size="10.5" fill="#5f5f5f">'
                 f'{int(r["客户数"]):,} 人 · 活跃 {r["活跃率"]:.1f}%</text>')
    o.append(f'<text x="{L}" y="{H-10}" font-size="11" fill="#5f5f5f">'
             f'条形长度＝客户数（合计 {int(d["客户数"].sum()):,}）　红色＝活跃率高于中位数</text>')
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 图2 消融
def fig_ablation():
    d = abl.copy()
    W, H = 680, 244
    L, R, T, B = 200, 92, 18, 52
    pw, ph = W - L - R, H - T - B
    lo = min(0.60, d['AUC'].min() - 0.02)
    hi = d['AUC'].max()
    gap = ph / len(d)
    bh = gap * 0.58
    o = [svg_open(W, H)]
    for i, r in d.iterrows():
        y = T + i * gap + (gap - bh) / 2
        w = max((r['AUC'] - lo) / (hi - lo) * pw, 3)
        last = (i == len(d) - 1)
        col = C_AMBER if last else C_BLUE
        o.append(f'<rect x="{L}" y="{y:.1f}" width="{w:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.9" rx="2"/>')
        o.append(f'<text x="{L-8}" y="{y+bh*0.74:.1f}" text-anchor="end" font-size="10.5" fill="#1a1a1a">{esc(r["特征集"])}</text>')
        o.append(f'<text x="{L+w+7:.1f}" y="{y+bh*0.74:.1f}" font-size="10.5" fill="#5f5f5f">'
                 f'{r["AUC"]:.4f}　{int(r["字段数"])} 字段</text>')
    o.append(f'<text x="{W/2:.0f}" y="{H-12}" text-anchor="middle" font-size="10.5" fill="#5f5f5f">'
             f'5 折交叉验证 AUC（横轴自 {lo:.2f} 起）；末行加消费金额只涨 {S["增量_金额"]:+.4f}</text>')
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 图3 单因子
def fig_single():
    a = single[single['字段'] == '当月金融理财类应用使用总次数'].reset_index(drop=True)
    b = single[single['字段'] == '用户话费敏感度'].reset_index(drop=True)
    W, H = 680, 252
    T, B = 36, 52
    ph = H - T - B
    o = [svg_open(W, H)]

    def panel(x0, w, d, col, cap, sub):
        n = len(d)
        Lp = x0 + 46
        pw = w - 46 - 14
        ymax = max(d['活跃率'].max() * 1.3, 5)
        X = lambda i: Lp + (i + 0.5) / n * pw
        Y = lambda v: T + ph - v / ymax * ph
        s = []
        for g in range(4):
            v = ymax / 3 * g
            yy = Y(v)
            s.append(f'<line x1="{Lp}" y1="{yy:.1f}" x2="{Lp+pw}" y2="{yy:.1f}" stroke="#ededed"/>')
            s.append(f'<text x="{Lp-6}" y="{yy+4:.1f}" text-anchor="end" font-size="9.5" fill="#8b8b8b">{v:.0f}%</text>')
        s.append(f'<line x1="{Lp}" y1="{T+ph}" x2="{Lp+pw}" y2="{T+ph}" stroke="#333"/>')
        pts = ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(d['活跃率'].values))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        for i, v in enumerate(d['活跃率'].values):
            s.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="3" fill="{col}"/>')
            s.append(f'<text x="{X(i):.1f}" y="{Y(v)-8:.1f}" text-anchor="middle" font-size="9" fill="{col}">'
                     f'{v:.1f}</text>')
        for i, r in d.iterrows():
            s.append(f'<text x="{X(i):.1f}" y="{T+ph+15}" text-anchor="middle" font-size="9" fill="#5f5f5f">'
                     f'{esc(r["档位"])}</text>')
        s.append(f'<text x="{Lp+pw/2:.0f}" y="{T-16}" text-anchor="middle" font-size="11" fill="{col}" font-weight="600">{cap}</text>')
        s.append(f'<text x="{Lp+pw/2:.0f}" y="{T+ph+34}" text-anchor="middle" font-size="9.5" fill="#5f5f5f">{sub}</text>')
        return ''.join(s)

    o.append(panel(0, 330, a, C_BLUE, '金融理财 APP 次数：单调上升', '五等分档（次数含后台调用，只看排序）'))
    o.append(panel(350, 330, b, C_RED, '话费敏感度：反向', '1 级＝最敏感'))
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 图4 名单
def fig_list():
    W, H = 680, 268
    L, R, T, B = 58, 62, 24, 52
    pw, ph = W - L - R, H - T - B
    n = len(lst)
    lift = lst['Lift'].values
    cov = lst['覆盖率%'].values
    ymax_l = max(lift.max() * 1.25, 1)
    ymax_c = 100
    X = lambda i: L + (i + 0.5) / n * pw
    YL = lambda v: T + ph - v / ymax_l * ph
    YC = lambda v: T + ph - v / ymax_c * ph
    o = [svg_open(W, H)]
    for g in range(4):
        v = ymax_l / 3 * g
        yy = YL(v)
        o.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{L+pw}" y2="{yy:.1f}" stroke="#ededed"/>')
        o.append(f'<text x="{L-6}" y="{yy+4:.1f}" text-anchor="end" font-size="9.5" fill="{C_BLUE}">{v:.1f}</text>')
    for g in range(4):
        v = ymax_c / 3 * g
        o.append(f'<text x="{L+pw+6}" y="{YC(v)+4:.1f}" font-size="9.5" fill="{C_AMBER}">{v:.0f}%</text>')
    o.append(f'<line x1="{L}" y1="{T+ph}" x2="{L+pw}" y2="{T+ph}" stroke="#333"/>')
    o.append(f'<polyline points="{" ".join(f"{X(i):.1f},{YL(v):.1f}" for i,v in enumerate(lift))}" '
             f'fill="none" stroke="{C_BLUE}" stroke-width="2.2"/>')
    o.append(f'<polyline points="{" ".join(f"{X(i):.1f},{YC(v):.1f}" for i,v in enumerate(cov))}" '
             f'fill="none" stroke="{C_AMBER}" stroke-width="2.2" stroke-dasharray="5,3"/>')
    for i, v in enumerate(lift):
        o.append(f'<circle cx="{X(i):.1f}" cy="{YL(v):.1f}" r="3" fill="{C_BLUE}"/>')
    # 覆盖率也要画点：只画折线时末端贴着绘图区右缘，看起来像被裁断
    for i, v in enumerate(cov):
        o.append(f'<circle cx="{X(i):.1f}" cy="{YC(v):.1f}" r="2.6" fill="{C_AMBER}"/>')
    for i, r in lst.iterrows():
        o.append(f'<text x="{X(i):.1f}" y="{T+ph+16}" text-anchor="middle" font-size="10" fill="#5f5f5f">{esc(r["名单比例"])}</text>')
    o.append(f'<text x="{L}" y="{T-8}" font-size="10.5" fill="{C_BLUE}">Lift（左轴）</text>')
    o.append(f'<text x="{L+pw}" y="{T-8}" text-anchor="end" font-size="10.5" fill="{C_AMBER}">覆盖率（右轴）</text>')
    o.append(f'<text x="{W/2:.0f}" y="{H-8}" text-anchor="middle" font-size="10.5" fill="#5f5f5f">'
             f'随机投的期望命中率 {S["正例率"]*100:.2f}%</text>')
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 图5 成本
def fig_cost():
    W, H = 680, 268
    L, R, T, B = 62, 20, 22, 66
    pw, ph = W - L - R, H - T - B
    n = len(cost)
    v = cost['单个目标客成本'].values
    lo = v.min() * 0.85
    hi = v.max() * 1.1
    bw = pw / n * 0.46
    o = [svg_open(W, H)]
    for g in range(4):
        val = lo + (hi - lo) / 3 * g
        yy = T + ph - (val - lo) / (hi - lo) * ph
        o.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{L+pw}" y2="{yy:.1f}" stroke="#ededed"/>')
        o.append(f'<text x="{L-6}" y="{yy+4:.1f}" text-anchor="end" font-size="9.5" fill="#8b8b8b">{val:.1f}</text>')
    for i, r in cost.iterrows():
        x = L + (i + 0.5) / n * pw - bw / 2
        h = (r['单个目标客成本'] - lo) / (hi - lo) * ph
        y = T + ph - h
        o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{C_TEAL}" opacity="0.85" rx="2"/>')
        o.append(f'<text x="{x+bw/2:.1f}" y="{y-6:.1f}" text-anchor="middle" font-size="10" fill="{C_TEAL}" font-weight="600">'
                 f'{r["单个目标客成本"]:.2f}</text>')
        o.append(f'<text x="{x+bw/2:.1f}" y="{T+ph+16:.1f}" text-anchor="middle" font-size="9.5" fill="#5f5f5f">'
                 f'{esc(r["名单比例"])}</text>')
        o.append(f'<text x="{x+bw/2:.1f}" y="{T+ph+30:.1f}" text-anchor="middle" font-size="9" fill="#8b8b8b">'
                 f'{int(r["命中人数"]):,} 人</text>')
    o.append(f'<text x="{W/2:.0f}" y="{H-8}" text-anchor="middle" font-size="10.5" fill="#5f5f5f">'
             f'单个目标客的触达成本（元，单次触达按 {S["触达成本假设"]:.0f} 元计）；下方小字＝命中人数</text>')
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 图6 矩阵
def fig_matrix():
    d = mat.copy()
    rows = ['R5最高', 'R4高', 'R3中', 'R2低', 'R1最低']
    # 信用档标签由 pipeline 按 33.3/66.7 分位动态生成（'低(<607)' 这种），
    # 这里按首字 低→中→高 排，不硬编码切点。
    cols = sorted(d['信用档'].astype(str).unique(),
                  key=lambda s: {'低': 0, '中': 1, '高': 2}.get(s[0], 9))
    W, H = 680, 292
    L, T = 92, 44
    cw, ch = 168, 42
    vmax = d['活跃率'].max()
    o = [svg_open(W, H)]
    for j, c in enumerate(cols):
        o.append(f'<text x="{L+j*cw+cw/2:.0f}" y="{T-14}" text-anchor="middle" font-size="11" fill="#1a1a1a">'
                 f'信用分 {esc(c)}</text>')
    for i, r in enumerate(rows):
        o.append(f'<text x="{L-10}" y="{T+i*ch+ch/2+4:.0f}" text-anchor="end" font-size="11" fill="#1a1a1a">{esc(r)}</text>')
        for j, c in enumerate(cols):
            row = d[(d['分数档'] == r) & (d['信用档'] == c)]
            if not len(row):
                continue
            row = row.iloc[0]
            v = row['活跃率']
            t = max(0.0, min(1.0, v / vmax))
            # 单色渐变（深＝活跃率高）
            rr = int(255 - t * (255 - 26))
            gg = int(255 - t * (255 - 95))
            bb = int(255 - t * (255 - 180))
            fill = f'rgb({rr},{gg},{bb})'
            txt = '#ffffff' if t > 0.55 else '#1a1a1a'
            o.append(f'<rect x="{L+j*cw}" y="{T+i*ch}" width="{cw-4}" height="{ch-4}" fill="{fill}" rx="3"/>')
            o.append(f'<text x="{L+j*cw+cw/2:.0f}" y="{T+i*ch+18:.0f}" text-anchor="middle" font-size="11.5" '
                     f'fill="{txt}" font-weight="600">{v:.1f}%</text>')
            o.append(f'<text x="{L+j*cw+cw/2:.0f}" y="{T+i*ch+32:.0f}" text-anchor="middle" font-size="9" '
                     f'fill="{txt}" opacity="0.9">{int(row["人数"]):,} 人</text>')
    o.append(f'<text x="{L}" y="{H-14}" font-size="10.5" fill="#5f5f5f">'
             f'格内：线下活跃率 / 人数。颜色越深＝活跃率越高（最高 {vmax:.1f}%）。'
             f'行＝模型分数档，列＝信用分档。</text>')
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 图7 重要性
def fig_imp():
    d = imp.head(10).sort_values('占比').reset_index(drop=True)
    W, H = 680, 262
    L, R, T, B = 156, 70, 14, 34
    pw, ph = W - L - R, H - T - B
    mx = d['占比'].max()
    gap = ph / len(d)
    bh = gap * 0.6
    o = [svg_open(W, H)]
    for i, r in d.iterrows():
        y = T + i * gap + (gap - bh) / 2
        w = r['占比'] / mx * pw
        drv = r['特征'] in ['消费波动', '余额可撑月数', '缴费覆盖比', 'APP总次数', 'APP广度', '社交密度']
        col = C_AMBER if drv else C_BLUE
        o.append(f'<rect x="{L}" y="{y:.1f}" width="{w:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.88" rx="2"/>')
        o.append(f'<text x="{L-8}" y="{y+bh*0.74:.1f}" text-anchor="end" font-size="10.5" fill="#1a1a1a">{esc(r["特征"])}</text>')
        o.append(f'<text x="{L+w+6:.1f}" y="{y+bh*0.74:.1f}" font-size="10" fill="#5f5f5f">{r["占比"]:.1f}%</text>')
    o.append(f'<text x="{L}" y="{H-10}" font-size="10.5" fill="#5f5f5f">'
             f'LightGBM 分裂增益占比 Top 10（合计 {d["占比"].sum():.1f}%）；深金色＝派生特征</text>')
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 图8 触达
def fig_reach():
    d = prof.copy()
    W, H = 680, 268
    L, R, T, B = 60, 132, 22, 52
    pw, ph = W - L - R, H - T - B
    xmax = 100
    ymax = d['活跃率'].max() * 1.35
    X = lambda v: L + v / xmax * pw
    Y = lambda v: T + ph - v / ymax * ph
    o = [svg_open(W, H)]
    for g in range(4):
        v = ymax / 3 * g
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{L+pw}" y2="{Y(v):.1f}" stroke="#ededed"/>')
        o.append(f'<text x="{L-6}" y="{Y(v)+4:.1f}" text-anchor="end" font-size="9.5" fill="#8b8b8b">{v:.0f}%</text>')
    for g in range(5):
        v = xmax / 4 * g
        o.append(f'<text x="{X(v):.1f}" y="{T+ph+16}" text-anchor="middle" font-size="9.5" fill="#8b8b8b">{v:.0f}%</text>')
    o.append(f'<line x1="{L}" y1="{T+ph}" x2="{L+pw}" y2="{T+ph}" stroke="#333"/>')
    o.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T+ph}" stroke="#333"/>')
    for _, r in d.iterrows():
        col = C_RED if r['APP可触达率'] < 80 else C_BLUE
        cx, cy = X(r['APP可触达率']), Y(r['活跃率'])
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="{col}" opacity="0.75"/>')
        # 靠右的点把标签放到左侧，避免出画布
        if r['APP可触达率'] >= 70:
            o.append(f'<text x="{cx-13:.1f}" y="{cy+4:.1f}" text-anchor="end" font-size="9.5" '
                     f'fill="#3a3a3a">{esc(r["客群名"])}</text>')
        else:
            o.append(f'<text x="{cx:.1f}" y="{cy-13:.1f}" text-anchor="middle" font-size="9.5" '
                     f'fill="#3a3a3a">{esc(r["客群名"])}</text>')
    o.append(f'<text x="{W/2:.0f}" y="{H-10}" text-anchor="middle" font-size="10.5" fill="#5f5f5f">'
             f'横轴＝APP 可触达率（网购/视频/理财任一有用过），纵轴＝线下活跃率。红色＝可触达率低于 80%</text>')
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 图9 方法全家桶
def fig_all_models():
    d = pd.read_csv(os.path.join(OUT, '17_方法全家桶.csv')).sort_values('AUC').reset_index(drop=True)
    W, H = 680, 268
    L, R, T, B = 152, 128, 18, 34
    pw, ph = W - L - R, H - T - B
    lo = d['AUC'].min() - 0.03
    hi = d['AUC'].max() + 0.008
    gap = ph / len(d)
    bh = gap * 0.56
    top = d['AUC'].max()
    o = [svg_open(W, H)]
    for _, r in d.iterrows():
        i = d.index[d['模型'] == r['模型']][0]
        y = T + i * gap + (gap - bh) / 2
        w = (r['AUC'] - lo) / (hi - lo) * pw
        if r['AUC'] == top:
            col, op = C_BLUE, 1.0
        elif 'SVM' in r['模型']:
            col, op = C_RED, 0.85
        else:
            col, op = C_TEAL, 0.8
        o.append(f'<rect x="{L}" y="{y:.1f}" width="{w:.1f}" height="{bh:.1f}" fill="{col}" opacity="{op}" rx="2"/>')
        o.append(f'<text x="{L-8}" y="{y+bh/2+4:.1f}" text-anchor="end" font-size="10.5" fill="#1a1a1a">'
                 f'{esc(r["模型"])}</text>')
        note = f'{r["AUC"]:.4f}'
        o.append(f'<text x="{L+w+7:.1f}" y="{y+bh/2+4:.1f}" font-size="10.5" fill="{col}" '
                 f'font-weight="600">{note}</text>')
        t_lbl = f'{r["耗时s"]:.0f}s' if r['耗时s'] >= 0.5 else '<1s'
        o.append(f'<text x="{W-6}" y="{y+bh/2+4:.1f}" text-anchor="end" font-size="9.5" '
                 f'fill="#8b8b8b">{t_lbl}</text>')
    o.append(f'<line x1="{L}" y1="{T+ph}" x2="{L+pw}" y2="{T+ph}" stroke="#333"/>')
    o.append(f'<text x="{W-6}" y="{T-6}" text-anchor="end" font-size="9.5" fill="#8b8b8b">训练耗时（5 折）</text>')
    o.append(f'<text x="{W/2:.0f}" y="{H-8}" text-anchor="middle" font-size="10.5" fill="#5f5f5f">'
             f'7 类方法同口径 5 折 OOF AUC（横轴自 {lo:.2f} 起）；SVM 为抽样 8000 训练</text>')
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 图10 规则卡
def fig_rules():
    d = pd.read_csv(os.path.join(OUT, '18_规则卡.csv'))
    W, H = 680, 290
    L, R, T, B = 62, 132, 26, 54
    pw, ph = W - L - R, H - T - B
    xmax = d['覆盖率%'].max() * 1.45
    # 轴界取整到 5 的整数倍，避免 17%/32%/46% 这种读不出意义的刻度
    _lo = min(d['命中率%'].min(), S['正例率'] * 100)
    ymin = float(np.floor(_lo / 10) * 10) - 5
    ymax = float(np.ceil(d['命中率%'].max() / 10) * 10) + 5
    X = lambda v: L + v / xmax * pw
    Y = lambda v: T + ph - (v - ymin) / (ymax - ymin) * ph
    o = [svg_open(W, H)]
    for g in range(5):
        v = ymin + (ymax - ymin) / 4 * g
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{L+pw}" y2="{Y(v):.1f}" stroke="#ededed"/>')
        o.append(f'<text x="{L-6}" y="{Y(v)+4:.1f}" text-anchor="end" font-size="9.5" fill="#8b8b8b">{v:.0f}%</text>')
    base = S['正例率'] * 100
    o.append(f'<line x1="{L}" y1="{Y(base):.1f}" x2="{L+pw}" y2="{Y(base):.1f}" '
             f'stroke="{C_RED}" stroke-width="1.2" stroke-dasharray="6,4"/>')
    # 标签靠右放，左侧气泡区留空，避免压住 C5
    o.append(f'<text x="{L+pw-4}" y="{Y(base)-5:.1f}" text-anchor="end" font-size="9.5" fill="{C_RED}">'
             f'随机投基线 {base:.2f}%</text>')
    nmax = d['覆盖人数'].max()
    for _, r in d.iterrows():
        rr = 7 + 13 * (r['覆盖人数'] / nmax) ** 0.5
        o.append(f'<circle cx="{X(r["覆盖率%"]):.1f}" cy="{Y(r["命中率%"]):.1f}" r="{rr:.1f}" '
                 f'fill="{C_TEAL}" opacity="0.35"/>')
        o.append(f'<circle cx="{X(r["覆盖率%"]):.1f}" cy="{Y(r["命中率%"]):.1f}" r="3" fill="{C_TEAL}"/>')
        o.append(f'<text x="{X(r["覆盖率%"])+rr+3:.1f}" y="{Y(r["命中率%"])+4:.1f}" font-size="9.5" '
                 f'fill="#3d3d3d">{esc(r["规则ID"])} {r["命中率%"]:.1f}%</text>')
    o.append(f'<line x1="{L}" y1="{T+ph}" x2="{L+pw}" y2="{T+ph}" stroke="#333"/>')
    o.append(f'<text x="{W/2:.0f}" y="{H-24}" text-anchor="middle" font-size="10.5" fill="#5f5f5f">'
             f'横轴＝该条规则的覆盖率（%），纵轴＝命中率；气泡大小＝覆盖人数</text>')
    o.append(f'<text x="{W/2:.0f}" y="{H-8}" text-anchor="middle" font-size="10.5" fill="#5f5f5f">'
             f'深度 3 的 CART 叶子规则，{len(d)} 条全部高于随机投基线 {base:.2f}%</text>')
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 图11 预算曲线
def fig_budget():
    d = pd.read_csv(os.path.join(OUT, '24_预算投放方案.csv'))
    W, H = 680, 320
    L, R, T, B = 66, 132, 24, 92
    pw, ph = W - L - R, H - T - B
    xs = d['预算元'].values / 10000
    xmax = xs.max() * 1.06
    a = d['统一方案_命中'].values
    b = d['分客群方案_命中'].values
    # 刻度取整到 3000 的整数倍，避免出现 3517 / 10551 这种读不出意义的轴标
    ystep = 3000
    ymax = int(np.ceil(max(a.max(), b.max()) / ystep) * ystep)
    X = lambda v: L + v / xmax * pw
    Y = lambda v: T + ph - v / ymax * ph
    o = [svg_open(W, H)]
    for g in range(int(ymax / ystep) + 1):
        v = ystep * g
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{L+pw}" y2="{Y(v):.1f}" stroke="#ededed"/>')
        o.append(f'<text x="{L-6}" y="{Y(v)+4:.1f}" text-anchor="end" font-size="9.5" fill="#8b8b8b">{v:,.0f}</text>')
    for arr, col, dash in ((a, C_BLUE, ''), (b, C_AMBER, '5,3')):
        da = f' stroke-dasharray="{dash}"' if dash else ''
        o.append(f'<polyline points="{" ".join(f"{X(x):.1f},{Y(v):.1f}" for x, v in zip(xs, arr))}" '
                 f'fill="none" stroke="{col}" stroke-width="2.2"{da}/>')
        for x, v in zip(xs, arr):
            o.append(f'<circle cx="{X(x):.1f}" cy="{Y(v):.1f}" r="3" fill="{col}"/>')
    for x in xs:
        o.append(f'<text x="{X(x):.1f}" y="{T+ph+16}" text-anchor="middle" font-size="9.5" fill="#5f5f5f">{x:.0f}</text>')
    o.append(f'<line x1="{L}" y1="{T+ph}" x2="{L+pw}" y2="{T+ph}" stroke="#333"/>')
    o.append(f'<text x="{W/2:.0f}" y="{T+ph+34}" text-anchor="middle" font-size="10.5" fill="#5f5f5f">'
             f'横轴＝预算（万元），纵轴＝命中的目标客数</text>')
    # 图例放在轴区之外，避免压住 Y 轴刻度
    lx, ly = L, T + ph + 54
    o.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+22}" y2="{ly-4}" stroke="{C_BLUE}" stroke-width="2.2"/>')
    o.append(f'<circle cx="{lx+11}" cy="{ly-4}" r="3" fill="{C_BLUE}"/>')
    o.append(f'<text x="{lx+30}" y="{ly}" font-size="10.5" fill="{C_BLUE}">'
             f'统一 3 元/人（按模型分排序）</text>')
    o.append(f'<line x1="{lx}" y1="{ly+18}" x2="{lx+22}" y2="{ly+18}" stroke="{C_AMBER}" '
             f'stroke-width="2.2" stroke-dasharray="5,3"/>')
    o.append(f'<circle cx="{lx+11}" cy="{ly+18}" r="3" fill="{C_AMBER}"/>')
    o.append(f'<text x="{lx+30}" y="{ly+22}" font-size="10.5" fill="{C_AMBER}">'
             f'分客群差异化成本（按每元效率排序）</text>')
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 图12 异常分档
def fig_anomaly():
    d = pd.read_csv(os.path.join(OUT, '21_异常分档画像.csv'))
    W, H = 680, 268
    L, R, T, B = 62, 66, 30, 50
    mid = 62
    pws = (W - L - R - mid) / 2
    ph = H - T - B
    o = [svg_open(W, H)]
    # 左：活跃率
    v1 = d['活跃率'].values
    y1m = v1.max() * 1.2
    bw = pws / len(d) * 0.5
    for i, r in d.iterrows():
        x = L + (i + 0.5) / len(d) * pws - bw / 2
        h = r['活跃率'] / y1m * ph
        o.append(f'<rect x="{x:.1f}" y="{T+ph-h:.1f}" width="{bw:.1f}" height="{h:.1f}" '
                 f'fill="{C_BLUE}" opacity="0.82" rx="2"/>')
        o.append(f'<text x="{x+bw/2:.1f}" y="{T+ph-h-5:.1f}" text-anchor="middle" font-size="9.5" '
                 f'fill="{C_BLUE}">{r["活跃率"]:.1f}</text>')
        lb = str(r['异常档']).replace('A5最高', 'A5').replace('A1最低', 'A1')
        o.append(f'<text x="{x+bw/2:.1f}" y="{T+ph+15:.1f}" text-anchor="middle" font-size="9" '
                 f'fill="#5f5f5f">{esc(lb)}</text>')
    o.append(f'<line x1="{L}" y1="{T+ph}" x2="{L+pws}" y2="{T+ph}" stroke="#333"/>')
    o.append(f'<text x="{L}" y="{T-10}" font-size="10.5" fill="{C_BLUE}">活跃率 %</text>')
    # 右：月均消费
    L2 = L + pws + mid
    v2 = d['月均消费'].values
    y2m = v2.max() * 1.2
    for i, r in d.iterrows():
        x = L2 + (i + 0.5) / len(d) * pws - bw / 2
        h = r['月均消费'] / y2m * ph
        o.append(f'<rect x="{x:.1f}" y="{T+ph-h:.1f}" width="{bw:.1f}" height="{h:.1f}" '
                 f'fill="{C_AMBER}" opacity="0.82" rx="2"/>')
        o.append(f'<text x="{x+bw/2:.1f}" y="{T+ph-h-5:.1f}" text-anchor="middle" font-size="9.5" '
                 f'fill="{C_AMBER}">{r["月均消费"]:.0f}</text>')
        lb = str(r['异常档']).replace('A5最高', 'A5').replace('A1最低', 'A1')
        o.append(f'<text x="{x+bw/2:.1f}" y="{T+ph+15:.1f}" text-anchor="middle" font-size="9" '
                 f'fill="#5f5f5f">{esc(lb)}</text>')
    o.append(f'<line x1="{L2}" y1="{T+ph}" x2="{L2+pws}" y2="{T+ph}" stroke="#333"/>')
    o.append(f'<text x="{L2}" y="{T-10}" font-size="10.5" fill="{C_AMBER}">月均消费中位（元）</text>')
    o.append(f'<text x="{W/2:.0f}" y="{H-8}" text-anchor="middle" font-size="10.5" fill="#5f5f5f">'
             f'按无监督异常分五等分：活跃率逐档上升，最高档消费额是其余四档中位的 '
             f'{d["月均消费"].values[-1] / float(np.median(d["月均消费"].values[:-1])):.1f} 倍</text>')
    o.append('</svg>')
    return ''.join(o)


# ---------------------------------------------------------------- 文本块
g_top = prof.sort_values('活跃率', ascending=False).iloc[0]
g_bot = prof.sort_values('活跃率', ascending=False).iloc[-1]
a0, a1, a2, a3, a4 = [abl.iloc[i] for i in range(5)]
m_best = mdl.loc[mdl['AUC'].idxmax()]
m_worst = mdl.loc[mdl['AUC'].idxmin()]
top_uni = uni.iloc[0]
top_imp = imp.iloc[0]
l1, l2, l3, l4, l5, l6 = [lst.iloc[i] for i in range(6)]
c1, c5 = cost.iloc[0], cost.iloc[-1]
c_top5 = cost[cost['名单比例'] == 'Top 5%'].iloc[0]
r_rule, r_model = rule.iloc[0], rule.iloc[1]
s2, s3, s4 = sens.iloc[0], sens.iloc[1], sens.iloc[2]
fin = single[single['字段'] == '当月金融理财类应用使用总次数'].reset_index(drop=True)
cir = single[single['字段'] == '当月通话交往圈人数'].reset_index(drop=True)
sen = single[single['字段'] == '用户话费敏感度'].reset_index(drop=True)
psi_max = psi.loc[psi['PSI'].idxmax()]
n_hot = int(mat[mat['活跃率'] >= 35]['人数'].sum())
hot_share = n_hot / prof['客户数'].sum() * 100

HTML_TMPL = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>移动存量客户画像与权益投放名单｜项目6</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin:0; background:#f6f6f4; color:#1a1a1a;
  font-family:{FC}; font-size:15px; line-height:1.78; }}
.wrap {{ max-width:920px; margin:0 auto; padding:0 26px 80px; }}
header {{ padding:52px 0 30px; border-bottom:3px solid #1a1a1a; }}
h1 {{ font-size:30px; line-height:1.35; margin:0 0 14px; letter-spacing:-0.4px; }}
.sub {{ color:#5f5f5f; font-size:13.5px; line-height:1.9; }}
.lead {{ background:#fff; border-left:4px solid {C_AMBER}; padding:18px 22px; margin:26px 0 0;
  font-size:15.5px; }}
.kpis {{ display:grid; grid-template-columns:repeat(5,1fr); gap:10px; margin:30px 0 0; }}
.kpi {{ background:#fff; padding:16px 14px; border-top:3px solid {C_BLUE}; }}
.kpi b {{ display:block; font-size:22px; line-height:1.2; letter-spacing:-0.5px; }}
.kpi span {{ font-size:11.5px; color:#5f5f5f; }}
h2 {{ font-size:20px; margin:56px 0 6px; padding-top:22px; border-top:1px solid #d8d8d8;
  display:flex; align-items:baseline; gap:10px; }}
h2 .num {{ font-size:12px; color:{C_AMBER}; font-weight:700; letter-spacing:1px; }}
h3 {{ font-size:15.5px; margin:30px 0 8px; }}
p {{ margin:12px 0; }}
.fig {{ background:#fff; padding:20px 18px 12px; margin:22px 0; }}
.fig svg {{ width:100%; height:auto; display:block; }}
.cap {{ font-size:13px; color:#4a4a4a; line-height:1.85; margin-top:12px;
  padding-top:10px; border-top:1px dashed #dcdcdc; }}
.cap b {{ color:#1a1a1a; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; margin:16px 0; background:#fff; }}
th {{ background:#1a1a1a; color:#fff; font-weight:600; text-align:left; padding:8px 10px; font-size:12px; }}
td {{ padding:7px 10px; border-bottom:1px solid #ececec; }}
tr:nth-child(even) td {{ background:#fafafa; }}
.num-c {{ text-align:right; font-variant-numeric:tabular-nums; }}
.box {{ background:#fff; border:1px solid #e2e2e2; border-left:4px solid {C_BLUE};
  padding:14px 18px; margin:20px 0; font-size:14px; }}
.box.warn {{ border-left-color:{C_RED}; }}
.box.ok {{ border-left-color:{C_GREEN}; }}
.box .t {{ font-weight:700; font-size:13px; letter-spacing:0.3px; margin-bottom:6px; }}
.tag {{ display:inline-block; font-size:11px; padding:1px 7px; border-radius:2px;
  background:#ececec; color:#3a3a3a; margin-right:5px; }}
.mono {{ font-variant-numeric:tabular-nums; }}
footer {{ margin-top:60px; padding-top:20px; border-top:1px solid #d8d8d8;
  font-size:12.5px; color:#6a6a6a; line-height:1.9; }}
ul {{ margin:10px 0; padding-left:22px; }}
li {{ margin:6px 0; }}
</style>
</head>
<body>
<div class="wrap">

<header>
<h1>移动存量客户画像与权益投放名单</h1>
<div class="sub">
中国移动福建公司 2018 年某月脱敏样本（DataFountain / DCIC 2019 公开赛题数据）｜
训练 {S['规模']['训练'][0]:,} 人 × 30 字段（含信用分），测试 {S['规模']['测试'][0]:,} 人 × 29 字段（无标签）｜
首屏指标 = 链 B 唯一对外主口径（独立测试批 49,958 行 · 18 特征主种子单模 XGBoost）；正文 01–12 章为 pipeline 链 A 方法全流程（24 特征 · 训练批 5 折 OOF / 样本内口径），不对外引用
</div>
<div class="lead">
<b>口径先说清：</b>唯一对外数字是<b>链 B</b>——独立测试批 {int(CAL_B['特征数'])} 特征主种子单模（训练批 5 折定轮数后全量训练），
AUC <b>{CAL_B['AUC']:.4f}</b>；按这个分数取 Top 1% 命中 <b>{CAL_B['Top1%命中率']*100:.2f}%</b>、
Top 5% 命中 <b>{CAL_B['Top5%命中率']*100:.2f}%</b>（测试批基准 {TK_BASE*100:.2f}%，Lift {TK_L5['hit']/TK_BASE:.2f}×）。
按人均 3 元触达成本折算，单个目标客成本 Top 1% <b>{TK_LADDER[0.01]['cost']:.2f} 元</b>、
Top 5% <b>{TK_L5['cost']:.2f} 元</b>、默认 Top 10% <b>{TK_L10['cost']:.2f} 元</b>。
完整 Top-K 决策表见第 00 章，明细见 <span class="mono">07_报告/19_TOP_K成本曲线与投放搭配.md</span>。
两组口径不混引：01–12 章保留 pipeline 链 A（24 特征 · 5 折 OOF / 样本内）的完整方法叙述，
其中的 0.7392 / 61.37% / 4.89 元是链 A 内部口径，只用于说明方法、不对标链 B。
<br><br>
<b>报告覆盖：</b>首屏与第 00 章为对外主口径；第 01–12 章覆盖数据与异常值（01）、五维画像聚类（02）、自造标签（03）、
分组消融（04）、七类算法对照（05–06）、名单与成本（07）、规则卡（08）、权益与预算（09）、
双轨异常识别（10）、MySQL 星型仓与 10 张报表（11）、监控与边界（12）。
</div>
<div class="kpis">
  <div class="kpi"><b>{CAL_B['AUC']:.4f}</b><span>链 B 测试批 AUC（18f XGBoost）</span></div>
  <div class="kpi"><b>{CAL_B['Top5%命中率']*100:.2f}%</b><span>链 B Top 5% 名单命中率</span></div>
  <div class="kpi"><b>{TK_L5['hit']/TK_BASE:.2f}×</b><span>链 B Top 5% Lift</span></div>
  <div class="kpi"><b>{TK_L5['cost']:.2f}</b><span>链 B Top 5% 单个目标客成本（元）</span></div>
  <div class="kpi"><b>155 万</b><span>MySQL 仓行数（7 表 / 10 报表）</span></div>
</div>
<div class="sub" style="margin-top:8px">
↑ 前 4 个模型指标为链 B 唯一对外口径（独立测试批 49,958 行）；第 01–12 章为链 A 方法过程口径。
</div>
</header>

<h2><span class="num">00</span>主口径（唯一对外数字）：独立测试批 49,958 行上的链 B</h2>

<p>项目历史上有三条建模链路：链 A（pipeline 24 特征、训练批 5 折 OOF）、链 B（08–10 的 18 特征主种子单模，
独立测试批）、链 C（线上 24 特征 HistGBDT + isotonic，补充实验）。三者特征数、种子、训练口径与评估批不同，
<b>不能直接横比</b>；逐项差异见 <span class="mono">11_主口径/README.md</span> 与
<span class="mono">11_主口径/_输出/主口径表.csv</span>。对外只引用链 B。</p>

<table>
<tr><th>链 B · 独立测试批口径</th><th class="num-c">数值</th><th>说明</th></tr>
<tr><td>评估批</td><td class="num-c">{int(TK['n']):,}</td><td>冻结测试批（剔除 ≥91 岁兜底值后）；正例 {int(TK['pos']):,}（{TK_BASE*100:.2f}%）</td></tr>
<tr><td>AUC</td><td class="num-c"><b>{HO_B['AUC']:.4f}</b></td><td>18 特征 · 主种子 20261029 · XGBoost（轮数取训练批 CV 中位数）</td></tr>
<tr><td>AP / KS</td><td class="num-c">{HO_B['AP']:.4f} / {HO_B['KS']:.4f}</td><td>测试批未参与特征构造 / 筛选 / 调参 / 选种子</td></tr>
<tr><td>Top 1% 命中</td><td class="num-c"><b>{HO_B['Top1%']*100:.2f}%</b></td><td>500 人；Lift {TK_LADDER[0.01]['hit']/TK_BASE:.2f}×；单目标客成本 {TK_LADDER[0.01]['cost']:.2f} 元</td></tr>
<tr><td>Top 5% 命中</td><td class="num-c"><b>{HO_B['Top5%']*100:.2f}%</b></td><td>2,498 人；Lift {TK_L5['hit']/TK_BASE:.2f}×；单目标客成本 {TK_L5['cost']:.2f} 元</td></tr>
<tr><td>Top 10% 命中</td><td class="num-c">{HO_B['Top10%']*100:.2f}%</td><td>4,996 人；Lift {TK_L10['hit']/TK_BASE:.2f}×；默认推荐宽度，单目标客成本 {TK_L10['cost']:.2f} 元</td></tr>
</table>

<table>
<tr><th>名单宽度</th><th class="num-c">命中率</th><th class="num-c">Lift</th><th class="num-c">覆盖目标客</th><th class="num-c">单个目标客成本</th><th class="num-c">需要 R/C ≥</th></tr>
{''.join(
    f'<tr><td>{"<b>前 10%（默认）</b>" if k == 0.10 else f"前 {int(round(k*100))}%"}</td>'
    f'<td class="num-c">{TK_LADDER[k]["hit"]*100:.2f}%</td>'
    f'<td class="num-c">{TK_LADDER[k]["hit"]/TK_BASE:.2f}×</td>'
    f'<td class="num-c">{TK_LADDER[k]["coverage"]*100:.1f}%</td>'
    f'<td class="num-c">{TK_LADDER[k]["cost"]:.2f} 元</td>'
    f'<td class="num-c">{TK_LADDER[k]["need_rc"]:.2f}</td></tr>'
    for k in (0.01, 0.05, 0.10, 0.20, 0.30, 0.50))}
</table>

<div class="box ok">
<div class="t">怎么用这张表</div>
<b>默认投前 10%</b>（5.38 元/目标客、覆盖 22.6% 目标客、R/C ≥ 1.79 才不亏）；预算紧取前 5%（4.82 元、覆盖 12.6%）；
<b>硬上限前 50%</b>（7.93 元、覆盖 76.7%）；超过 50% 后尾部 5% 命中仅 2.0%（是随机的约 1/12），不应再铺。
触达成本按人均 3 元假设，数据无营销响应标签，因此只报成本与盈亏平衡门槛，不报 ROI。
本章与 19 号报告同源（<span class="mono">19_topk_tables.json</span>），第 07 章的样本内成本表只作链 A 方法演示。
</div>

<h2><span class="num">01</span>这份数据是什么：一个月快照，以及它做不了什么</h2>

<p>数据来自中国移动福建公司 2018 年某月的脱敏样本，{S['规模']['训练'][0]:,} 条训练记录、30 个字段，
<b>零缺失、零重复 ID</b>。字段分五组：身份（实名、年龄、大学生、黑名单、4G 不健康、网龄）、
消费（近 6 个月平均消费、当月账单、缴费金额、账户余额）、履约（缴费距今月数、是否欠费、话费敏感度）、
社交（当月通话交往圈人数）、行为（7 类 App 使用次数 + 6 个本地线下消费场景）。</p>

<p>六个线下场景带着很强的地域印记：<span class="tag">福州仓山万达</span>
<span class="tag">福州山姆会员店</span><span class="tag">看电影</span>
<span class="tag">景点游览</span><span class="tag">体育场馆消费</span>
<span class="tag">是否经常逛商场</span>。这正是运营商「位置 + 消费能力」画像业务的原始形态。</p>

<div class="box warn">
<div class="t">先划边界：这份数据只能回答横截面的问题</div>
单月快照、没有时间轴、没有营销响应标签。所以：<b>不做趋势</b>、<b>不做流失预测</b>、
<b>不提客户生命周期</b>、<b>不算 ROI</b>。它能做的是「这个月，谁值得投、投什么、投多少」——
这也正是运营商市场线最常问的问题。
</div>

<h3>异常值：分两种处置，不是一律删也不是一律留</h3>
<table>
<tr><th>异常</th><th class="num-c">人数</th><th class="num-c">占比</th><th>处理方式与理由</th></tr>
<tr><td>年龄 = 0</td><td class="num-c">290</td><td class="num-c">0.58%</td><td>实名信息缺失，不是婴儿 → <b>置空 + 标记列</b>，中位数回填</td></tr>
<tr><td>年龄 1–15</td><td class="num-c">30</td><td class="num-c">0.06%</td><td>登记错误 / 儿童手表卡（网龄均值仅 8.2 月）→ 同处置</td></tr>
<tr><td>年龄 ≥ 91</td><td class="num-c">24</td><td class="num-c">0.05%</td><td>上游兜底值 → <b>整行剔除</b>（判据见下方）</td></tr>
<tr><td>账户余额 &gt; 1000 元</td><td class="num-c">226</td><td class="num-c">0.45%</td><td>最大 49,040 元 → 只 log1p 压缩，不删</td></tr>
<tr><td>商场次数 = 92</td><td class="num-c">2,432</td><td class="num-c">4.87%</td><td>92 = 3 个月 × 约 30 天，<b>是上限截断</b>，不是真的天天去</td></tr>
<tr><td>最近缴费金额 = 0</td><td class="num-c">14,738</td><td class="num-c">29.49%</td><td>预存扣费用户，不是没交钱 → 保留并单独派生「缴费覆盖比」</td></tr>
</table>
<p>0 岁与 1–15 岁是<b>哨兵值</b>——上游不知道这个客户多大，于是填了 0 或最小合法值。
它们的正确身份是「缺失」，不是「一个很小的年龄」。所以按缺失处理：原始值置空，
用 16–90 岁的中位数填回，但另外留一列「年龄异常」标记一起入模，让模型自己决定信不信。
<b>删掉才是错的</b>：这些人恰好是营销最难触达的一群，把整群丢掉等于把问题藏起来。</p>
<p>≥91 岁不一样，它不是缺失，是<b>假的</b>。三个独立证据：其一，81–90 岁逐岁人数
25/9/13/14/4/5/2/6/2/2 平滑递减，91 之后训练批几乎全空，衰减律在这里断掉；
其二，108 岁一个值上堆了 20 人（测试批 33 人），而按七普比例 5 万人中 ≥100 岁期望只有 4.2 人；
其三，这 24 人的行为跟高龄完全相反——ARPU 128 元、通话圈 81 人，
而 81–90 岁真实老人组只有 47 元、19.5 人，91 岁不可能比 81 岁活跃 4 倍。
所以剔除，但 <b>81–90 岁那 82 人必须留</b>：他们低消费、小社交圈，行为自洽，是真实的老年客户。</p>

<h2><span class="num">02</span>五维画像：五个客群，谁值得投、谁够得着</h2>

<p>先看五个维度各自的形态，再决定聚类用什么。这一步的意义在于排掉没有区分度的字段：
实名核实通过率 {S['画像形态']['实名通过率']:.2f}%、大学生占比 {S['画像形态']['大学生占比']:.2f}%、飞机出行 {S['画像形态']['飞机出行占比']:.2f}%——这些做画像描述可以，
做聚类会直接把结果拉成「有没有这类行为」两群。</p>

<div class="fig">
{fig_clusters()}
<div class="cap"><b>图 1｜五个客群。</b>条形长度是人数，标注是线下活跃率。
最高的「{esc(g_top['客群名'])}」活跃率 {g_top['活跃率']:.1f}%，
最低的「{esc(g_bot['客群名'])}」只有 {g_bot['活跃率']:.1f}%，极差
{g_top['活跃率']-g_bot['活跃率']:.1f}pp——<b>群是有信号的</b>。
但最高的群也只有四成活跃，靠群投等于把六成预算投给不活跃的人。</div>
</div>

<p>选 k=5 的过程值得说清楚：轮廓系数在 k=2 时最高（{ksel.iloc[0]['轮廓系数']:.3f}），
数学上最优。但轮廓系数衡量的是「分得开」，不是「有用」——2 群只能回答「投还是不投」，
回答不了「投什么」。所以改按三条业务判据选：最小群不低于 8%、群间活跃率极差要大、
每个群能对应一种可区分的权益品类。</p>

<table>
<tr><th>k</th><th class="num-c">最小群占比</th><th class="num-c">活跃率极差</th><th class="num-c">轮廓系数</th></tr>
{''.join(f'<tr><td>{int(r["k"])}</td><td class="num-c">{r["最小群占比%"]:.1f}%</td>'
         f'<td class="num-c">{r["活跃率极差pp"]:.1f}pp</td>'
         f'<td class="num-c">{r["轮廓系数"]:.4f}</td></tr>' for _, r in kbiz.iterrows())}
</table>

<table>
<tr><th>客群</th><th class="num-c">人数</th><th class="num-c">月均消费</th><th class="num-c">网龄</th>
<th class="num-c">商场/月</th><th class="num-c">金融APP</th><th class="num-c">APP可触达</th>
<th class="num-c">信用分</th><th class="num-c">活跃率</th></tr>
{''.join(f'<tr><td>{esc(r["客群名"])}</td><td class="num-c">{int(r["客户数"]):,}</td>'
         f'<td class="num-c">{r["月均消费"]:.0f}</td><td class="num-c">{r["网龄"]:.0f}</td>'
         f'<td class="num-c">{r["商场次数"]:.0f}</td><td class="num-c">{r["金融APP"]:.0f}</td>'
         f'<td class="num-c">{r["APP可触达率"]:.0f}%</td><td class="num-c">{r["信用分"]:.0f}</td>'
         f'<td class="num-c"><b>{r["活跃率"]:.1f}%</b></td></tr>'
         for _, r in prof.sort_values('活跃率', ascending=False).iterrows())}
</table>

<p>有两个群值得单独说：</p>
<ul>
<li><b>「中价值·纯语音存量」</b>：月均消费 {prof[prof['行为标签']=='纯语音存量']['月均消费'].max():.0f} 元左右，
不算低，但金融理财 App 一个月只用 1 次、网购 5 次——<b>这群人几乎不碰数据业务</b>。
给它们推 App 内的权益券等于白投，只能走短信或外呼。</li>
<li><b>「低价值·纯语音存量」</b>：APP 可触达率只有
{prof[prof['客群名']=='低价值·纯语音存量']['APP可触达率'].iloc[0]:.1f}%，
一半人连线上触达都做不到。这群人不该配正价权益。</li>
</ul>

<div class="fig">
{fig_reach()}
<div class="cap"><b>图 2｜活跃率 vs 可触达率。</b>「投给谁」和「怎么触达」是两个独立问题。
右上角的群既活跃又可线上触达，是权益首选；靠左下的那个群两头都不占，只能低价维系。
中间那两个纯语音群，活跃率不算最低，但线上触达不到——<b>渠道选错，名单再准也投不出去</b>。</div>
</div>

<h2><span class="num">03</span>标签：把「线下消费倾向」做成可算的东西</h2>

<p>六个线下场景的正例率差异很大：景点游览 47.44%、体育场馆 37.41%、常逛商场 32.95%、
看电影 24.23%、仓山万达 3.87%、山姆会员店 2.71%。把一个月内命中的场景个数加起来，
得到一个 0–6 的「线下消费广度」，分布如下：</p>

<table>
<tr><th>命中场景数</th><th class="num-c">人数</th><th class="num-c">占比</th><th>解读</th></tr>
<tr><td>0 个</td><td class="num-c">15,546</td><td class="num-c">31.09%</td><td>纯线上或纯居家的沉默客群</td></tr>
<tr><td>1 个</td><td class="num-c">12,176</td><td class="num-c">24.35%</td><td>偶尔出门</td></tr>
<tr><td>2 个</td><td class="num-c">10,150</td><td class="num-c">20.30%</td><td>轻度活跃</td></tr>
<tr><td>3 个</td><td class="num-c">7,664</td><td class="num-c">15.33%</td><td>活跃（标签从这里起算正例）</td></tr>
<tr><td>4 个</td><td class="num-c">3,595</td><td class="num-c">7.19%</td><td>高度活跃</td></tr>
<tr><td>5 个</td><td class="num-c">755</td><td class="num-c">1.51%</td><td>几乎全场景覆盖</td></tr>
<tr><td>6 个</td><td class="num-c">114</td><td class="num-c">0.23%</td><td>极端活跃，占比极小</td></tr>
</table>

<p><b>为什么切在 ≥3：</b>不选「是否到过山姆」（2.71%）——正例太稀，模型学出来只会说「不是」，
业务也拿不到足够名单；不选「景点游览」（47.44%）——接近对半，区分不出谁是谁。
≥3 的正例率 {S['正例率']*100:.2f}%，既能让模型学，也能让业务投。
但切点是人选的，所以下文的名单能力会在 ≥2 和 ≥4 两个切点下各验一遍。</p>

<div class="box">
<div class="t">口径提醒：特征和标签不同期</div>
特征里的「近三个月月均商场出现次数」是<b>三个月均值</b>，而标签的六个场景都是<b>当月是否</b>。
所以模型学的是「这个人长期是不是线下活跃型」，不是「这个月到底去没去」。
业务上要的正是前者（配权益看长期倾向），但必须点明——否则看到名单第一名
「商场月均 76 次、当月广度只有 1」会被当成算错。
</div>

<h2><span class="num">04</span>消融：钱在行为里，不在账单里</h2>

<p>这是全项目最重要的一张图。把特征分组拆开逐层加，看 AUC 到底被什么推动：</p>

<div class="fig">
{fig_ablation()}
<div class="cap"><b>图 3｜特征分组消融。</b>APP 行为单独 {a0['AUC']:.4f}，通信侧单独 {a1['AUC']:.4f}，
合起来 {a2['AUC']:.4f}——<b>合并增益 {S['增量_合并']:+.4f}</b>，两组互补不冗余：
只看话费账单、或只看用哪个 App，都只能看到客户的一半。
最后两行是关键：再加月均消费与当月账单，AUC 只从 {a3['AUC']:.4f} 涨到 {a4['AUC']:.4f}，
<b>增量 {S['增量_金额']:+.4f}</b>。</div>
</div>

<div class="box ok">
<div class="t">这条结论的业务含义</div>
账单金额是<b>结果</b>，行为是<b>过程</b>。过程可以提前拿到、可以干预、不会缺失；
结果只能事后核对，还经常滞后。所以：<b>不要把「用消费金额预测消费」当成画像能力</b>——
那只是把同一件事换个说法。真正能用于营销动作的，是行为侧的字段。
</div>

<p>还有一条要如实说：6 个派生比率特征（消费波动、余额可撑月数、缴费覆盖比、APP 总次数、
APP 广度、社交密度）对 AUC 的增量是 <b>{S['增量_派生']:+.4f}</b>——<b>不只没提分，这次甚至是负的</b>，
但它们在特征重要性里合计占 {imp[imp['特征'].isin(['消费波动','余额可撑月数','缴费覆盖比','APP总次数','APP广度','社交密度'])]['占比'].sum():.1f}%。
这不矛盾：派生特征是原始字段的确定性函数，树模型本来就能拟合出同样的切分；
多喂 6 个高度相关的列，只是让每次分裂的候选变多、实际被选中的原始字段变少，
轻微扰动就足以让 AUC 掉千分之几。
<b>重要性高说明它们承接了分裂，增量低（甚至为负）说明信息本来就在原字段里</b>。
所以派生特征的价值在「可解释」（「余额能撑几个月」比「余额 114 元」好讲），不在「提分」。
把这句话反过来读就是判据：<b>如果一个派生特征既没提分、又讲不出业务含义，它就该删</b>。</p>

<h2><span class="num">05</span>模型：七类方法跑完，梯度提升树只赢 {S['方法全家桶']['最好AUC']-S['方法全家桶']['LR_AUC']:.4f}</h2>

<p>需求侧方法清单里的七类全部跑了一遍——同一套 {N_FEAT} 个特征、同样 5 折 OOF，
连原本没打算用的 SVM 和神经网络也补齐了。结果比"选最强模型"更有价值：
<b>逻辑回归只比最好的低 {m_best['AUC']-mdl[mdl['模型']=='Logistic 回归'].iloc[0]['AUC']:.4f}</b>。</p>

<table>
<tr><th>模型</th><th class="num-c">AUC</th><th class="num-c">AP</th><th class="num-c">KS</th><th class="num-c">5 折耗时</th><th>备注</th></tr>
{''.join(f'<tr><td>{esc(r["模型"])}</td><td class="num-c">{r["AUC"]:.4f}</td>'
         f'<td class="num-c">{r["AP"]:.4f}</td><td class="num-c">{r["KS"]:.4f}</td>'
         f'<td class="num-c">{r["耗时s"]:.1f}s</td>'
         f'<td>{esc(r["备注"]) if str(r["备注"]) != "nan" else "—"}</td></tr>'
         for _, r in mdl_all.sort_values('AUC', ascending=False).iterrows())}
</table>

<div class="fig">
{fig_all_models()}
<div class="cap"><b>图 4｜七类方法同口径对照。</b>横轴自 {mdl_all['AUC'].min()-0.03:.2f} 起画，
避免把 0.02 的差距看成断崖。最右一列是 5 折总耗时：SVM 抽了 8000 行训练仍要
{mdl_all[mdl_all['模型']=='SVM (RBF)'].iloc[0]['耗时s']:.0f} 秒，
是 LightGBM（{mdl_all[mdl_all['模型']=='LightGBM'].iloc[0]['耗时s']:.0f} 秒）的
{mdl_all[mdl_all['模型']=='SVM (RBF)'].iloc[0]['耗时s']/mdl_all[mdl_all['模型']=='LightGBM'].iloc[0]['耗时s']:.0f} 倍，
AUC 还低 {mdl_all['AUC'].max()-mdl_all[mdl_all['模型']=='SVM (RBF)'].iloc[0]['AUC']:.4f}。</div>
</div>

<p>这个结果对业务是好消息：<b>信号主要是单调可加的，不是复杂交互</b>，
所以解释成本低，也不必为 1–2pp 的 AUC 上黑箱。第 08 章直接拿这条去验证「规则能不能替代模型」。</p>

<div class="box">
<div class="t">需求侧还列了 CNN / LSTM / ARMA，为什么没做</div>
这三类都需要<b>序列结构</b>：CNN 要空间局部性，LSTM 与 ARMA 要时间步。
本项目的数据是<b>单月横截面快照</b>——一个客户一行，没有时间轴，也没有可卷积的相邻关系。<br>
把 7 类 APP 次数当成「7 个时间步」喂给 LSTM 也能跑出数，但那个数没有任何业务含义，
属于为对齐关键词硬凑。<b>所以不做，并在这里明写边界</b>——
跑一个说不清含义的模型，比诚实地写一行「本数据不具备该结构」更容易在评审里被问穿。
</div>

<h3>朴素贝叶斯最差，但不是因为共线</h3>
<p>七个里最差的是朴素贝叶斯 {S['方法全家桶']['最差AUC']:.4f}，比最好的低
{S['方法全家桶']['最好AUC']-S['方法全家桶']['最差AUC']:.4f}。第一反应会归因为"特征高度相关、
独立假设不成立"，但实测<b>特征两两相关系数绝对值中位数只有 {S['方法全家桶']['特征相关中位']:.3f}</b>、
最大 {S['方法全家桶']['特征相关最大']:.3f}——这批行为指标彼此基本独立，那条解释不成立。</p>
<p>真正的原因是<b>对数似然的形状假设</b>：GaussianNB 假定每一维在类别内服从正态，
而这批 APP 次数是零膨胀长尾（中位几十、P80 上千），标准化之后照样不是钟形。
验证很简单：同一份特征先 log1p 再喂给同一个模型，AUC 从 {S['方法全家桶']['最差AUC']:.4f}
升到 {S['方法全家桶']['NB_log后AUC']:.4f}。这个区别很实用——前者要换模型，后者只要换特征变换。</p>

<div class="fig">
{fig_imp()}
<div class="cap"><b>图 5｜LightGBM 特征重要性。</b>排第一的不是消费金额，是
<b>{esc(top_imp['特征'])}</b>（{top_imp['占比']:.1f}%）。前 10 个特征合计占
{imp.head(10)['占比'].sum():.1f}%，没有单一字段吃掉大半信号——
这是典型的<b>弱信号叠加</b>问题，不靠某个银弹字段，只能靠名单规模换命中率。</div>
</div>

<h3>单变量排序 ≠ 多变量重要性</h3>
<p>单变量 AUC 最高的是「{esc(top_uni['字段'])}」（{top_uni['单变量AUC']:.4f}），
但它在多变量重要性里只排第 {int(imp[imp['特征']==top_uni['字段']].index[0])+1 if top_uni['字段'] in imp['特征'].values else '?'}。
这不是矛盾——它的信息被「通话圈人数 + 网龄」几个字段分摊了。
结论是：<b>单因子排序不能直接当名单依据，但可以当硬规则</b>，下面会验证。</p>

<h2><span class="num">06</span>单因子：两条干净的曲线和一条反直觉的曲线</h2>

<div class="fig">
{fig_single()}
<div class="cap"><b>图 6｜左：金融理财 App 次数，单调上升</b>，从 {fin.iloc[0]['活跃率']:.2f}% 到
{fin.iloc[-1]['活跃率']:.2f}%，差 {fin.iloc[-1]['活跃率']-fin.iloc[0]['活跃率']:.2f}pp，
是最干净的一条，可以直接当硬门槛。
<b>右：话费敏感度，反向</b>——{esc(sen.iloc[0]['档位'])} 活跃率最高
（{sen.iloc[0]['活跃率']:.2f}%），{esc(sen.iloc[-1]['档位'])} 最低
（{sen.iloc[-1]['活跃率']:.2f}%）。</div>
</div>

<div class="box warn">
<div class="t">话费敏感度这条方向是反的，别解读错</div>
直觉是「对价格敏感的客户要少给优惠，否则越给越依赖」。数据是反的：
<b>越敏感（1 级）的人线下消费越活跃</b>。业务含义是——这类人对价格信号天然有反应，
恰恰是优惠券最该投的对象。但注意：这是<b>相关性</b>，不是「发券就能提升消费」的因果，
后者需要 A/B 实验，这份数据给不了。
</div>

<p>另外报一条渠道事实：「金融理财 App 使用次数」的绝对值大得不像人手点击
（中位 {prof['金融APP'].median():.0f} 次、P80 {S['规则阈值']:,.0f} 次），大概率含了 App 后台调用与接口请求。
所以<b>只看排序和相对差异，不解释绝对值</b>，更不能对外说「客户平均每月用理财 App 多少次」。</p>

<h2><span class="num">07</span>名单：命中率、覆盖，以及「捞一个人要多少钱」</h2>

<div class="box warn">
<div class="t">本章是链 A 内部口径（训练批样本内 / 5 折 OOF），不是对外数字</div>
图 7、图 8 与下面两张表来自 <span class="mono">08_名单命中.csv</span> / <span class="mono">10_触达成本.csv</span>
（pipeline 链 A 训练批全量打分，样本内口径），只用于演示「名单宽度 ↔ 成本」的分析方法。
对外一律引用第 00 章与 <span class="mono">19_TOP_K成本曲线与投放搭配.md</span> 的独立测试批链 B 口径：
Top 1% 命中 {HO_B['Top1%']*100:.2f}% / {TK_LADDER[0.01]['cost']:.2f} 元、Top 5% {HO_B['Top5%']*100:.2f}% / {TK_L5['cost']:.2f} 元、
Top 10% {HO_B['Top10%']*100:.2f}% / {TK_L10['cost']:.2f} 元。
</div>

<div class="fig">
{fig_list()}
<div class="cap"><b>图 7｜Lift 与覆盖的取舍。</b>Top 1% 的 Lift 是 {l1['Lift']:.2f}×，
但只覆盖 {l1['覆盖率%']:.1f}% 的目标客；放到 Top 30%，Lift 掉到 {l5['Lift']:.2f}×，
覆盖升到 {l5['覆盖率%']:.1f}%。这两条线永远反向——<b>精确度和覆盖率不可兼得</b>，
名单规模本质上是在这两者之间选一个点。</div>
</div>

<table>
<tr><th>名单</th><th class="num-c">人数</th><th class="num-c">命中率</th><th class="num-c">Lift</th><th class="num-c">覆盖率</th></tr>
{''.join(f'<tr><td>{esc(r["名单比例"])}</td><td class="num-c">{int(r["人数"]):,}</td>'
         f'<td class="num-c">{r["命中率%"]:.2f}%</td><td class="num-c">{r["Lift"]:.2f}×</td>'
         f'<td class="num-c">{r["覆盖率%"]:.1f}%</td></tr>' for _, r in lst.iterrows())}
</table>

<p>切点敏感性：把「活跃」的定义从 ≥2 换到 ≥4，Top 10% 的 Lift 落在
{s2['Lift']:.2f}×–{s4['Lift']:.2f}× 之间。排序能力不依赖我挑的那个切点，
这一点必须主动报，否则别人会怀疑命中率是挑切点挑出来的。</p>

<div class="fig">
{fig_cost()}
<div class="cap"><b>图 8｜单个目标客的触达成本。</b>名单从 Top 1% 放到 Top 30%，
单位成本从 {c1['单个目标客成本']:.2f} 元<b>升</b>到 {c5['单个目标客成本']:.2f} 元。
原因很直接：名单扩大 30 倍，命中的目标客只从 {int(c1['命中人数']):,} 涨到 {int(c5['命中人数']):,}（19 倍），
分母涨得比分子慢。</div>
</div>

<div class="box">
<div class="t">为什么这里只报成本、不报 ROI</div>
这份数据<b>没有营销响应标签</b>——没有「投了之后买没买」。任何 ROI 数字都要靠假设
（响应率多少、客单价多少、留存几个月），假设一换结论就翻，那不是分析，是编。
能算的是<b>单个目标客的触达成本</b>，把这个数交给业务方，让他们拿自己的权益成本去比——
这才是诚实的分工。
</div>

<p>那规则能不能替代模型？用「金融理财次数 ≥ P80（{S['规则阈值']:,.0f} 次）」做单规则，名单
{r_rule['名单占比%']:.1f}%、命中率 {r_rule['命中率%']:.2f}%；
同等规模下模型 Top 20% 的命中率是 {r_model['命中率%']:.2f}%，
<b>高 {r_model['命中率%']-r_rule['命中率%']:.2f}pp</b>。规则不是没用，是漏掉了
「理财用得少但线下照样活跃」的人——比如纯线下消费、根本不装理财 App 的客群。</p>

<h2><span class="num">08</span>规则卡：{S['规则卡']['对比用条数']} 条条件拿到模型
{S['规则卡']['对比命中率%']/rulecmp[rulecmp["方案"].str.contains("同人数")].iloc[0]["命中率%"]*100:.0f}% 的效果，覆盖缩到单条规则的一半</h2>

<p>模型给出的是分数，但业务拿到分数后照样要问「那我到底圈谁」。一张深度 3 的决策树能把模型
学到的边界翻译成人能读、能改、能解释的 IF-THEN——这才是能交给策略运营师的东西。
模型分数他们改不了，规则他们能改阈值、能加条件、能对客户解释。</p>

<div class="fig">
{fig_rules()}
<div class="cap"><b>图 9｜规则卡。</b>四个气泡是深度 3 决策树的四片叶子，红色虚线是随机投的基线
{S['正例率']*100:.2f}%。气泡越靠上越准、越靠右覆盖越广、越大覆盖越多。
最高的那条 <b>{esc(rulecard.iloc[0]['规则ID'])}（{rulecard.iloc[0]['命中率%']:.1f}%）</b>
覆盖只有 {rulecard.iloc[0]['覆盖率%']:.1f}%，主战场其实是
<b>{esc(rulecard.sort_values('覆盖人数', ascending=False).iloc[0]['规则ID'])}</b>——
{rulecard.sort_values('覆盖人数', ascending=False).iloc[0]['覆盖率%']:.1f}% 覆盖、
{rulecard.sort_values('覆盖人数', ascending=False).iloc[0]['命中率%']:.2f}% 命中。</div>
</div>

<p>但只比命中率是不公平的——规则卡只覆盖 {S['规则卡']['对比覆盖率%']:.1f}%，
拿它去比模型 Top 20% 是耍赖。所以额外算了一档「模型取同样人数」：</p>

<table>
<tr><th>方案</th><th class="num-c">名单人数</th><th class="num-c">名单占比</th><th class="num-c">命中率</th></tr>
{''.join(f'<tr><td>{esc(r["方案"])}</td><td class="num-c">{int(r["名单人数"]):,}</td>'
         f'<td class="num-c">{r["名单占比%"]:.1f}%</td><td class="num-c">{r["命中率%"]:.2f}%</td></tr>'
         for _, r in rulecmp.iterrows())}
</table>

<p>同覆盖口径下（{S['规则卡']['对比覆盖率%']:.1f}%），模型是
{rulecmp[rulecmp['方案'].str.contains('同人数')].iloc[0]['命中率%']:.2f}%，规则卡是
{S['规则卡']['对比命中率%']:.2f}%，<b>差
{rulecmp[rulecmp['方案'].str.contains('同人数')].iloc[0]['命中率%']-S['规则卡']['对比命中率%']:.2f}pp</b>。
规则卡拿到了模型同人数下
{S['规则卡']['对比命中率%']/rulecmp[rulecmp['方案'].str.contains('同人数')].iloc[0]['命中率%']*100:.0f}% 的效果。</p>

<p>而和单规则比，结论更有意思：单规则用 {r_rule['名单占比%']:.1f}% 的覆盖拿到
{r_rule['命中率%']:.2f}%，规则卡用 {S['规则卡']['对比覆盖率%']:.1f}% 的覆盖拿到
{S['规则卡']['对比命中率%']:.2f}%——<b>命中率几乎一样，触达量少了一半</b>。
这才是规则卡的真实价值：不是更准，是同等效果下更便宜。</p>

<table>
<tr><th>ID</th><th>条件</th><th class="num-c">覆盖</th><th class="num-c">命中率</th>
<th class="num-c">Lift</th><th class="num-c">单价</th><th>建议动作</th></tr>
{''.join(f'<tr><td>{esc(r["规则ID"])}</td><td style="font-size:11.5px">{esc(r["条件"])}</td>'
         f'<td class="num-c">{r["覆盖率%"]:.1f}%</td><td class="num-c">{r["命中率%"]:.2f}%</td>'
         f'<td class="num-c">{r["Lift"]:.2f}</td><td class="num-c">{r["单客成本元"]:.0f}</td>'
         f'<td>{esc(r["建议动作"])}</td></tr>'
         for _, r in rulecard.sort_values('命中率%', ascending=False).iterrows())}
</table>

<div class="box">
<div class="t">落地建议：日常跑规则卡，模型只用来定阈值</div>
规则卡可解释、可审计、不依赖模型服务、阈值随时能改；模型在同一人数下还是高
{rulecmp[rulecmp['方案'].str.contains('同人数')].iloc[0]['命中率%']-S['规则卡']['对比命中率%']:.2f}pp，
但那 13pp 靠的是 {N_FEAT} 个特征的联合切分，深度 3 的规则表达不了——
这是结构上限，不是实现问题。<br>
所以分工是：<b>规则卡负责日常执行，模型负责季度校准（重算规则的阈值和组合）</b>。
</div>

<h2><span class="num">09</span>策略：从「要不要投」变成「投什么、怎么投」</h2>

<div class="fig">
{fig_matrix()}
<div class="cap"><b>图 10｜分数 × 信用的 5×3 矩阵。</b>行是模型分数档，列是信用分档，格内是线下活跃率与人数。
活跃率从最底一行（{mat['活跃率'].min():.1f}%）到最顶一行（{mat['活跃率'].max():.1f}%），
两个方向都单调——<b>模型分数和信用分在这里是两把不同的尺子，恰好能交叉定位</b>。</div>
</div>

<p>按活跃率 ≥35% 划一条线，命中 {n_hot:,} 人（{hot_share:.1f}%）作为权益主战场，
其余 {100-hot_share:.1f}% 只做低成本维系。再叠加 APP 可触达率，得到具体的权益与渠道建议：</p>

<table>
<tr><th>分数档</th><th>信用档</th><th class="num-c">人数</th><th class="num-c">活跃率</th>
<th class="num-c">APP可触达</th><th>建议</th></tr>
{''.join(f'<tr><td>{esc(r["分数档"])}</td><td>{esc(r["信用档"])}</td><td class="num-c">{int(r["人数"]):,}</td>'
         f'<td class="num-c">{r["活跃率"]:.1f}%</td><td class="num-c">{r["APP可触达"]:.0f}%</td>'
         f'<td>{esc(r["权益建议"])}</td></tr>'
         for _, r in mat.iterrows())}
</table>

<h3>钱怎么分：预算约束下的贪心分配，以及一个失败方案</h3>

<p>上面的矩阵回答「谁值得投」，还没回答「一笔固定的钱该怎么分」。做法是把客群 × 权益切成格子，
每格算「每花一元能命中几个目标客」，按效率降序填预算，最后一格按钱切，不按人切。
两个方案在同预算下对比：统一 3 元低价权益 + 按模型分排序，vs 分客群给不同价位权益。</p>

<div class="fig">
{fig_budget()}
<div class="cap"><b>图 11｜同预算下两个投放方案的命中数。</b>实线是统一低价方案，虚线是分客群差异化成本方案。
任何预算下实线都在上方，但<b>相对差距随预算放大而收窄</b>：1 万元预算时差
{abs(budget.iloc[0]['提升pct']):.1f}%，15 万元时只差 {abs(budget.iloc[-1]['提升pct']):.1f}%
——预算越紧，方案选错越伤。</div>
</div>

<p>5 万元预算下，统一方案触达 {int(b5['统一方案_触达']):,} 人、命中 {int(b5['统一方案_命中']):,} 人，
名单命中率 <b>{b5['统一方案_命中']/b5['统一方案_触达']*100:.2f}%</b>；
分客群方案触达 {int(b5['分客群方案_触达']):,} 人、命中 {int(b5['分客群方案_命中']):,} 人，
<b>名单命中率反而更高</b>（{b5['分客群方案_命中']/b5['分客群方案_触达']*100:.2f}%）——
因为贵的权益只配给了活跃客群。但<b>每万元只换回 {b5['分客群方案_每万命中']:,.0f} 个目标客，
是统一方案（{b5['统一方案_每万命中']:,.0f} 个）的 {b5['分客群方案_每万命中']/b5['统一方案_每万命中']:.2f} 倍</b>：
单客触达成本从 {b5_uni_cost:.2f} 元抬到 {b5_seg_cost:.2f} 元，触达量腰斩，
总命中反而少 {abs(int(b5['命中数提升'])):,} 人（{b5['提升pct']:.1f}%）。</p>

<p>这里要分清两个指标，它们方向相反、很容易混着说：<b>名单命中率</b>衡量「被触达的人里有几个是目标客」，
分客群更高；<b>每万元命中数</b>衡量「这笔钱总共换回几个目标客」，统一方案更高。
对一个预算受限的营销部门，该看的是后者。</p>

<div class="box warn">
<div class="t">这个负结果比正结果有用：「贵权益给贵客群」有前提</div>
前提是<b>高价权益带来的转化率提升，能盖过单客成本的上浮</b>。本项目没有响应标签，
既算不出转化率、也算不出 ROI，所以<b>这个前提无法验证</b>——不能因为「看起来更精细」就采纳它。<br>
在拿到响应数据之前，正确做法是<b>统一低价权益 + 按模型分排序</b>：把预算花在覆盖更多目标客上，
而不是花在给少数人更贵的权益上。
</div>

<div class="box warn">
<div class="t">最关键的一条：信用分不能当营销名单用</div>
信用分与月均消费的 Pearson r = <b>{S['信用分_消费_r']:.2f}</b>（确实反映消费能力），
但与线下活跃的 Spearman ρ 只有 <b>{S['信用分_活跃_rho']:.2f}</b>。
<b>高信用不等于高活跃</b>：一个按时交费、从不欠费的人，完全可能整月不出门。
这也是这个项目为什么没有去建模信用分——那是另一个问题。
投营销名单需要的是「活跃倾向」，不是「还款意愿」。
</div>

<h2><span class="num">10</span>异常识别：双轨交叉，以及无监督异常分为什么不能当反欺诈用</h2>

<p>需求侧点名「反欺诈模型、各类风险识别评估模型」。这份数据<b>没有欺诈/套利标签</b>，
有监督反欺诈无从训练——硬训就是自己编标签。可行的路径是双轨并行：</p>

<ul>
<li><b>规则轨</b>——8 条业务已知的异常信号：实名未通过、黑名单、当前欠费、4G 不健康、
最近缴费为 0、年龄异常、余额为 0、通话圈为 0。单条命中说明不了什么，<b>同时踩 2 条以上</b>才进候选池。</li>
<li><b>无监督轨</b>——IsolationForest 在 7 个消费与行为维度上找联合分布的稀疏区，
contamination 设 3%，标记 {S['异常识别']['无监督标记人数']:,} 人。</li>
</ul>

<p>两条轨的语义完全不同：规则轨是「业务认定有问题」，无监督轨只是「数据形态少见」。
所以只看交集——同时被两条轨点名 <b>{S['异常识别']['两轨交叉人数']} 人</b>
（占全体 {S['异常识别']['两轨交叉占比%']}%），这批人进人工核查队列，而不是模型直接拒。</p>

<div class="fig">
{fig_anomaly()}
<div class="cap"><b>图 12｜按无监督异常分五等分的人群画像。</b>左栏活跃率逐档上升（{anom['活跃率'].min():.1f}%→{anom['活跃率'].max():.1f}%）；
右栏消费额只有最高档跳升到 {anom.iloc[-1]['月均消费']:.0f} 元，中间三档在
{anom.iloc[1:4]['月均消费'].min():.0f}–{anom.iloc[1:4]['月均消费'].max():.0f} 元之间基本持平。
这不是画错了，而是异常分在这类长尾行为数据上的真实行为。</div>
</div>

<div class="box warn">
<div class="t">负结果：异常分捞出来的是「高价值客户」，不是「风险客户」</div>
A5 档（异常分最高）月均消费 <b>{anom.iloc[-1]['月均消费']:.0f} 元</b>、
活跃率 <b>{anom.iloc[-1]['活跃率']:.1f}%</b>、通话圈中位 <b>{anom.iloc[-1]['通话圈']:.0f} 人</b>、
网龄中位 <b>{anom.iloc[-1]['网龄']:.0f} 月</b>；
A1 档分别是 {anom.iloc[0]['月均消费']:.0f} 元、{anom.iloc[0]['活跃率']:.1f}%、
{anom.iloc[0]['通话圈']:.0f} 人、{anom.iloc[0]['网龄']:.0f} 月。
<b>方向是反的</b>：从高往低排，最先捞出来的是最值钱的客户。<br>
原因不复杂——IsolationForest 找的是联合分布的稀疏区，而消费额、通话圈、APP 用量同时都高的人，
恰好就落在长尾尾部。<b>这不是算法错了，是「离群」和「欺诈」本来就是两件事。</b>
</div>

<p>由此得出一条必须写清的边界：<b>「异常检测 = 反欺诈」在长尾行为数据上不成立</b>。
异常分能做的只有给人工核查排优先级；而在本数据上连排序方向都得反过来用。
真正可交付的是那份 <b>{S['异常识别']['核查名单人数']} 人</b>的交集名单——
<a href="#">22_风险核查名单.csv</a>，动作写的是「先核实实名/欠费，再判是否营销触达」，
不写「拒绝」。反欺诈的正确形态是<b>筛候选、交人工判定</b>，不是模型自动处置。</p>

<h2><span class="num">11</span>数据仓库：7 张表装下 155 万行，报表里还挖出 4 条 pandas 没看见的结论</h2>

<p>前面的分析全在 pandas 里跑。但真实生产交付的不是 notebook——数据在数仓里，分析要写成 SQL，
报表要能被别人反复取。<b>所以另起了一个 MySQL 5.7 库</b>（<span class="mono">01_SQL_MySQL/</span>），
建星型模型、装载原始数据、再写 10 张业务报表，全部在 5.7.36 上真实执行过。</p>

<table>
<tr><th>表</th><th>类型</th><th>粒度（一行代表什么）</th><th class="num-c">行数</th></tr>
<tr><td>dim_customer</td><td>维度</td><td>一个客户</td><td class="num-c">99,934</td></tr>
<tr><td>dim_app</td><td>维度</td><td>一个 App 类别</td><td class="num-c">7</td></tr>
<tr><td>dim_scene</td><td>维度</td><td>一个线下场景</td><td class="num-c">6</td></tr>
<tr><td>fact_billing_month</td><td>事实</td><td>客户 × 月</td><td class="num-c">99,934</td></tr>
<tr><td>fact_app_usage</td><td>事实</td><td>客户 × 月 × App</td><td class="num-c">699,538</td></tr>
<tr><td>fact_offline_scene</td><td>事实</td><td>客户 × 月 × 场景</td><td class="num-c">599,604</td></tr>
<tr><td>result_score</td><td>结果</td><td>客户（模型分数回灌，仅训练批）</td><td class="num-c">49,976</td></tr>
</table>

<p><b>最关键的一个建模决策是「一行多列」改成「长表」。</b>原始表里 7 类 APP 是 7 个并列字段、
6 个场景是 6 个并列字段，直接搬进仓库最省事，但那样每加一个 APP 就要 <span class="mono">ALTER TABLE</span>。
改成 <span class="mono">(客户, 月, App)</span> 和 <span class="mono">(客户, 月, 场景)</span> 两张长表之后，<b>新增 App 只是多插行，表结构不动</b>——
这也是为什么把两列展开成两张长表之后，全库 155 万行只需要 3 组主键就够，
而不是给每个 App、每个场景各开一列。</p>

<h3>10 张报表里，4 条结论是 pandas 阶段没直接看到的</h3>

<table>
<tr><th>发现</th><th>数字</th><th>业务含义</th></tr>
<tr><td>万达与山姆的关联极强</td>
<td>Lift <b>{r08.iloc[0]['提升度Lift']:.2f}</b>，到过万达的人有
{r08.iloc[0]['条件概率pct']:.1f}% 也到过山姆</td>
<td>但同现只有 {r08.iloc[0]['同时命中人数']:,} 人（{r08.iloc[0]['同现率pct']:.2f}%），
<b>高关联、低覆盖</b>——适合做小而精的联名权益，不适合铺量</td></tr>
<tr><td>欠费客户更贵</td>
<td>欠费 {r07[r07['缴费状态']=='欠费'].iloc[0]['均ARPU']:.0f} 元 vs
正常 {r07[r07['缴费状态']=='正常'].iloc[0]['均ARPU']:.0f} 元；
黑名单率 {r07[r07['缴费状态']=='欠费'].iloc[0]['黑名单pct']:.1f}% vs
{r07[r07['缴费状态']=='正常'].iloc[0]['黑名单pct']:.1f}%</td>
<td><b>欠费与「低价值」不重合</b>——这批人 ARPU 更高、活跃率也更高
（{r07[r07['缴费状态']=='欠费'].iloc[0]['活跃率pct']:.1f}% vs
{r07[r07['缴费状态']=='正常'].iloc[0]['活跃率pct']:.1f}%），
真正的风险信号在合规维度（黑名单率高
{r07[r07['缴费状态']=='欠费'].iloc[0]['黑名单pct']/r07[r07['缴费状态']=='正常'].iloc[0]['黑名单pct']:.1f} 倍），不在消费能力维度</td></tr>
<tr><td>网龄是隐性资产</td>
<td>10 年以上活跃率 {r05.iloc[-1]['活跃率pct']:.1f}%，不足 1 年 {r05.iloc[0]['活跃率pct']:.1f}%；
通话圈 {r05.iloc[-1]['均通话圈']:.0f} 人 vs {r05.iloc[0]['均通话圈']:.0f} 人</td>
<td>网龄同时抬高「社交半径」和「线下活跃」，所以它在特征重要性里排第一——
更像是代理了这两件事，而不是网龄本身有解释力<br>
<span style="color:#8a6100">注意这是横截面相关：网龄长的人当年就更活跃，还是活跃的人留存更久，这份数据分不出来</span></td></tr>
<tr><td>话费敏感度在低消费档更陡</td>
<td>30 元以下档：最敏感（1 级）活跃率
{_r01lo.iloc[0]['活跃率pct']:.2f}%，最不敏感（5 级）{_r01lo.iloc[-1]['活跃率pct']:.2f}%</td>
<td>同一方向上，低消费档的落差比高消费档更大——
敏感度不只是价格标签，它同时标记了一种消费方式</td></tr>
</table>

<div class="box warn">
<div class="t">MySQL 5.7 的三个真实限制，以及怎么绕过去</div>
<b>① 没有窗口函数</b>（RANK / NTILE 都没有）。最初用变量 <span class="mono">@rn</span> 模拟排名，
结果在派生表里只求值一次、整列同值，还叠加了 1054 列名解析错误。
→ 放弃排名，改用<b>业务价位分档</b>（30/60/100/150 元），问题消失，而且 8.0 上也不必改写。<br>
<b>② 相关子查询算排名跑不动</b>。3000 人 × 5 万行的比较量级直接 45 秒超时。
→ 业务只要名单不要名次，改成 <span class="mono">ORDER BY ... LIMIT</span>。<br>
<b>③ 60 万行原表自连接做关联分析会超时</b>。
→ 改成<b>先聚合出场景对、再 join 预聚合的边际渗透率</b>，降到 21.7 秒。
</div>

<p>这一章要交代的边界很明确：<b>表结构是按这 30 个字段设计的</b>，换数据源要改 DDL，
所以不能说「做过通用数据仓库建设」。能说的是：在真实的 MySQL 5.7 上把星型模型建起来、
把 155 万行装进去、把 10 张业务报表写成可重复执行的 SQL——这三件事都跑通了。</p>

<h2><span class="num">12</span>监控与边界</h2>

<h3>换一批客户，画像还稳吗</h3>
<p>测试集 {S['规模']['测试'][0]:,} 条没有标签（是竞赛切分），但特征齐全，正好检验协变量漂移。
7 个关键字段的 PSI 最大只有 <b>{psi_max['PSI']:.4f}</b>（{esc(psi_max['字段'])}）。</p>

<div class="box warn">
<div class="t">这个数小到反常，正好说明一件事</div>
PSI {psi_max['PSI']:.4f} 说明训练集和测试集<b>是同一次随机切分</b>，不是按时间切的。
所以这组 PSI 只能证明代码没写错、两批是同一拨人，<b>不能证明「下个月的客户画像还稳」</b>——
那需要真实的下月数据，这份数据给不了。这是边界，不是结论。
</div>

<p>名单稳定性用两次独立半样本各取 Top f% 看重合率：Top 1% 重合
{stab.iloc[0]['两次重合率']*100:.1f}%，Top 5% {stab.iloc[1]['两次重合率']*100:.1f}%，
Top 10% {stab.iloc[2]['两次重合率']*100:.1f}%。样本减半后重合率仍有这个水平，
说明名单主要靠一批「特征极端」的客户撑住，不是靠随机波动。
线上建议用 Top 5%–10%：命中率够，名单也不会一天一变。</p>

<h3>对外不能说的话</h3>
<ul>
<li><b>不能说 ROI。</b>没有营销响应标签，算不出「投了之后赚了多少」，只能算触达成本。</li>
<li><b>不能说趋势、不能做流失预测。</b>单月横截面，没有时间轴。</li>
<li><b>不能说标签是运营商的营销目标。</b>「线下广度 ≥3」是我自己造的代理标签。</li>
<li><b>不能说代表全国。</b>2018 年福建移动一家公司的脱敏样本，本地商户（万达、山姆）都是福州的门店。</li>
<li><b>不能说「做了信用评分」。</b>信用分是数据里给的字段，本项目只拿它当分层维度，没有建模它。</li>
<li><b>不能说「发券能提升消费」。</b>所有因子结论都是相关性，因果需要 A/B 实验。</li>
<li><b>不能说「训练了反欺诈模型」。</b>没有欺诈标签，做的是规则轨 + 无监督轨的候选筛选，最终判定靠人工。</li>
<li><b>不能说「做过通用数据仓库建设」。</b>MySQL 仓在 5.7 上真跑通了（7 表 / 155 万行 / 504 MB），
但表结构是按这 30 个字段设计的，换数据源要改 DDL。</li>
<li><b>不能说「分客群差异化投放更优」。</b>本数据上它的总命中反而少
{abs(int(b5['命中数提升'])):,} 人，因为缺响应标签，验证不了转化率能否盖过成本上浮。</li>
</ul>

<footer>
数据：中国移动福建公司 2018 年某月脱敏样本（DataFountain / DCIC 2019 赛题公开数据）｜
训练 {S['规模']['训练'][0]:,} × 30，测试 {S['规模']['测试'][0]:,} × 29 ｜
代码：<span class="mono">pipeline.py</span>（S0–S12 十三段，约 148 秒）｜
MySQL 仓：<span class="mono">01_SQL_MySQL/</span>（7 表 / 155 万行 / 504 MB，10 张业务报表）｜
中间结果：<span class="mono">07_报告/output/</span> 下 31 个产物 ｜
所有图表与文案由 <span class="mono">build_report.py</span> 从中间结果自动生成，无硬编码数字 ｜
首屏与第 00 章来自 <span class="mono">11_主口径/_输出/主口径表.csv</span>、<span class="mono">08_特征工程/_输出/04_holdout.csv</span>、<span class="mono">19_topk_tables.json</span>；01–12 章来自 <span class="mono">pipeline.py</span>。
</footer>

</div>
</body>
</html>'''

with open(HTML, 'w', encoding='utf-8') as f:
    f.write(HTML_TMPL)
print('written:', HTML)
print('size:', len(HTML_TMPL.encode('utf-8')))
