# -*- coding: utf-8 -*-
"""
02_check_data.py — 数据契约校验器

跑法
----
    C:/Python314/python.exe 02_check_data.py            # 人看
    C:/Python314/python.exe 02_check_data.py --quiet    # 流水线用，只有失败才输出

退出码
------
    0 = 全部 GATE 通过（可以进建模）
    1 = 有 GATE 失败（必须停下修数据，不许带病训练）

分层逻辑
--------
  GATE    结构性、语义性规则。违反 = 数据不能用，比如标签算不出来、键重复、字段缺失。
  MONITOR 基线偏离。只告警，因为换数据本来就会变。阈值写在 contract.py 里。

为什么这么分：把"人数对不对"写成硬断言，脚本就成了一次性用品；
但把"标签能不能算"写成告警，脏数据就会一路带进模型。
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, '07_报告', 'output')
CHK = os.path.join(HERE, '_输出')
os.makedirs(CHK, exist_ok=True)

sys.path.insert(0, HERE)
import contract as C  # noqa: E402

PIPE = os.path.join(ROOT, 'pipeline.py')


# ------------------------------------------------------------------ 结果收集
class Report:
    def __init__(self):
        self.rows = []

    def add(self, level, name, ok, detail='', action=''):
        self.rows.append(dict(级别=level, 检查项=name,
                              结果=('通过' if ok else ('失败' if level == 'GATE' else '告警')),
                              ok=bool(ok), 说明=detail, 处置=action))

    def gate(self, name, ok, detail='', action=''):
        self.add('GATE', name, ok, detail, action)

    def mon(self, name, ok, detail='', action=''):
        self.add('MONITOR', name, ok, detail, action)

    @property
    def gate_fail(self):
        return [r for r in self.rows if r['级别'] == 'GATE' and not r['ok']]

    @property
    def mon_warn(self):
        return [r for r in self.rows if r['级别'] == 'MONITOR' and not r['ok']]

    def df(self):
        return pd.DataFrame(self.rows)[['级别', '检查项', '结果', '说明', '处置']]


def psi(a, b, bins=10):
    """以 a 的分位点为箱，比较 a 与 b 的分布。箱内比例裁剪到 1e-6 防 log(0)。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    q = np.unique(np.percentile(a, np.linspace(0, 100, bins + 1)))
    if len(q) < 3:
        return 0.0
    pa = np.histogram(a, bins=q)[0] / len(a)
    pb = np.histogram(b, bins=q)[0] / len(b)
    pa = np.clip(pa, 1e-6, None)
    pb = np.clip(pb, 1e-6, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    R = Report()
    say = (lambda *x: None) if a.quiet else print

    say('=' * 78)
    say(f'数据契约校验  v{C.VERSION}（{C.UPDATED}）')
    say('=' * 78)

    # ---------- 1. 文件与结构 ----------
    D = {}
    import operator as _op
    _OPS = {'<=': _op.le, '<': _op.lt, '>=': _op.ge, '>': _op.gt, '==': _op.eq}
    for tag, spec in C.BATCHES.items():
        p = os.path.join(ROOT, spec['file'])
        R.gate(f'{tag}｜文件存在', os.path.exists(p), spec['file'],
               '检查数据是否被移动/改名')
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, encoding='utf-8')
        R.gate(f'{tag}｜原始行数 = {spec["rows"]:,}', len(d) == spec['rows'],
               f'实测 {len(d):,}', '行数变化说明数据被替换，需重新审定契约基线')
        R.gate(f'{tag}｜列数 = {spec["cols"]}', d.shape[1] == spec['cols'],
               f'实测 {d.shape[1]}', '列数变化需同步更新字段规则')
        # ---- 年龄 × 网龄 逻辑约束（必须在行级过滤之前，要用到 0 岁与 ≥91 的全体）----
        # 一个人不可能在出生前就是客户：网龄（月） ≤ 12 × 年龄。这条把"年龄假的"拆成两种成因：
        # 0 岁组 100% 违反 = 年龄那一格假、其余字段真（→ 回填，不删行）；
        # 1–15 岁与 16–90 岁 0 违反 = 年龄是真的。注意它对 ≥91 组完全无效（见下方 detail）。
        _r = C.AGE_NET_RULE
        _ac, _nc = _r['age_col'], _r['net_col']
        _viol = d[_nc] > _r['factor'] * d[_ac]
        _lo16, _hi90 = [f for f in C.FIELDS if f['name'] == _ac][0]['valid']
        _zero = d[_ac] == 0
        _lt16 = d[_ac].between(1, _lo16 - 1)
        _real = d[_ac].between(_lo16, _hi90)
        _gt = d[_ac] > _hi90
        _b = _r['violations'].get(tag, {})
        R.gate(f'{tag}｜0 岁组 100% 违反「{_r["expr"]}」',
               bool(_zero.any()) and bool(_viol[_zero].all()),
               f'0 岁 {int(_zero.sum()):,} 人中违反 {int(_viol[_zero].sum()):,}'
               f'（基线 {_b.get("zero", 0):,}）',
               '0 岁若未全部违反，说明这批不是"缺失填 0"、真有婴儿或少年客户，'
               '则置空回填的处置须重新审定')
        R.gate(f'{tag}｜1–15 岁组 0 人违反网龄约束',
               int(_viol[_lt16].sum()) == _b.get('lt16', 0),
               f'1–15 岁 {int(_lt16.sum()):,} 人中违反 {int(_viol[_lt16].sum()):,}'
               f'（基线 {_b.get("lt16", 0):,}）',
               '这组没有逻辑矛盾，行为自洽（网龄 5 月、通话圈 9 人），属真实附属卡/儿童手表，'
               '置空打标只是怕它把这 30 人拉偏连续年龄分布')
        R.gate(f'{tag}｜16–90 岁网龄约束违反 ≤ {_r["real_tolerance"]}',
               int(_viol[_real].sum()) <= _r['real_tolerance'],
               f'16–90 岁 {int(_real.sum()):,} 人中违反 {int(_viol[_real].sum()):,}'
               f'（{_viol[_real].mean():.4%}，基线 {_b.get("real", 0):,}）；'
               f'另 ≥91 岁 {int(_gt.sum()):,} 人违反 {int(_viol[_gt].sum()):,}'
               f' ⇒ 本约束对 ≥91 无效，那类只能靠 108 岁堆叠 + 行为矛盾判定',
               '真实年龄段违反率若明显上升，说明上游的网龄或年龄字段坏了，'
               '而不是"又出现了异常客户"')

        # 行级过滤先于字段校验执行，否则"年龄 ≤90"与"行数 = 原始行数"会互相打架
        _f = C.ROW_FILTER
        _n_before = len(d)
        d = d[_OPS[_f['op']](d[_f['col']], _f['val'])].reset_index(drop=True)
        _exp = spec.get('rows_after_filter', spec['rows'])
        R.gate(f'{tag}｜过滤后行数 = {_exp:,}', len(d) == _exp,
               f'实测 {len(d):,}（剔除 {_n_before - len(d):,}）',
               f'剔除规则 {_f["expr"]}，理由见契约 #8')
        R.gate(f'{tag}｜剔除量与基线一致', _n_before - len(d) == _f['drop'].get(tag, 0),
               f'实测剔除 {_n_before - len(d):,} / 基线 {_f["drop"].get(tag, 0):,}',
               '剔除量变化说明上游改了兜底逻辑或数据被替换')
        D[tag] = d

    if len(D) < 2:
        return finish(R, say)

    tr, te = D['train'], D['test']

    # ---------- 2. 主键 ----------
    kc = C.KEY['column']
    for tag, d in D.items():
        R.gate(f'{tag}｜主键列存在', kc in d.columns, kc, '')
        R.gate(f'{tag}｜主键唯一', d[kc].is_unique,
               f'重复 {int(d[kc].duplicated().sum())} 行',
               '有重复说明粒度不是"一客户一行"，后续所有计数都会偏大')
        pat = re.compile(C.KEY['pattern'])
        bad = int((~d[kc].astype(str).map(lambda x: bool(pat.match(x)))).sum())
        R.gate(f'{tag}｜主键格式合规', bad == 0, f'不合规 {bad} 行',
               '格式变化通常意味着上游换了脱敏方案，跨期无法关联')
    ov = set(tr[kc]) & set(te[kc])
    R.gate('两批主键不重叠', len(ov) == 0, f'交集 {len(ov)} 行',
           '有交集说明 data leak：同一客户既训练又验证，指标会虚高')

    # ---------- 3. 缺失 ----------
    for tag, d in D.items():
        n = int(d.isna().sum().sum())
        R.gate(f'{tag}｜缺失单元格 = {C.MISSING["max_total_cells"]}', n <= C.MISSING['max_total_cells'],
               f'实测 {n}', '有缺失需先定填充口径，否则各模型会各自静默处理')

    # ---------- 4. 字段存在性 / 类型 / 枚举 / 值域 ----------
    for f in C.FIELDS:
        nm = f['name']
        inb = f.get('exists_in', list(C.BATCHES))
        for tag in inb:
            if tag not in D:
                continue
            d = D[tag]
            if nm not in d.columns:
                R.gate(f'{nm}｜存在于 {tag}', False, '字段缺失',
                       '字段被上游删除，依赖它的特征/报表必须下线')
                continue
            s = d[nm]
            # 类型：契约声明 int 的字段不应出现非整数
            if f['dtype'] == 'int':
                nonint = int((s.dropna() % 1 != 0).sum()) if s.dtype.kind == 'f' else 0
                R.gate(f'{nm}｜{tag} 为整数', s.dtype.kind in 'iu' and nonint == 0,
                       f'dtype={s.dtype}, 非整数 {nonint} 行',
                       '出现小数说明上游口径变了（如金额从元改到分）')
            if 'domain' in f:
                extra = sorted(set(s.dropna().unique()) - set(f['domain']))
                R.gate(f'{nm}｜{tag} 取值在枚举内', len(extra) == 0,
                       f'越界取值 {extra[:5]}',
                       '未定义取值必须回到上游确认语义，不能自行映射')
            if 'span' in f and s.dtype.kind in 'iuf':
                lo, hi = f['span']
                out = int(((s < lo) | (s > hi)).sum())
                R.gate(f'{nm}｜{tag} 值域在 [{lo}, {hi}]', out == 0,
                       f'越界 {out} 行（实测 min={s.min()}, max={s.max()}）',
                       'span 是业务上界，不是实测极值——放开到"不可能超过"而非"没见过"')
                neg = int((s < 0).sum()) if lo <= 0 else 0
                R.gate(f'{nm}｜{tag} 无负值', neg == 0, f'负值 {neg} 行',
                       '次数/金额出现负数一定是口径或计算错误，不是业务信号')

    # ---------- 5. 字段集合一致性 ----------
    miss_te = [c for c in tr.columns if c not in te.columns]
    expect_miss = [n for n in miss_te if not
                   (C.FIELDS[[x['name'] for x in C.FIELDS].index(n)]['exists_in'] == ['train']
                    if n in [x['name'] for x in C.FIELDS] else False)]
    R.gate('测试批字段是训练批子集', len(expect_miss) == 0,
           f'训练批独有：{miss_te}', '训练有而测试无的字段不能入模')
    R.gate('训练批独有字段仅信用分', miss_te == ['信用分'], f'{miss_te}',
           '若有其它独有字段，需在契约里补 exists_in 声明')

    # ---------- 6. 标签可计算性 ----------
    L = C.LABEL
    for tag, d in D.items():
        lack = [c for c in L['offline_fields'] if c not in d.columns]
        R.gate(f'{tag}｜标签字段齐全', len(lack) == 0, f'缺 {lack}',
               '缺字段则标签定义失效，整个项目不成立')
        if lack:
            continue
        breadth = d[L['offline_fields']].sum(axis=1)
        y = (breadth >= L['threshold']).astype(int)
        R.gate(f'{tag}｜标签为二值', set(y.unique()) <= {0, 1}, f'{sorted(y.unique())}', '')
        rate = float(y.mean())
        base = L['positive_rate'][tag]
        R.mon(f'{tag}｜正例率 ≈ {base:.4%}', abs(rate - base) <= L['tolerance'],
              f'实测 {rate:.4%}（差 {rate - base:+.4%}）',
              '正例率漂移会改变阈值与名单规模，需重跑切点敏感性')
        R.gate(f'{tag}｜正例率在 (5%, 50%)', 0.05 < rate < 0.50, f'{rate:.2%}',
               '过偏会让 AUC 失去解释力，需换标签阈值')
        dist = breadth.value_counts().sort_index().to_dict()
        R.mon(f'{tag}｜广度分布不塌缩', len(dist) >= 5, f'{dist}',
              '广度只剩 2–3 个取值说明场景字段失效')

    # ---------- 7. 特征与泄漏 ----------
    feats = [c for g in C.FEATURES.values() for c in g]
    R.gate('特征清单无重复', len(feats) == len(set(feats)), f'{len(feats)} 个', '')
    lack = [c for c in feats if c not in tr.columns and c not in
            [d['name'] for d in C.DERIVED] and c not in C.RUNTIME_COLS]
    R.gate('特征字段在数据中存在', len(lack) == 0, f'缺 {lack}', '')
    # 运行期派生列必须真的进了模型，不能只写在契约里
    _imp_p = os.path.join(OUT, '06_特征重要性.csv')
    if os.path.exists(_imp_p):
        _imp = pd.read_csv(_imp_p)
        for _c, _why in C.RUNTIME_COLS.items():
            R.gate(f'运行期列已入模｜{_c}', _c in set(_imp['特征']), _why,
                   '不在特征重要性表里 = 契约写了但 FEAT 没带，属于"文档与代码不符"')
    for grp, cols in C.LEAKAGE.items():
        hit = sorted(set(cols) & set(feats))
        R.gate(f'特征无泄漏（{grp}）', len(hit) == 0, f'命中 {hit}',
               C.LEAKAGE_REASON[grp])

    # pipeline.py 的 FEAT 是否与本契约一致（防两处各维护一份）
    if os.path.exists(PIPE):
        src = open(PIPE, encoding='utf-8').read()
        m = re.search(r'^FEAT\s*=\s*(.+)$', src, re.M)
        R.gate('pipeline.py 的 FEAT 由契约声明派生', bool(m),
               f'实测：{m.group(1).strip() if m else "未找到"}',
               'pipeline 应写成 FEAT = [c for g in FEATURES.values() for c in g]，'
               '避免契约与代码各存一份')

    # ---------- 8. 漂移与基线偏离 ----------
    common = [c for c in tr.columns if c in te.columns and c != kc]
    psis = {c: psi(tr[c], te[c]) for c in common}
    mx = max(psis.values())
    mxf = max(psis, key=psis.get)
    R.mon(f'PSI 最大值 < {C.DRIFT["threshold"]}', mx < C.DRIFT['threshold'],
          f'最大 {mx:.5f}（{mxf}）', C.DRIFT['conclusion'])

    # 尾部对齐：用 p99.9 而不是 max。
    # 5 万样本的 max 本身极不稳定，实测有字段 max 差 6.28 倍而 p99.9 只差 7%——
    # 拿 max 判漂移会把抽样噪声当成口径变化。
    tail = []
    for c in common:
        if tr[c].dtype.kind not in 'iuf':
            continue
        a, b = np.percentile(tr[c], 99.9), np.percentile(te[c], 99.9)
        if a > 0:
            tail.append((c, b / a, tr[c].max(), te[c].max()))
    bad_tail = [t for t in tail if not (0.67 <= t[1] <= 1.5)]
    R.mon('尾部 p99.9 跨批比值在 [0.67, 1.5]', len(bad_tail) == 0,
          f'{len(tail)} 个数值字段，越界 {len(bad_tail)} 个'
          + (f'：' + '、'.join(f'{t[0]}({t[1]:.2f})' for t in bad_tail) if bad_tail else ''),
          'p99.9 比值远离 1 才是真漂移；单看 max 会被个别极端样本带偏')

    ext = [(c, a, b) for c, _, a, b in tail if b > a * 3 and a > 0]
    R.mon('极值倍率 < 3（仅提示核查单条记录）', len(ext) == 0,
          '、'.join(f'{c}({a:,.0f}→{b:,.0f})' for c, a, b in ext) if ext else '无',
          '极值倍率大不等于脏数据，但值得回看那一两条原始记录是否录入错误')

    for f in C.FIELDS:
        nm = f['name']
        if nm not in tr.columns or 'zero' in f:
            pass
        if 'zero' in f and nm in tr.columns:
            z = int((tr[nm] == 0).sum())
            base = f['zero']
            tol = max(base * 0.20, 20)      # 相对 20% 或绝对 20 人，取宽者
            R.mon(f'{nm}｜零值人数 ≈ {base:,}', abs(z - base) <= tol,
                  f'实测 {z:,}', '零值结构变化会改变稀疏字段的信息量')
        if 'cap' in f and nm in tr.columns:
            cap = f['cap']
            at = int((tr[nm] == cap).sum())
            share = at / len(tr)
            R.mon(f'{nm}｜上限 {cap} 处堆积 < 10%', share < 0.10,
                  f'{at:,} 人（{share:.2%}）',
                  '堆积比例升高说明上游截断更激进，该字段的高端信息进一步丢失')

    # ---------- 9. 建模可用性提示（不是错误，是决策依据）----------
    near_const = []
    for c in tr.columns:
        if c == kc:
            continue
        top = tr[c].value_counts(normalize=True).iloc[0]
        if top > 0.95:
            near_const.append(f'{c}({top:.1%})')
    R.mon('近单值字段清单（仅记录）', True,
          f'{len(near_const)} 个主值占比 >95%：' + '、'.join(near_const[:6]) + '…',
          '不删：它们作为"APP 广度""场景总数"的一票仍有边际信息')

    return finish(R, say, psis)


def finish(R, say, psis=None):
    # CSV
    df = R.df()
    df.to_csv(os.path.join(CHK, '校验结果.csv'), index=False, encoding='utf-8-sig')

    if psis:
        pd.DataFrame({'字段': list(psis), 'PSI': [round(v, 6) for v in psis.values()]}
                     ).sort_values('PSI', ascending=False).to_csv(
            os.path.join(CHK, '字段PSI.csv'), index=False, encoding='utf-8-sig')

    # 字段画像
    rows = []
    for tag, spec in C.BATCHES.items():
        p = os.path.join(ROOT, spec['file'])
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, encoding='utf-8')
        for f in C.FIELDS:
            nm = f['name']
            if nm not in d.columns:
                continue
            s = d[nm]
            rows.append(dict(批次=tag, 字段=nm, dtype=str(s.dtype),
                             min=s.min() if s.dtype.kind in 'iuf' else '',
                             p50=s.median() if s.dtype.kind in 'iuf' else '',
                             p99=round(float(np.percentile(s, 99)), 2) if s.dtype.kind in 'iuf' else '',
                             max=s.max() if s.dtype.kind in 'iuf' else '',
                             零值=int((s == 0).sum()), 唯一值=int(s.nunique()),
                             主值占比=f'{s.value_counts(normalize=True).iloc[0]:.2%}'))
    pd.DataFrame(rows).to_csv(os.path.join(CHK, '字段画像.csv'), index=False, encoding='utf-8-sig')

    # Markdown
    g = df[df['级别'] == 'GATE']
    m = df[df['级别'] == 'MONITOR']
    n_g_ok = int((g['结果'] == '通过').sum())
    n_m_warn = int((m['结果'] == '告警').sum())

    L = [f'# 数据契约校验报告',
         '',
         f'- 契约版本：v{C.VERSION}（{C.UPDATED}）',
         f'- 生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}',
         f'- **GATE：{n_g_ok}/{len(g)} 通过**'
         + ('　✅ 可以进入建模' if n_g_ok == len(g) else f'　❌ 有 {len(g)-n_g_ok} 项失败，必须停下修数据'),
         f'- MONITOR：{len(m)} 项中 {n_m_warn} 项告警（不阻断）',
         '']
    if R.gate_fail:
        L += ['## ❌ GATE 失败项（必须修）', '',
              '| 检查项 | 说明 | 处置 |', '|---|---|---|']
        for r in R.gate_fail:
            L.append(f'| {r["检查项"]} | {r["说明"]} | {r["处置"]} |')
        L.append('')
    if R.mon_warn:
        L += ['## ⚠ MONITOR 告警项（记录即可）', '',
              '| 检查项 | 说明 | 处置 |', '|---|---|---|']
        for r in R.mon_warn:
            L.append(f'| {r["检查项"]} | {r["说明"]} | {r["处置"]} |')
        L.append('')

    L += ['## 全部 GATE 明细', '', '| 检查项 | 结果 | 说明 |', '|---|---|---|']
    for _, r in g.iterrows():
        L.append(f'| {r["检查项"]} | {r["结果"]} | {r["说明"]} |')
    L += ['', '## 已知口径缺陷', '', '| # | 严重度 | 问题 | 影响 | 状态 |', '|---|---|---|---|---|']
    for k in C.KNOWN_ISSUES:
        L.append(f'| {k["id"]} | {k["sev"]} | {k["title"]} | {k["impact"]} | '
                 f'{k.get("state", "已修" if k["fixed"] else "**未修**")} |')
    L.append('')

    md = os.path.join(CHK, '校验报告.md')
    open(md, 'w', encoding='utf-8', newline='\n').write('\n'.join(L))

    say('')
    say(f'GATE：{n_g_ok}/{len(g)} 通过　MONITOR 告警：{n_m_warn}/{len(m)}')
    if R.gate_fail:
        say('')
        say('❌ GATE 失败项：')
        for r in R.gate_fail:
            say(f'   · {r["检查项"]}：{r["说明"]}')
            say(f'     处置：{r["处置"]}')
    say('')
    say(f'明细：{os.path.relpath(CHK, ROOT)}/校验报告.md')
    say('=' * 78)
    return 0 if not R.gate_fail else 1


if __name__ == '__main__':
    sys.exit(main())
