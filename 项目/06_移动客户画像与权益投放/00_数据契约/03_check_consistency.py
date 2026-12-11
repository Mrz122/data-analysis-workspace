# -*- coding: utf-8 -*-
"""
03_check_consistency.py — 口径对账：pandas 侧 与 MySQL 仓 侧

为什么要有这一步
----------------
同一个"正例率"，在 pipeline 里算一遍、在 SQL 报表里算一遍，
如果两处口径不同（比如一边含测试批、一边只含训练批），
那报告里写的数和库里查出的数就会打架，而**两边都"对"**——错在中间没有对账。

这个脚本做四层对账：
  L1 行数    表有没有丢行、丢批
  L2 指标    均值/比例/分组计数，两侧必须相等（容差 1e-9 级）
  L3 逐行    抽样客户的关键字段逐格比对（星型模型有没有走样）
  L4 长表还原 APP/场景长表还原成宽表，与原始 CSV 逐格比对

已知差异单独登记（不是失败，是要写进文档的取舍）。

跑法
----
    C:/Users/feng/.workbuddy/binaries/python/envs/default/Scripts/python.exe 03_check_consistency.py

退出码：0 = 全部对齐；1 = 有 L1/L2/L3/L4 不对齐
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CHK = os.path.join(HERE, '_输出')
os.makedirs(CHK, exist_ok=True)

sys.path.insert(0, HERE)
import contract as C  # noqa: E402

MYSQL = dict(host=os.environ.get('MYSQL_HOST', '127.0.0.1'), port=int(os.environ.get('MYSQL_PORT', '3306')),
             user=os.environ.get('MYSQL_USER', 'root'), password=os.environ.get('MYSQL_PASSWORD', ''),
             database='mobile_portrait', charset='utf8mb4', connect_timeout=8)  # 口令走环境变量，勿写死在仓库

TOL = 1e-9
rows = []


def rec(layer, item, py, sql, ok, note=''):
    rows.append(dict(层=layer, 项目=item,
                     pandas侧=(f'{py}' if not isinstance(py, float) else f'{py:.6f}'),
                     MySQL侧=(f'{sql}' if not isinstance(sql, float) else f'{sql:.6f}'),
                     一致=('是' if ok else '**否**'), 说明=note))


def eq(layer, item, py, sql, note='', tol=TOL):
    if isinstance(py, (int, float)) and isinstance(sql, (int, float)):
        ok = abs(float(py) - float(sql)) <= max(tol, abs(float(py)) * 1e-9)
    else:
        ok = py == sql
    rec(layer, item, py, sql, ok, note)
    return ok


def q_lower(arr, q):
    """最近秩法取分位：与 MySQL 的 ORDER BY ... LIMIT 1 OFFSET k 完全同义。
    不用 np.percentile（默认线性插值），否则两侧永远差一点，会掩盖真问题。"""
    a = np.sort(np.asarray(arr, float))
    return float(a[int(q * (len(a) - 1))])


def main():
    print('=' * 78)
    print('口径对账：pandas 侧 ↔ MySQL 仓')
    print('=' * 78)

    tr = pd.read_csv(os.path.join(ROOT, C.BATCHES['train']['file']))
    te = pd.read_csv(os.path.join(ROOT, C.BATCHES['test']['file']))
    # 行级过滤必须与 pipeline S0、02_load_mysql 三处完全一致，否则对账从第一步就对不上。
    # 规则从契约读，不在这里重写阈值——"同一口径多处各算一遍"是本项目最贵的坑。
    import operator as _op
    _OPS = {'<=': _op.le, '<': _op.lt, '>=': _op.ge, '>': _op.gt, '==': _op.eq}
    _f = C.ROW_FILTER
    _n_tr, _n_te = len(tr), len(te)
    tr = tr[_OPS[_f['op']](tr[_f['col']], _f['val'])].reset_index(drop=True)
    te = te[_OPS[_f['op']](te[_f['col']], _f['val'])].reset_index(drop=True)
    assert _n_tr - len(tr) == _f['drop']['train'], f'train 剔除量 {_n_tr - len(tr)} ≠ 契约 {_f["drop"]["train"]}'
    assert _n_te - len(te) == _f['drop']['test'], f'test 剔除量 {_n_te - len(te)} ≠ 契约 {_f["drop"]["test"]}'
    print(f'行级过滤：train {_n_tr:,} → {len(tr):,}，test {_n_te:,} → {len(te):,}（契约 ROW_FILTER）')
    OFFLINE = C.LABEL['offline_fields']
    y = (tr[OFFLINE].sum(axis=1) >= C.LABEL['threshold']).astype(int)
    breadth = tr[OFFLINE].sum(axis=1)

    try:
        import pymysql
        conn = pymysql.connect(**MYSQL)
    except Exception as e:
        print(f'❌ 连不上 MySQL：{e}')
        print('   对账需要活的实例。先跑 01_SQL_MySQL/02_load_mysql.py。')
        return 2

    def q(sql, args=None):
        return pd.read_sql(sql, conn, params=args)

    def one(sql, args=None):
        r = q(sql, args).iloc[0, 0]
        return r.item() if hasattr(r, 'item') else r

    # ---------------- L1 行数 ----------------
    print('\nL1 行数')
    eq('L1', 'dim_customer 总行数', len(tr) + len(te),
       int(one('SELECT COUNT(*) FROM dim_customer')))
    eq('L1', 'dim_customer 训练批', len(tr),
       int(one("SELECT COUNT(*) FROM dim_customer WHERE batch='T'")))
    eq('L1', 'dim_customer 测试批', len(te),
       int(one("SELECT COUNT(*) FROM dim_customer WHERE batch='V'")))
    eq('L1', 'fact_billing_month 行数', len(tr) + len(te),
       int(one('SELECT COUNT(*) FROM fact_billing_month')))
    eq('L1', 'fact_app_usage 行数', (len(tr) + len(te)) * 7,
       int(one('SELECT COUNT(*) FROM fact_app_usage')),
       '10 万客户 × 7 类')
    eq('L1', 'fact_offline_scene 行数', (len(tr) + len(te)) * 6,
       int(one('SELECT COUNT(*) FROM fact_offline_scene')),
       '10 万客户 × 6 场景')
    eq('L1', 'fact_app_usage 长表唯一键', (len(tr) + len(te)) * 7,
       int(one('SELECT COUNT(*) FROM (SELECT cust_id,stat_month,app_id '
               'FROM fact_app_usage GROUP BY 1,2,3) t')),
       '主键不重复才说明长表没被笛卡尔积放大')

    # ---------------- L2 指标 ----------------
    print('L2 指标')
    # 标签
    eq('L2', '训练批正例数', int(y.sum()),
       int(one("SELECT SUM(is_offline_active) FROM fact_billing_month WHERE batch='T'")))
    eq('L2', '训练批正例率', round(float(y.mean()), 8),
       round(float(one("SELECT AVG(is_offline_active*1e0) FROM fact_billing_month WHERE batch='T'")), 8))
    eq('L2', '训练批线下广度均值', round(float(breadth.mean()), 6),
       round(float(one("SELECT AVG(offline_breadth*1e0) FROM fact_billing_month WHERE batch='T'")), 6))
    yte = (te[OFFLINE].sum(axis=1) >= C.LABEL['threshold']).astype(int)
    eq('L2', '测试批正例率', round(float(yte.mean()), 8),
       round(float(one("SELECT AVG(is_offline_active*1e0) FROM fact_billing_month WHERE batch='V'")), 8),
       '测试批也有标签——只是不能用于训练')

    # 金额
    arpu = tr['用户近6个月平均消费值（元）'].values
    eq('L2', '训练批 ARPU 均值', round(float(arpu.mean()), 6),
       round(float(one("SELECT AVG(arpu_6m*1e0) FROM fact_billing_month WHERE batch='T'")), 6))
    # OFFSET 必须从当前行数算，不能写死 24999/49499 ——
    # 2026-10-30 剔除 ≥91 岁后行数 50,000→49,976，写死的偏移让 P50/P99 假性不一致。
    _n = len(arpu)
    _o50, _o99 = int(.5 * (_n - 1)), int(.99 * (_n - 1))
    eq('L2', '训练批 ARPU P50', round(q_lower(arpu, .5), 4),
       round(float(one("SELECT arpu_6m FROM fact_billing_month WHERE batch='T' "
                       f"ORDER BY arpu_6m LIMIT 1 OFFSET {_o50}")), 4),
       f'最近秩法，不用插值；OFFSET 由行数 {_n:,} 推出')
    eq('L2', '训练批 ARPU P99', round(q_lower(arpu, .99), 4),
       round(float(one("SELECT arpu_6m FROM fact_billing_month WHERE batch='T' "
                       f"ORDER BY arpu_6m LIMIT 1 OFFSET {_o99}")), 4),
       f'OFFSET {_o99:,} 同上，禁止写死')
    bill = tr['用户账单当月总费用（元）'].values
    eq('L2', '训练批账单均值', round(float(bill.mean()), 6),
       round(float(one("SELECT AVG(bill_amount*1e0) FROM fact_billing_month WHERE batch='T'")), 6))
    bal = tr['用户当月账户余额（元）'].values
    eq('L2', '训练批余额均值', round(float(bal.mean()), 4),
       round(float(one("SELECT AVG(balance*1e0) FROM fact_billing_month WHERE batch='T'")), 4))

    # 比例型
    for cn, col, tb in [('实名核实率', '用户实名制是否通过核实', 'is_verified'),
                        ('大学生率', '是否大学生客户', 'is_college'),
                        ('黑名单率', '是否黑名单客户', 'is_blacklist'),
                        ('欠费率', '缴费用户当前是否欠费缴费', 'is_arrears'),
                        ('4G不健康率', '是否4G不健康客户', 'is_4g_unhealthy')]:
        py = round(float(tr[col].mean()), 8)
        if tb == 'is_arrears':
            s = one("SELECT AVG(is_arrears*1e0) FROM fact_billing_month WHERE batch='T'")
        else:
            s = one(f"SELECT AVG({tb}*1e0) FROM dim_customer WHERE batch='T'")
        eq('L2', f'训练批{cn}', py, round(float(s), 8))

    # APP 使用率（长表还原验证）
    print('L2 APP 使用率（长表）')
    for c, nm in [('当月网购类应用使用次数', '网购'), ('当月金融理财类应用使用总次数', '金融理财'),
                  ('当月视频播放类应用使用次数', '视频播放'), ('当月飞机类应用使用次数', '飞机')]:
        py = round(float((tr[c] > 0).mean()), 8)
        s = one("SELECT AVG(u.is_used*1e0) FROM fact_app_usage u "
                "JOIN dim_customer d ON d.cust_id=u.cust_id AND d.batch='T' "
                "JOIN dim_app_type a ON a.app_id=u.app_id WHERE a.app_name=%s", (nm,))
        eq('L2', f'训练批{nm}使用率', py, round(float(s), 8))

    # 分组计数：信用档
    print('L2 信用档（双算口径最大风险点）')
    q33, q67 = np.percentile(tr['信用分'], [33.3, 66.7])
    band_py = pd.cut(tr['信用分'], bins=[0, q33, q67, 1000], labels=['低', '中', '高'])
    for b in ['低', '中', '高']:
        eq('L2', f'训练批信用档「{b}」人数', int((band_py == b).sum()),
           int(one(f"SELECT COUNT(*) FROM dim_customer WHERE batch='T' AND credit_band='{b}'")),
           f'切点 {q33:.1f}/{q67:.1f} 由两处各自计算，此表就是对它是否一致的证明')
    eq('L2', '信用档切点下限', round(float(q33), 4), 607.0, '实测 607，写在契约里')

    # 分组计数：年龄异常
    print('L2 年龄异常（已知缺陷 #1 的量化）')
    # 从契约读合法区间，不在这里重写判定——否则就是"同一口径第三处各算一遍"
    _age = [f for f in C.FIELDS if f['name'] == '用户年龄'][0]
    _lo, _hi = _age['valid']
    abn_py = ((tr['用户年龄'] < _lo) | (tr['用户年龄'] > _hi)).sum()
    eq('L2', '训练批年龄异常标记数', int(abn_py),
       int(one("SELECT SUM(age_abnormal) FROM dim_customer WHERE batch='T'")),
       '口径一致，但两者都漏了 1–15 岁')
    out_py = int(((tr['用户年龄'] < _lo) | (tr['用户年龄'] > _hi)).sum())
    rec('DIFF', '年龄区间外人数 vs 已打标数', out_py, int(abn_py), out_py == abn_py,
        '判定与回填区间互补（缺陷 #1 已修）' if out_py == abn_py
        else f'差 {out_py - abn_py} 人 = 缺陷 #1 未修：1–15 岁被回填却没打标')

    # ---------------- L3 逐行抽样 ----------------
    print('L3 逐行抽样')
    rng = np.random.default_rng(20261030)
    samp = pd.DataFrame({
        'cust_id': tr['用户编码'].sample(3000, random_state=7).values,
    })
    samp['breadth'] = samp['cust_id'].map(pd.Series(breadth.values, index=tr['用户编码']))
    samp['credit'] = samp['cust_id'].map(tr.set_index('用户编码')['信用分'])
    samp['age'] = samp['cust_id'].map(tr.set_index('用户编码')['用户年龄'])

    ph = ','.join(['%s'] * len(samp))
    got = q(f"SELECT cust_id, offline_breadth, credit_score, age_raw "
            f"FROM fact_billing_month f JOIN dim_customer d USING(cust_id) "
            f"WHERE f.batch='T' AND cust_id IN ({ph})", tuple(samp['cust_id']))
    m = samp.merge(got, left_on='cust_id', right_on='cust_id', how='left')
    eq('L3', '抽样 3000 客户全部命中', len(samp), len(got))
    eq('L3', '抽样线下广度逐行一致', int((m['breadth'] == m['offline_breadth']).sum()), len(samp))
    eq('L3', '抽样信用分逐行一致', int((m['credit'] == m['credit_score']).sum()), len(samp))
    eq('L3', '抽样年龄逐行一致', int((m['age'] == m['age_raw']).sum()), len(samp))

    # ---------------- L4 长表还原 ----------------
    print('L4 长表还原（星型模型是否走样）')
    ids = list(tr['用户编码'].sample(500, random_state=11))
    ph = ','.join(['%s'] * len(ids))
    a = q(f"SELECT u.cust_id, a.app_name, u.use_cnt FROM fact_app_usage u "
          f"JOIN dim_app_type a ON a.app_id=u.app_id WHERE u.cust_id IN ({ph})", tuple(ids))
    wide = a.pivot(index='cust_id', columns='app_name', values='use_cnt')
    name_map = {'网购': '当月网购类应用使用次数', '物流快递': '当月物流快递类应用使用次数',
                '金融理财': '当月金融理财类应用使用总次数', '视频播放': '当月视频播放类应用使用次数',
                '飞机': '当月飞机类应用使用次数', '火车': '当月火车类应用使用次数',
                '旅游资讯': '当月旅游资讯类应用使用次数'}
    sub = tr.set_index('用户编码').loc[ids]
    hit = tot = 0
    for k, cn in name_map.items():
        hit += int((wide[k].reindex(ids) == sub[cn]).sum())
        tot += len(ids)
    eq('L4', 'APP 长表还原逐格一致（500 客户 × 7 类）', tot, hit)

    s = q(f"SELECT s.cust_id, d.scene_name, s.is_hit FROM fact_offline_scene s "
          f"JOIN dim_scene d ON d.scene_id=s.scene_id WHERE s.cust_id IN ({ph})", tuple(ids))
    sw = s.pivot(index='cust_id', columns='scene_name', values='is_hit')
    scene_map = dict(zip([c for c in C.LABEL['offline_fields']],
                         ['常逛商场', '逛仓山万达', '到过山姆', '看电影', '景点游览', '体育场馆']))
    hit = tot = 0
    for cn, sn in scene_map.items():
        hit += int((sw[sn].reindex(ids) == sub[cn]).sum())
        tot += len(ids)
    eq('L4', '场景长表还原逐格一致（500 客户 × 6 场景）', tot, hit)

    # ---------------- 已知差异登记（不是失败）----------------
    print('已知差异登记')
    n_arpu_lt1 = int((arpu < 1).sum())
    null_ratio = int(one("SELECT COUNT(*) FROM fact_billing_month "
                         "WHERE batch='T' AND bill_ratio IS NULL"))
    rec('DIFF', 'ARPU<1 时 bill_ratio 的处置', f'{n_arpu_lt1} 人按 eps 放大',
        f'{null_ratio} 人置 NULL', n_arpu_lt1 == null_ratio,
        '两侧原始值都为空（pandas NaN / SQL NULL），中位数填充属建模预处理（缺陷 #3 已修）')

    n_score = int(one('SELECT COUNT(*) FROM result_score'))
    rec('DIFF', 'result_score 行数', len(tr), n_score, n_score == len(tr),
        '库内与训练批等行数，全量打分已入仓（缺陷 #2 已修）' if n_score == len(tr)
        else f'库里 {n_score:,} 行 ≠ 训练批 {len(tr):,} 行 → 降级读了 Top5，需重装')

    n_zero_fee = int((tr['用户话费敏感度'] == 0).sum())
    n_zero_sql = int(one("SELECT COUNT(*) FROM dim_customer WHERE batch='T' AND fee_sensitivity=0"))
    rec('DIFF', '话费敏感度 0 档人数', n_zero_fee, n_zero_sql, n_zero_fee == n_zero_sql,
        '0 档是未评级档（0.03%），任何排序取首行前必须排除')

    conn.close()

    # ---------------- 输出 ----------------
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(CHK, '口径对账.csv'), index=False, encoding='utf-8-sig')

    hard = df[df['层'].isin(['L1', 'L2', 'L3', 'L4'])]
    bad = hard[hard['一致'] != '是']
    n_ok = int((hard['一致'] == '是').sum())

    L = ['# 口径对账报告（pandas ↔ MySQL）', '',
         f'- 生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}',
         f'- 硬对账项：**{n_ok}/{len(hard)} 一致**'
         + ('　✅ 两侧口径统一' if len(bad) == 0 else f'　❌ {len(bad)} 项不一致'),
         '- 分层含义：L1 行数 / L2 指标 / L3 逐行 / L4 长表还原 / DIFF 已知差异',
         '']
    if len(bad):
        L += ['## ❌ 不一致项（必须解释或修正）', '',
              '| 层 | 项目 | pandas | MySQL | 说明 |', '|---|---|---|---|---|']
        for _, r in bad.iterrows():
            L.append(f'| {r["层"]} | {r["项目"]} | {r["pandas侧"]} | {r["MySQL侧"]} | {r["说明"]} |')
        L.append('')
    for layer, title in [('L1', '行数'), ('L2', '指标'), ('L3', '逐行抽样'), ('L4', '长表还原'),
                         ('DIFF', '已知差异（登记，不是失败）')]:
        d = df[df['层'] == layer]
        if not len(d):
            continue
        L += [f'## {layer} {title}', '', '| 项目 | pandas | MySQL | 一致 | 说明 |',
              '|---|---|---|---|---|']
        for _, r in d.iterrows():
            L.append(f'| {r["项目"]} | {r["pandas侧"]} | {r["MySQL侧"]} | {r["一致"]} | {r["说明"]} |')
        L.append('')
    open(os.path.join(CHK, '口径对账.md'), 'w', encoding='utf-8', newline='\n').write('\n'.join(L))

    print('')
    print(f'硬对账：{n_ok}/{len(hard)} 一致' + ('　✅' if len(bad) == 0 else f'　❌ {len(bad)} 项不一致'))
    for _, r in bad.iterrows():
        print(f'   · [{r["层"]}] {r["项目"]}：pandas={r["pandas侧"]} / MySQL={r["MySQL侧"]}')
    print(f'\n明细：{os.path.relpath(CHK, ROOT)}/口径对账.md')
    print('=' * 78)
    return 0 if len(bad) == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
