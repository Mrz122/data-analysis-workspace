# -*- coding: utf-8 -*-
"""
02_load_mysql.py — 把 CSV 宽表拆成星型模型并装入 MySQL 5.7

职责边界：只做「建库 + 装数」，不做分析。分析全在 03_reports_mysql.sql。
运行：C:/Users/feng/.workbuddy/binaries/python/envs/default/Scripts/python.exe 02_load_mysql.py

设计要点
  1. 宽表 → 星型：7 个 APP 次数与 6 个线下场景标记原本是并列列，转成长表
     (客户, 月, APP) / (客户, 月, 场景)。新增一个 APP 只是加行，不动表结构。
  2. 派生字段在装载时一次算好（账单比、余额可撑月数、线下广度），
     下游报表不必重复推导，避免"同一个比率在三个报表里算出三个值"。
  3. 装数用多值 INSERT（每批 2000 行）而不是 executemany ——
     pymysql 的 executemany 对 INSERT 是循环单条执行，130 万行会跑到天荒地老。
  4. 取字段一律用「列名 → 位置」映射，不用 itertuples 的属性访问：
     本项目列名含全角括号（如「用户网龄（月）」），不是合法标识符，
     itertuples 会把它们重命名成 _7/_9 之类，属性访问必然抛 AttributeError。
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import pymysql

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, '00_数据契约'))
import contract as C  # noqa: E402  行过滤/年龄区间一律从契约读，不在本文件重写一遍
DATA_TR = os.path.join(ROOT, '00_数据', 'mobile_fujian_train.csv')
DATA_TE = os.path.join(ROOT, '00_数据', 'mobile_fujian_test.csv')
DDL = os.path.join(HERE, '01_ddl_mysql.sql')
SCORE_FULL = os.path.join(ROOT, '07_报告', 'output', '16_全量打分.csv')
SCORE_TOP5 = os.path.join(ROOT, '07_报告', 'output', '15_交付名单_top5.csv')

MYSQL = dict(host=os.environ.get('MYSQL_HOST', '127.0.0.1'), port=int(os.environ.get('MYSQL_PORT', '3306')),
             user=os.environ.get('MYSQL_USER', 'root'), password=os.environ.get('MYSQL_PASSWORD', ''),
             charset='utf8mb4', autocommit=False, connect_timeout=10)  # 口令走环境变量，勿写死在仓库
STAT_MONTH = '2018-XX'   # 原始数据只声明"2018 年某月"，月份未知。不臆造一个具体月。

OFFLINE = ['是否经常逛商场的人', '当月是否逛过福州仓山万达', '当月是否到过福州山姆会员店',
           '当月是否看电影', '当月是否景点游览', '当月是否体育场馆消费']
APP = ['当月网购类应用使用次数', '当月物流快递类应用使用次数', '当月金融理财类应用使用总次数',
       '当月视频播放类应用使用次数', '当月飞机类应用使用次数', '当月火车类应用使用次数',
       '当月旅游资讯类应用使用次数']

APP_DIM = [
    (1, '网购', '消费'), (2, '物流快递', '消费'), (3, '金融理财', '消费'),
    (4, '视频播放', '内容'), (5, '飞机', '出行'), (6, '火车', '出行'), (7, '旅游资讯', '资讯'),
]
SCENE_DIM = [
    (1, '常逛商场', '商圈'), (2, '逛仓山万达', '商圈'), (3, '到过山姆', '会员店'),
    (4, '看电影', '文娱'), (5, '景点游览', '出游'), (6, '体育场馆', '运动'),
]


def lit(v):
    """Python 值 → SQL 字面量。只处理本脚本会遇到的类型。"""
    if v is None:
        return 'NULL'
    if isinstance(v, (bool, np.bool_)):
        return '1' if v else '0'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if pd.isna(v):
            return 'NULL'
        return repr(float(v))
    if pd.isna(v):
        return 'NULL'
    s = str(v).replace('\\', '\\\\').replace("'", "''")
    return "'" + s + "'"


def bulk(cur, table, cols, rows, chunk=2000):
    """多值 INSERT。返回写入行数。"""
    if not rows:
        return 0
    head = f"INSERT INTO {table} ({','.join(cols)}) VALUES "
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]
        body = ','.join('(' + ','.join(lit(v) for v in r) + ')' for r in part)
        cur.execute(head + body)
    return len(rows)


def main():
    t0 = time.time()
    print('=' * 74)
    print('装载：CSV 宽表 → MySQL 星型模型')
    print('=' * 74)

    df = pd.read_csv(DATA_TR)
    dte = pd.read_csv(DATA_TE)
    print(f'训练 {df.shape[0]:,} × {df.shape[1]}   验证 {dte.shape[0]:,} × {dte.shape[1]}')

    # 行级过滤：与 pipeline S0、03_check_consistency 三处同一条规则，阈值从契约读。
    # 不在这里重写 90 —— 本项目最贵的坑就是"同一口径在多个文件里各写一遍"。
    _f = C.ROW_FILTER
    _ops = {'<=': lambda s, v: s <= v, '<': lambda s, v: s < v,
            '>=': lambda s, v: s >= v, '>': lambda s, v: s > v}
    _n0 = (len(df), len(dte))
    df = df[_ops[_f['op']](df[_f['col']], _f['val'])].reset_index(drop=True)
    dte = dte[_ops[_f['op']](dte[_f['col']], _f['val'])].reset_index(drop=True)
    assert _n0[0] - len(df) == _f['drop']['train'], '训练批剔除量与契约不符'
    assert _n0[1] - len(dte) == _f['drop']['test'], '测试批剔除量与契约不符'
    print(f'行级过滤 {_f["expr"]}：训练 {_n0[0]:,} → {len(df):,}，'
          f'验证 {_n0[1]:,} → {len(dte):,}')

    # 列名 → 位置
    itr = {c: i for i, c in enumerate(df.columns)}
    ite = {c: i for i, c in enumerate(dte.columns)}

    # ---------- 建库 ----------
    conn = pymysql.connect(**{**MYSQL, 'database': 'mysql'})
    with conn.cursor() as cur:
        sql = open(DDL, encoding='utf-8').read()
        stmts, buf = [], []
        for line in sql.splitlines():
            if line.strip().startswith('--') or not line.strip():
                continue
            buf.append(line)
            if line.rstrip().endswith(';'):
                stmts.append('\n'.join(buf))
                buf = []
        for s in stmts:
            cur.execute(s)
    conn.commit()
    conn.close()
    print(f'DDL 执行完成：{len(stmts)} 条语句 → mobile_portrait')

    conn = pymysql.connect(**{**MYSQL, 'database': 'mobile_portrait'})
    cur = conn.cursor()
    cur.execute("SET FOREIGN_KEY_CHECKS=0")

    # ---------- 维度：APP / 场景 ----------
    bulk(cur, 'dim_app_type', ['app_id', 'app_name', 'app_group'], APP_DIM)
    bulk(cur, 'dim_scene', ['scene_id', 'scene_name', 'scene_group'], SCENE_DIM)
    conn.commit()
    print('维度：dim_app_type 7 行 / dim_scene 6 行')

    # ---------- 维度：客户 ----------
    q33, q67 = np.percentile(df['信用分'], [33.3, 66.7])
    _age_lo, _age_hi = [f for f in C.FIELDS if f['name'] == '用户年龄'][0]['valid']
    age_med = float(df.loc[df['用户年龄'].between(_age_lo, _age_hi), '用户年龄'].median())
    print(f'信用分档切点（训练批 33/67 分位）：{q33:.0f} / {q67:.0f}；'
          f'年龄异常回填中位数：{age_med:.0f}（区间 {_age_lo}–{_age_hi}）')

    dim_rows = []
    for tag, d, ix in (('T', df, itr), ('V', dte, ite)):
        has_credit = '信用分' in ix
        for row in d.itertuples(index=False, name=None):
            age = int(row[ix['用户年龄']])
            # 标记与回填区间严格互补，判定式从契约 valid 区间派生（不写死 16/80）。
            # 早期写成 (age==0 or age>80)，漏了 1–15 岁——他们的年龄被回填却没打标。
            # ≥91 岁已在读入时整行剔除，这里走不到。
            abn = 1 if (age < _age_lo or age > _age_hi) else 0
            afix = int(round(age_med)) if abn else age
            cs = int(row[ix['信用分']]) if has_credit else None
            band = None
            if cs is not None:
                band = '低' if cs <= q33 else ('中' if cs <= q67 else '高')
            dim_rows.append((row[ix['用户编码']], tag, age, afix, abn,
                             int(row[ix['用户网龄（月）']]),
                             int(row[ix['用户实名制是否通过核实']]),
                             int(row[ix['是否大学生客户']]),
                             int(row[ix['是否黑名单客户']]),
                             int(row[ix['是否4G不健康客户']]),
                             int(row[ix['用户话费敏感度']]), cs, band))
    n = bulk(cur, 'dim_customer',
             ['cust_id', 'batch', 'age_raw', 'age_fixed', 'age_abnormal', 'tenure_month',
              'is_verified', 'is_college', 'is_blacklist', 'is_4g_unhealthy',
              'fee_sensitivity', 'credit_score', 'credit_band'], dim_rows)
    conn.commit()
    print(f'维度：dim_customer {n:,} 行')

    # ---------- 事实：账务 ----------
    bill_rows = []
    for tag, d, ix in (('T', df, itr), ('V', dte, ite)):
        for row in d.itertuples(index=False, name=None):
            arpu = float(row[ix['用户近6个月平均消费值（元）']])
            bill = float(row[ix['用户账单当月总费用（元）']])
            bal = float(row[ix['用户当月账户余额（元）']])
            breadth = int(sum(int(row[ix[c]]) for c in OFFLINE))
            bill_rows.append((row[ix['用户编码']], STAT_MONTH, tag, arpu, bill, bal,
                              float(row[ix['缴费用户最近一次缴费金额（元）']]),
                              int(row[ix['用户最近一次缴费距今时长（月）']]),
                              int(row[ix['缴费用户当前是否欠费缴费']]),
                              int(row[ix['当月通话交往圈人数']]),
                              int(row[ix['近三个月月均商场出现次数']]),
                              breadth, 1 if breadth >= 3 else 0,
                              # arpu 近 0（实测 17 人 <1 元，其中 12 人为 0）时，
                              # 任何"除以消费额"的比率都会爆到百万级，且业务上无意义
                              # → 置 NULL，让下游报表显式区分"未定义"和"比值很大"。
                              round(bill / arpu, 4) if arpu >= 1 else None,
                              round(bal / arpu, 2) if arpu >= 1 else None))
    n = bulk(cur, 'fact_billing_month',
             ['cust_id', 'stat_month', 'batch', 'arpu_6m', 'bill_amount', 'balance',
              'pay_amount', 'pay_recency', 'is_arrears', 'call_circle', 'mall_freq_3m',
              'offline_breadth', 'is_offline_active', 'bill_ratio', 'balance_months'],
             bill_rows)
    conn.commit()
    print(f'事实：fact_billing_month {n:,} 行')

    # ---------- 事实：APP 长表 ----------
    app_rows = []
    for tag, d, ix in (('T', df, itr), ('V', dte, ite)):
        for row in d.itertuples(index=False, name=None):
            cid = row[ix['用户编码']]
            for i, c in enumerate(APP, start=1):
                v = int(row[ix[c]])
                app_rows.append((cid, STAT_MONTH, i, v, 1 if v > 0 else 0))
    n = bulk(cur, 'fact_app_usage', ['cust_id', 'stat_month', 'app_id', 'use_cnt', 'is_used'],
             app_rows)
    conn.commit()
    print(f'事实：fact_app_usage {n:,} 行（= 10 万客户 × 7 类）')

    # ---------- 事实：场景长表 ----------
    sc_rows = []
    for tag, d, ix in (('T', df, itr), ('V', dte, ite)):
        for row in d.itertuples(index=False, name=None):
            cid = row[ix['用户编码']]
            for i, c in enumerate(OFFLINE, start=1):
                sc_rows.append((cid, STAT_MONTH, i, int(row[ix[c]])))
    n = bulk(cur, 'fact_offline_scene', ['cust_id', 'stat_month', 'scene_id', 'is_hit'], sc_rows)
    conn.commit()
    print(f'事实：fact_offline_scene {n:,} 行（= 10 万客户 × 6 场景）')

    # ---------- 结果：模型打分 ----------
    if os.path.exists(SCORE_FULL):
        sc = pd.read_csv(SCORE_FULL)
        ixs = {c: i for i, c in enumerate(sc.columns)}
        rows = []
        for row in sc.itertuples(index=False, name=None):
            rows.append((row[ixs['用户编码']], 'T', float(row[ixs['分数']]),
                         row[ixs['分数档']], row[ixs['客群名']], row[ixs['信用档']],
                         int(row[ixs['排名']]), int(row[ixs['是否Top5']])))
        n = bulk(cur, 'result_score',
                 ['cust_id', 'batch', 'score', 'score_band', 'cluster_name', 'credit_band',
                  'rank_all', 'is_top5'], rows)
        conn.commit()
        print(f'结果：result_score {n:,} 行（来源 16_全量打分.csv，全量）')
    elif os.path.exists(SCORE_TOP5):
        sc = pd.read_csv(SCORE_TOP5)
        ixs = {c: i for i, c in enumerate(sc.columns)}
        rows = [(row[ixs['用户编码']], 'T', float(row[ixs['分数']]), None,
                 row[ixs['客群名']], None, None, 1)
                for row in sc.itertuples(index=False, name=None)]
        n = bulk(cur, 'result_score', ['cust_id', 'batch', 'score', 'score_band',
                                       'cluster_name', 'credit_band', 'rank_all', 'is_top5'], rows)
        conn.commit()
        print(f'结果：result_score {n:,} 行（只有 Top5%，全量文件未生成 —— 先跑 pipeline.py）')
    else:
        print('结果：result_score 跳过（无打分文件，先跑 pipeline.py）')

    # ---------- 回填渗透率 ----------
    cur.execute("""
        UPDATE dim_app_type a
        JOIN (SELECT app_id, ROUND(SUM(is_used)/COUNT(*)*100, 3) p
              FROM fact_app_usage GROUP BY app_id) t ON t.app_id = a.app_id
        SET a.penetration = t.p
    """)
    cur.execute("""
        UPDATE dim_scene s
        JOIN (SELECT scene_id, ROUND(SUM(is_hit)/COUNT(*)*100, 3) p
              FROM fact_offline_scene GROUP BY scene_id) t ON t.scene_id = s.scene_id
        SET s.penetration = t.p
    """)
    conn.commit()

    cur.execute("SET FOREIGN_KEY_CHECKS=1")
    print('\n' + '-' * 74)
    for t in ['dim_app_type', 'dim_scene', 'dim_customer', 'fact_billing_month',
              'fact_app_usage', 'fact_offline_scene', 'result_score']:
        cur.execute(f'SELECT COUNT(*) FROM {t}')
        print(f'  {t:<22} {cur.fetchone()[0]:>9,} 行')
    cur.execute("""
        SELECT ROUND(SUM(data_length+index_length)/1024/1024, 1) FROM information_schema.tables
        WHERE table_schema='mobile_portrait'
    """)
    print(f'  {"库总大小(MB)":<22} {cur.fetchone()[0]:>9}')
    cur.close()
    conn.close()
    print(f'\n[完成] 用时 {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
