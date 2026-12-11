# -*- coding: utf-8 -*-
"""
04_run_reports.py — 执行 03_reports_mysql.sql 的 10 张报表，逐张落 CSV

为什么要单独一个执行器：报表 SQL 是要交给业务方挂调度的，必须能脱离 Python 独立跑；
这个脚本只是把结果抓下来做留档与核对，不参与计算。

运行：C:/Users/feng/.workbuddy/binaries/python/envs/default/Scripts/python.exe 04_run_reports.py
产出：../07_报告/output/sql/R01_xxx.csv ... R10_xxx.csv + 执行日志
"""
import os
import re
import time

import pandas as pd
import pymysql

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SQLF = os.path.join(HERE, '03_reports_mysql.sql')
OUTD = os.path.join(ROOT, '07_报告', 'output', 'sql')
os.makedirs(OUTD, exist_ok=True)

MYSQL = dict(host=os.environ.get('MYSQL_HOST', '127.0.0.1'), port=int(os.environ.get('MYSQL_PORT', '3306')),
             user=os.environ.get('MYSQL_USER', 'root'), password=os.environ.get('MYSQL_PASSWORD', ''),
             database='mobile_portrait', charset='utf8mb4', connect_timeout=10)  # 口令走环境变量，勿写死在仓库


def split_sql(text):
    """按分号切语句，同时把每条语句上方最近的 '-- Rxx｜标题' 带出来做文件名。"""
    stmts, buf, title = [], [], None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith('--'):
            m = re.match(r'--\s*(R\d{2})｜(.+)', s)
            if m:
                title = f'{m.group(1)}_{m.group(2).split("：")[0].strip()}'
            continue
        if not s:
            continue
        buf.append(line)
        if s.endswith(';'):
            body = '\n'.join(buf).strip()
            if body:
                stmts.append((title, body))
            buf, title = [], None
    return stmts


def safe_name(t, i):
    if not t:
        return f'R{i:02d}_未命名'
    t = re.sub(r'[\\/:*?"<>|\s]+', '_', t)
    return t


def main():
    t0 = time.time()
    stmts = split_sql(open(SQLF, encoding='utf-8').read())
    print(f'切出 {len(stmts)} 条语句（含 SET 变量语句）')

    conn = pymysql.connect(**MYSQL)
    log, fails = [], []
    ridx = 0
    for title, sql in stmts:
        head = sql.strip().splitlines()[0].upper()
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
                if head.startswith('SELECT'):
                    cols = [d[0] for d in cur.description]
                    rows = cur.fetchall()
                    df = pd.DataFrame(rows, columns=cols)
                    ridx += 1
                    fn = safe_name(title, ridx) + '.csv'
                    df.to_csv(os.path.join(OUTD, fn), index=False, encoding='utf-8-sig')
                    msg = f'  {fn:<44} {len(df):>6,} 行 × {len(cols):>2} 列'
                    print(msg)
                    log.append(msg)
                else:
                    print(f'  [SET] {sql.strip()[:60]}')
        except Exception as e:
            conn.rollback()
            fails.append((title, str(e)[:200]))
            print(f'  ✗ {title}  {e}')
            print(f'     {sql.strip()[:180]}')
    conn.commit()
    conn.close()
    print(f'\n[完成] {ridx} 张报表，失败 {len(fails)} 条，用时 {time.time()-t0:.1f}s')
    open(os.path.join(OUTD, '_执行日志.txt'), 'w', encoding='utf-8').write(
        f'执行于 {time.strftime("%Y-%m-%d %H:%M:%S")}\n' + '\n'.join(log)
        + ('\n失败：\n' + '\n'.join(f'{a} | {b}' for a, b in fails) if fails else ''))


if __name__ == '__main__':
    main()
