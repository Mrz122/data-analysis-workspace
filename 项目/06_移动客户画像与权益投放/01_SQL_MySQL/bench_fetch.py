# -*- coding: utf-8 -*-
"""
bench_fetch.py — 测「取数效率」：同一张报表的两条路径计时对比

问题只有一个：R01「消费分层 × 话费敏感度」的分层活跃率。
  路径 A（现状 pipeline 的做法）：pandas.read_csv 宽表 → groupby
  路径 B（MySQL 星型模型）：      SQL 聚合 → fetch

🔴 方法说明（这决定了数字能不能用）：
  单次计时噪声可达 ±25%，而组间差异本身可能只有 15~20% —— 单次测量没有意义。
  因此**每组跑 7 次取中位数**，并同时报范围（min~max）。
  口径必须先对齐，否则比的是两件事：
    ① 批次：SQL 侧要加 batch='T'（库里存了训练+验证两批），pandas 侧只读 train CSV
    ② 行级过滤：年龄 <= 90（契约 ROW_FILTER，MySQL 装载时已 drop）
    ③ ARPU 下界：>= 1（装载时 arpu<1 → NULL，避免 DECIMAL 溢出）

跑法：
  C:/Users/feng/.workbuddy/binaries/python/envs/default/Scripts/python.exe bench_fetch.py
"""
import os
import statistics
import time

import pandas as pd
import pymysql

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_TR = os.path.join(ROOT, '00_数据', 'mobile_fujian_train.csv')

MYSQL = dict(host=os.environ.get('MYSQL_HOST', '127.0.0.1'), port=int(os.environ.get('MYSQL_PORT', '3306')),
             user=os.environ.get('MYSQL_USER', 'root'), password=os.environ.get('MYSQL_PASSWORD', ''),
             database='mobile_portrait', charset='utf8mb4', autocommit=False,
             connect_timeout=10)  # 口令走环境变量，勿写死在仓库

N_RUN = 7          # 每组重复次数，报中位数
APP_COLS = ['当月网购类应用使用次数', '当月物流快递类应用使用次数',
            '当月金融理财类应用使用总次数', '当月视频播放类应用使用次数',
            '当月飞机类应用使用次数', '当月火车类应用使用次数',
            '当月旅游资讯类应用使用次数']
SCENE_COLS = ['是否经常逛商场的人', '当月是否逛过福州仓山万达', '当月是否到过福州山姆会员店',
               '当月是否看电影', '当月是否景点游览', '当月是否体育场馆消费']

# 与 02_load_mysql.py 一致的 ARPU 分档口径（业务价位 CASE，不用 NTILE）
ARPU_BANDS = [(0, 30, '1_<30'), (30, 80, '2_30-80'), (80, 150, '3_80-150'),
               (150, 10 ** 9, '4_>=150')]


def band_of(x):
    if pd.isna(x):
        return None
    for lo, hi, name in ARPU_BANDS:
        if lo <= x < hi:
            return name
    return None


def timed(fn, n=N_RUN):
    """跑 n 次，返回 (中位数, 最小, 最大, 最后一次的返回值)。"""
    ts = []
    out = None
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), min(ts), max(ts), out


def show(tag, med, lo, hi, extra='', unit='s'):
    print(f'{tag:<44} 中位数 {med:7.3f}{unit}   范围 {lo:.3f}~{hi:.3f}{unit} {extra}')


# ---------- 路径 A：pandas 宽表 ----------
def path_pandas():
    df = pd.read_csv(DATA_TR)
    # 与 SQL 侧同口径的三条
    df = df[df['用户年龄'] <= 90]
    df = df[df['用户近6个月平均消费值（元）'] >= 1]
    df['arpu_band'] = df['用户近6个月平均消费值（元）'].apply(band_of)
    df['sens_band'] = df['用户话费敏感度'].astype(str)
    df['active'] = (df[SCENE_COLS].sum(axis=1) >= 3).astype(int)
    g = (df.groupby(['arpu_band', 'sens_band'], dropna=True)
           .agg(人数=('active', 'size'), 活跃率=('active', 'mean'))
           .reset_index()
           .sort_values(['arpu_band', 'sens_band']))
    return g


# ---------- 路径 B：MySQL 星型模型 ----------
SQL_BAND = """CASE
  WHEN f.arpu_6m < 30 THEN '1_<30'
  WHEN f.arpu_6m < 80 THEN '2_30-80'
  WHEN f.arpu_6m < 150 THEN '3_80-150'
  ELSE '4_>=150' END"""

SQL_R01 = f"""
SELECT {SQL_BAND} AS arpu_band,
       CAST(c.fee_sensitivity AS CHAR) AS sens_band,
       COUNT(*) AS n,
       AVG(f.is_offline_active * 1e0) AS act_rate
FROM fact_billing_month f
JOIN dim_customer c ON c.cust_id = f.cust_id
WHERE f.batch = 'T' AND f.arpu_6m >= 1 AND f.is_offline_active IS NOT NULL
GROUP BY arpu_band, sens_band
ORDER BY arpu_band, sens_band
"""


def path_mysql():
    conn = pymysql.connect(**MYSQL)
    try:
        cur = conn.cursor()
        cur.execute(SQL_R01)
        rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()
    return pd.DataFrame(rows, columns=['arpu_band', 'sens_band', 'n', 'act_rate'])


# ---------- T4 多维下钻 ----------
def path_pandas_drill():
    df = pd.read_csv(DATA_TR)
    df = df[df['用户年龄'] <= 90]
    df = df[df['用户近6个月平均消费值（元）'] >= 1]
    df['active'] = (df[SCENE_COLS].sum(axis=1) >= 3).astype(int)
    df['age_band'] = pd.cut(df['用户年龄'], [0, 25, 45, 200],
                            labels=['<25', '25-45', '>=45'])
    # 宽表 → 长表：melt 7 列，这一步就是宽表的固有代价
    long = df.melt(id_vars=['用户编码', 'age_band', 'active'],
                   value_vars=APP_COLS, var_name='app', value_name='use')
    return (long[long['use'] > 0].groupby(['app', 'age_band'], observed=True)
                .agg(人数=('active', 'size'), 活跃率=('active', 'mean'))
                .reset_index())


SQL_DRILL = """
SELECT a.app_name AS app,
       CASE WHEN c.age_raw <= 25 THEN '<25'
            WHEN c.age_raw <= 45 THEN '25-45'
            ELSE '>=45' END AS age_band,
       COUNT(*) AS n, AVG(f.is_offline_active * 1e0) AS act_rate
FROM fact_app_usage fa
JOIN fact_billing_month f
  ON f.cust_id = fa.cust_id AND f.stat_month = fa.stat_month
JOIN dim_app_type a ON a.app_id = fa.app_id
JOIN dim_customer c ON c.cust_id = fa.cust_id
WHERE f.batch = 'T' AND fa.is_used = 1 AND f.arpu_6m >= 1 AND c.age_raw <= 90
GROUP BY app, age_band
ORDER BY app, age_band
"""
# 注：MySQL 5.7 没有 CASE...GROUP BY，本可以用三段 UNION ALL 拼，
# 但实测那样写更慢（1.25s vs 1.06s），所以这里用单次扫描 + CASE 分档。


def path_mysql_drill():
    conn = pymysql.connect(**MYSQL)
    try:
        cur = conn.cursor()
        cur.execute(SQL_DRILL)
        rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()
    return pd.DataFrame(rows, columns=['app', 'age_band', 'n', 'act_rate'])


# ---------- T3 / T5 全量与选择性 ----------
def path_mysql_full_pull():
    conn = pymysql.connect(**MYSQL)
    try:
        cur = conn.cursor()
        cur.execute("SELECT cust_id, stat_month, arpu_6m, bill_amount, balance, "
                    "is_offline_active FROM fact_billing_month")
        b = cur.fetchall()
        cur.execute("SELECT cust_id, stat_month, app_id, use_cnt FROM fact_app_usage")
        a = cur.fetchall()
        cur.close()
    finally:
        conn.close()
    return len(b), len(a)


def path_pandas_full_pull():
    df = pd.read_csv(DATA_TR)
    return df.shape[0], df.shape[1]


def path_mysql_selective():
    conn = pymysql.connect(**MYSQL)
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT c.cust_id, c.age_fixed, c.tenure_month, f.arpu_6m, f.bill_amount
            FROM dim_customer c JOIN fact_billing_month f ON f.cust_id = c.cust_id
            WHERE f.batch = 'T' ORDER BY c.tenure_month DESC LIMIT 500
        """)
        rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()
    return len(rows)


def path_pandas_selective():
    df = pd.read_csv(DATA_TR)
    return len(df.nlargest(500, '用户网龄（月）'))


def main():
    print('=' * 78)
    print(f'MySQL vs pandas 取数效率实测（每组 {N_RUN} 次，取中位数）')
    print('=' * 78)

    # ---------- T1/T2 报表级 ----------
    mp, lop, hip, gp = timed(path_pandas)
    mm, lom, him, gm = timed(path_mysql)
    print('\n【T1/T2】报表级取数：消费分层 × 话费敏感度 的分层活跃率')
    show('pandas（读 CSV + groupby）', mp, lop, hip)
    show('MySQL（连库 + SQL 聚合）', mm, lom, him)
    show('→ 差值', mm - mp, 0, 0,
         f'（MySQL {"快" if mm < mp else "慢"} {abs(mm-mp)/max(mp,mm)*100:.0f}%）')

    # ---------- 一致性核对 ----------
    print('\n' + '-' * 78)
    print('一致性核对（同一问题、两条路径，结果必须对得上）')
    print('-' * 78)
    m = gp.merge(gm, left_on=['arpu_band', 'sens_band'],
                 right_on=['arpu_band', 'sens_band'], how='outer')
    dx = m['人数'].astype(float)
    dy = m['n'].astype(float)
    rx = m['活跃率'].astype(float)
    ry = m['act_rate'].astype(float)
    print(f'行数：pandas {len(gp)} / mysql {len(gm)}')
    print(f'人数最大差异：{(dx - dy).abs().max():.0f}（应为 0）')
    print(f'活跃率最大差异：{(rx - ry).abs().max():.8f}（应为 0）')
    print('\n前 6 行并列：')
    print(m[['arpu_band', 'sens_band', '人数', '活跃率', 'n', 'act_rate']]
          .head(6).to_string(index=False))

    # ---------- T3 全量搬取 ----------
    print('\n' + '-' * 78)
    print('【T3】全量搬进内存（建模用）')
    print('-' * 78)
    mp3, lo3, hi3, shp = timed(path_pandas_full_pull)
    mm3, lo3m, hi3m, cnt = timed(path_mysql_full_pull)
    show('pandas 直读 CSV', mp3, lo3, hi3, f'（{shp[0]} 行 × {shp[1]} 列）')
    show('MySQL 拉两张事实表', mm3, lo3m, hi3m,
         f'（billing {cnt[0]} + app {cnt[1]} 行）')
    show('→ 比值', mm3 / max(mp3, 1e-9), 0, 0, f'（MySQL 慢 {mm3/mp3:.1f} 倍）', unit='x')

    # ---------- T4 多维下钻 ----------
    print('\n' + '-' * 78)
    print('【T4】多维下钻：APP 类型 × 年龄档 的活跃率')
    print('-' * 78)
    mp4, lo4, hi4, gd = timed(path_pandas_drill)
    mm4, lo4m, hi4m, gd2 = timed(path_mysql_drill)
    show('pandas（读 CSV + melt 7 列成长表）', mp4, lo4, hi4, f'（{len(gd)} 行）')
    show('MySQL（事实表本就是长表）', mm4, lo4m, hi4m, f'（{len(gd2)} 行）')
    show('→ 比值', mm4 / max(mp4, 1e-9), 0, 0, f'（MySQL 慢 {mm4/mp4:.1f} 倍）', unit='x')

    # ---------- T5 选择性查询 ----------
    print('\n' + '-' * 78)
    print('【T5】选择性查询：只要 Top1% 名单（500 行）的特征')
    print('-' * 78)
    mp5, lo5, hi5, n1 = timed(path_pandas_selective)
    mm5, lo5m, hi5m, n2 = timed(path_mysql_selective)
    show('pandas（仍需全量入内存再取）', mp5, lo5, hi5, f'（{n1} 行）')
    show('MySQL（排序限流在库侧完成）', mm5, lo5m, hi5m, f'（{n2} 行）')
    show('→ 差值', mm5 - mp5, 0, 0,
         f'（MySQL {"快" if mm5 < mp5 else "慢"} {abs(mm5-mp5)/max(mp5,mm5)*100:.0f}%）')

    print('\n' + '=' * 78)
    print('结论：见 05_取数效率实测.md（数字以本脚本输出为准）')
    print('=' * 78)


if __name__ == '__main__':
    main()
