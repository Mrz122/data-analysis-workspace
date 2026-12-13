# -*- coding: utf-8 -*-
"""Step0 探针：在动手复现前，先验证 Top1 原代码里几个容易被忽略的行为。

只回答三个问题，不下结论：
  Q1 `df.loc[mask,'用户年龄'] = df['用户年龄'].mode()` 到底把年龄变成了什么？
  Q2 99.9%/0.1% 分位截断 + log1p 会改动多少行（判断特征工程是否"动了实值"）
  Q3 原版 df_data[:50000] / [50000:] 的假设在本机数据上是否成立
"""
import pathlib
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

ROOT = str(pathlib.Path(__file__).resolve().parents[1])   # 项目/06_移动客户画像与权益投放
SEP = '=' * 72


def main():
    tr = pd.read_csv(f'{ROOT}/00_数据/mobile_fujian_train.csv', encoding='utf-8-sig')
    te = pd.read_csv(f'{ROOT}/00_数据/mobile_fujian_test.csv', encoding='utf-8-sig')
    df = pd.concat([tr, te], ignore_index=True)
    print(f'合并后 {df.shape}')
    print(f'train 列数 {tr.shape[1]}，含信用分；test 列数 {te.shape[1]}，'
          f'{"含" if "信用分" in te.columns else "不含"}信用分')
    print(f'→ concat 后信用分自然变成 {df["信用分"].isna().sum()} 行 NaN（test 段）')

    print(f'\n{SEP}\nQ1  mode() 赋值行为\n{SEP}')
    before_zero = (df['用户年龄'] == 0).sum()
    mode_val = df['用户年龄'].mode()
    print(f'年龄==0 的行数：{before_zero}  （train {(tr["用户年龄"] == 0).sum()} / '
          f'test {(te["用户年龄"] == 0).sum()}）')
    print(f'mode() 返回类型 {type(mode_val).__name__}，内容 {mode_val.tolist()}，'
          f'index {mode_val.index.tolist()}')

    d2 = df.copy()
    mask = d2['用户年龄'] == 0
    d2.loc[mask, '用户年龄'] = d2['用户年龄'].mode()
    after_nan = d2['用户年龄'].isna().sum()
    print(f'赋值后：选中 {mask.sum()} 行，其中变成 NaN 的 {d2.loc[mask, "用户年龄"].isna().sum()} 行')
    print(f'全表年龄 NaN：{after_nan} 行（原始 0 行）')
    print(f'赋值后年龄 == 0 的行数：{(d2["用户年龄"] == 0).sum()}')
    print(f'赋值后年龄唯一值个数：{d2["用户年龄"].nunique()}')
    print(f'→ 结论：原句等价于「把年龄 0 的行改成 NaN」，众数并没有填进去。')

    # 正确写法对照
    d3 = df.copy()
    d3.loc[mask, '用户年龄'] = mode_val.iloc[0]
    print(f'   正确写法（.iloc[0] 取标量）后：年龄 0 剩 {(d3["用户年龄"] == 0).sum()} 行，'
          f'NaN {(d3["用户年龄"].isna()).sum()} 行，填入值 {mode_val.iloc[0]}')

    print(f'\n{SEP}\nQ2  截断 + log1p 的影响面\n{SEP}')
    cols = ['用户年龄', '用户网龄（月）', '当月通话交往圈人数',
            '近三个月月均商场出现次数', '当月网购类应用使用次数',
            '当月物流快递类应用使用次数', '当月金融理财类应用使用次数'.replace('次数', '使用总次数'),
            '当月视频播放类应用使用次数', '当月飞机类应用使用次数',
            '当月火车类应用使用次数', '当月旅游资讯类应用使用次数',
            '缴费用户最近一次缴费金额（元）', '用户近6个月平均消费值（元）',
            '用户账单当月总费用（元）', '用户当月账户余额（元）']
    cols = [c for c in cols if c in df.columns]
    print(f'{"列":34s} {"上界":>10s} {"被截断行":>9s} {"占比":>7s}')
    for c in cols:
        hi = np.percentile(df[c].values, 99.9)
        n = int((df[c] > hi).sum())
        print(f'{c:34s} {hi:10.1f} {n:9d} {n / len(df) * 100:6.2f}%')
    print('（0.1% 下界同理，每列最多 100 行）')

    print(f'\n{SEP}\nQ3  50000 切分假设\n{SEP}')
    print(f'concat 后前 50000 行含信用分数：{df["信用分"].iloc[:50000].notna().sum()}')
    print(f'concat 后后 50000 行含信用分数：{df["信用分"].iloc[50000:].notna().sum()}')
    print('→ 假设成立：前 5 万是 train（有标签），后 5 万是 test（无标签）')

    print(f'\n{SEP}\n附：信用分标签分布（原赛题的回归目标）\n{SEP}')
    s = tr['信用分']
    print(f'min {s.min()}  max {s.max()}  mean {s.mean():.2f}  std {s.std():.2f}  '
          f'median {s.median()}  唯一值 {s.nunique()}')
    print(f'若全部预测均值，MAE = {(s - s.mean()).abs().mean():.4f}  '
          f'（Top1 的 14.66 比这个常数基线低多少，就是模型真实含金量）')
    print(f'若全部预测中位数，MAE = {(s - s.median()).abs().mean():.4f}')


if __name__ == '__main__':
    main()
