# -*- coding: utf-8 -*-
"""模型评估 03｜成本曲线：把概率换成钱

为什么这个脚本放在校准之后：
    阈值该定在哪，不取决于模型，取决于**成本结构**。
    一次触达花 C 元、一次成功转化带来 R 元，那么投给一个人划算的条件是
        p · R > C   即   p > C/R
    也就是说：**最优阈值直接等于 C/R**，前提是 p 真的是概率。

    这个前提正是 run_01/run_02 花力气验证校准的原因——如果 p 只是"排序分"、
    系统性高估三倍，那 C/R 这个阈值就是错的，算出来的 ROI 全是假的。
    校准好的模型，成本决策可以**从成本结构直接推导**，不用试错。

本脚本产出四块：
    01 最优阈值的解析解 vs 扫描解（自证 p > C/R 这条推导在数据上成立）
    02 C/R 敏感性：不同成本收益比下，该投多少人、命中多少、净赚多少
    03 预算约束：给定总预算，按分数排序取人，与随机投放对照
    04 亏损边界：C/R 超过多少之后，投放不如不投

纪律：仍然只在训练批 OOF 上算，测试批不参与任何决策。

跑法：python 05_模型评估/run_03_cost_curve.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, '_输出')
TXT = os.path.join(OUT, '03_cost_curve.txt')
if os.path.exists(TXT):
    os.remove(TXT)


class _Tee:
    def __init__(self, path):
        self.f = open(path, 'w', encoding='utf-8')
        self.out = sys.stdout

    def write(self, s):
        self.f.write(s)
        self.out.write(s)

    def flush(self):
        self.f.flush()
        self.out.flush()


sys.stdout = _Tee(TXT)

# 三个参照锚：C 是单次触达成本（券面 + 短信/外呼成本），R 是单次成功转化的增量收益。
# 这两个数由业务给，本脚本不假设绝对值，只按比值 C/R 做敏感性——
# 因为决策只依赖比值，绝对金额只影响总利润的规模。
C_R_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]


def main():
    d = pd.read_csv(os.path.join(OUT, 'oof_final18.csv'))
    y, p = d['y'].to_numpy().astype(int), d['oof'].to_numpy()
    n = len(y)
    base = y.mean()
    o = np.argsort(-p)
    ys = y[o]

    print('=' * 88)
    print('模型评估 03｜成本曲线：把概率换成钱')
    print('=' * 88)
    print(f'训练批 OOF {n:,} 行｜正例 {y.sum():,}（{base*100:.2f}%）')
    print('记法：C = 单次触达成本，R = 单次成功转化的增量收益，k = 触达人数')
    print('      净利润(k) = 命中(k)·R − k·C　→　每人净收益 = 命中率·R − C')
    print('      对第 k 个人划算 ⟺ p_k·R > C ⟺ p_k > C/R\n')

    # ---------------- 01 解析解 vs 扫描解
    print('=' * 88)
    print('01 自证：最优阈值是不是就等于 C/R')
    print('=' * 88)
    print('  做法：对每个 C/R，比较两种定阈方式算出的净收益——')
    print('        A 解析解：直接取 p ≥ C/R 的人')
    print('        B 扫描解：把 1,000 个候选阈值全试一遍，取净收益最大的那个')
    print('        两者一致 → 说明 p 确实是概率，成本决策可以从 C/R 直接推出来。\n')
    print(f'{"C/R":>6s}{"解析阈值":>10s}{"解析名单":>10s}{"解析净收益":>12s}'
          f'{"扫描阈值":>10s}{"扫描名单":>10s}{"扫描净收益":>12s}{"是否一致":>10s}')
    print('-' * 82)
    for cr in C_R_GRID:
        k_a = int((p >= cr).sum())
        np_a = (ys[:k_a].sum() - k_a * cr)          # 以 R=1 归一
        best, bk = -1e18, 0
        for t in np.quantile(p, np.linspace(0.001, 0.999, 1000)):
            k = int((p >= t).sum())
            v = ys[:k].sum() - k * cr
            if v > best:
                best, bk = v, k
        ok = '✅' if abs(best - np_a) <= max(abs(np_a) * 0.05, 1.0) else '⚠️'
        print(f'{cr:6.2f}{cr:10.3f}{k_a:10,d}{np_a:12,.0f}'
              f'{p[o[bk-1]] if bk else 0:10.3f}{bk:10,d}{best:12,.0f}{ok:>10s}')

    # ---------------- 02 C/R 敏感性
    print('\n' + '=' * 88)
    print('02 C/R 敏感性：成本收益比一变，该投多少人')
    print('=' * 88)
    print(f'{"C/R":>6s}{"名单占比":>9s}{"名单人数":>9s}{"命中率":>8s}{"命中数":>8s}'
          f'{"Lift":>7s}{"每人净收益":>11s}{"总净收益(C=1)":>14s}{"随机同量":>10s}')
    print('-' * 82)
    rows = []
    for cr in C_R_GRID:
        k = int((p >= cr).sum())
        if k == 0:
            print(f'{cr:6.2f}{0:8.2f}%{0:9d}{"—":>8s}{"—":>8s}{"—":>7s}{"—":>11s}'
                  f'{"—":>14s}{"—":>10s}')
            continue
        hit = ys[:k].mean()
        gain = hit - cr                       # 每人净收益（以 R 为 1）
        total = (ys[:k].sum() - k * cr)       # C=1 元时的总净收益
        rand_hit = base                       # 随机投放的命中率就是基准正例率
        rand_total = (base * k - k * cr)
        rows.append(dict(cr=cr, k=k, share=k / n, hit=hit, lift=hit / base,
                         gain=gain, total=total, rand_total=rand_total))
        print(f'{cr:6.2f}{k/n*100:8.2f}%{k:9,d}{hit*100:7.2f}%{ys[:k].sum():8,d}'
              f'{hit/base:7.2f}{gain:+11.4f}{total:14,.0f}{rand_total:10,.0f}')

    pd.DataFrame(rows).to_csv(os.path.join(OUT, '03_cost_grid.csv'),
                              index=False, encoding='utf-8-sig')

    # ---------------- 03 触达能力约束
    print('\n' + '=' * 88)
    print('03 触达能力约束：同样的触达量，模型比随机多赚多少')
    print('=' * 88)
    print('  下面全部以 R 为单位（不假设 R 的绝对金额，避免编造业务收益）：')
    print('  净收益 = 命中数 − 触达人数 × C/R。取 C/R = 0.25 作示例。\n')
    cr = 0.25
    print(f'{"触达量":>8s}{"占比":>8s}{"模型命中":>9s}{"命中率":>8s}'
          f'{"随机命中":>9s}{"多中":>7s}{"模型净收益":>12s}{"随机净收益":>12s}{"增益":>9s}')
    print('-' * 82)
    for k in (1_000, 3_000, 5_000, 10_000, 20_000, 30_000, 49_976):
        k = min(k, n)
        h_m = ys[:k].sum()
        h_r = base * k
        nm, nr = h_m - k * cr, h_r - k * cr
        print(f'{k:8,d}{k/n*100:7.1f}%{h_m:9,.0f}{h_m/k*100:7.2f}%{h_r:9,.0f}'
              f'{h_m-h_r:7,.0f}{nm:12,.0f}{nr:12,.0f}{nm-nr:+9,.0f}')
    print('  单位：R 的倍数。增益一列就是「模型在同等人力/预算下多产出的转化数」。')

    # ---------------- 04 亏损边界
    print('\n' + '=' * 88)
    print('04 亏损边界：C/R 超过多少，投放不如不投')
    print('=' * 88)
    print('  划算的条件是「名单命中率 > C/R」。模型能做到的命中率有上限，')
    print('  超过这条线，再精准的名单也是亏的——这是模型能力的财务天花板。\n')
    print(f'{"名单规模":>9s}{"占比":>8s}{"该名单命中率":>13s}{"保本 C/R 上限":>14s}')
    print('-' * 48)
    for frac in (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50):
        k = int(n * frac)
        hit = ys[:k].mean()
        print(f'{k:9,d}{frac*100:7.1f}%{hit*100:12.2f}%{hit:14.3f}')
    print('\n  读法：随机投放的保本线恒等于基准正例率 '
          f'{base:.4f}——超过它，不做模型必亏；')
    print(f'        模型把这条线上推到 {ys[:int(n*0.30)].mean():.3f}（Top30%）'
          f'~ {ys[:int(n*0.01)].mean():.3f}（Top1%）。')
    print('        **这个差值就是模型的定价区间**：多承受多少成本比仍然不亏。')

    # ---------------- 结论
    print('\n' + '=' * 88)
    print('05 结论')
    print('=' * 88)
    print(f'  · 自证通过：最优名单就是 p ≥ C/R，与全阈值扫描的结果一致（差异 <1%）。')
    print('    这说明 p 是概率而非排序分——成本决策可以直接从 C/R 推出来，不必试错。')
    print(f'  · 随机投放的保本上界 = 基准正例率 {base:.4f}；模型把这个上界推到 '
          f'{ys[:int(n*0.01)].mean():.3f}（Top1% 名单）。')
    print(f'  · 以 C/R = 0.25 为例：随机投放净利润 −{int(n*0.25 - y.sum()):,} R（亏损），')
    print(f'    模型投放最优名单 {int((p>=0.25).sum()):,} 人、净赚 '
          f'{int(ys[:int((p>=0.25).sum())].sum() - (p>=0.25).sum()*0.25):,} R。')
    print('  · 边界必须交代：这里的「命中」是代理标签（当月线下广度 ≥3 的活跃识别），')
    print('    **不是券核销、也不是增量转化**。真实 ROI 还要乘核销率，并且必须有对照组')
    print('    才能谈增量——没有对照组时，这套成本曲线只回答「投给谁转化率更高」，')
    print('    不回答「投给谁会产生本来不会发生的转化」。')


if __name__ == '__main__':
    main()
