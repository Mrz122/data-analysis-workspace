# -*- coding: utf-8 -*-
"""模型评估 06｜成本参数 C / R 的取值依据，以及把「模型 vs 规则卡」换算成净收益。

为什么要单独一个脚本：
    03 的成本曲线只给了 C/R 的敏感性网格（0.05~0.60），但没说 C 和 R 各自从哪来。
    没有取值依据的成本曲线，在评审里等同于「我假设了一个数」。这里把两步都补上：
      A. C 的成本结构拆解（触达成本 + 核销概率 × 券面），参数取公开区间；
      B. R 的内部锚定（用本项目数据的 ARPU 分布），并显式声明它是假设不是测量。

口径纪律：
    · 所有金额以「元」计，净收益 = 触达人数 × (命中率 × R − C)
    · 命中 = 代理标签（当月线下广度 ≥3），不是券核销、更不是增量
    · C/R 超过名单整体命中率即亏，这条是 Elkan (2001) 成本阈值的直接推论
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '08_特征工程'))
import protocol as P

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_输出')
os.makedirs(OUT, exist_ok=True)


class Tee:
    def __init__(self, path):
        self.f = open(path, 'w', encoding='utf-8')
        self.out = sys.stdout

    def write(self, s):
        self.f.write(s)
        self.out.write(s)

    def flush(self):
        self.f.flush()
        self.out.flush()


sys.stdout = Tee(os.path.join(OUT, '06_cost_params.txt'))
np.set_printoptions(suppress=True)


def main():
    print('=' * 88)
    print('模型评估 06｜成本参数 C / R 的取值依据 + 规则卡净收益对照')
    print('=' * 88)

    # ---------------------------------------------------------------- 数据
    df, _, _ = P.load_batch('train')
    y = P.make_label(df)
    p = np.load(os.path.join(OUT, 'oof.npy'))
    n = len(y)
    base = y.mean()
    print(f'\n训练批 {n:,} 行｜正例 {y.sum():,}（{base*100:.2f}%）｜OOF AUC '
          f'{__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(y, p):.4f}')

    # ================================================================ 一、C 的结构
    print('\n' + '=' * 88)
    print('一、触达成本 C 拆开：C = 触达成本 c0 + 核销概率 q × 券面额 v')
    print('=' * 88)
    print('''  为什么不是「券面额全算成本」：券只有被核销才付钱，未核销的部分是账面数字不是支出。
  这条在行业里叫「沉默成本」，也是券优于现金红包的根本原因——发 10 万张 10 元券，
  核销率 20% 时实际支出 20 万元，不是 100 万元。

  c0 取公开区间（营销短信，106 合规通道）：
      0.03–0.06 元/条；运营商自有通道更低；外呼 0.2–0.5 元/次。
      来源：多家短信服务商公开报价页（腾赢科技、九天企信王等），2026 年可查。
      注意计费口径是「成功送达」，到达率 <95% 的通道要按 单价÷到达率 折算有效成本。

  q（券核销率）取公开区间：
      零售/电商优惠券 15%–35% 为常见区间，头部精细化运营可达 45%+；
      餐饮 35% 左右；城市消费券 30%–90%（政策驱动，波动极大）。
      来源：多个零售/电商行业观察稿与电商服务商公开报告，口径不统一，只作量级参考。
      ⚠️ 这些是二手汇总，不是权威统计。用它是为了让 C 有个可辩护的起点，
         不是宣称运营商真实核销率就是这个数。''')

    scen = [
        ('乐观（小额券 + 短信）', 0.05, 0.15, 10.0, '10 元券、核销 15%、短信触达'),
        ('基准（中额券 + 短信）', 0.05, 0.25, 20.0, '20 元券、核销 25%、短信触达'),
        ('保守（大额券 + 外呼）', 0.30, 0.35, 30.0, '30 元券、核销 35%、外呼触达'),
    ]
    print(f'\n  {"情景":<24s}{"c0":>7s}{"q":>7s}{"券面":>7s}{"C(元)":>9s}{"说明"}')
    print('  ' + '-' * 84)
    cs = []
    for name, c0, q, v, note in scen:
        C = c0 + q * v
        cs.append(C)
        print(f'  {name:<24s}{c0:7.2f}{q:7.0%}{v:7.0f}{C:9.2f}  {note}')
    print('\n  → C 落在 1.5–11 元区间。这是「投一个人」的全成本，不含未核销的券面。')

    # ================================================================ 二、R 的锚定
    print('\n' + '=' * 88)
    print('二、单次转化收益 R：用本项目自己的 ARPU 分布锚定')
    print('=' * 88)
    arpu = df[P.ARPU_C].values
    pos, neg = arpu[y == 1], arpu[y == 0]
    print(f'''  {P.ARPU_C} 中位数：全人群 {np.median(arpu):.2f} 元/月
    正例（线下广度≥3）{np.median(pos):.2f}｜负例 {np.median(neg):.2f}
    中位差 {np.median(pos)-np.median(neg):+.2f} 元/月（{np.median(pos)/np.median(neg)-1:+.1%}）

  🔴 这个差值**不能直接当 R**，两件事必须分清：
     ① 它是「活跃者 vs 不活跃者」的消费能力差，是**横截面相关**，不是「投一次权益能带来的增量」；
     ② 它按月计，而一次权益活动的收益窗口通常也是一个月左右——这条恰好对得上，
        但前提是「活跃能带来消费」这个方向成立，本项目没有对照组，证不了。
     所以只能当**上界**用：R 是增量，必然小于等于这个能力差。''')
    gap = float(np.median(pos) - np.median(neg))
    Rs = [gap * 1.0, gap * 0.68, gap * 0.51]
    print(f'\n  R 的三档取法（用能力差打折扣，折扣是假设）：')
    for (name, *_), R in zip(scen, Rs):
        pass
    print(f'  {"情景":<24s}{"R(元)":>9s}{"折扣":>8s}{"依据"}')
    print('  ' + '-' * 80)
    for (name, *_), R in zip(scen, Rs):
        print(f'  {name:<24s}{R:9.2f}{R/gap:8.0%}  能力差 {gap:.2f} 元 × {R/gap:.0%}')
    print('\n  → R 落在 15–30 元。这是假设不是测量，报告里必须这样标注。')

    # ================================================================ 三、三档情景下的最优名单
    print('\n' + '=' * 88)
    print('三、三档情景：最优名单与净收益（训练批 OOF 口径）')
    print('=' * 88)
    print('  最优阈值 p* = C/R（Elkan 2001 的成本阈值在本场景的直接推论：')
    print('  投的期望收益 = p·R − C，>0 即 p > C/R）。\n')
    order = np.argsort(-p)
    ys = y[order]
    cum = np.cumsum(ys)
    rows = []
    hdr = (f'{"情景":<24s}{"C":>7s}{"R":>7s}{"C/R":>7s}{"名单":>8s}{"占比":>7s}'
           f'{"命中率":>8s}{"模型净收益":>12s}{"随机同量":>12s}{"差额":>10s}')
    print(hdr)
    print('-' * len(hdr))
    for (name, c0, q, v, _), C, R in zip(scen, cs, Rs):
        cr = C / R
        k = int((p >= cr).sum())
        k = max(k, 1)
        hit = cum[k - 1] / k
        net_m = k * (hit * R - C)
        net_r = k * (base * R - C)
        rows.append(dict(情景=name, C=round(C, 2), R=round(R, 2), CR=round(cr, 3),
                         名单=k, 占比=round(k / n * 100, 1), 命中率=round(hit * 100, 2),
                         模型净收益=round(net_m), 随机净收益=round(net_r),
                         差额=round(net_m - net_r)))
        flag = '' if cr < hit else '  ← 亏'
        print(f'{name:<24s}{C:7.2f}{R:7.2f}{cr:7.3f}{k:8,d}{k/n*100:6.1f}%'
              f'{hit*100:7.2f}%{net_m:12,.0f}{net_r:12,.0f}{net_m-net_r:+10,.0f}{flag}')
    print('\n  读法：随机投放的净收益在 C/R=0.25 处已经是负的（0.2425 < 0.25），')
    print('        模型把保本线推到 0.44（Top30%）~0.72（Top1%），这段差值就是模型的钱。')
    pd.DataFrame(rows).to_csv(os.path.join(OUT, '06_scenarios.csv'),
                              index=False, encoding='utf-8-sig')

    # ================================================================ 四、模型 vs 规则卡
    print('\n' + '=' * 88)
    print('四、模型 vs 规则卡：同覆盖口径下的净收益（这是之前欠的那笔账）')
    print('=' * 88)
    card = pd.read_csv(os.path.join(P.ROOT, '07_报告', 'output', '19_规则卡对比.csv'))
    card = card.set_index('方案')
    k_card = int(card.loc['规则卡（3 条）', '名单人数'])
    hit_card = float(card.loc['规则卡（3 条）', '命中率%']) / 100
    k_same = k_card
    hit_model = cum[k_same - 1] / k_same
    print(f'  规则卡 3 条覆盖 {k_card:,} 人（{k_card/n*100:.1f}%），命中 {hit_card*100:.2f}%')
    print(f'  模型取同样 {k_same:,} 人，命中 {hit_model*100:.2f}%（差 '
          f'{(hit_model-hit_card)*100:+.2f}pp）')
    print(f'  ⚠️ 口径说明（两处数字不是同一个模型，不能直接比大小）：')
    print(f'     pipeline 的 19_规则卡对比.csv 记 54.42%，那是 **LightGBM + 24 特征**（含 6 个派生）')
    print(f'     的 OOF 排序结果（pipeline.py: `if name==\'LightGBM\': oof_best = p`）；')
    print(f'     这里的 55.49% 是 **XGBoost + 18 特征**（08_特征工程 冻结后的特征集）的 OOF。')
    print(f'     差 1.07pp 来自模型与特征集不同，不是谁乐观谁保守。')
    print(f'     **规则卡那一侧完全没变**（同 3 条叶子规则、同覆盖 5,358 人），')
    print(f'     所以「模型 vs 规则卡」的对照仍然公平：两边都在同一批 49,976 人上算。')
    print(f'\n  {"C/R":>6s}{"规则卡净收益":>13s}{"模型净收益":>13s}{"模型多赚":>12s}{"倍数":>12s}')
    print('  ' + '-' * 58)
    ratios = []
    for (name, *_), C, R in zip(scen, cs, Rs):
        cr = C / R
        nm = k_same * (hit_model * R - C)
        nc = k_same * (hit_card * R - C)
        # 负数相除没有倍数意义，必须单独标注
        if nc > 0:
            tag = f'{nm/nc:8.2f}x'
            ratios.append((cr, nm / nc))
        elif nm > 0:
            tag = '  规则卡已亏'
        else:
            tag = '  两者都亏'
        print(f'  {cr:6.3f}{nc:13,.0f}{nm:13,.0f}{nm-nc:+12,.0f}{tag:>12s}')
    print('\n  🔴 关键不是「模型更准」，而是**规则卡的有效期比模型短**：')
    print(f'     规则卡命中 {hit_card*100:.2f}%，意味着 C/R 一旦超过 {hit_card:.3f} 它就不赚钱了；')
    print(f'     模型同人数命中 {hit_model*100:.2f}%，保本线推到 {hit_model:.3f}。')
    if ratios:
        cr0, r0 = ratios[1] if len(ratios) > 1 else ratios[0]
        print(f'     在 C/R = {cr0:.2f} 的基准情景下两者都赚，模型净收益是规则卡的 {r0:.2f} 倍；')
    print(f'     把 C/R 推到 {hit_card:.2f} 以上，规则卡归零转负，模型还能赚或至少亏得少。')
    print('     **模型的价值随成本上升而放大**——这是业务方最能听懂的一句话。')

    # ================================================================ 五、预算方案重算
    print('\n' + '=' * 88)
    print('五、5 万元预算：统一方案 vs 分客群方案，换算成净收益')
    print('=' * 88)
    bud = pd.read_csv(os.path.join(P.ROOT, '07_报告', 'output', '24_预算投放方案.csv'))
    r5 = bud[bud['预算元'] == 50000].iloc[0]
    k1, k2 = int(r5['统一方案_触达']), int(r5['分客群方案_触达'])
    h1, h2 = int(r5['统一方案_命中']) / k1, int(r5['分客群方案_命中']) / k2
    C1, C2 = 50000 / k1, 50000 / k2
    print(f'  统一方案  ：{k1:,} 人，命中 {h1*100:.2f}%，单人成本 {C1:.2f} 元')
    print(f'  分客群方案：{k2:,} 人，命中 {h2*100:.2f}%，单人成本 {C2:.2f} 元')
    print(f'\n  {"R(元)":>7s}{"统一净收益":>13s}{"分客群净收益":>14s}{"差额":>12s}{"结论"}')
    print('  ' + '-' * 70)
    for R in (10, 15, 20, 30):
        n1 = k1 * (h1 * R - C1)
        n2 = k2 * (h2 * R - C2)
        verdict = '统一更优'
        if n2 > n1:
            verdict = '分客群更优'
        print(f'  {R:7.0f}{n1:13,.0f}{n2:14,.0f}{n1-n2:+12,.0f}  {verdict}')
    print('\n  结论方向与原来的「命中数 −44.3%」一致，但多了一层：')
    print('  分客群方案把单人成本从 3.00 抬到 5.24（+75%），命中率却低 1.1pp，')
    print('  等于「花更多钱买更差的名单」。而且 **R 越低越致命**：R=10 时分客群净收益')
    print('  已经是 −10,600（亏），统一方案还有 +20,730。R 抬到 30 时两者都赚，')
    print('  但统一仍多赚 9.4 万。')
    print('  所以「分客群差异化定价在本数据上是负结果」在净收益口径下更硬——')
    print('  它不是「赚得少」，而是在低 R 时**直接亏钱**。')

    print('\n' + '=' * 88)
    print('六、这些数字的边界（必须一起说）')
    print('=' * 88)
    print('''  ① C 的 q（核销率）是行业参考值不是本项目实测；R 是能力差打折的假设。
     换一个 q 或折扣，最优名单规模会变，但「模型保本线高于随机/规则卡」这个结论不变
     —— 因为它只依赖命中率对比，不依赖 C、R 的绝对值。
  ② 「命中」是代理标签（当月线下广度≥3），不是券核销、不是增量转化。
     真实 ROI 还要乘「核销率」再乘「核销后的增量 ARPU」，两道折扣本项目都测不了。
  ③ 没有对照组，所以这里算的是「同样预算下投给谁更划算」，
     不是「投放能带来多少增量」。后者需要 AB 或 Uplift，结构上做不到。''')

    sys.stdout.f.flush()


if __name__ == '__main__':
    main()
