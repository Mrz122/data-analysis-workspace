# -*- coding: utf-8 -*-
"""模型评估 05｜这个标签到底在预测什么：线下活跃的业务含义与边界

要回答的质疑（也是最容易在评审里被问穿的一句）：
    「你预测用户线下活跃，有什么意义？」

拆成四个必须分开答的问题：
    01  标签构造：六个线下场景求和 ≥3，这个门槛意味着什么
    02  同期性判定：特征和标签是不是同一个时间窗（决定它是 nowcasting 还是 forecasting）
    03  模型是不是 ARPU 的代理：如果只是「找有钱人」，运营按 ARPU 排序就够，模型没价值
    04  增量问题：没有对照组，能不能谈「发券提升了活跃」

跑法：python 10_模型评估/run_05_what_is_label.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, '08_特征工程'))
import protocol as P          # noqa: E402

OUT = os.path.join(HERE, '_输出')
TXT = os.path.join(OUT, '05_label_meaning.txt')
if os.path.exists(TXT):
    sys.stdout = P.tee(TXT)
else:
    sys.stdout = P.tee(TXT)

SCENE = {
    '是否经常逛商场的人': '逛商场（习惯）',
    '当月是否逛过福州仓山万达': '仓山万达',
    '当月是否到过福州山姆会员店': '山姆会员店',
    '当月是否看电影': '看电影',
    '当月是否景点游览': '景点游览',
    '当月是否体育场馆消费': '体育场馆',
}


def main():
    df, _, _ = P.load_batch('train')
    y = P.make_label(df)
    # 优先用**最终模型**（5 种子 bagging）的 OOF；没有则退回单种子 OOF。
    # 口径说明：oof_bag5.npy 由 run_07_final_bagging.py 产出（变体 B：
    # seed 同时驱动折划分与模型 random_state）。用最终模型做对照，
    # 避免「文档里说的模型」与「被检验的模型」不是同一个。
    bag_path = os.path.join(OUT, 'oof_bag5.npy')
    if os.path.exists(bag_path):
        p = np.load(bag_path)
        P_SRC = '5 种子 bagging（最终模型，run_07 变体 B）'
    else:
        p = np.load(os.path.join(OUT, 'oof_final18.npy'))
        P_SRC = '单种子 OOF（run_02，run_07 未跑时的回退口径）'
    n = len(df)

    print('=' * 86)
    print('模型评估 05｜这个标签到底在预测什么')
    print('=' * 86)
    print(f'训练批 {n:,} 行｜正例 {y.sum():,}（{y.mean()*100:.2f}%）\n')

    # ---------------- 01 标签构造
    print('=' * 86)
    print('01 标签构造：六个线下场景求和 ≥ 3')
    print('=' * 86)
    print(f'{"场景":<22s}{"字段取值=1 的占比":>18s}{"该场景人群的活跃率":>20s}')
    print('-' * 62)
    for col, name in SCENE.items():
        hit = df[col].astype(int) == 1
        hb = y[hit.values].mean() if hit.sum() else np.nan
        print(f'{name:<22s}{hit.mean()*100:17.2f}%{hb*100:19.2f}%')

    s = df[list(SCENE)].astype(int).sum(axis=1)
    print(f'\n  场景数分布（0–6）：')
    dist = s.value_counts().sort_index()
    for k, v in dist.items():
        print(f'    {k} 个场景 {v:7,d} 人 {v/n*100:6.2f}%'
              f'{"   ← 正例" if k >= 3 else ""}')
    print(f'\n  门槛取 3 的含义：至少覆盖三类线下场景。')
    print(f'  取 1 会命中 {((s>=1).mean()*100):.1f}% 的人（几乎人人算活跃，没有区分度）；')
    print(f'  取 3 命中 {((s>=3).mean()*100):.1f}%；取 5 只剩 {(s>=5).mean()*100:.1f}%'
          f'（{int((s>=5).sum()):,} 人，样本不足以训练）。')
    print(f'  3 是「能反映稳定习惯」与「样本够训」之间的折中。')

    # ---------------- 02 同期性
    print('\n' + '=' * 86)
    print('02 同期性判定：这是 nowcasting，不是 forecasting')
    print('=' * 86)
    print('  逐字段核对时间窗（这一步决定了整套结论能不能说「预测未来」）：\n')
    print(f'{"字段":<30s}{"时间窗":<12s}{"角色"}')
    print('-' * 66)
    rows_time = [
        ('当月是否逛过福州仓山万达', '当月', '标签原料'),
        ('当月是否看电影', '当月', '标签原料'),
        ('当月通话交往圈人数', '当月', '特征'),
        ('当月网购类应用使用次数', '当月', '特征'),
        ('用户当月账户余额（元）', '当月', '特征'),
        ('用户账单当月总费用（元）', '当月', '特征'),
        ('用户近6个月平均消费值（元）', '近 6 个月', '特征'),
        ('用户网龄（月）', '累计', '特征'),
        ('用户年龄', '累计', '特征'),
    ]
    for c, w, role in rows_time:
        print(f'{c:<30s}{w:<12s}{role}')
    print('\n  结论：标签与绝大部分特征处在**同一个「当月」窗口**。')
    print('  所以模型回答的是「在拿不到线下消费明细的情况下，能否用当月其他行为')
    print('  把这批人里的线下活跃者识别出来」——是**同期的代理推断**，不是预测下个月。')
    print('  要到「预测下月」还差一步：必须证明行为有惯性。单期截面数据做不到这件事。')

    # ---------------- 03 是不是 ARPU 的代理
    print('\n' + '=' * 86)
    print('03 模型是不是「高消费人群」的代理')
    print('=' * 86)
    print('  这是最关键的质疑：如果模型只是把有钱人挑出来，运营按 ARPU 排序就行，')
    print(f'  模型毫无增量。下面用单变量排序做对照（全部在训练批 OOF 口径下）。')
    print(f'  模型口径：{P_SRC}\n')

    cand = {
        '模型（18 特征）': p,
        '模型（单种子对照）': np.load(os.path.join(OUT, 'oof_final18.npy')),
        'ARPU 单变量': df[P.ARPU_C].to_numpy(),
        '账单总额 单变量': df[P.BILL_C].to_numpy(),
        '通话圈 单变量': df[P.CIRC_C].to_numpy(),
        'APP 总次数 单变量': df['APP总次数'].to_numpy() if 'APP总次数' in df else
                            df[P.APP].sum(axis=1).to_numpy(),
        '网龄 单变量': df[P.NET_C].to_numpy(),
    }
    print(f'{"排序依据":<20s}{"AUC":>9s}{"Top1%命中":>11s}{"Top5%命中":>11s}'
          f'{"Top10%命中":>12s}{"Top20%命中":>12s}')
    print('-' * 76)
    for name, v in cand.items():
        v = np.asarray(v, dtype=float)
        auc = roc_auc_score(y, v)
        row = f'{name:<20s}{auc:9.4f}'
        for frac in (0.01, 0.05, 0.10, 0.20):
            k = int(n * frac)
            row += f'{y[np.argsort(-v)[:k]].mean()*100:10.2f}%'
        print(row)

    # 控制 ARPU 后的增量信息
    print('\n  —— 控制消费能力后，模型还有没有分辨力 ——')
    print('  把人群按 ARPU 四等分，在每个档内部单独算 AUC。')
    print('  若每档 AUC 仍明显高于 0.5，说明模型给的是「同消费水平内的线下偏好」，')
    print('  不是 ARPU 的另一种写法。\n')
    q = pd.qcut(df[P.ARPU_C], 4, labels=['Q1 低', 'Q2', 'Q3', 'Q4 高'], duplicates='drop')
    print(f'  {"ARPU 档":<10s}{"人数":>8s}{"该档活跃率":>11s}'
          f'{"模型 AUC":>10s}{"ARPU AUC":>11s}{"模型优势":>10s}')
    print('  ' + '-' * 62)
    for lab in q.cat.categories:
        m = (q == lab).values
        if m.sum() < 300 or len(np.unique(y[m])) < 2:
            continue
        a_m = roc_auc_score(y[m], p[m])
        a_r = roc_auc_score(y[m], df[P.ARPU_C].to_numpy()[m])
        print(f'  {str(lab):<10s}{int(m.sum()):8,d}{y[m].mean()*100:10.2f}%'
              f'{a_m:10.4f}{a_r:11.4f}{a_m-a_r:+10.4f}')

    # ---------------- 04 增量问题
    print('\n' + '=' * 86)
    print('04 增量问题：这套模型能不能说「发券把活跃度提上去了」')
    print('=' * 86)
    print('  不能，而且不是数据质量问题，是设计问题。理由三条：\n')
    print('   ① 没有对照组。全量数据是「同一批人同一个月的截面快照」，没有「发了券」')
    print('      与「没发券」的平行世界，任何前后对比都无法排除自然波动与季节效应。')
    print('   ② 标签与特征同期。模型学的是「活跃的人长什么样」，不是「什么动作能让人变活跃」。')
    print('      预测准 ≠ 可干预。')
    print('   ③ 高分人群正是本来就活跃的人。给他们发券，核销率高，但核销不等于增量——')
    print('      他们本来就会去。真正的增量只存在于「不发券就不去」的那部分人身上，')
    print('      而模型没有任何信息能定位这部分人。')
    print('\n  所以这套东西的定位必须收窄成两句话：')
    print('    · 能回答「同样预算下，投给谁转化率更高」——名单排序与预算分配；')
    print('    · 不能回答「投给谁会多产生本来不会发生的转化」——那需要 Uplift 建模或 AB 实验。')

    print('\n  可用的业务落点（三条，都只依赖排序，不依赖增量）：')
    print('   ① 权益品类匹配：线下活跃者配影院/商场/景点类权益，纯线上用户配流量/视频类，')
    print('      降低「发了不用」的浪费。ARPU 决定发什么品类，活跃率决定要不要发。')
    print('   ② 名单预算切分：按 C/R 定价（见 03_cost_curve），同一笔预算在不同人群里')
    print('      买到的转化数不同，模型用于决定钱怎么分。')
    print('   ③ 沉默用户预警的反向用法：低分人群不是「不值得投」，而是「线下触达无效」，')
    print('      应改走线上渠道——这是渠道选择，不是放弃。')

    print('\n' + '=' * 86)
    print('05 一句话结论')
    print('=' * 86)
    print('  这不是「预测谁会活跃」的模型，是「在拿不到线下消费明细时，用可得的')
    print('  通信行为把线下活跃者识别出来」的代理推断模型。它的价值在排序与品类匹配，')
    print('  不在增量归因；单期截面数据也不可能回答增量。')
    print('  对外表述必须避开「预测下月活跃」「提升活跃度」这两句——它们超出了数据能支撑的范围。')


if __name__ == '__main__':
    main()
