# -*- coding: utf-8 -*-
"""
特征批次定义 —— 每一批只做一件事，单独评估、单独归因

设计依据：04_特征工程方法论_可迁移.md 的「数据形态判定」。
本数据集是**宽表（1 行 = 1 个客户）**，不是 Home Credit 那种一主多明细，
所以方法论里收益最大的「聚合特征 / 切片特征」在这里基本用不上（没有 1:N 明细可聚合），
主攻方向落在宽表最有效的那几条：**比率 / 差值 / 占比 / 生命周期换算 / 分箱**。

每批的命名与论文对应见 00_文献与依据.md。批次之间互不依赖，可任意组合。
"""
import numpy as np

ARPU_C = '用户近6个月平均消费值（元）'
BILL_C = '用户账单当月总费用（元）'
BAL_C = '用户当月账户余额（元）'
PAYAMT_C = '缴费用户最近一次缴费金额（元）'
NET_C = '用户网龄（月）'
CIRC_C = '当月通话交往圈人数'
FIN_C = '当月金融理财类应用使用总次数'
SHOP_C = '当月网购类应用使用次数'
VIDEO_C = '当月视频播放类应用使用次数'
PLANE_C = '当月飞机类应用使用次数'
TRAIN_C = '当月火车类应用使用次数'

APP = [SHOP_C, '当月物流快递类应用使用次数', FIN_C, VIDEO_C, PLANE_C, TRAIN_C,
       '当月旅游资讯类应用使用次数']


def _safe_div(a, b):
    """安全除法：分母 ≤ 0 时返回 NaN，交给 XGBoost 的缺失方向去学。

    不用 +1 兜底的三个理由：① 会造出「余额 0 元 ÷ 1 元 = 0 个月」这种假值；
    ② 分母为 0 与「接近 0」在业务上是两件事；③ XGBoost 的 sparsity-aware split
    本来就会给 NaN 学一个默认分裂方向（Chen & Guestrin 2016, §4.2）。
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.full(len(a), np.nan)
    m = np.isfinite(b) & (b > 0)
    out[m] = a[m] / b[m]
    return out


# ================================================================ FE1 比率与差值
def fe1_ratio_diff(d):
    """方法论 §4：业务上成对出现的量做除或减，刻画「强度 / 缺口」而不是绝对量。

    三个「减 ARPU」是本批的新意：现有 3 个派生比率全是 **除**，
    差值能拿到比率拿不到的东西——一个月光族（账单 > ARPU）和一个月光族里的
    「刚好多 30 元」与「多 300 元」，比率上都是 1.3 vs 1.03 的微小差别，
    差值直接给出绝对缺口。
    """
    arpu = d[ARPU_C].where(d[ARPU_C] >= 1)
    bill, bal, pay = d[BILL_C], d[BAL_C], d[PAYAMT_C]
    return {
        '账单_减_ARPU': bill - arpu,
        '余额_减_ARPU': bal - arpu,
        '缴费_减_ARPU': pay - arpu,
        '余额_比账单': _safe_div(bal, bill),      # 账户余额相当于几个月账单
        '缴费_比账单': _safe_div(pay, bill),      # 这次缴费顶了几个月账单
        '缴费_比余额': _safe_div(pay, bal),       # 缴费规模相对账户存量
    }


# ================================================================ FE2 APP 结构占比
def fe2_app_share(d):
    """方法论 §4「占比」：单品类占总量的比例。

    动机：绝对次数混着「手机用得多久」和「偏好哪一类」两个因素。
    理财 500 次可能是重度手机用户，也可能是只玩理财的人——占比才分得开。
    """
    tot = d[APP].sum(axis=1)
    fin, shop, video = d[FIN_C], d[SHOP_C], d[VIDEO_C]
    travel = d[PLANE_C] + d[TRAIN_C]
    return {
        '理财占比': _safe_div(fin, tot),
        '网购占比': _safe_div(shop, tot),
        '视频占比': _safe_div(video, tot),
        '出行占比': _safe_div(travel, tot),
        '理财_比网购': _safe_div(fin, shop),
        '理财_比视频': _safe_div(fin, video),
    }


# ================================================================ FE3 生命周期
def fe3_lifecycle(d):
    """方法论 §5：时间维度加工（生命周期换算、相对时长）。

    本数据集没有时间戳，只有「网龄（月）」和「距上次缴费（月）」两个时长快照，
    所以做不了时间窗聚合；能做的是**把绝对时长换成相对占比**——
    「用了 60 个月」对 20 岁和 60 岁的客户意义完全不同。
    """
    net = d[NET_C].astype(float)
    age = d['年龄_修正'].astype(float)
    day = d['用户最近一次缴费距今时长（月）'].astype(float)
    arpu = d[ARPU_C].where(d[ARPU_C] >= 1)
    return {
        '网龄_占年龄': _safe_div(net, age * 12),        # 人生中当客户的比例
        '缴费距今_占网龄': _safe_div(day, net),         # 距上次缴费占已入网时长的比重
        '消费强度_每网龄月': _safe_div(arpu, net + 1),  # 单位网龄的消费额
        '通话圈_占年龄': _safe_div(d[CIRC_C].astype(float), age),
    }


# ================================================================ FE4 集约度
def fe4_intensity(d):
    """方法论 §4「强度」+ §2.3 聚合思想的宽表变体（无明细可聚合，退而求「人均」）。"""
    tot = d[APP].sum(axis=1)
    return {
        'APP人均次数': _safe_div(tot, d['APP广度']),        # 每个用到的 App 平均点多少
        '通话圈_比APP总': _safe_div(d[CIRC_C], tot),
        '余额_比网龄': _safe_div(d[BAL_C], d[NET_C] + 1),
    }


# ================================================================ FE5 分箱
def _qcut_codes(s, q=10, edges=None):
    """等频分箱 → 有序整数编码。边界用训练批分位点，测试批复用同一套边界。

    注意：分位点**不用标签**，属无监督预处理，不构成标签泄漏；
    但为了让「训练批与测试批用同一把尺子」，边界只从训练批算一次并落盘。
    """
    v = np.asarray(s, dtype=float)
    if edges is None:
        edges = np.unique(np.nanquantile(v, np.linspace(0, 1, q + 1)))
    e = edges.copy()
    e[0], e[-1] = -np.inf, np.inf
    code = np.searchsorted(e[1:-1], v, side='right').astype(float)
    code[~np.isfinite(v)] = np.nan
    return code, edges


FE5_SPEC = [(ARPU_C, 'ARPU档'), (CIRC_C, '通话圈档'), (NET_C, '网龄档'),
            (BAL_C, '余额档'), (BILL_C, '账单档'), ('年龄_修正', '年龄段')]


def fe5_bins(d, edges_map=None, fit=False):
    """方法论 §6：等频分箱。**预期对树模型增益接近 0**——树本来就在找切点，
    分箱只是把候选切点从「所有取值」压到「9 个」。做这一批是为了把预期验证掉，
    而不是因为相信它有用。若无增益会在报告里如实写成"证伪"。"""
    out, new_edges = {}, {}
    for col, name in FE5_SPEC:
        e = None if fit else (edges_map or {}).get(col)
        code, ed = _qcut_codes(d[col], 10, e)
        out[name] = code
        new_edges[col] = ed
    return out, new_edges


# ================================================================ FE6 稀疏与零膨胀
def fe6_sparsity(d):
    """零膨胀信号。物流/飞机/旅游三个 App 有 96%~99% 的记录是 0，
    「完全没用过某个 App」本身可能是用户类型标签。

    注意 `APP零用量` 与现有 `APP广度` 严格互补（7 − 广度），是完全共线的，
    保留它是为了验证「完全共线的特征会不会在重要性上被稀释」这个经典现象。
    """
    zero_cnt = (d[APP] == 0).sum(axis=1)
    return {
        'APP零用量': zero_cnt.astype(float),
        '理财为零': (d[FIN_C] == 0).astype(float),
        '视频为零': (d[VIDEO_C] == 0).astype(float),
    }


# ================================================================ FE8 单调变换（证伪批）
def fe8_log(d):
    """方法论 §5 / magnimind 那篇提到的 log 变换。

    对树模型来说，log1p 是**严格单调变换**，不改变任何一对样本的排序，
    因此不可能改变任何一个候选分裂点的信息增益 → AUC 必须**逐位相同**。
    这一批的作用是把"树模型不需要标准化/不需要 log"从口头结论变成可复现证据。
    """
    return {
        'log_ARPU': np.log1p(d[ARPU_C]),
        'log_通话圈': np.log1p(d[CIRC_C]),
        'log_网龄': np.log1p(d[NET_C]),
        'log_余额': np.log1p(d[BAL_C]),
    }


# ================================================================ FE9 交互
def fe9_interact(d):
    """方法论 §11：树模型能自学交互，但**手写交互能把一次分裂变成一次比较**，
    在训练样本有限时更省统计预算。只放两个业务上讲得通的，不做笛卡尔积。"""
    return {
        '欠费×余额': d['缴费用户当前是否欠费缴费'].astype(float) * np.log1p(d[BAL_C]),
        '理财×年龄': np.log1p(d[FIN_C]) * d['年龄_修正'].astype(float),
    }


BATCHES = {
    'FE1 比率与差值': fe1_ratio_diff,
    'FE2 APP结构占比': fe2_app_share,
    'FE3 生命周期': fe3_lifecycle,
    'FE4 集约度': fe4_intensity,
    'FE6 稀疏零膨胀': fe6_sparsity,
    'FE8 单调变换(证伪)': fe8_log,
    'FE9 交互': fe9_interact,
}
