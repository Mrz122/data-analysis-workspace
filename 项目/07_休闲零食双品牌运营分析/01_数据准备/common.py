# -*- coding: utf-8 -*-
"""
项目7 共用数据层：清洗与派生指标
=================================
唯一口径来源：00_数据契约/README.md
所有下游分析脚本必须 import 本模块，不得各自读原始 Excel 自行解析。

口径要点（见契约）：
1. 主指标一律 30 天口径（30天销量 / 30天销售额），累计字段只用于体量参照
2. 折扣率 = 售价/原价（付费率），数值越高＝折扣越浅
3. 剔除：购物金/兑换卡（非实物）、销售价=99999（占位符）
4. 净含量统一折算为 g；元/100g 是跨品牌唯一可比价格口径
5. 两店快照日不同（老街口≈2022-07-16，良品铺子≈2022-05-30），绝对量对比需标注
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "原始"
OUT = BASE / "out"
OUT.mkdir(parents=True, exist_ok=True)

SNAPSHOT = {"老街口": "2022-07-16", "良品铺子": "2022-05-30"}

# 非实物：购物金 / 兑换卡 / 优惠券
NON_GOODS_CATS = {"食品购物金", "购物金", "兑换卡", "零食类兑换卡"}


def _num(s):
    """把 '38.57%' / '2107天' / '1,234' 这类字符串转数值。
    注意：pandas 2.x 起字符串列 dtype 可能是 'str' 而非 object，
    必须用 is_numeric_dtype 判断，否则会静默跳过清洗、整列变 NaN。"""
    if not pd.api.types.is_numeric_dtype(s):
        s = (s.astype(str)
             .str.replace("%", "", regex=False)
             .str.replace("天", "", regex=False)
             .str.replace("年", "", regex=False)
             .str.replace(",", "", regex=False)
             .str.replace(" ", "", regex=False)
             .replace({"nan": np.nan, "-": np.nan, "": np.nan, "None": np.nan}))
    return pd.to_numeric(s, errors="coerce")


# 捆绑销售：一件成交含多个不同 SKU，净含量与成交单位不对应，元/100g 不可比
BUNDLE_PAT = r"礼包|礼盒|组合|任选|整箱|箱装|大礼包|零食包|混合装|混装|多款"


def parse_net_weight(s):
    """净含量 → 克。支持 '2000g' / '1kg' / '500克' / '250ml'(按1g/ml近似，单独标记)
    纯数字（如 '110'）按克处理——生意参谋部分类目只回数值不带单位。"""
    def one(x):
        if pd.isna(x):
            return np.nan, np.nan
        t = str(x).replace(" ", "").upper()
        if re.fullmatch(r"\d+(?:\.\d+)?", t):
            return float(t), 0
        m = re.search(r"(\d+(?:\.\d+)?)(KG|G|克|千克|ML|L)", t)
        if not m:
            return np.nan, np.nan
        v, u = float(m.group(1)), m.group(2)
        if u in ("KG", "千克"):
            return v * 1000, 0
        if u in ("G", "克"):
            return v, 0
        if u == "ML":
            return v, 1
        if u == "L":
            return v * 1000, 1
        return np.nan, np.nan
    res = s.apply(one)
    return (pd.DataFrame(res.tolist(), index=s.index, columns=["g", "is_liquid"])
            .astype({"g": float, "is_liquid": float}))


def title_weight(t):
    """从标题解析总净重（含 ×N 袋倍数）。用于修正「净含量」字段只记单包的问题。
    取所有「数字+单位[×N]」组合中的最大值。"""
    if pd.isna(t):
        return np.nan
    s = str(t).upper().replace(" ", "").replace("克", "G").replace("千克", "KG")
    pat = r"(\d+(?:\.\d+)?)(KG|G|斤)(?:[*X×](\d+)(?:袋|包|盒|罐|桶|瓶|支|杯|条|只|串|个)?)?"
    best = np.nan
    for m in re.finditer(pat, s):
        v, u, n = float(m.group(1)), m.group(2), m.group(3)
        g = v * 1000 if u == "KG" else (v * 500 if u == "斤" else v)
        if n:
            g *= int(n)
        if pd.isna(best) or g > best:
            best = g
    return best


def net_weight_g(row_field, row_title):
    """最终净重口径：字段优先；若标题显示多包装倍数（1.05–3 倍）则采用标题总重。
    超过 3 倍的多为「整箱/批发」描述，不代表成交单位，不采用。"""
    wf = row_field
    wt = row_title
    if pd.notna(wt) and pd.notna(wf) and 1.05 <= wt / wf <= 3.0:
        return wt
    if pd.notna(wf):
        return wf
    return wt


def load_store(name):
    """读取并清洗单店商品表，返回带派生指标的 DataFrame"""
    fn = {"老街口": "商品_老街口_411.xls", "良品铺子": "商品_良品铺子_574.xls"}[name]
    d = pd.read_excel(RAW / fn)

    d = d.copy()
    d["店"] = name
    d["宝贝id"] = d["宝贝id"].astype(str)

    # --- 原始数值列 ---
    for c in ["原价最低", "原价最高", "销售价最低", "销售价最高", "sku数量", "库存", "邮费",
              "总销量", "总销售额", "近30天付款", "30天销量", "30天销售额",
              "总收藏量", "总评价数", "PC总分享量"]:
        if c in d.columns:
            d[c] = _num(d[c])

    d["折扣率_pct"] = _num(d["折扣率"])          # 售价/原价×100
    d["创建天数"] = _num(d["宝贝创建天数"])
    d["创建时间"] = pd.to_datetime(d["宝贝创建时间"], errors="coerce")
    d["创建年"] = d["创建时间"].dt.year

    nw = parse_net_weight(d["净含量"])
    d["净含量_g"] = nw["g"]
    d["是否液体"] = nw["is_liquid"].fillna(0).astype(int)

    # 净重校正：字段只记单包时，用标题的 ×N 倍数还原总重
    d["标题净重_g"] = d["标题"].apply(title_weight)
    d["净重_g"] = [net_weight_g(a, b) for a, b in zip(d["净含量_g"], d["标题净重_g"])]
    d["净重已校正"] = (d["净重_g"] != d["净含量_g"]) & d["净重_g"].notna()

    d["保质期_天"] = _num(d["保质期"]) if "保质期" in d.columns else np.nan

    # --- 剔除标记 ---
    d["非实物"] = d["二级类目"].isin(NON_GOODS_CATS) | d["一级类目"].isin(NON_GOODS_CATS)
    d["占位价"] = (d["销售价最高"] >= 99999) | (d["原价最高"] >= 99999)
    d["捆绑"] = d["标题"].astype(str).str.contains(BUNDLE_PAT)

    # --- 派生指标（在全量上算，便于对账；分析时再筛选）---
    d["件均价"] = d["30天销售额"] / d["30天销量"].replace(0, np.nan)
    d["元每100g"] = d["件均价"] / d["净重_g"] * 100
    d["挂牌元每100g"] = d["销售价最低"] / d["净重_g"] * 100
    d["库存可售天数"] = d["库存"] / (d["30天销量"] / 30).replace(0, np.nan)
    d["库存金额"] = d["库存"] * d["件均价"]
    d["动销"] = d["30天销量"] > 0
    d["收藏转化"] = d["总收藏量"] / d["总销量"].replace(0, np.nan)
    d["评价率"] = d["总评价数"] / d["总销量"].replace(0, np.nan)

    # ABC 分级（按本店 30 天销售额累计占比；A≤70%, B≤90%, C 其余）
    s = d.loc[~d["非实物"], "30天销售额"].sort_values(ascending=False)
    cum = s.cumsum() / s.sum()
    abc = pd.Series(np.where(cum <= 0.70, "A", np.where(cum <= 0.90, "B", "C")), index=s.index)
    d["ABC"] = abc.reindex(d.index)
    return d


def load_all():
    A = load_store("老街口")
    B = load_store("良品铺子")
    return A, B


def analysis_set(d):
    """分析口径：剔除购物金/兑换卡与占位价商品"""
    return d.loc[~d["非实物"] & ~d["占位价"]].copy()


# 元/100g 的合理区间：低于 0.5 说明净含量记的是整箱、高于 200 说明记的是单包
PRICE_PER_100G_RANGE = (0.5, 200.0)


def unit_price_set(d):
    """单件可比价口径：剔除捆绑装 + 净含量缺失 + 元/100g 越界。
    只用于「按重量看价格」的分析，不能用于 GMV 类汇总（会漏掉礼包）。"""
    a = analysis_set(d)
    ok = a["净重_g"].notna() & (~a["捆绑"]) & a["元每100g"].between(*PRICE_PER_100G_RANGE)
    return a.loc[ok].copy()


def md(df, floatfmt=",.2f"):
    """不依赖 tabulate 的 markdown 表格"""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r.tolist():
            if isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            elif isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else format(v, floatfmt))
            else:
                cells.append("" if pd.isna(v) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def hhi(shares):
    """赫芬达尔指数，输入为占比（0-1），返回 0-10000"""
    s = np.asarray(shares, dtype=float)
    s = s / s.sum()
    return float((s ** 2).sum() * 10000)


def cr_n(values, n):
    """前 n 项集中度 CRn"""
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    return float(v[:n].sum() / v.sum() * 100)


# ============================================================
# 文本关键词匹配（块7 起使用；口径见 00_数据契约/README.md §文本口径）
# ============================================================
# 🔴 为什么不能直接 df.str.contains("坏|霉|烂|虫")：
#    中文评价里否定式极多——「没有坏的」「无坏种」「坏的很少」全都会被命中，
#    而「包装箱烂了」是物流问题被算进商品品质。实测裸正则会虚高 40%+。
# 做法：先按标点/空白分句，再对每个命中做三件事
#    ① 看命中词前面 12 字里有没有否定词 → 有则判为否定表述，不计
#    ② 看命中词后面 6 字里有没有「少/不多」这类轻微化词 → 可选剔除
#    ③ 看命中词前面是不是在讲包装/快递 → 有则归物流，不计入商品品质
SPLIT_PAT = r"[。！？；，,、\s\n\r~～\|!?.…]+"
NEG_TAIL = (r"(?:没有|没啥|没什么|没|无|并不|不|别|不再|不会|不想|不建议|没打算)"
            r"(?:什么|啥|太多|怎么|那么|见到|看到|发现|吃到|吃出|碰到|遇到"
            r"|一颗|一个|会|想|打算|再|过|太|是|用|算|觉得)?$")
MIN_TAIL = r"^[的子粒果籽包袋]{0,2}(?:非常|特别|极|很|比较|挺|较|太)?(?:少|不多|小)"
PACK_TAIL = r"(?:包装|箱子|外箱|纸箱|盒子|袋子|外袋|快递|物流|运输|运费)[^。！？，,]{0,6}$"


def match_kw(texts, pat, drop_neg=True, drop_min=False, drop_pack=False, tail_neg=None):
    """分句 + 否定剔除的关键词命中判定，返回与 texts 等长的布尔 Series。

    texts     : 文本 Series
    pat       : 主题正则
    drop_neg  : 剔除否定表述（「没有坏的」）
    drop_min  : 剔除轻微化表述（「坏的少」「坏的很少」）
    drop_pack : 剔除讲包装/物流的句子（「包装箱烂了」）
    tail_neg  : 主题自身需要排除的后缀，如「物流快」要排除「物流慢」→ 传 "慢|差|烂"
    """
    out = []
    for t in texts:
        ok = False
        for cl in re.split(SPLIT_PAT, str(t)):
            if not cl:
                continue
            for m in re.finditer(pat, cl):
                pre = cl[max(0, m.start() - 12):m.start()]
                post = cl[m.end():m.end() + 6]
                if drop_neg and re.search(NEG_TAIL, pre):
                    continue
                if drop_min and re.search(MIN_TAIL, post):
                    continue
                if drop_pack and re.search(PACK_TAIL, pre):
                    continue
                if tail_neg and re.search(tail_neg, post):
                    continue
                ok = True
                break
            if ok:
                break
        out.append(ok)
    return pd.Series(out, index=texts.index, dtype=bool)


# ============================================================================
# 评价标签：平台为每个商品挂的最多 6 个「买家印象词」+ 提及次数
# 🔴 关键机制（实测）：每商品标签位固定上限 6，且同义标签互斥
#    老街口 311 个有标签商品中，「很好吃」与「口感味道好」同时出现 0 个。
#    => 标签之间是零和竞争，绝对不能把提及次数当独立证据做「主题占比」。
#    可用口径只有两个：① 某标签的商品覆盖率 ② 同一标签跨商品的量级比较。
# ============================================================================
TAG_PAT = re.compile(r"([^;\(（]+)[\(（](\d+)[\)）]")


def parse_tags(s):
    """'很好吃(123);价格很便宜(45)' -> {'很好吃':123,'价格很便宜':45}"""
    return {m.group(1).strip(): int(m.group(2)) for m in TAG_PAT.finditer(str(s))}


def tag_frame(d):
    """把标签列展开成宽表：行=商品，列=标签，值=提及次数（缺失填 0）"""
    recs = [parse_tags(s) for s in d["评价标签"].fillna("")]
    f = pd.DataFrame(recs).fillna(0)
    f.index = d.index
    return f


def tag_cover(d, tag):
    """某标签的商品覆盖率（出现该标签的商品数 / 有标签的商品数）"""
    has = d["评价标签"].notna()
    f = tag_frame(d.loc[has])
    if tag not in f.columns:
        return np.nan
    return float((f[tag] > 0).mean() * 100)


# ============================================================================
# 货龄：详情页「生产日期」字段
# 🔴 性质（实测）：这是人工维护的详情页文案，不是真实批次。
#    - 老街口 411 行只有 154 个唯一值；两家各有 5~6 个商品「已耗保质期>100%」
#      仍在正常在售 => 字段存在更新滞后。
#    - 因此只能做「店内相对排序」，不能跨店断言真实库存周转。
#    但老街口货龄与库存可售天数正相关（rho=+0.189, p=0.0001），
#    说明它部分反映了真实周转，不是纯噪声。
# ============================================================================
DATE_PAT = re.compile(r"(\d{4})年(\d{2})月(\d{2})日")


def parse_prod_date(s):
    """'2022年05月16日 至 2022年05月26日' -> (Timestamp 最早, Timestamp 最晚)"""
    m = DATE_PAT.findall(str(s))
    if not m:
        return (pd.NaT, pd.NaT)
    ds = [pd.Timestamp(f"{y}-{mo}-{dd}") for y, mo, dd in m]
    return (min(ds), max(ds))


def add_shelf_life(d, store_key=None):
    """加货龄列。store_key 缺省时按 d['店'] 取快照日。
    货龄_天 = 快照日 - 生产日期的「最晚」那天（保守：批次已全部产出）。"""
    d = d.copy()
    if store_key is None:
        snap = d["店"].map(lambda x: pd.Timestamp(SNAPSHOT[x if x in SNAPSHOT else "老街口"]))
    else:
        snap = pd.Series(pd.Timestamp(SNAPSHOT[store_key]), index=d.index)
    pr = d["生产日期"].map(parse_prod_date)
    d["生产起"] = [x[0] for x in pr]
    d["生产止"] = [x[1] for x in pr]
    d["快照日"] = snap
    d["货龄_天"] = (snap - d["生产止"]).dt.days
    d["耗保质期%"] = d["货龄_天"] / d["保质期_天"] * 100
    d["剩余保质_天"] = d["保质期_天"] - d["货龄_天"]
    return d


if __name__ == "__main__":
    A, B = load_all()
    for n, d in [("老街口", A), ("良品铺子", B)]:
        a = analysis_set(d)
        u = unit_price_set(d)
        print(f"{n}: 原始 {len(d)} 行 → 分析口径 {len(a)} 行 | "
              f"剔除 非实物 {int(d['非实物'].sum())} / 占位价 {int(d['占位价'].sum())}")
        print(f"   30天GMV {a['30天销售额'].sum():,.0f} | 30天销量 {a['30天销量'].sum():,.0f} | "
              f"净含量可解析 {a['净含量_g'].notna().sum()}/{len(a)}")
        print(f"   捆绑装 {int(a['捆绑'].sum())} 条（GMV {a.loc[a['捆绑'],'30天销售额'].sum()/a['30天销售额'].sum()*100:.1f}%）"
              f" | 可算单位价 {len(u)} 条（覆盖 GMV {u['30天销售额'].sum()/a['30天销售额'].sum()*100:.1f}%）")
