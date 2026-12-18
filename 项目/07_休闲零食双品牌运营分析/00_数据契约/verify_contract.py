# -*- coding: utf-8 -*-
"""
项目7 v2 契约校验：把 `00_数据契约/README.md` 里的每条断言变成可执行检查。

用法：
    python verify_contract.py            # 打印结果并写 校验报告.md
    python verify_contract.py --quiet    # 只返回退出码

退出码：0 = 全部通过；1 = 有失败项
"""
import sys
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
RAW = BASE.parent / "01_数据准备" / "data" / "原始"

RESULTS = []


def check(name, actual, expect, tol=0, note=""):
    """expect 可为数值（按容差比较）或字符串（精确比较）。"""
    if isinstance(expect, (int, float)) and not isinstance(expect, bool):
        ok = abs(float(actual) - float(expect)) <= tol
    else:
        ok = str(actual) == str(expect)
    RESULTS.append(dict(检查项=name, 期望=expect, 实测=actual, 结果="PASS" if ok else "FAIL", 备注=note))
    return ok


def pct_to_float(s):
    return pd.to_numeric(s.astype(str).str.replace("%", "", regex=False).str.strip(), errors="coerce")


def days_to_int(s):
    return pd.to_numeric(s.astype(str).str.replace("天", "", regex=False).str.strip(), errors="coerce")


def num(s):
    return pd.to_numeric(s, errors="coerce")


# ------------------------------------------------------------------ 载入
A = pd.read_excel(RAW / "商品_老街口_411.xls")
B = pd.read_excel(RAW / "商品_良品铺子_574.xls")
A["宝贝id"] = num(A["宝贝id"])
B["宝贝id"] = num(B["宝贝id"])

# ------------------------------------------------------------------ §一 §二 主表规模
check("A 行数（老街口）", len(A), 411, 0, "§二 主表 A")
check("A 宝贝id 唯一数", A["宝贝id"].nunique(), 411, 0, "唯一主键")
check("A 列数", A.shape[1], 66, 0, "原始导出列数")
check("B 行数（良品铺子）", len(B), 574, 0, "§二 主表 B")
check("B 宝贝id 唯一数", B["宝贝id"].nunique(), 574, 0, "唯一主键")
check("B 列数", B.shape[1], 102, 0, "原始导出列数")
check("A 全字段重复行", int(A.duplicated().sum()), 0, 0, "§一")
check("B 全字段重复行", int(B.duplicated().sum()), 0, 0, "§一")

# ------------------------------------------------------------------ §一 类目
a_lv1 = A["一级类目"].value_counts().to_dict()
b_lv1 = B["一级类目"].value_counts().to_dict()
check("A 一级类目＝零食/坚果/特产", int(a_lv1.get("零食/坚果/特产", 0)), 410, 0, "另有购物金 1")
check("A 一级类目＝购物金", int(a_lv1.get("购物金", 0)), 1, 0, "非商品，需剔除")
check("A 二级类目数", A["二级类目"].nunique(), 7, 0, "§一")
check("B 一级类目数", B["一级类目"].nunique(), 8, 0, "§一 含购物金/兑换卡")
check("B 二级类目数", B["二级类目"].nunique(), 21, 0, "§一")

# ------------------------------------------------------------------ §三 字段类型处理
a_disc = pct_to_float(A["折扣率"])
b_disc = pct_to_float(B["折扣率"])
check("A 折扣率可解析率(%)", round(a_disc.notna().mean() * 100, 2), 100.0, 0.01, "str→float，非缺失")
check("B 折扣率可解析率(%)", round(b_disc.notna().mean() * 100, 2), 100.0, 0.01, "str→float，非缺失")
a_days = days_to_int(A["宝贝创建天数"])
b_days = days_to_int(B["宝贝创建天数"])
check("A 创建天数可解析率(%)", round(a_days.notna().mean() * 100, 2), 100.0, 0.01, "str→int，非缺失")
check("B 创建天数可解析率(%)", round(b_days.notna().mean() * 100, 2), 100.0, 0.01, "str→int，非缺失")

# 价格占位符
a_p = num(A["销售价最高"])
b_p = num(B["销售价最高"])
check("A 价格 99999 占位行数", int((a_p == 99999).sum()), 2, 0, "§三 须剔除")
check("B 价格 99999 占位行数", int((b_p == 99999).sum()), 1, 0, "§三 须剔除")

# ------------------------------------------------------------------ §五 口径冲突
a_q, a_q30 = num(A["总销量"]), num(A["30天销量"])
b_q, b_q30 = num(B["总销量"]), num(B["30天销量"])
check("A 30天销量>总销量 行数", int((a_q30 > a_q).sum()), 14, 0, "§五")
check("B 30天销量>总销量 行数", int((b_q30 > b_q).sum()), 108, 0, "§五 18.8%")

# ------------------------------------------------------------------ §五 隐含均价自洽
def implied_ok(d, qcol, amtcol):
    q, amt = num(d[qcol]), num(d[amtcol])
    lo, hi = num(d["销售价最低"]), num(d["销售价最高"])
    imp = amt / q.replace(0, np.nan)
    return round(imp.between(lo * 0.9, hi * 1.1).mean() * 100, 1)


check("A 隐含均价落在价格区间内(%)", implied_ok(A, "总销量", "总销售额"), 99.3, 0.05, "§一 自洽性")
check("B 隐含均价落在价格区间内(%)", implied_ok(B, "总销量", "总销售额"), 96.2, 0.05, "§一 自洽性")

# ------------------------------------------------------------------ §七 缺失
check("B 总销量缺失行数", int(num(B["总销量"]).isna().sum()), 21, 0, "§七")
check("B 库存缺失行数", int(num(B["库存"]).isna().sum()), 18, 0, "§七")

# ------------------------------------------------------------------ §七 评价表
ev_files = ["评价_老街口_2000.xls", "评价_良品铺子_2000.xls",
            "评价_老街口_100.xlsx", "评价_良品铺子_100.xlsx"]
ev = pd.concat([pd.read_excel(RAW / f) for f in ev_files], ignore_index=True)
sub = ["所属店铺", "宝贝ID", "买家", "SKU", "评价类型", "评论内容", "追评", "回复", "评价时间"]
ev_d = ev.drop_duplicates(subset=sub)
check("评价合并行数", len(ev), 4200, 0, "§二")
check("评价去重后行数", len(ev_d), 4000, 0, "§七")
check("评价类型种类数", ev_d["评价类型"].nunique(), 1, 0, "§七 只有好评")
check("评价类型唯一值", ev_d["评价类型"].unique()[0], "好评", "", "§七 禁算好评率")
check("老街口评价唯一宝贝数", ev_d.loc[ev_d["所属店铺"] == "老街口旗舰店", "宝贝ID"].nunique(), 1, 0, "§七 单爆款")
check("良品铺子评价唯一宝贝数", ev_d.loc[ev_d["所属店铺"] == "良品铺子旗舰店", "宝贝ID"].nunique(), 1, 0, "§七 单爆款")
check("评价覆盖商品表比例(%)", round(ev_d["宝贝ID"].nunique() / (A["宝贝id"].nunique() + B["宝贝id"].nunique()) * 100, 2),
      round(2 / 985 * 100, 2), 0.01, "2/985")

# ------------------------------------------------------------------ §二 类目细分表
cat = pd.read_excel(RAW / "类目细分_老街口.xls")
check("老街口类目细分表行数", len(cat), 26, 0, "§二 校验用")

# ------------------------------------------------------------------ §七 降权表
dq = pd.read_excel(RAW / "降权_良品铺子.xls")
TITLE_COL = dq.columns[1]
check("降权表行数", len(dq), 100, 0, "§七 第三方推断，非平台结论")
check("降权表标题唯一数", dq[TITLE_COL].nunique(), 100, 0, "§七 无重复标题")
check("降权表说明唯一值数", dq["说明"].nunique(), 1, 0, "§七 全部为「怀疑被降权」")
check("降权表权重差值为负的行数", int((dq["权重差值"] < 0).sum()), 100, 0, "§七 无一条正向")
check("降权表标题可关联商品表数", int(dq[TITLE_COL].isin(B["标题"]).sum()), 94, 0, "§七 标题是唯一可用主键")

# ------------------------------------------------------------------ §十 价值深挖四字段
# 10.1 评价标签：每商品最多 6 个标签位、同义标签互斥
TAG_PAT = re.compile(r"([^;\(（]+)[\(（](\d+)[\)）]")


def tagdict(s):
    return {m.group(1).strip(): int(m.group(2)) for m in TAG_PAT.finditer(str(s))}


_NON_GOODS = {"食品购物金", "购物金", "兑换卡", "零食类兑换卡"}
def _analysis(d):
    return d[~(d["二级类目"].isin(_NON_GOODS) | d["一级类目"].isin(_NON_GOODS))
             & ~((num(d["销售价最高"]) >= 99999) | (num(d["原价最高"]) >= 99999))]

for nm, d in [("老街口", _analysis(A)), ("良品铺子", _analysis(B))]:
    tf = pd.DataFrame([tagdict(s) for s in d["评价标签"].fillna("")]).fillna(0)
    npos = tf.gt(0).sum(axis=1)
    check(f"{nm}评价标签最多标签位数", int(npos.max()), 6, 0, "§10.1 固定 6 个展示位")
    both = int(((tf["很好吃"] > 0) & (tf["口感味道好"] > 0)).sum()) if {"很好吃", "口感味道好"} <= set(tf.columns) else 0
    check(f"{nm}「很好吃」与「口感味道好」同现商品数", both, 0, 0, "§10.1 同义标签互斥，铁证")
    cov = d.loc[d["评价标签"].notna(), "30天销售额"].sum() / d["30天销售额"].sum() * 100
    check(f"{nm}评价标签GMV覆盖率%（分析口径）", round(cov, 1), 99.3 if nm == "老街口" else 99.5, 0.15, "§10.1 覆盖全店顾客之声（408/570 口径）")

# 10.2 生产日期：可解析率 + 已过期仍在售数
def _prod_end(s):
    m = re.findall(r"(\d{4})年(\d{2})月(\d{2})日", str(s))
    return max(pd.Timestamp(f"{y}-{mo}-{dd}") for y, mo, dd in m) if m else pd.NaT


SNAP = {"老街口": "2022-07-16", "良品铺子": "2022-05-30"}
for nm, d in [("老街口", A), ("良品铺子", B)]:
    pe = d["生产日期"].map(_prod_end)
    check(f"{nm}生产日期可解析率%", round(pe.notna().mean() * 100, 1), 99.5, 0.4, "§10.2")
    age = (pd.Timestamp(SNAP[nm]) - pe).dt.days
    ratio = age / pd.to_numeric(d["保质期"], errors="coerce")
    # 原始表口径（分析口径剔除非实物/占位价后为 3 / 5）
    check(f"{nm}已耗保质期>100%仍在售数", int((ratio > 1).sum()), 5 if nm == "老街口" else 6, 0,
          "§10.2 证明该字段为人工文案、有滞后（分析口径 3 / 5）")

# 10.3 近30天付款：客单价分母
check("老街口近30天付款合计", int(pd.to_numeric(A["近30天付款"], errors="coerce").sum()), 252090, 0, "§10.3 人数口径（原始表）")
check("良品铺子近30天付款合计", int(pd.to_numeric(B["近30天付款"], errors="coerce").sum()), 1992514, 0, "§10.3 人数口径（原始表）")

# 邮费：原契约写「全为 0」是错的
check("老街口非零邮费商品数", int((pd.to_numeric(A["邮费"], errors="coerce").fillna(0) > 0).sum()), 30, 0,
      "§10 修正原「全为0」的失实表述")
check("良品铺子非零邮费商品数", int((pd.to_numeric(B["邮费"], errors="coerce").fillna(0) > 0).sum()), 134, 0,
      "§10 修正原「全为0」的失实表述")

# ------------------------------------------------------------------ 输出
df = pd.DataFrame(RESULTS)
fail = int((df["结果"] == "FAIL").sum())

if "--quiet" not in sys.argv:
    pd.set_option("display.width", 200)
    pd.set_option("display.unicode.east_asian_width", True)
    print(df.to_string(index=False))
    print(f"\n合计 {len(df)} 项 | PASS {len(df) - fail} | FAIL {fail}")

    def md(frame):
        cols = list(frame.columns)
        out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, r in frame.iterrows():
            out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(out)

    rpt = f"""# 项目7 契约校验报告（v2 · 休闲零食双品牌）

> 脚本：`00_数据契约/verify_contract.py`（可复跑）
> 数据：`01_数据准备/data/原始/`
> 结论：**{len(df)} 项断言，PASS {len(df) - fail}，FAIL {fail}**

## 明细

{md(df)}

## 判读

- 全部通过 ⇒ 契约 §一~§七 的数字断言与原始文件一致，可据此进入清洗。
- 若某项 FAIL，**先改契约或先查数据，不得直接改代码绕过**。
"""
    (BASE / "校验报告.md").write_bytes(rpt.encode("utf-8"))
    print(f"[落盘] {BASE / '校验报告.md'}")

sys.exit(0 if fail == 0 else 1)
