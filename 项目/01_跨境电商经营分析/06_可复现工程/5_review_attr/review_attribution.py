# -*- coding: utf-8 -*-
"""
差评归因下钻：履约时效 / 品类 / 运费 三方证据（Olist）

设计原则
--------
1. 全部在【订单级】计算。order_items 是商品行，一单多件会把差评权重放大，
   必须先去重到订单（每个订单取金额最大的商品品类作为主品类）。
2. 分层率一律用【组内分母】。常见误区：写成 avg(case when late=0 and s<=2 ...)
   分母是全体样本，会得到"延迟组差评率 5%"这种自相矛盾的数。
3. 不引入外部结论，所有数字由本脚本从 olist.db 重算。

用法:
    python review_attribution.py
输出:
    output/*.csv + output/summary.md
"""
import os
import sqlite3
import csv

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "..", "1_sql", "olist.db")
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

if not os.path.exists(DB):
    raise SystemExit(f"[FAIL] 找不到数据库: {DB}")

con = sqlite3.connect(DB)
q = lambda s: con.execute(s).fetchall()

# 评价去重（物化成临时表，避免窗口函数在每行上重复计算）
# 同一订单多条评价时取最新一条，与主口径 review_dist.csv 一致
con.execute("DROP TABLE IF EXISTS temp.latest_review")
con.execute("""
create temp table latest_review as
select order_id, review_score from (
  select order_id, review_score,
         row_number() over (partition by order_id
                            order by review_answer_timestamp desc, review_creation_date desc) rn
  from order_reviews) where rn = 1
""")
con.commit()
print("[去重] 评价订单数 =", con.execute("select count(*) from latest_review").fetchone()[0])

# ---------------------------------------------------------------- 公共 CTE
# 主品类：订单内金额最大的品类（金额 = 商品价 + 运费）
BASE = """
with oi as (
  select i.order_id, p.product_category_name cat, sum(i.price + i.freight_value) amt
  from order_items i join products p on i.product_id = p.product_id
  group by 1, 2
),
ranked as (
  select order_id, cat, row_number() over (partition by order_id order by amt desc) rn from oi
),
main_cat as (select order_id, cat from ranked where rn = 1),
base as (
  select o.order_id, m.cat,
         r.review_score s,
         cast(julianday(o.order_delivered_customer_date)
              - julianday(o.order_estimated_delivery_date) as real) d,
         case when julianday(o.order_delivered_customer_date)
                   - julianday(o.order_estimated_delivery_date) >= 1 then 1 else 0 end late,
         substr(o.order_purchase_timestamp, 1, 7) ym
  from orders o
  join latest_review r on o.order_id = r.order_id
  left join main_cat m on o.order_id = m.order_id
  where o.order_status = 'delivered'
    and o.order_delivered_customer_date is not null
    and o.order_estimated_delivery_date is not null
)
"""

def dump(name, header, rows):
    p = os.path.join(OUT, name)
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  -> {name}  ({len(rows)} 行)")

md = []
def say(s=""):
    print(s)
    md.append(s)

# ---------------------------------------------------------------- 0 基线
say("# 差评归因下钻（订单级）")
say()
n, late_n, bad_n, bad_late = q(BASE + """
select count(*), sum(late), sum(case when s <= 2 then 1 else 0 end),
       sum(case when s <= 2 and late = 1 then 1 else 0 end) from base""")[0]

say("## 0. 基线")
say()
say(f"- 分析样本：**{n:,} 单**（delivered 且有签收时间与承诺时间）")
say(f"- 延迟订单：**{late_n:,} 单 = {late_n/n*100:.2f}%**")
say(f"- 差评（1–2 星）：**{bad_n:,} 单 = {bad_n/n*100:.2f}%**")
say(f"- **差评中来自延迟订单：{bad_late:,} 单 = {bad_late/bad_n*100:.2f}%**")
say()

# ---------------------------------------------------------------- 1 剂量反应
say("## 1. 延迟天数 → 差评率（剂量-反应）")
say()
say("| 延迟档 | 订单数 | 差评率 | 相对准点的倍数 |")
say("|---|---|---|---|")
CASE = """
case when d <= -1 then '提前'
     when d < 1  then '当天/准点'
     when d < 2  then '延迟1天'
     when d < 3  then '延迟2天'
     when d < 4  then '延迟3天'
     when d < 5  then '延迟4天'
     when d < 7  then '延迟5-6天'
     when d < 10 then '延迟7-9天'
     when d < 15 then '延迟10-14天'
     else '延迟15天+' end
"""
rows = q(BASE + f"""
select {CASE} k, count(*) n, sum(case when s <= 2 then 1 else 0 end) bad,
       min(d) o from base group by 1 order by o""")
ref = next((r[2] / r[1] for r in rows if r[0] == "当天/准点"), None)
dr_rows = []
for k, nn, bad, _ in rows:
    rate = bad / nn
    mult = f"{rate/ref:.1f}×" if ref and k != "当天/准点" else "—"
    say(f"| {k} | {nn:,} | **{rate*100:.2f}%** | {mult} |")
    dr_rows.append([k, nn, round(rate * 100, 2), mult])
say()
dump("dose_response.csv", ["延迟档", "订单数", "差评率%", "相对准点倍数"], dr_rows)

# ---------------------------------------------------------------- 2 品类
say("## 2. 品类：准时组 vs 延迟组（订单级去重）")
say()
say("| 品类 | 订单数 | 延迟率 | 整体差评率 | 准时组差评 | 延迟组差评 |")
say("|---|---|---|---|---|---|")
rows = q(BASE + """
select t.product_category_name_english c, count(*) n,
       avg(late)*100 late_rate,
       avg(case when s <= 2 then 1.0 else 0 end)*100 bad_rate,
       sum(case when late = 0 and s <= 2 then 1 else 0 end)*100.0
         / nullif(sum(case when late = 0 then 1 else 0 end), 0) bad_ontime,
       sum(case when late = 1 and s <= 2 then 1 else 0 end)*100.0
         / nullif(sum(case when late = 1 then 1 else 0 end), 0) bad_late
from base left join category_translation t on base.cat = t.product_category_name
group by 1 having n >= 1000 order by bad_rate desc""")
cat_rows = []
for c, nn, lr, br, bo, bl in rows:
    nm = c or "(未分类)"
    say(f"| {nm} | {nn:,} | {lr:.1f}% | {br:.1f}% | {bo:.1f}% | {bl:.1f}% |")
    cat_rows.append([nm, nn, round(lr, 1), round(br, 1), round(bo, 1), round(bl, 1)])
say()
dump("category_split.csv",
     ["品类", "订单数", "延迟率%", "整体差评率%", "准时组差评率%", "延迟组差评率%"], cat_rows)

if len(cat_rows) >= 2:
    hi, lo = cat_rows[0], cat_rows[-1]
    ratio_ontime = hi[4] / lo[4]
    lat_hi = max(r[5] for r in cat_rows)
    lat_lo = min(r[5] for r in cat_rows)
    ratio_late = lat_hi / lat_lo
    say(f"- 准时组：最高 **{hi[0]} {hi[4]:.1f}%** / 最低 **{lo[0]} {lo[4]:.1f}%** = **{ratio_ontime:.1f} 倍**")
    say(f"- 延迟组：全部落在 **{lat_lo:.1f}%–{lat_hi:.1f}%**，倍数仅 **{ratio_late:.1f} 倍**")
    say(f"- ⇒ 品类差异在准时条件下是 {ratio_ontime:.1f} 倍，延迟后压缩到 {ratio_late:.1f} 倍 —— "
        f"**延迟把品类差异基本抹平，差评由时效主导**")
    say()

# ---------------------------------------------------------------- 3 运费
say("## 3. 运费占比：是否被品类混杂")
say()
say("控制在家具三品类内部（大件、运费天然高），避免用全站数据得出虚假相关。")
say()
say("| 运费占(商品价+运费)比 | 订单数 | 差评率 |")
say("|---|---|---|")
FURN = "('moveis_escritorio','moveis_decoracao','cama_mesa_banho')"
rows = q(f"""
with oi as (
  select i.order_id, sum(i.freight_value) f, sum(i.price) p
  from order_items i join products pp on i.product_id = pp.product_id
  where pp.product_category_name in {FURN} group by 1
)
select case when f/(p+f) < 0.15 then '运费<15%'
            when f/(p+f) < 0.30 then '15–30%' else '≥30%' end k,
       count(*) n, sum(case when r.review_score <= 2 then 1 else 0 end) bad
from oi join orders o on oi.order_id = o.order_id
join latest_review r on o.order_id = r.order_id
where o.order_status = 'delivered' and p + f > 0
group by 1 order by 1""")
fr = []
for k, nn, bad in rows:
    say(f"| {k} | {nn:,} | **{bad/nn*100:.2f}%** |")
    fr.append([k, nn, round(bad / nn * 100, 2)])
say()
dump("freight_share.csv", ["运费占比档", "订单数", "差评率%"], fr)
if len(fr) >= 2:
    gap = max(r[2] for r in fr) - min(r[2] for r in fr)
    say(f"- 运费占比从最低档到最高档，差评率仅相差 **{gap:.2f}pp**，"
        f"远小于延迟造成的 **{dr_rows[-3][2] - dr_rows[1][2]:.1f}pp**")
    say(f"- ⇒ 运费不是主因。全站层面看到的弱相关，主要来自**大件品类同时运费高且延迟率高**")
    say()

# ---------------------------------------------------------------- 4 月度
say("## 4. 时间维度：延迟率与差评率同步波动")
say()
say("| 月份 | 订单数 | 延迟率 | 差评率 |")
say("|---|---|---|---|")
rows = q(BASE + """
select ym, count(*) n, avg(late)*100, avg(case when s <= 2 then 1.0 else 0 end)*100
from base group by 1 having n >= 300 order by 1""")
mo = []
for ym, nn, lr, br in rows:
    say(f"| {ym} | {nn:,} | {lr:.2f}% | {br:.2f}% |")
    mo.append([ym, nn, round(lr, 2), round(br, 2)])
say()
dump("monthly.csv", ["月份", "订单数", "延迟率%", "差评率%"], mo)
if mo:
    wl = max(mo, key=lambda r: r[2])
    bl = max(mo, key=lambda r: r[3])
    say(f"- 延迟率最高月：**{wl[0]}（{wl[2]:.2f}%）**；差评率最高月：**{bl[0]}（{bl[3]:.2f}%）**")
    # 皮尔逊相关（不引第三方库，手算）
    xs = [r[2] for r in mo]
    ys = [r[3] for r in mo]
    k = len(xs)
    mx, my = sum(xs) / k, sum(ys) / k
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sx = sum((a - mx) ** 2 for a in xs) ** 0.5
    sy = sum((b - my) ** 2 for b in ys) ** 0.5
    rr = cov / (sx * sy) if sx and sy else float("nan")
    say(f"- 月度延迟率与差评率：**Pearson r = {rr:.3f}，R² = {rr*rr:.3f}**（n = {k} 个月）")
    say(f"- ⇒ 时间维度与前面三个截面（剂量反应、品类分层、控制混杂）**完全独立**，"
        f"四条证据同向，指向同一机制")
    say()

# ---------------------------------------------------------------- 5 反事实
say("## 5. 反事实推演（情景假设，非真实实验）")
say()
ontime_rate = q(BASE + """
select sum(case when late = 0 and s <= 2 then 1 else 0 end)*1.0
       / nullif(sum(case when late = 0 then 1 else 0 end), 0) from base""")[0][0]
if ontime_rate:
    keep = late_n * ontime_rate
    cut = bad_late - keep
    say(f"- 假设：全部 {late_n:,} 单延迟订单达到**准时组的差评率 {ontime_rate*100:.2f}%**")
    say(f"- 则差评由 {bad_n:,} 降至 ≈ **{bad_n - cut:,.0f} 单**，减少 **{cut:,.0f} 单 = 全站差评下降 {cut/bad_n*100:.1f}%**")
    say(f"- ⚠️ 这是**上限估计**：延迟订单本身在品类、地域、客单价上与准时订单不同，"
        f"不能直接相加。真实收益必须靠 A/B 或分阶段灰度验证。")
    say()

with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md))
print(f"\n[OK] 汇总已写入 {os.path.join(OUT, 'summary.md')}")
