# -*- coding: utf-8 -*-
"""构建并执行 09_分析过程/江浙沪喜茶订单经营分析.ipynb，然后导出同名 HTML。"""
import shutil
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
NBDIR = Path(__file__).resolve().parent
NBDIR.mkdir(exist_ok=True)
(NBDIR / "assets").mkdir(exist_ok=True)
# 生成隔离 AMD 的全局版 ECharts：nbconvert/Notebook 页面自带 require.js（define.amd），
# 直接引用 UMD 版 echarts.min.js 会被注册为 AMD 模块而不挂载 window.echarts。
_echarts_src = (ROOT / "07_BI看板" / "assets" / "echarts.min.js").read_text(encoding="utf-8")
(NBDIR / "assets" / "echarts_global.js").write_text(
    "(function(){var define,exports,module;\n" + _echarts_src + "\n}).call(window);\n",
    encoding="utf-8",
)

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 江浙沪喜茶订单经营分析（2025）

> 数据源：江浙沪喜茶订单数据集（天池 235565），2025-01-01 至 2025-12-31，96,027 条销售记录。  
> 本 Notebook 为项目汇报与复核型：读取 `out/01–05` 单一真值 JSON 与 `out/lists/*.csv`，并直接读取 `data/dwd_sales_line.parquet` 做核心口径复算（总量与订单键、日类型与节假日同星期匹配、分省单店活跃日记录强度）；原始 CSV 不进入仓库、不在本 Notebook 中展开明细。

**分析口径与四项边界**

1. **一行 = 一条销售记录**（96,027 条），不直接称为「订单」；推定订单数 = `订单ID|销售日期|销售时间|门店名称` 去重（95,956 组，71 组同键 2 行）。订单ID不可作年度唯一主键：12,356 个订单ID出现多行、12,315 个跨日期、37 个跨门店、2,276 个跨渠道。
2. **门店覆盖不均**：82 家门店活跃 3–365 天（全量 82 家门店中位 318 天），有效门店 79 家（活跃 ≥90 天，中位 321 天）；分省单店活跃日记录数（有效门店均值/中位）：上海 6.05/5.32、江苏 2.83/2.69、浙江 1.67/1.68，浙江全量 22 家门店中位活跃 198 天（有效 19 家中位 225 天）；区域份额差异混杂采集覆盖差异，不据此下经营优劣结论。
3. **无成本/标价/退款/折扣/用户标识**：只输出销售金额、销量、成交均价代理（销售金额/销售数量）、结构占比；不输出利润、复购、转化、客户价值或因果结论。
4. **仅代表 2025 年该数据集覆盖的门店**；低样本分组（16 条）不参与四象限与铺货矩阵切分，也不用于头部排名结论；产品 ABC 全量列示 24 个产品，低样本均落 C 类，不影响 A/B 阈值；完整口径见 `00_需求与数据契约/口径与边界说明.md`。
""")

code("""
import json
from pathlib import Path
import sys

import pandas as pd
from IPython.display import display, Markdown, HTML, Image

ROOT = Path.cwd().resolve()
if ROOT.name == "09_分析过程":
    ROOT = ROOT.parent
OUT = ROOT / "out"
LISTS = OUT / "lists"
FIG = ROOT / "06_可视化" / "figs"

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 150)
pd.set_option("display.max_colwidth", 60)

def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))

qual = load("01_数据质量与数据契约.json")
sqlqa = load("02_SQL对账.json")
agg = load("03_总览与一二级聚合.json")
adv = load("04_专题分析与检验.json")
mdl = load("05_探索建模.json")

def pct(x, d=2):
    return f"{x * 100:.{d}f}%"

def echarts_html(chart_id, option, height=340):
    opt = json.dumps(option, ensure_ascii=False)
    display(HTML(
        f'<div id="{chart_id}" style="width:100%;height:{height}px"></div>'
        '<script src="assets/echarts_global.js"></script>'
        '<script>(function(){'
        f'var el=document.getElementById("{chart_id}");'
        'if(typeof echarts==="undefined"){el.innerHTML="ECharts 未加载，请确认 09_分析过程/assets/echarts_global.js 存在";return;}'
        f'var ch=echarts.init(el);ch.setOption({opt});'
        '})();</script>'
    ))

print("项目根:", ROOT)
print("Python:", sys.version.split()[0], "| pandas:", pd.__version__)
print("已加载真值: out/01–05 JSON；图表目录:", FIG.relative_to(ROOT))
""")

md("""
## 1. 数据质量与主键口径

15 项质量门禁全部通过；行数、销量、金额与契约一致，清洗前后无差异。SQLite 24 个视图全部执行断言并与 Pandas 核对通过（18 个汇总视图逐行核对、6 张二维交叉表逐单元格核对，`all_ok = true`）。
""")

code("""
checks = pd.DataFrame([{"检查项": k, "结果": "PASS" if v else "FAIL"} for k, v in qual["checks"].items()])
print(f"质量门禁通过 {int(checks['结果'].eq('PASS').sum())}/{len(checks)}，状态：{qual['status']}")
display(checks)

oa, mk, cv = qual["order_audit"], qual["order_audit"]["multi_key_detail"], qual["coverage"]
audit = pd.DataFrame([
    ("唯一订单ID", f'{oa["unique_order_ids"]:,}'),
    ("出现多行的订单ID", f'{oa["order_ids_with_multi_rows"]:,}'),
    ("跨日期的订单ID / 跨门店 / 跨渠道", f'{oa["order_ids_cross_date"]:,} / {oa["order_ids_cross_store"]:,} / {oa["order_ids_cross_channel"]:,}'),
    ("组合键 order_key 组数（推定订单）", f'{oa["order_keys"]:,}'),
    ("同键多行组数 / 行数", f'{mk["groups"]} 组 / {mk["rows"]} 行'),
    ("同键多行金额（占比）", f'{mk["amount_total"]:,.2f} 元（{pct(mk["amount_share"], 4)}）'),
    ("有效门店 / 全量门店", f'{cv["valid_stores"]} / {cv["stores"]} 家'),
    ("活跃门店-日数", f'{cv["active_store_days"]:,}'),
    ("单店活跃天数", f'{cv["store_active_days_min"]}–{cv["store_active_days_max"]} 天（全量 {cv["stores"]} 家门店中位 {cv["store_active_days_median"]} 天）'),
    ("门店 <90 天数量", f'{cv["stores_active_lt90"]} 家'),
], columns=["审计项", "结果"])
display(audit)
""")

code("""
low = pd.read_csv(LISTS / "低样本清单.csv", encoding="utf-8-sig")
display(Markdown(f"**低样本清单（{len(low)} 条；记录数 <300 或覆盖月份 <3；不参与四象限与铺货矩阵切分，不用于头部排名结论；产品 ABC 全量列示，低样本均落 C 类）**"))
display(low[["level", "name", "parent", "records", "amount", "months_covered", "reason"]])

sql_rows = [
    ("SQLite 视图数", f'{sqlqa["views_created_count"]} 个', "—"),
    ("SQL 视图断言核对", f'{sqlqa["views_verified_count"]}/{sqlqa["views_created_count"]} 个（其中逐单元格 {sqlqa["cell_level_view_count"]} 张交叉表）', "通过" if sqlqa["views_all_ok"] else "复核"),
    ("总览指标一致", f'{sum(1 for x in sqlqa["overview"] if x["ok"])}/{len(sqlqa["overview"])} 项', "通过" if all(x["ok"] for x in sqlqa["overview"]) else "复核"),
    ("门店 R-F-M 代理分格一致", f'{sqlqa["store_rfm_proxy"]["score_cells_matched"]}/{sqlqa["store_rfm_proxy"]["score_cells_total"]} 格', "通过" if sqlqa["store_rfm_proxy"]["ok"] else "复核"),
    ("二维交叉表逐单元格核对", f'{sum(1 for v in sqlqa["cross_tables"].values() if v.get("ok"))} / {len(sqlqa["cross_tables"])} 张', "通过" if all(v.get("ok") for v in sqlqa["cross_tables"].values()) else "复核"),
    ("全部对账 all_ok", str(sqlqa["all_ok"]), "通过" if sqlqa["all_ok"] else "复核"),
]
display(Markdown("**SQL 与 Pandas 口径对账（out/02_SQL对账.json）**"))
display(pd.DataFrame(sql_rows, columns=["对账项", "结果", "状态"]))
""")

md("""
### 1.1 核心口径复算（直接读取 DWD）

为便于复核「文档数字可追溯」，本小节不读取聚合 JSON，而是直接基于 `data/dwd_sales_line.parquet` 重新计算三类主口径，并与 `out/02–03` JSON 对照：①总量、订单键与单店自然日日均；②四类日类型与节假日同星期匹配指数；③分省单店活跃日记录强度（有效门店口径）。
""")

code("""
dwd = pd.read_parquet(ROOT / "data" / "dwd_sales_line.parquet")
recalc_total = pd.DataFrame([
    ("销售记录数", len(dwd), agg["overview"]["records"]),
    ("销售数量", int(dwd["qty"].sum()), agg["overview"]["qty"]),
    ("销售金额", round(float(dwd["amount"].sum()), 2), round(agg["overview"]["amount"], 2)),
    ("推定订单数", int(dwd["order_key"].nunique()), agg["overview"]["est_orders"]),
    ("活跃门店-日数", int(dwd[["store_name", "sale_date"]].drop_duplicates().shape[0]), qual["coverage"]["active_store_days"]),
    ("有效门店数", int(dwd.loc[dwd["is_valid_store"], "store_name"].nunique()), qual["coverage"]["valid_stores"]),
    ("单店自然日日均(元)", round(float(dwd["amount"].sum()) / (82 * 365), 2), agg["overview"]["avg_store_calendar_daily_amount"]),
], columns=["指标", "DWD 直接复算", "JSON 真值"])
recalc_total["一致"] = (recalc_total["DWD 直接复算"] == recalc_total["JSON 真值"])
display(Markdown("**A. 总量、订单键与自然日日均**"))
display(recalc_total)

daily = dwd.groupby("sale_date").agg(amount=("amount", "sum"), day_type=("day_type", "first"), weekday=("weekday", "first")).reset_index()
dt_re = daily.groupby("day_type").agg(days=("amount", "size"), amount=("amount", "sum")).reset_index()
dt_re["avg_daily_amount"] = (dt_re["amount"] / dt_re["days"]).round(2)
dt_json = pd.DataFrame(agg["time"]["day_type"])[["day_type", "days", "amount", "avg_daily_amount"]].copy()
dt_re["amount"] = dt_re["amount"].round(2)
dt_cmp = dt_re.merge(dt_json, on="day_type", suffixes=("_复算", "_JSON"), how="outer")
display(Markdown("**B. 四类日类型（天数、金额、日均）**"))
display(dt_cmp)

normal_daily = daily.loc[daily["day_type"].isin(["普通工作日", "普通周末"])].copy()
wd_base = normal_daily.groupby("weekday")["amount"].mean()
hol_daily = daily.loc[daily["day_type"] == "法定节假日"].copy()
hol_daily["expected"] = hol_daily["weekday"].map(wd_base)
hol_recalc = round(float(hol_daily["amount"].mean() / hol_daily["expected"].mean()), 4)
hol = agg["time"]["holiday"]
display(Markdown(f"节假日实际日均 {hol_daily['amount'].mean():,.2f} 元，同星期匹配期望日均 {hol_daily['expected'].mean():,.2f} 元；复算匹配指数 **{hol_recalc:.4f}**，JSON 真值 **{hol['holiday_index_weekday_matched']:.4f}**（未匹配指数 {hol['holiday_index_vs_normal']:.4f}）。"))

store_days = dwd.groupby(["province", "store_name", "is_valid_store"]).agg(
    records=("sale_date", "size"), active_days=("sale_date", "nunique")).reset_index()
store_days["records_per_active_day"] = store_days["records"] / store_days["active_days"]
pv_re = store_days.loc[store_days["is_valid_store"]].groupby("province")["records_per_active_day"].agg(
    有效门店数="size", 均值="mean", 中位="median").round(2).reset_index()
pv_json = pd.DataFrame([{
    "province": p["province"],
    "有效门店数": p["valid_stores"],
    "均值": round(p["store_level_records_per_active_day_valid_mean"], 2),
    "中位": round(p["store_level_records_per_active_day_valid_median"], 2),
} for p in agg["region"]["provinces"]])
display(Markdown("**C. 分省单店活跃日记录数（有效门店口径，复算 vs JSON）**"))
display(pv_re.merge(pv_json, on="province", suffixes=("_复算", "_JSON")))
""")

md("""
## 2. 总览与集中度

全年销售记录 96,027 条、销量 110,275 杯、销售金额 1,668,952.42 元，推定订单 95,956 组。产品集中度高（CR5 61.39%、CR10 80.34%），渠道次之（CR1 48.80%），有效门店较分散（CR10 32.58%）。
""")

code("""
ov = agg["overview"]
kpi = pd.DataFrame([
    ("销售记录数", f'{ov["records"]:,} 条', "行数；一行=一条销售记录"),
    ("销售数量", f'{ov["qty"]:,} 杯', "Σ 销售数量"),
    ("销售金额", f'{ov["amount"]:,.2f} 元', "Σ 销售金额"),
    ("推定订单数", f'{ov["est_orders"]:,} 组', "order_key 去重（订单ID|日期|时间|门店）"),
    ("行均金额", f'{ov["avg_record_amount"]:.2f} 元/条', "销售金额 / 销售记录数"),
    ("成交均价代理", f'{ov["avg_unit_price"]:.2f} 元/杯', "销售金额 / 销售数量"),
    ("推定订单均价", f'{ov["avg_est_order_amount"]:.2f} 元/组', "销售金额 / 推定订单数"),
    ("单店活跃日日均金额", f'{ov["avg_amount_per_store_active_day"]:.2f} 元', "销售金额 / 活跃门店-日数"),
    ("单店自然日日均金额", f'{ov["avg_store_calendar_daily_amount"]:.2f} 元', "销售金额 / (82 店 × 365 天)"),
    ("月均销售金额", f'{ov["monthly_avg_amount"]:,.2f} 元', "销售金额 / 12"),
    ("多杯记录占比", pct(ov["multi_record_share"]), "qty ≥ 2 的记录 / 全部记录"),
    ("有效门店金额占比", pct(ov["valid_store_amount_share"]), "79 家有效门店金额 / 全量金额"),
], columns=["指标", "数值", "口径 / 分母"])
display(Markdown("**核心 KPI**"))
display(kpi)

conc = []
for key, label in [("product", "产品（24）"), ("channel", "渠道（5）"), ("store_valid", "有效门店（79）")]:
    c = agg["concentration"][key]
    conc.append([label, pct(c["cr1"]), pct(c["cr3"]), pct(c["cr5"]), pct(c["cr10"]), f'{c["hhi"]:,.1f}', f'{c["norm_entropy"]:.4f}'])
display(Markdown("**集中度**"))
display(pd.DataFrame(conc, columns=["维度（组数）", "CR1", "CR3", "CR5", "CR10", "HHI", "归一化熵"]))
cm = agg["concentration"]["monthly"]
print(f'月度金额：均值 {cm["mean"]:,.2f} 元，总体标准差 {cm["std_pop"]:,.2f}，CV={cm["cv_pop"]:.4f}；'
      f'最高 {cm["max_month"]}（{cm["max_amount"]:,.2f} 元），最低 {cm["min_month"]}（{cm["min_amount"]:,.2f} 元），极值比 {cm["max_min_ratio"]:.2f}')
""")

code("""
display(Image(filename=str(FIG / "fig01_月度趋势.png"), width=860))
""")

md("""
## 3. 时间结构：月度、周内、时段与节假日

- 7–8 月为全年高点：7 月 219,911.41 元（环比 +102.06%）、8 月 231,236.50 元；4 月最低 104,900.75 元。
- 日类型主口径：普通周末 89 天、日均 6,894.29 元，为普通工作日（243 天，3,593.70 元）的 1.92 倍；法定节假日 28 天日均 5,222.57 元，调休上班 5 天日均 7,172.04 元。自然口径下周六/周日 104 天（含法定节假日）日均 6,922.55 元，对比周一至周五（含节假日与调休）3,636.04 元（1.90 倍），后者不称「纯工作日」。
- 时段以晚间（37.46%）、下午（25.46%）、午间（22.00%）为主；峰值在周日 17 时。
- 节假日采用**同星期匹配**基线（普通工作日+普通周末中相同星期几的日均金额，期望日均 4,773.59 元）：整体匹配指数 1.094（未匹配 1.166）；**仅春节各窗口高于同星期普通日**（节前 1.39、节中 1.96、节后 1.46），其余节日节中 0.74–0.83（元旦 0.83、清明 0.81、劳动节 0.79、端午 0.74、国庆中秋 0.78），节前/节后多数低于 1。
""")

code("""
tm = pd.DataFrame(agg["time"]["monthly"])[["month", "records", "qty", "amount", "mom_rate", "seasonal_index"]].copy()
tm["mom_rate"] = tm["mom_rate"].apply(lambda x: "—" if pd.isna(x) else pct(x))
tm.columns = ["月份", "记录数", "销量", "金额(元)", "环比", "季节指数"]
display(tm)

dt = pd.DataFrame(agg["time"]["day_type"])[["day_type", "days", "records", "amount", "amount_share", "avg_daily_amount", "avg_amount_per_store_active_day", "avg_daily_vs_ordinary_weekday"]].copy()
dt["amount_share"] = dt["amount_share"].apply(pct)
dt.columns = ["日类型", "天数", "记录数", "金额(元)", "金额占比", "日均金额(元)", "单店活跃日日均(元)", "相对普通工作日"]
display(Markdown("**日类型汇总（主口径）**"))
display(dt)

ww = pd.DataFrame(agg["time"]["weekend_vs_weekday"])[["label", "days", "records", "amount", "amount_share", "avg_daily_amount", "avg_record_amount"]]
ww.columns = ["自然口径分组", "天数", "记录数", "金额(元)", "金额占比", "日均金额(元)", "行均金额(元)"]
ww["金额占比"] = ww["金额占比"].apply(pct)
display(Markdown("**自然周六日 vs 周一至周五（含节假日与调休，仅作对照）**"))
display(ww)

pe = pd.DataFrame(agg["time"]["period"])[["period", "records", "amount", "amount_share", "unit_price", "avg_daily_amount"]]
pe["amount_share"] = pe["amount_share"].apply(pct)
pe.columns = ["时段", "记录数", "金额(元)", "金额占比", "成交均价(元)", "日均金额(元)"]
display(pe)

hd = agg["time"]["holiday"]
hb = []
for b in hd["blocks"]:
    hb.append([b["name"],
               "—" if b["pre"]["index_weekday_matched"] is None else f'{b["pre"]["index_weekday_matched"]:.2f}',
               f'{b["mid"]["index_weekday_matched"]:.2f}', f'{b["post"]["index_weekday_matched"]:.2f}',
               f'{b["mid"]["index_vs_normal"]:.2f}'])
display(Markdown(f'**节假日窗口指数（主口径：同星期普通日 = 1；节假日整体匹配指数 {hd["holiday_index_weekday_matched"]:.4f}，未匹配 {hd["holiday_index_vs_normal"]:.4f}；预期日均 {hd["holiday_expected_avg_weekday_matched"]:,.2f} 元）**'))
display(pd.DataFrame(hb, columns=["节日", "节前 3 日（匹配）", "节中（匹配）", "节后 3 日（匹配）", "节中（未匹配，对照）"]))
""")

code("""
months = [m["month"][5:] + "月" for m in agg["time"]["monthly"]]
amounts = [round(m["amount"] / 10000, 1) for m in agg["time"]["monthly"]]
opt_month = {
    "title": {"text": "2025 年各月销售金额（万元）", "left": "center", "textStyle": {"fontSize": 14}},
    "tooltip": {"trigger": "axis", "valueFormatter": "__JS__"},
    "grid": {"left": 56, "right": 24, "top": 46, "bottom": 34},
    "xAxis": {"type": "category", "data": months},
    "yAxis": {"type": "value", "name": "万元"},
    "series": [{
        "type": "bar", "barWidth": "56%", "data": amounts,
        "itemStyle": {"color": "#2E6DB4", "borderRadius": [3, 3, 0, 0]},
        "label": {"show": True, "position": "top", "fontSize": 10},
        "markLine": {"silent": True, "symbol": "none", "lineStyle": {"color": "#C84B4B", "type": "dashed"},
                     "label": {"formatter": "月均 13.9 万", "fontSize": 10, "position": "insideEndTop", "color": "#C84B4B"},
                     "data": [{"yAxis": round(agg["overview"]["monthly_avg_amount"] / 10000, 1)}]}
    }]
}
s = json.dumps(opt_month, ensure_ascii=False).replace('"__JS__"', "function(v){return v.toFixed(1)+' 万元';}")
display(HTML(f'<div id="nbMonthly" style="width:100%;height:330px"></div>'
             '<script src="assets/echarts_global.js"></script>'
             '<script>(function(){var el=document.getElementById("nbMonthly");if(typeof echarts==="undefined"){el.innerHTML="ECharts 未加载";return;}echarts.init(el).setOption(' + s + ');})();</script>'))
""")

code("""
display(Image(filename=str(FIG / "fig02_周内与时段.png"), width=860))
display(Image(filename=str(FIG / "fig03_周内小时热力.png"), width=860))
display(Image(filename=str(FIG / "fig12_节假日窗口.png"), width=860))
""")

md("""
## 4. 产品结构：ABC、四象限与铺货贡献

- 多肉葡萄单品的金额占 22.93%（382,704.35 元，13.70 元/杯，79 店），Top5 产品合计 61.39%。
- ABC 主阈值（80/95）：A 类 9 个产品贡献 77.14%，B 类 7 个 17.52%，C 类 8 个 5.34%；70/90 阈值下有 5 个产品跨档，但头部集中结论不变。
- 产品四象限仅纳入 22 个非低样本产品（覆盖 99.51% 金额，剔除纯绿妍、清爽绿妍），切点为 22 个产品未加权中位数：金额占比 3.13%、成交均价代理 15.43 元。高贡献高均价 6 个占 36.78%，高贡献低均价 5 个占 46.70%（多肉葡萄、多肉芒芒甘露、芝芝莓莓、生打椰椰芒、生椰芋泥波波），低贡献高均价 5 个占 5.41%，低贡献低均价 6 个占 10.61%。
- 铺货×贡献（仅 22 个非低样本产品，中位铺货率 98.73% ≈ 78/79 家）：铺货率≥中位·贡献≥中位 10 个；铺货率≥中位·贡献<中位 2 个；铺货率<中位·贡献≥中位仅爆芋泥波波冰 1 个（77/79，差 2 家）；铺货率<中位·贡献<中位 9 个（布蕾脆脆芋泥 71/79，差 8 家）。**中位切点仅表示相对中位，不代表绝对低铺货**；可讨论动作仅为核查爆芋泥波波冰剩余 2 家未售门店原因，扩铺空间有限。
""")

code("""
prods = agg["product"]["list"]
top10 = pd.DataFrame([{
    "产品": p["product_name"], "记录数": p["records"], "销量": p["qty"], "金额(元)": p["amount"],
    "金额占比": pct(p["amount_share"]), "销量占比": pct(p["qty_share"]), "成交均价(元)": p["unit_price"],
    "铺货门店": p["stores_valid"], "ABC": p["abc_main"], "四象限": p["quadrant"]
} for p in prods[:10]])
display(Markdown("**产品 Top 10（按销售金额）**"))
display(top10)

abc = pd.DataFrame([{
    "类别": a["class"], "产品数": a["products"], "记录数": a["records"], "金额(元)": round(a["amount"], 2),
    "金额占比": pct(a["amount_share"]), "销量占比": pct(a["qty_share"]), "成交均价(元)": a["unit_price"],
    "代表产品": "、".join(a["product_names"][:5]) + ("…" if len(a["product_names"]) > 5 else "")
} for a in agg["product"]["abc"]["main"]])
display(Markdown("**ABC 分类（主阈值 80/95%）**"))
display(abc)

quad = pd.DataFrame([{
    "象限": q["quadrant"], "产品数": q["n"], "金额占比": pct(q["amount_share"]),
    "产品": "、".join(x["product_name"] for x in q["products"])
} for q in agg["product"]["quadrant"]["quadrants"]])
qd = agg["product"]["quadrant"]
display(Markdown(f'**产品四象限（{qd["sample"]}，切点金额占比 {qd["cut_x"]:.2%} / 均价 {qd["cut_y"]:.2f} 元；未纳入低样本：{"、".join(qd["excluded_low_sample_products"])}）**'))
display(quad)

covm = agg["product"]["coverage_matrix"]
cov = pd.DataFrame([{
    "分组": g["group"], "产品数": g["n"],
    "产品": "、".join([x if isinstance(x, str) else x.get("product_name", "") for x in g["products"]])
} for g in covm["groups"]])
display(Markdown(f'**铺货 × 贡献矩阵（{covm["sample"]}；{covm["cut_note"]}）**'))
display(cov)

pc = pd.read_csv(LISTS / "二维_产品x渠道.csv", encoding="utf-8-sig")
top8 = prods[:8] and [p["product_name"] for p in prods[:8]]
mat = pc[pc["product_name"].isin(top8)].pivot(index="product_name", columns="channel", values="share_in_product").reindex(index=top8).fillna(0)
display(Markdown("**Top 8 产品 × 渠道 金额份额（产品内占比）**"))
display((mat * 100).round(1).astype(str) + "%")
""")

code("""
display(Image(filename=str(FIG / "fig04_产品帕累托ABC.png"), width=820))
display(Image(filename=str(FIG / "fig05_产品四象限.png"), width=820))
""")

md("""
## 5. 区域与门店结构

- 省级：上海 63.85%、江苏 29.08%、浙江 7.07%。**浙江份额低首先与采集覆盖稀疏一致**：浙江全量 22 家门店活跃天数中位 198 天（有效 19 家中位 225 天）；单店活跃日记录数（有效门店均值/中位）上海 6.05/5.32、江苏 2.83/2.69、浙江 1.67/1.68（全量口径浙江 1.59/1.60），不能解读为浙江经营差。
- 有效门店 79 家活跃日日均金额中位 50.83 元、最高 241.16 元（4.74 倍中位），Top10 全为上海门店。
- 门店四象限（切点 50.83 元、宽度 19）：高效率高宽度 34 家贡献 69.14% 金额；低效率高宽度 21 家占 13.92%。
""")

code("""
prov = pd.DataFrame(agg["region"]["provinces"])[[
    "province", "records", "amount", "amount_share", "cities", "stores", "valid_stores", "active_days_median_all",
    "active_days_median_valid", "unit_price", "store_level_records_per_active_day_valid_mean",
    "store_level_records_per_active_day_valid_median", "store_level_records_per_active_day_all_median"
]].copy()
prov["amount_share"] = prov["amount_share"].apply(pct)
prov.columns = ["省份", "记录数", "金额(元)", "金额占比", "城市数", "全量门店", "有效门店", "活跃天数中位(全量)",
                "活跃天数中位(有效)", "成交均价(元)", "单店活跃日记录均值(有效)", "单店活跃日记录中位(有效)", "单店活跃日记录中位(全量)"]
display(Markdown("**分省覆盖与单店记录强度**"))
display(prov)

cities = pd.DataFrame(agg["region"]["cities"]).sort_values("amount", ascending=False).head(10)[["city", "province", "amount", "amount_share", "stores", "unit_price", "is_low_sample"]].copy()
cities["amount_share"] = cities["amount_share"].apply(pct)
cities.columns = ["城市", "省份", "金额(元)", "金额占比", "门店数", "成交均价(元)", "低样本"]
display(Markdown("**城市 Top 10（按销售金额）**"))
display(cities)

sm = agg["store"]["summary"]
st_sum = pd.DataFrame([
    ("活跃日日均金额（元）", f'{sm["avg_daily_amount_min"]:.2f} / {sm["avg_daily_amount_median"]:.2f} / {sm["avg_daily_amount_max"]:.2f}', f'最高为中位的 {sm["top1_avg_daily_amount_over_median"]:.2f} 倍'),
    ("产品宽度（个）", f'{sm["product_width_min"]} / {sm["product_width_median"]:.0f} / {sm["product_width_max"]}', "有效门店 14–23 个"),
    ("活跃天数（天）", f'{sm["active_days_min"]} / {sm["active_days_median"]:.0f} / 365', f'全年 365 天 {sm["stores_full_year"]} 家；≥300 天 {sm["stores_ge300d"]} 家'),
], columns=["指标", "最小 / 中位 / 最大", "说明"])
display(Markdown("**有效门店效率概览（79 家）**"))
display(st_sum)

sq = pd.DataFrame([{"象限": q["quadrant"], "门店数": q["n"], "金额占比": pct(q["amount_share"]),
                    "日均中位(元)": q["avg_daily_amount_median"], "宽度中位": q["product_width_median"]}
                   for q in agg["store"]["quadrants"]])
display(Markdown("**门店四象限**"))
display(sq)

top_st = pd.DataFrame(agg["store"]["top10_avg_daily_amount"])[["store_name", "province", "city", "amount", "active_days", "avg_daily_amount", "product_width", "quadrant"]]
top_st.columns = ["门店", "省", "市", "金额(元)", "活跃天数", "日均金额(元)", "产品宽度", "象限"]
display(Markdown("**门店效率 Top 10（有效门店，活跃日日均金额）**"))
display(top_st)
""")

code("""
display(Image(filename=str(FIG / "fig06_门店四象限.png"), width=820))
display(Image(filename=str(FIG / "fig11_区域结构.png"), width=860))
""")

md("""
## 6. 渠道结构与评分卡

- 堂食规模第一（48.80%）、有效门店覆盖 79 家，但成交均价最低（14.25 元/杯）、产品丰富度与结构稳定得分偏低；美团 28.45%、均价 16.61 元；饿了么仅 4.43% 但均价最高（17.96 元）。
- 渠道评分卡在 6 个候选指标中按 |r|≥0.85 剔除共线指标（交易效率 r=0.960、覆盖广度 r=-0.905、城市数 r=-0.922），保留规模贡献、价值水平、产品丰富度、结构稳定 4 项；熵权：0.378 / 0.294 / 0.147 / 0.181。
- 熵权参考得分：美团 0.6257、饿了么 0.5660、京东 0.4079、堂食 0.3779、小程序 0.2966；CRITIC 前二同为美团/饿了么，等权下饿了么反超美团（τ=0.6），美团与饿了么得分 95% CI 重叠，美团第 1 概率 0.716、饿了么 0.248。**对外只用梯队**：第一梯队 美团/饿了么（差距不稳定）、第二梯队 京东/堂食、第三梯队 小程序。
- **评分只代表选定 4 个指标下的综合经营表现，不宣称精确名次，也不代表渠道优劣或利润贡献。**
""")

code("""
chdf = pd.DataFrame(agg["channel"]["list"]).copy()
chdf_out = chdf[["channel", "records", "qty", "amount", "amount_share", "avg_record_amount", "unit_price",
                 "product_entropy_norm", "monthly_cv", "multi_record_share", "valid_store_count"]].copy()
chdf_out["amount_share"] = chdf_out["amount_share"].apply(pct)
chdf_out["multi_record_share"] = chdf_out["multi_record_share"].apply(pct)
chdf_out.columns = ["渠道", "记录数", "销量", "金额(元)", "金额占比", "行均金额(元)", "成交均价(元)", "产品归一化熵", "月度CV", "多杯记录占比", "有效门店数"]
display(Markdown("**渠道结构（按销售金额降序）**"))
display(chdf_out)

sc = adv["channel_scorecard"]
wt = pd.DataFrame({k: sc["weights"][k] for k in ["entropy", "critic", "equal"]}).T
wt.index = ["熵权", "CRITIC", "等权"]
display(Markdown("**指标权重**"))
display(wt.round(4))

scr = pd.DataFrame([{
    "渠道": r["channel"], "熵权得分": r["score_entropy"], "熵权排名": r["rank_entropy"],
    "CRITIC 得分": r["score_critic"], "CRITIC 排名": r["rank_critic"],
    "等权得分": r["score_equal"], "等权排名": r["rank_equal"],
    "bootstrap 最高频名次": r["boot_rank_mode"], "第 1 概率": pct(r["boot_prob_rank1"], 1),
    "得分 95% CI": f'[{sc["bootstrap"]["per_channel"][r["channel"]]["score_ci95"][0]:.4f}, {sc["bootstrap"]["per_channel"][r["channel"]]["score_ci95"][1]:.4f}]'
} for r in sc["scorecard_rows"]])
display(Markdown("**渠道评分结果**"))
display(scr)
""")

code("""
scr_sorted = sorted(sc["scorecard_rows"], key=lambda r: r["score_entropy"])
opt_score = {
    "title": {"text": "渠道综合经营表现（熵权得分，仅作讨论参考）", "left": "center", "textStyle": {"fontSize": 13}},
    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
    "grid": {"left": 70, "right": 96, "top": 40, "bottom": 26},
    "xAxis": {"type": "value", "max": 0.75},
    "yAxis": {"type": "category", "data": [r["channel"] for r in scr_sorted]},
    "series": [{
        "type": "bar", "barWidth": "52%",
        "data": [{"value": r["score_entropy"], "itemStyle": {"color": "#2E6DB4" if r["rank_entropy"] == 1 else ("#4C9A6A" if r["rank_entropy"] == 2 else "#9AA5B1")}} for r in scr_sorted],
        "label": {"show": True, "position": "right", "formatter": "__JS__", "fontSize": 11}
    }]
}
js_fmt = "function(p){var r=" + json.dumps([{"rank": r["rank_entropy"], "score": r["score_entropy"]} for r in scr_sorted]) + "[p.dataIndex];return '#'+r.rank+'  '+r.score.toFixed(4);}"
s2 = json.dumps(opt_score, ensure_ascii=False).replace('"__JS__"', js_fmt)
display(HTML(f'<div id="nbScore" style="width:100%;height:300px"></div>'
             '<script src="assets/echarts_global.js"></script>'
             '<script>(function(){var el=document.getElementById("nbScore");if(typeof echarts==="undefined"){el.innerHTML="ECharts 未加载";return;}echarts.init(el).setOption(' + s2 + ');})();</script>'))
""")

code("""
display(Image(filename=str(FIG / "fig07_渠道结构.png"), width=860))
display(Image(filename=str(FIG / "fig08_渠道评分卡.png"), width=860))
""")

md("""
## 7. 统计检验与敏感性

- 渠道×产品关联最强（χ²=16,566.98，V=0.2077）；渠道×时段、渠道×省份、渠道×多杯、省份×产品为弱关联；渠道×周六日不显著（p=0.700），渠道×四类日类型 χ²=23.60、V=0.0091、p=0.0231，关联极弱。
- 评分卡梯队与边界：美团/饿了么为第一梯队但差距不稳定（CI 重叠），京东/堂食为第二梯队，小程序为第三梯队；不作利润或渠道质量评价。
- 随机性检查仅说明关联与稳定性，不作因果解释。
- 敏感性：IQR 规则仅对记录数 ≥30 行的 106/118 个产品×渠道细胞生效，标记 1,804 行（1.88%、金额 2.61%），剔除后渠道成交均价排序不变、产品价格排序 Spearman 0.9983；单杯口径（记录 90.80%、金额 82.13%）下渠道价格排序与全量一致，产品价格排序 Spearman 0.9852。
""")

code("""
ct = adv["statistical_tests"]["chi_square_tests"]
tests = pd.DataFrame([{
    "检验": v["test"], "χ²": round(v["chi2"], 2), "自由度": v["dof"],
    "p 值": "<1e-300" if v["p_value"] == 0 else f'{v["p_value"]:.3g}',
    "Cramér's V": round(v["cramers_v"], 4),
    "期望<5 格数 / 总格数": f'{v["cells_expected_lt5"]} / {v["cells"]}'
} for v in ct.values()])
display(Markdown("**卡方独立性检验**"))
display(tests)

boot = pd.DataFrame(adv["statistical_tests"]["bootstrap_ci"])[["metric", "denominator", "point", "ci95_low", "ci95_high", "B"]]
boot["point"] = boot["point"].round(4)
boot["ci95_low"] = boot["ci95_low"].round(4)
boot["ci95_high"] = boot["ci95_high"].round(4)
boot.columns = ["指标", "分母", "点估计", "CI 下限", "CI 上限", "B"]
display(Markdown("**Bootstrap 95% 置信区间（百分位法）**"))
display(boot)

sens = adv["sensitivity"]
po, sp = sens["price_outlier"], sens["single_cup_price"]
ab = sens["abc_threshold"]
ss = sens["store_sample"]
display(Markdown(f'''
**敏感性复核摘要**

- 价格极端值（产品×渠道 IQR，仅 ≥30 行细胞）：{po["eligible_cells"]}/{po["total_cells"]} 个细胞生效，标记 {po["flagged_records"]:,} 行（{pct(po["flagged_record_share"])}），金额占 {pct(po["flagged_amount_share"])}，涉及 {po["flagged_cells"]} 个细胞；不足 30 行的 {po["excluded_small_cell_flags"]} 条超界记录不标记；剔除后渠道价格排序不变，产品价格排序 Spearman={po["product_price_spearman_full_vs_ex"]:.4f}。
- 单杯 vs 多杯：单杯 {sp["single_records"]:,} 行（记录 {pct(sp["single_record_share"])}、金额 {pct(sp["single_amount_share"])}）；单杯均价 {sp["single_unit_price"]:.2f} 元 vs 多杯 {sp["multi_unit_price"]:.2f} 元（差 {sp["multi_discount_amount"]:.2f} 元，多杯低 {abs(sp["multi_discount_rate"])*100:.2f}%）；单杯口径渠道价格排序 Spearman={sp["channel_rank_spearman_all_vs_single"]:.1f}；{sp["products_multi_lower_than_single"]}/{sp["products_with_multi"]} 个产品多杯均价低于单杯。
- ABC 70/90 阈值：A 类 7 个产品占 {pct(ab["sens_70_90"]["summary"][0]["amount_share"])}，5 个产品跨档，头部集中结论不变。
- 门店样本：有效门店与全量 82 家在活跃日日均 Top10 排名无差异；活跃日日均 vs 自然日日均排名 Spearman={ss["valid_store_rank_spearman_avg_daily_vs_calendar_daily"]:.4f}。
'''))
""")

md("""
## 8. 探索性附录：门店 R-F-M 代理与 K-Means

- **直接降为附录**：R-F-M 是**门店代理**而非客户价值：59/79 家最近活跃日为 2025-12-31（R 并列），R 仅区分尾部 6 家；M 即销售金额本身，高分组占金额 70.42% 带有定义上的同义反复；12/9 分档阈值无业务依据。不进入摘要主结论。
- K-Means（79 有效店、7 特征、标准化）按轮廓系数选 K=2（0.2100），簇 1「日均较高·产品较多」33 家占金额 65.95%，簇 2「日均较低·产品较少」46 家占 34.05%；bootstrap ARI 均值 0.5305、p10 0.2555、≥0.8 仅 0.16，结构弱且不稳定，且与门店四象限高度重复，**仅作方法演示，不进入主结论**。
""")

code("""
rfm = adv["store_rfm_proxy"]
segs = pd.DataFrame(rfm["segments"])[["segment", "n", "n_share", "amount", "amount_share", "median_recency_days", "median_frequency_days", "median_monetary"]].copy()
segs["n_share"] = segs["n_share"].apply(pct)
segs["amount_share"] = segs["amount_share"].apply(pct)
segs.columns = ["分层（≥12 高 / 9–11 中 / ≤8 低）", "门店数", "门店占比", "金额(元)", "金额占比", "R 中位(天)", "F 中位(天)", "M 中位(元)"]
display(Markdown("**门店 R-F-M 代理分层**"))
display(segs)

dist_rows = []
for k, label in [("r_score", "R 分档"), ("f_score", "F 分档"), ("m_score", "M 分档")]:
    dist_rows.append([label, "；".join(f"{d} 档:{n} 家" for d, n in rfm["score_distribution"][k].items())])
display(Markdown("**R / F / M 分档分布**"))
display(pd.DataFrame(dist_rows, columns=["维度", "分布"]))
print("说明:", rfm.get("recency_note", "R 并列严重，仅区分尾部门店"))
print("附录定位:", rfm.get("appendix_note", "探索性附录，不作客户价值或经营评价"))

km = adv["store_kmeans"]
ksel = pd.DataFrame([{"K": int(k), "轮廓系数": v["silhouette"], "inertia": v["inertia"], "簇规模": str(v["sizes"])}
                     for k, v in km["k_selection"]["candidates"].items()])
display(Markdown(f'**K-Means K 选择（best_k = {km["k_selection"]["best_k"]}）**'))
display(ksel)
clus = pd.DataFrame([{
    "簇": c["cluster_name"], "门店数": c["n"], "金额占比": pct(c["amount_share"]),
    "日均金额(元)": c["avg_daily_amount"], "日均记录数": c["avg_daily_records"], "成交均价(元)": c["unit_price"],
    "产品宽度": c["product_width"], "渠道归一化熵": c["channel_entropy_norm"], "月均活跃天数": c["active_days_mean"]
} for c in km["clusters"]])
display(clus)
ari = km["bootstrap_ari"]
print(f'Bootstrap ARI（B={ari["B"]}）: mean={ari["mean"]:.4f}, p10={ari["p10"]:.4f}, p25={ari["p25"]:.4f}, share≥0.8={pct(ari["share_ge_0.8"], 0)}')
print("附录定位:", km.get("appendix_note", "探索性附录，结构弱且不稳定"))
""")

code("""
display(Image(filename=str(FIG / "fig10_门店聚类.png"), width=820))
""")

md("""
## 9. P2 探索建模（仅探索附页）

- **多杯记录识别**（分类，时间切分）：仅使用门店、产品、渠道、月份、周内、小时、时段、是否周末/节假日，不使用数量与金额。按验证集 PR-AUC 选 XGBoost（valid 0.2505），但**测试集 XGBoost PR-AUC 0.2366 略低于随机森林/LightGBM 的 0.2415**（基线 0.0915），所选模型并非测试最优；ROC-AUC 0.71 左右，整体区分力弱，概率只反映关联，不作决策依据。
- **门店日销售预测**（回归，79 有效店 × 365 天）：缺失门店日 5,057 行（17.54%）按 0 补齐（口径尚未确认）；仅做一步预测且使用真实滞后值。按验证集 WAPE 选 LightGBM(L1)（valid 0.5008）；测试 WAPE 0.4926、MAE 22.43 元、bias −9.81%，相对上周同日 WAPE −26.81%，相对最佳朴素基线（28 日移动平均 0.5630）仅 −12.5%。存在 0 填充、真实滞后与偏低估问题，仅作教学式基线附页。
""")

code("""
cls_rows = []
for m in mdl["classification"]["models"]:
    cls_rows.append([m["model"], round(m["valid"]["pr_auc"], 4), round(m["test"]["pr_auc"], 4), round(m["test"]["roc_auc"], 4),
                     round(m["test"]["brier"], 4), "—" if m["test"]["top10pct_lift"] is None else f'{m["test"]["top10pct_lift"]:.2f}'])
cls_df = pd.DataFrame(cls_rows, columns=["模型", "验证 PR-AUC", "测试 PR-AUC", "测试 ROC-AUC", "测试 Brier", "测试 Top10% lift"])
display(Markdown(f'**多杯记录识别模型对比（按验证集 PR-AUC 选 {mdl["classification"]["best_by_valid_pr_auc"]}）**'))
display(cls_df)
print("验证集选择说明:", mdl["classification"].get("selection_caveat", ""))
print("测试集最优 PR-AUC:", mdl["classification"].get("test_best_pr_auc", {}))

fc_rows = []
for m in mdl["forecasting"]["models"]:
    fc_rows.append([m["model"], f'{m["valid"]["wape"]:.4f}', f'{m["test"]["wape"]:.4f}', round(m["test"]["mae"], 2),
                    pct(m["test"]["bias"])])
fc_df = pd.DataFrame(fc_rows, columns=["模型", "验证 WAPE", "测试 WAPE", "测试 MAE(元)", "测试 bias"])
display(Markdown(f'**门店日销售预测模型对比（按验证集 WAPE 选 {mdl["forecasting"]["best_by_valid_wape"]}）**'))
display(fc_df)
print("分类增益 vs 基线（测试）:", mdl["classification"]["gain_vs_baseline_test"])
print("回归增益 vs 上周同日:", mdl["forecasting"]["gain_vs_baseline_test"])
print("回归增益 vs 最佳朴素基线:", mdl["forecasting"]["gain_vs_best_naive_test"])
for c in mdl["forecasting"].get("caveats", []):
    print("回归注意:", c)
""")

code("""
display(Image(filename=str(FIG / "fig14_模型评价.png"), width=860))
""")

md("""
## 10. 结论、建议与局限

**主要结论**

1. 全年销售金额 1,668,952.42 元、销量 110,275 杯、销售记录 96,027 条；产品集中度高（Top10 占 80.34%），多肉葡萄单品占 22.93%。
2. 时间上呈现「7–8 月高峰 + 日类型差异 + 晚间主导（37.46%）」：普通周末 89 天日均 6,894.29 元，为普通工作日 3,593.70 元的 1.92 倍；法定节假日 28 天日均 5,222.57 元、调休上班 5 天 7,172.04 元。同星期匹配后整体节假日指数 1.094，仅春节各窗口高于同星期普通日（节中 1.964），其余节日节中 0.74–0.83。
3. 区域份额上海第一（63.85%），但省间差异与门店活跃覆盖高度混杂：浙江全量 22 店活跃天数中位 198 天（有效 19 店 225 天），单店活跃日记录数有效门店均值 1.67 条（上海 6.05、江苏 2.83），不可直接比较经营质量。
4. 产品四象限基于 22 个非低样本产品：高贡献高均价 6 个占 36.78%，高贡献低均价 5 个占 46.70%；铺货率低于中位且贡献高于中位的仅爆芋泥波波冰（77/79，差 2 家），布蕾脆脆芋泥属铺货与贡献均低于中位，扩铺空间有限。
5. 渠道评分卡在 5 个渠道下用梯队表述：第一梯队 美团/饿了么（CI 重叠，差距不稳定），第二梯队 京东/堂食，第三梯队 小程序；不宣称精确名次，也不代表利润。
6. 门店 R-F-M 代理（R 退化、M 同义反复）与 K-Means（轮廓系数 0.21、bootstrap ARI 0.53）降为探索附页；P2 分类在验证集选 XGBoost 但测试集 PR-AUC 略低于随机森林/LightGBM，回归存在 0 填充、真实滞后与偏低估；价格极端值（106/118 细胞、1,804 行）与单杯口径敏感性支持渠道价格排序稳健。

**经营建议（按字段支撑程度分层）**

*可直接基于现有字段验证：*

- 守住 9 个 A 类产品（77.14% 金额），在数据范围内监测其月度金额与铺货率；重点关注多肉葡萄、烤黑糖波波鲜奶、多肉芒芒甘露等 A 类产品的可得性。
- 核查爆芋泥波波冰剩余 2 家未售门店（77/79）的原因，以及布蕾脆脆芋泥等 8 家缺口（71/79）是否为供应/门店差异；中位切点仅代表相对中位，扩铺空间有限。
- 普通周末与春节窗口是按现有字段可识别的销售高峰，可作为解释月度波动与设定同比观察基准的日历锚点；具体排班人数、备料量与产能安排需补充人力、库存与产能数据后测算（见下方待验证假设）。
- 上海 28 店贡献 63.85% 金额、分省记录密度最高；江苏为次重点；浙江先核实数据采集完整性与缺失日期含义，再讨论区域经营。
- 渠道按梯队分工：美团与饿了么为第一梯队（饿了么均价最高 17.96 元但规模 4.43%；美团规模 28.45%、均价 16.61 元），京东/堂食居中（堂食规模 48.80% 但均价最低 14.25 元），小程序靠后；渠道间产品结构差异（V=0.208）最明显，可先核对 Top 产品与时段分布。

*待验证业务假设（需补充数据后才能执行）：*

- 提价、规格或组合策略：成交均价代理受多杯与渠道结构影响且无标价、成本、折扣、退款字段，需补充这些数据后做对照验证。
- 排班人数、备料量与库存优化：需补充人力、产能、库存与损耗数据；现有字段只能识别高峰时段。
- 营销资源分配、客流与复购判断：无营销费用、曝光、客流与用户标识，不能评估投放 ROI、客流变化或复购。
- 复制「上海经验」：省间差异与采集覆盖、门店数量混杂，不能做因果归因。

**局限**

- 销售金额是否实收、渠道定义、订单ID重复原因、门店缺失日期含义均待业务确认（见 `10_交付文档/对账与评审模板.xlsx` 业务评审清单）。
- 无用户标识、无成本字段：不做客户价值、复购、转化、利润与因果推断。
- P2 模型仅为方法验证与探索附页，不进入经营主结论；RF-M 与 K-Means 仅作探索附页展示。
""")

code("""
deliverables = [
    "00_需求与数据契约/需求口径文档_v1.0.md",
    "00_需求与数据契约/字段字典.md",
    "00_需求与数据契约/口径与边界说明.md",
    "01_数据准备/s1_质量门禁与数据契约.py",
    "02_SQL口径/02_聚合口径.sql",
    "02_SQL口径/s2_SQL口径对账.py",
    "03_聚合分析/s3_总览与一二级聚合.py",
    "04_进阶分析/s4_专题分析与检验.py",
    "05_探索建模/s5_探索建模.py",
    "06_可视化/s6_图表.py",
    "07_BI看板/喜茶经营看板.html",
    "08_结果分析/01_数据质量报告.md",
    "08_结果分析/02_异常清单与处理说明.md",
    "08_结果分析/03_分析报告.md",
    "09_分析过程/江浙沪喜茶订单经营分析.ipynb",
    "09_分析过程/江浙沪喜茶订单经营分析.html",
    "09_分析过程/build_notebook.py",
    "10_交付文档/BI看板需求说明.md",
    "10_交付文档/Excel对账模板说明.md",
    "10_交付文档/对账与评审模板.xlsx",
    "out/01_数据质量与数据契约.json",
    "out/02_SQL对账.json",
    "out/03_总览与一二级聚合.json",
    "out/04_专题分析与检验.json",
    "out/05_探索建模.json",
    "README.md",
    "requirements.txt",
]
chk = pd.DataFrame([{
    "产物": d, "存在": (ROOT / d).exists(),
    "大小(KB)": round((ROOT / d).stat().st_size / 1024, 1) if (ROOT / d).exists() else 0
} for d in deliverables])
display(Markdown("**交付物核对清单**"))
display(chk)
print("全部存在:", bool(chk["存在"].all()), "| 产物数:", len(chk))
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb["metadata"]["language_info"] = {"name": "python"}

nb_path = NBDIR / "江浙沪喜茶订单经营分析.ipynb"
print("executing notebook ...")
client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(NBDIR)}})
client.execute()
nbformat_write = nbf.writes(nb, version=4)
nb_path.write_text(nbformat_write, encoding="utf-8")
print("saved ipynb", nb_path, "bytes", nb_path.stat().st_size)

exporter = HTMLExporter(template_name="lab")
body, resources = exporter.from_notebook_node(nb)
html_path = NBDIR / "江浙沪喜茶订单经营分析.html"
html_path.write_text(body, encoding="utf-8")
print("saved html", html_path, "bytes", html_path.stat().st_size)
# 输出错误检查
errors = []
for i, c in enumerate(nb.cells):
    if c.cell_type == "code":
        for o in c.get("outputs", []):
            if o.output_type == "error":
                errors.append((i, o.ename, o.evalue))
print("execute errors:", errors)