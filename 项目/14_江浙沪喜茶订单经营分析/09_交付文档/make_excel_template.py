# -*- coding: utf-8 -*-
"""生成 09_交付文档/对账与评审模板.xlsx（Excel 复核与业务评审模板）。

用法：python make_excel_template.py
说明：模板内的计算列全部为 Excel 公式（SUMIFS/COUNTIFS/INDEX-MATCH/RANK/SUMPRODUCT/QUARTILE/PERCENTRANK 等），
     单一真值来自 out/01–04 JSON 与 out/lists/*.csv（只读）；打开后会自动重算。
"""
import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "lib"))
from paths import OUT  # noqa: E402
from util import load_json  # noqa: E402

LISTS = OUT / "lists"
agg = load_json(OUT / "03_总览与一二级聚合.json")
adv = load_json(OUT / "04_专题分析与检验.json")

NAVY = "1F3864"
LIGHT = "D9E2F3"
GREY = "F2F4F7"
ORANGE = "FCE4D6"
WHITE = "FFFFFF"
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
F_TITLE = Font(name="微软雅黑", size=14, bold=True, color=NAVY)
F_SUB = Font(name="微软雅黑", size=10, color="595959")
F_HEAD = Font(name="微软雅黑", size=10, bold=True, color=WHITE)
F_BODY = Font(name="微软雅黑", size=10)
F_BOLD = Font(name="微软雅黑", size=10, bold=True)
FILL_HEAD = PatternFill("solid", fgColor=NAVY)
FILL_LIGHT = PatternFill("solid", fgColor=LIGHT)
FILL_GREY = PatternFill("solid", fgColor=GREY)
FILL_WARN = PatternFill("solid", fgColor=ORANGE)
WRAP = Alignment(wrap_text=True, vertical="center")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)


def title(ws, text, sub=None, width_cols=10):
    ws["A1"] = text
    ws["A1"].font = F_TITLE
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=width_cols)
    if sub:
        ws["A2"] = sub
        ws["A2"].font = F_SUB
        ws["A2"].alignment = LEFT
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=width_cols)
        ws.row_dimensions[2].height = 30


def header_row(ws, row, headers, widths=None, height=26):
    for j, h in enumerate(headers, 1):
        c = ws.cell(row=row, column=j, value=h)
        c.font = F_HEAD
        c.fill = FILL_HEAD
        c.alignment = CENTER
        c.border = BORDER
    ws.row_dimensions[row].height = height
    if widths:
        for j, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(j)].width = w


def body_cell(c, fmt=None, align=None, fill=None, bold=False):
    c.font = F_BOLD if bold else F_BODY
    c.border = BORDER
    c.alignment = align or LEFT
    if fmt:
        c.number_format = fmt
    if fill:
        c.fill = fill


def style_row(ws, row, ncols, fmts=None, aligns=None, fill=None, bold=False):
    for j in range(1, ncols + 1):
        c = ws.cell(row=row, column=j)
        body_cell(c, fmts[j - 1] if fmts else None, aligns[j - 1] if aligns else None, fill, bold)


def status_colors(ws, rng):
    """对「通过/一致」标绿、「复核/差异」标橙。"""
    green = PatternFill("solid", fgColor="E2EFDA")
    for row in ws[rng]:
        for c in row:
            if c.value in ("通过", "一致", "全部一致", "已确认"):
                c.fill = green
            elif c.value in ("复核", "差异", "需复核", "不一致", "待确认"):
                c.fill = FILL_WARN


wb = Workbook()

# =====================================================================
# 说明
# =====================================================================
ws = wb.active
ws.title = "说明"
title(ws, "江浙沪喜茶订单经营分析 · 对账与评审模板（2025）",
      "用途：业务复核、口径对账与评审留痕。本模板只做展示与复核，不承载唯一口径；单一真值以 out/ 目录 JSON 与 out/lists/*.csv 为准。", 8)
lines = [
    ("", ""),
    ("一、使用说明", "1. 打开工作簿时自动重算（已设置 fullCalcOnLoad）；如未重算请按 F9。所有「模板计算值」列为 Excel 公式，「单一真值」列为 out JSON 固化数值。"),
    ("", "2. 只修改浅色单元格（权重、评审状态、评审意见）；不要改动灰色输入区与真值区。"),
    ("", "3. 状态列：差异在容差内显示「通过」，否则显示「复核」。数值容差 0.01（计数容差 0.5，评分容差 0.001）。"),
    ("", ""),
    ("二、工作表清单", "总览对账 / 月度对账 / 产品ABC对账 / 渠道评分对账 / 价格分位辅助 / 低样本清单 / 业务评审清单 / 经营行动清单 / 门店核查名单 / 聚合_月份x渠道 / 真值_产品。"),
    ("", ""),
    ("三、覆盖的 Excel 高级函数", "SUMIFS、COUNTIFS（月度对账）；INDEX+MATCH（产品ABC、总览最高月份）；RANK / SUMPRODUCT（渠道评分、产品排名）；QUARTILE / PERCENTRANK（价格分位辅助，兼容旧版函数名，等价于 QUARTILE.INC / PERCENTRANK.INC）；IF/ROUND/ABS 容差校验。"),
    ("", "透视演练：在「聚合_月份x渠道」表选中 A1:G61 → 插入 → 数据透视表，行=月份、列=渠道、值=金额(求和)，可与「月度对账」「产品/渠道结构」交叉复核。"),
    ("", ""),
    ("四、口径边界（评审必读）", "1. 一行=一条销售记录，不直接称为订单；推定订单数=订单ID|日期|销售时间|门店 去重，共 95,956 组（71 组同键 2 行）。"),
    ("", "2. 订单ID不可作年度唯一订单主键（12,356 个订单ID出现多行、12,315 个跨日期、37 个跨门店、2,276 个跨渠道）。"),
    ("", "3. 无成本/标价/退款/折扣/用户标识：不输出利润、复购、转化、客户价值或因果结论；价格均为成交均价代理=销售金额/销售数量。"),
    ("", "4. 门店覆盖不均：82 家门店活跃 3–365 天；门店效率与门店四象限默认使用活跃≥90 天的 79 家有效门店；浙江份额低首先归因于采集覆盖稀疏。"),
    ("", "5. 原始 CSV 不分发；公开仅展示汇总指标、图表与来源说明。"),
    ("", ""),
    ("五、经营行动台账", "「经营行动清单」预置产品、时间、渠道、门店、单杯多杯与口径六类动作，可在执行状态/负责人/完成日期/备注列维护；「门店核查名单」按门店合并短活跃、浙江采集覆盖、高低效率四象限、A类缺品与Top10标杆事项。"),
    ("", "台账仅用于任务分派与复盘留痕，不改变单一真值；行动结论与边界以 07_结果分析/04_业务落地方案.md 为准。"),
    ("", ""),
    ("六、数据来源", "江浙沪喜茶订单数据集（天池 235565），2025-01-01 至 2025-12-31；本地分析，模板内只保留聚合数值，不含原始明细。"),
]
r = 3
for a, b in lines:
    if a:
        ws.cell(row=r, column=1, value=a).font = F_BOLD
        ws.cell(row=r, column=1).alignment = Alignment(vertical="top")
        ws.cell(row=r, column=2, value=b).font = F_BODY
        ws.cell(row=r, column=2).alignment = LEFT
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)
    elif b:
        ws.cell(row=r, column=2, value=b).font = F_BODY
        ws.cell(row=r, column=2).alignment = LEFT
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)
    r += 1
ws.column_dimensions["A"].width = 22
for col in "BCDEFGH":
    ws.column_dimensions[col].width = 16
ws.sheet_view.showGridLines = False

# =====================================================================
# 聚合_月份x渠道（输入区）
# =====================================================================
df_mc = pd.read_csv(LISTS / "二维_月份x渠道.csv", encoding="utf-8-sig")
ws_mc = wb.create_sheet("聚合_月份x渠道")
title(ws_mc, "聚合输入：月份 × 渠道（来自 out/lists/二维_月份x渠道.csv）", "灰色输入区，供 SUMIFS / COUNTIFS / 透视表引用；不要手工改动。", 7)
header_row(ws_mc, 3, ["月份", "渠道", "记录数", "销量", "金额(元)", "月度内占比", "渠道内占比"], [11, 10, 10, 10, 14, 12, 12])
for i, row in df_mc.iterrows():
    rr = 4 + i
    vals = [row["month"], row["channel"], int(row["records"]), int(row["qty"]), float(row["amount"]),
            float(row["share_in_month"]), float(row["share_of_channel"])]
    for j, v in enumerate(vals, 1):
        ws_mc.cell(row=rr, column=j, value=v)
    style_row(ws_mc, rr, 7, [None, None, "#,##0", "#,##0", "#,##0.00", "0.00%", "0.00%"],
              [CENTER, CENTER, None, None, None, None, None], FILL_GREY)
ws_mc.freeze_panes = "A4"

# =====================================================================
# 月度对账
# =====================================================================
df_m = pd.read_csv(LISTS / "一维_月度.csv", encoding="utf-8-sig")
ws_m = wb.create_sheet("月度对账")
title(ws_m, "月度对账（SUMIFS / COUNTIFS）",
      "模板列由「聚合_月份x渠道」按月份条件汇总，与 out/lists/一维_月度.csv 真值对账；容差 0.01 元。", 12)
header_row(ws_m, 3, ["月份", "记录数(SUMIFS)", "销量(SUMIFS)", "金额(SUMIFS)", "环比", "季节指数", "真值金额",
                     "金额差异", "状态", "真值记录数", "记录差异", "状态"], [10, 13, 12, 14, 10, 10, 14, 11, 9, 11, 10, 9])
for i, row in df_m.iterrows():
    rr = 4 + i
    ws_m.cell(row=rr, column=1, value=row["month"])
    ws_m.cell(row=rr, column=2, value=f"=SUMIFS(聚合_月份x渠道!$C$4:$C$63,聚合_月份x渠道!$A$4:$A$63,$A{rr})")
    ws_m.cell(row=rr, column=3, value=f"=SUMIFS(聚合_月份x渠道!$D$4:$D$63,聚合_月份x渠道!$A$4:$A$63,$A{rr})")
    ws_m.cell(row=rr, column=4, value=f"=SUMIFS(聚合_月份x渠道!$E$4:$E$63,聚合_月份x渠道!$A$4:$A$63,$A{rr})")
    ws_m.cell(row=rr, column=5, value=('=""' if i == 0 else f"=ROUND(D{rr}/D{rr-1}-1,4)"))
    ws_m.cell(row=rr, column=6, value=f"=ROUND(D{rr}/AVERAGE($D$4:$D$15),4)")
    ws_m.cell(row=rr, column=7, value=float(row["amount"]))
    ws_m.cell(row=rr, column=8, value=f"=ROUND(G{rr}-D{rr},2)")
    ws_m.cell(row=rr, column=9, value=f'=IF(ABS(H{rr})<0.01,"通过","复核")')
    ws_m.cell(row=rr, column=10, value=int(row["records"]))
    ws_m.cell(row=rr, column=11, value=f"=J{rr}-B{rr}")
    ws_m.cell(row=rr, column=12, value=f'=IF(K{rr}=0,"通过","复核")')
    style_row(ws_m, rr, 12, [None, "#,##0", "#,##0", "#,##0.00", "0.00%", "0.0000", "#,##0.00", "#,##0.00", None, "#,##0", "#,##0", None],
              [CENTER, None, None, None, None, None, None, None, CENTER, None, None, CENTER])
status_colors(ws_m, "I4:I15")
status_colors(ws_m, "L4:L15")
ws_m.cell(row=17, column=1, value="核对结论").font = F_BOLD
ws_m.cell(row=17, column=2, value='=IF(COUNTIF(I4:I15,"通过")+COUNTIF(L4:L15,"通过")=24,"24/24 通过（金额与记录数全部一致）","存在差异，请复核")').font = F_BOLD
ws_m.merge_cells("B17:L17")
ws_m.cell(row=18, column=1, value="注：环比首月无上期，留空；季节指数 = 当月金额 / 月均金额。").font = F_SUB
ws_m.freeze_panes = "B4"

# =====================================================================
# 真值_产品（输入区）
# =====================================================================
df_p = pd.read_csv(LISTS / "一维_产品.csv", encoding="utf-8-sig")
ws_tp = wb.create_sheet("真值_产品")
title(ws_tp, "产品真值表（来自 out/lists/一维_产品.csv）", "供 INDEX+MATCH 查找；不要手工改动。", 7)
header_row(ws_tp, 3, ["产品", "金额(元)", "ABC(主阈值)", "四象限", "成交均价代理(元)", "金额占比", "销量"], [16, 14, 12, 18, 14, 10, 10])
for i, row in df_p.iterrows():
    rr = 4 + i
    vals = [row["product_name"], float(row["amount"]), row["abc_main"], row["quadrant"], float(row["unit_price"]),
            float(row["amount_share"]), int(row["qty"])]
    for j, v in enumerate(vals, 1):
        ws_tp.cell(row=rr, column=j, value=v)
    style_row(ws_tp, rr, 7, [None, "#,##0.00", None, None, "#,##0.00", "0.00%", "#,##0"], None, FILL_GREY)
ws_tp.freeze_panes = "A4"

# =====================================================================
# 总览对账
# =====================================================================
ov = agg["overview"]
conc_m = agg["concentration"]["monthly"]
ws_o = wb.create_sheet("总览对账")
title(ws_o, "总览对账（金额 / 记录 / 均价 / 月度极值）",
      "模板计算值均由公式从「聚合_月份x渠道」「月度对账」推导；单一真值来自 out/03_总览与一二级聚合.json。数值容差 0.01，计数容差 0.5。", 6)
header_row(ws_o, 3, ["指标", "口径 / 公式说明", "单一真值", "模板计算值", "差异", "状态"], [18, 46, 16, 18, 12, 10])
rows_ov = [
    ("销售记录数", "聚合_月份x渠道 记录数求和 =SUM(C)", ov["records"], "=SUM(聚合_月份x渠道!C4:C63)", 0.5, "#,##0"),
    ("销售数量", "聚合_月份x渠道 销量求和 =SUM(D)", ov["qty"], "=SUM(聚合_月份x渠道!D4:D63)", 0.5, "#,##0"),
    ("销售金额(元)", "聚合_月份x渠道 金额求和 =SUM(E)", ov["amount"], "=SUM(聚合_月份x渠道!E4:E63)", 0.01, "#,##0.00"),
    ("行均金额(元/条)", "销售金额 / 销售记录数", ov["avg_record_amount"], "=ROUND(D6/D4,2)", 0.01, "0.00"),
    ("成交均价代理(元/杯)", "销售金额 / 销售数量", ov["avg_unit_price"], "=ROUND(D6/D5,2)", 0.01, "0.00"),
    ("月均金额(元)", "AVERAGE(月度对账!D4:D15)", ov["monthly_avg_amount"], "=ROUND(AVERAGE('月度对账'!D4:D15),2)", 0.01, "#,##0.00"),
    ("最高月金额(元)", "MAX(月度对账!D4:D15)", conc_m["max_amount"], "=MAX('月度对账'!D4:D15)", 0.01, "#,##0.00"),
    ("最低月金额(元)", "MIN(月度对账!D4:D15)", conc_m["min_amount"], "=MIN('月度对账'!D4:D15)", 0.01, "#,##0.00"),
    ("月极值比", "最高月金额 / 最低月金额", conc_m["max_min_ratio"], "=ROUND(D10/D11,3)", 0.01, "0.000"),
    ("最高月份", "INDEX(月份, MATCH(MAX(金额), 金额, 0))", conc_m["max_month"], "=INDEX('月度对账'!$A$4:$A$15,MATCH(MAX('月度对账'!$D$4:$D$15),'月度对账'!$D$4:$D$15,0))", None, None),
]
for i, (name, desc, truth, formula, tol, fmt) in enumerate(rows_ov):
    rr = 4 + i
    ws_o.cell(row=rr, column=1, value=name)
    ws_o.cell(row=rr, column=2, value=desc)
    ws_o.cell(row=rr, column=3, value=truth)
    ws_o.cell(row=rr, column=4, value=formula)
    if tol is None:
        ws_o.cell(row=rr, column=5, value="—")
        ws_o.cell(row=rr, column=6, value=f'=IF(C{rr}=D{rr},"通过","复核")')
    else:
        ws_o.cell(row=rr, column=5, value=f"=ROUND(C{rr}-D{rr},4)")
        ws_o.cell(row=rr, column=6, value=f'=IF(ABS(E{rr})<={tol},"通过","复核")')
    style_row(ws_o, rr, 6, [None, None, fmt, fmt, "#,##0.0000", None], [LEFT, LEFT, None, None, None, CENTER])
status_colors(ws_o, "F4:F13")
ws_o.cell(row=15, column=1, value="核对结论").font = F_BOLD
ws_o.cell(row=15, column=2, value='=IF(COUNTIF(F4:F13,"通过")=10,"10/10 通过（总览 KPI 与月度极值全部一致）","存在差异，请复核")').font = F_BOLD
ws_o.merge_cells("B15:F15")
ws_o.freeze_panes = "A4"

# =====================================================================
# 产品ABC对账
# =====================================================================
ws_p = wb.create_sheet("产品ABC对账")
title(ws_p, "产品 ABC 对账（INDEX+MATCH / RANK / COUNTIF / SUMIF）",
      "按金额降序；金额占比=产品金额/合计，累计占比=累计金额/合计；ABC 主阈值：累计≤80% 为 A、≤95% 为 B、其余 C。", 10)
header_row(ws_p, 3, ["产品", "金额(元)", "金额占比", "累计占比", "模板ABC", "真值ABC(INDEX/MATCH)", "一致性", "金额排名(辅助)",
                     "真值金额", "金额差异"], [22, 14, 11, 11, 10, 16, 10, 12, 14, 11])
n_p = len(df_p)
first_p, last_p = 4, 3 + n_p
for i, row in df_p.iterrows():
    rr = 4 + i
    ws_p.cell(row=rr, column=1, value=row["product_name"])
    ws_p.cell(row=rr, column=2, value=float(row["amount"]))
    ws_p.cell(row=rr, column=3, value=f"=B{rr}/SUM($B${first_p}:$B${last_p})")
    ws_p.cell(row=rr, column=4, value=f"=SUM($B${first_p}:B{rr})/SUM($B${first_p}:$B${last_p})")
    ws_p.cell(row=rr, column=5, value=f'=IF(ROUND(D{rr},6)<=0.8,"A",IF(ROUND(D{rr},6)<=0.95,"B","C"))')
    ws_p.cell(row=rr, column=6, value=f"=INDEX(真值_产品!$C$4:$C${3+n_p},MATCH(A{rr},真值_产品!$A$4:$A${3+n_p},0))")
    ws_p.cell(row=rr, column=7, value=f'=IF(E{rr}=F{rr},"一致","不一致")')
    ws_p.cell(row=rr, column=8, value=f"=RANK(B{rr},$B${first_p}:$B${last_p})")
    ws_p.cell(row=rr, column=9, value=f"=INDEX(真值_产品!$B$4:$B${3+n_p},MATCH(A{rr},真值_产品!$A$4:$A${3+n_p},0))")
    ws_p.cell(row=rr, column=10, value=f"=ROUND(I{rr}-B{rr},2)")
    style_row(ws_p, rr, 10, [None, "#,##0.00", "0.00%", "0.00%", None, None, None, "0", "#,##0.00", "#,##0.00"],
              [LEFT, None, None, None, CENTER, CENTER, CENTER, CENTER, None, None])
status_colors(ws_p, f"G{first_p}:G{last_p}")
ws_p.freeze_panes = "B4"
sr = last_p + 2
summary_rows = [
    ("一致性检查", f'=IF(COUNTIF(G{first_p}:G{last_p},"一致")={n_p},"全部一致（{n_p}/{n_p}）","存在差异，请复核")', None),
    ("A 类产品数（模板 / 真值）", f'=COUNTIF(E{first_p}:E{last_p},"A")', 9),
    ("B 类产品数（模板 / 真值）", f'=COUNTIF(E{first_p}:E{last_p},"B")', 7),
    ("C 类产品数（模板 / 真值）", f'=COUNTIF(E{first_p}:E{last_p},"C")', 8),
    ("A 类金额占比", f"=ROUND(SUMIF(E{first_p}:E{last_p},\"A\",B{first_p}:B{last_p})/SUM(B{first_p}:B{last_p}),4)", 0.7714),
    ("CR1（金额最大产品占比）", f"=ROUND(MAX(B{first_p}:B{last_p})/SUM(B{first_p}:B{last_p}),4)", 0.2293),
    ("CR5（金额前 5 产品占比）", f'=ROUND(SUMIF(H{first_p}:H{last_p},"<=5",B{first_p}:B{last_p})/SUM(B{first_p}:B{last_p}),4)', 0.6139),
    ("CR10（金额前 10 产品占比）", f'=ROUND(SUMIF(H{first_p}:H{last_p},"<=10",B{first_p}:B{last_p})/SUM(B{first_p}:B{last_p}),4)', 0.8034),
]
for i, (label, formula, truth) in enumerate(summary_rows):
    rr = sr + i
    ws_p.cell(row=rr, column=1, value=label).font = F_BOLD
    ws_p.cell(row=rr, column=2, value=formula).font = F_BODY
    if truth is not None:
        ws_p.cell(row=rr, column=3, value=truth).number_format = ("0" if isinstance(truth, int) else "0.00%")
        ws_p.cell(row=rr, column=4, value=f'=IF(ABS(B{rr}-C{rr})<=0.0005,"通过","复核")').alignment = CENTER
    ws_p.cell(row=rr, column=1).fill = FILL_LIGHT
ws_p.cell(row=sr, column=4, value="—").alignment = CENTER

# =====================================================================
# 渠道评分对账
# =====================================================================
sc = adv["channel_scorecard"]
used = sc["collinearity"]["indicators_used"]  # 规模贡献、价值水平、产品丰富度、结构稳定
w_ent = sc["weights"]["entropy"]
norm = {row["channel"]: row for row in sc["normalized_values"]}
score_rows = {row["channel"]: row for row in sc["scorecard_rows"]}
order_ch = [r["channel"] for r in sc["scorecard_rows"]]

ws_c = wb.create_sheet("渠道评分对账")
title(ws_c, "渠道评分卡对账（SUMPRODUCT / RANK / 权重敏感性）",
      "标准化值为极差标准化（0–1，逆向指标已反向后标准化）；熵权权重可修改，模板得分 = SUMPRODUCT(标准化值, 权重)。", 11)
ws_c.cell(row=3, column=1, value="熵权权重（可调整）").font = F_BOLD
ws_c.cell(row=3, column=1).fill = FILL_LIGHT
ws_c.cell(row=3, column=1).border = BORDER
for j, ind in enumerate(used, 2):
    c = ws_c.cell(row=3, column=j, value=float(w_ent[ind]))
    c.number_format = "0.0000"
    c.fill = FILL_WARN
    c.border = BORDER
    c.alignment = CENTER
    c.font = F_BOLD
header_row(ws_c, 4, ["渠道"] + used + ["模板得分", "模板排名", "真值得分", "真值排名", "得分差异", "状态"],
           [10, 11, 11, 12, 11, 11, 10, 11, 10, 11, 9], height=30)
for i, ch in enumerate(order_ch):
    rr = 5 + i
    ws_c.cell(row=rr, column=1, value=ch)
    for j, ind in enumerate(used, 2):
        ws_c.cell(row=rr, column=j, value=float(norm[ch][ind]))
    ws_c.cell(row=rr, column=6, value=f"=ROUND(SUMPRODUCT(B{rr}:E{rr},$B$3:$E$3),4)")
    ws_c.cell(row=rr, column=7, value=f"=RANK(F{rr},$F$5:$F$9)")
    ws_c.cell(row=rr, column=8, value=float(score_rows[ch]["score_entropy"]))
    ws_c.cell(row=rr, column=9, value=int(score_rows[ch]["rank_entropy"]))
    ws_c.cell(row=rr, column=10, value=f"=ROUND(F{rr}-H{rr},4)")
    ws_c.cell(row=rr, column=11, value=f'=IF(AND(ABS(J{rr})<=0.001,G{rr}=I{rr}),"通过","复核")')
    style_row(ws_c, rr, 11, [None, "0.0000", "0.0000", "0.0000", "0.0000", "0.0000", "0", "0.0000", "0", "0.0000", None],
              [CENTER] * 11)
status_colors(ws_c, "K5:K9")
ws_c.cell(row=11, column=1, value="权重合计").font = F_BOLD
ws_c.cell(row=11, column=2, value="=SUM(B3:E3)").number_format = "0.0000"
ws_c.cell(row=11, column=3, value='=IF(ABS(B11-1)<=0.0001,"通过","复核")').alignment = CENTER
notes = [
    "解读边界：评分仅表示「选定 4 个指标下的综合经营表现」，不代表渠道质量、利润贡献或优劣；样本仅 5 个渠道，bootstrap（365 天有放回 500 次）显示名次存在不确定性（美团第 1 概率 0.716、饿了么 0.248，二者得分 95% CI 重叠）。对外优先采用梯队判断：第一梯队 美团/饿了么（差距不稳定），第二梯队 京东/堂食，第三梯队 小程序。",
    "稳健性：CRITIC 权重排名与熵权一致（Kendall τ=1.0）；等权下饿了么与美团互换前二、堂食与小程序互换后二（τ=0.6），精确名次不作结论。",
    "剔除记录：交易效率（与价值水平 r=0.9603）、覆盖广度（与价值水平 r=-0.9051）；城市数区分度低且 r=-0.9223，未进入候选。",
]
for i, t in enumerate(notes):
    rr = 13 + i
    ws_c.cell(row=rr, column=1, value=t).font = F_SUB
    ws_c.cell(row=rr, column=1).alignment = LEFT
    ws_c.merge_cells(start_row=rr, start_column=1, end_row=rr, end_column=11)
    ws_c.row_dimensions[rr].height = 28
ws_c.freeze_panes = "B5"

# =====================================================================
# 价格分位辅助
# =====================================================================
ws_q = wb.create_sheet("价格分位辅助")
title(ws_q, "价格分位辅助（QUARTILE / PERCENTRANK 演示）",
      "对 24 个产品的成交均价代理（等权）演示 Excel 分位函数（兼容旧版函数名，等价于 QUARTILE.INC / PERCENTRANK.INC）；产品级分位不等同于明细级 unit_price 四分位（明细级边界 11.80 / 14.95 / 18.22 元）。", 6)
header_row(ws_q, 3, ["产品", "成交均价代理(元)", "金额(元)", "金额排名"], [22, 16, 14, 10])
df_ps = df_p.sort_values("unit_price", ascending=False).reset_index(drop=True)
for i, row in df_ps.iterrows():
    rr = 4 + i
    ws_q.cell(row=rr, column=1, value=row["product_name"])
    ws_q.cell(row=rr, column=2, value=float(row["unit_price"]))
    ws_q.cell(row=rr, column=3, value=float(row["amount"]))
    ws_q.cell(row=rr, column=4, value=f"=RANK(C{rr},$C$4:$C$27)")
    style_row(ws_q, rr, 4, [None, "0.00", "#,##0.00", "0"], [LEFT, None, None, CENTER])
qrows = [
    ("产品级 Q1（QUARTILE 1）", "=QUARTILE(B4:B27,1)", "0.00"),
    ("产品级中位数（QUARTILE 2）", "=QUARTILE(B4:B27,2)", "0.00"),
    ("产品级 Q3（QUARTILE 3）", "=QUARTILE(B4:B27,3)", "0.00"),
    ("15 元在 24 个产品均价中的相对位置（PERCENTRANK）", "=PERCENTRANK(B4:B27,15)", "0.00%"),
    ("最高产品均价（MAX）", "=MAX(B4:B27)", "0.00"),
    ("最低产品均价（MIN）", "=MIN(B4:B27)", "0.00"),
]
for i, (label, formula, fmt) in enumerate(qrows):
    rr = 30 + i
    ws_q.cell(row=rr, column=1, value=label).font = F_BOLD
    ws_q.cell(row=rr, column=1).fill = FILL_LIGHT
    ws_q.cell(row=rr, column=2, value=formula).number_format = fmt
ws_q.cell(row=37, column=1, value="注：PERCENTRANK 返回 15 元在 24 个产品均价中的相对位置（0–1），等价于 PERCENTRANK.INC；与明细级 unit_price 分布不可直接对比。").font = F_SUB

# =====================================================================
# 低样本清单
# =====================================================================
df_low = pd.read_csv(LISTS / "低样本清单.csv", encoding="utf-8-sig")
ws_l = wb.create_sheet("低样本清单")
title(ws_l, "低样本清单（记录数 < 300 或覆盖月份 < 3；不参与四象限与铺货矩阵切分，不用于头部排名结论）",
      "来源：out/lists/低样本清单.csv；产品 ABC 全量列示 24 个产品，低样本均落 C 类，不影响 A/B 阈值；看板与报告对以下分组显示样本量及低样本警告。", 9)
header_row(ws_l, 3, ["层级", "名称", "所属上级", "记录数", "销量", "金额(元)", "覆盖月份", "门店数", "原因"], [9, 18, 16, 10, 10, 12, 10, 9, 20])
for i, row in df_low.iterrows():
    rr = 4 + i
    vals = [row["level"], row["name"], row["parent"], int(row["records"]), int(row["qty"]), float(row["amount"]),
            int(row["months_covered"]), (None if pd.isna(row["stores"]) else int(row["stores"])), row["reason"]]
    for j, v in enumerate(vals, 1):
        ws_l.cell(row=rr, column=j, value=v)
    style_row(ws_l, rr, 9, [None, None, None, "#,##0", "#,##0", "#,##0.00", "0", "0", None], [CENTER, LEFT, LEFT, None, None, None, CENTER, CENTER, LEFT], FILL_WARN)
ws_l.freeze_panes = "A4"

# =====================================================================
# 业务评审清单
# =====================================================================
ws_r = wb.create_sheet("业务评审清单")
title(ws_r, "业务评审清单（待确认口径 · 验收核对 · 评审留痕）",
      "请业务/评审方在「状态」列选择（下拉），在「确认意见/评审意见」列填写；本表不改变单一真值。", 7)
ws_r.cell(row=3, column=1, value="A. 待确认业务口径假设（暂按需求文档假设执行）").font = F_BOLD
ws_r.cell(row=3, column=1).fill = FILL_LIGHT
ws_r.merge_cells("A3:G3")
header_row(ws_r, 4, ["序号", "待确认事项", "当前处理假设", "影响的指标 / 结论", "状态", "确认结论 / 备注", "确认人"], [6, 26, 30, 32, 11, 26, 10])
assumptions = [
    ("A1", "销售金额是否为实收金额，是否已扣优惠券/满减", "按订单记录金额（未扣减）视作销售金额", "销售金额、成交均价代理、渠道/产品价格水平与评分卡"),
    ("A2", "「小程序」「京东」渠道的具体下单与履约含义", "按字段原值视为 5 个平行销售渠道，不合并为线上/外卖", "渠道结构、渠道 × 时段/产品/日类型检验、渠道评分卡"),
    ("A3", "订单ID重复的原因（脱敏复用 / 拼单 / 记录异常）", "不把订单ID当年度唯一订单主键；以组合键给出推定订单 95,956 组，披露 71 组同键 2 行", "推定订单数、推定订单均价；不影响行级金额/销量"),
    ("A4", "门店缺失日期是停业、无销售还是未被采集", "日均默认「活跃日日均」；自然日口径另算；缺失日不按 0 填充", "门店效率、门店四象限、自然日日均"),
    ("A5", "有效门店与低样本判定阈值（活跃天数 ≥90 天；记录数 <300 或覆盖月份 <3）是否符合业务口径", "按当前分析约定执行：有效门店 79 家；低样本 16 条不参与四象限与铺货矩阵切分", "有效门店口径、低样本标注、四象限与铺货矩阵样本范围"),
]
dv_status = DataValidation(type="list", formula1='"待确认,已确认,暂不适用"', allow_blank=True)
ws_r.add_data_validation(dv_status)
for i, (no, item, assume, impact) in enumerate(assumptions):
    rr = 5 + i
    ws_r.cell(row=rr, column=1, value=no)
    ws_r.cell(row=rr, column=2, value=item)
    ws_r.cell(row=rr, column=3, value=assume)
    ws_r.cell(row=rr, column=4, value=impact)
    ws_r.cell(row=rr, column=5, value="待确认")
    dv_status.add(ws_r.cell(row=rr, column=5))
    ws_r.cell(row=rr, column=6, value="")
    ws_r.cell(row=rr, column=7, value="")
    style_row(ws_r, rr, 7, None, [CENTER, LEFT, LEFT, LEFT, CENTER, LEFT, CENTER])
    ws_r.row_dimensions[rr].height = 42
status_colors(ws_r, "E5:E9")

ws_r.cell(row=11, column=1, value="B. 验收核对（需求文档第 11 节）").font = F_BOLD
ws_r.cell(row=11, column=1).fill = FILL_LIGHT
ws_r.merge_cells("A11:G11")
header_row(ws_r, 12, ["序号", "验收项", "验收标准 / 证据", "期望值 / 核对点", "状态", "核对结果 / 评审意见", "核对人"], [6, 20, 44, 26, 11, 26, 10])
dv_res = DataValidation(type="list", formula1='"通过,需复核,不通过"', allow_blank=True)
ws_r.add_data_validation(dv_res)
accept = [
    ("B1", "数据对账", "out/01_数据质量与数据契约.json：checks 15/15、reconciliation；Excel「总览对账」「月度对账」", "记录 96,027；销量 110,275；金额 1,668,952.42 元"),
    ("B2", "主键正确", "out/01 order_audit；口径说明第 3 节；「业务评审清单」A3", "推定订单 95,956 组；同键多行 71 组（2,514.35 元，占 0.15%）"),
    ("B3", "样本透明", "out/01 coverage / low_sample；out/lists/低样本清单.csv；看板低样本提示", "有效门店 79 家；低样本 16 条不参与四象限与铺货矩阵切分；82 家全量对照可见"),
    ("B4", "指标一致", "out/02_SQL对账.json：all_ok=true；23/23 视图均已核对（6 张二维交叉表逐单元格）；Excel 各对账表", "总览 20 项 + 23 视图断言通过"),
    ("B5", "结论有据", "07_结果分析/03_分析报告.md；out/03–04 JSON；out/lists/*.csv", "结论可追溯到聚合表；不出现无字段支撑的利润/复购/转化/因果结论"),
    ("B6", "方法克制", "口径与边界说明第 4 节；out/04；out/lists/*.csv", "主分析采用字段可支撑、结果可复算的描述性分析、统计检验与对账；不纳入字段无法支撑或结果不稳定的模型；不适用方法明确声明"),
    ("B7", "复现性", "README 复现步骤；lib/paths.py SEED=42；01–05 分析脚本；08 Notebook 已执行", "固定种子可重跑；SQL/Pandas/BI/Excel 口径一致"),
    ("B8", "合规", "项目 .gitignore 与根 .gitignore；README 数据声明", "原始 CSV 不入库、不分发；公开仅汇总指标、图表与来源说明"),
]
for i, (no, item, evid, expect) in enumerate(accept):
    rr = 13 + i
    ws_r.cell(row=rr, column=1, value=no)
    ws_r.cell(row=rr, column=2, value=item)
    ws_r.cell(row=rr, column=3, value=evid)
    ws_r.cell(row=rr, column=4, value=expect)
    ws_r.cell(row=rr, column=5, value="")
    dv_res.add(ws_r.cell(row=rr, column=5))
    ws_r.cell(row=rr, column=6, value="")
    ws_r.cell(row=rr, column=7, value="")
    style_row(ws_r, rr, 7, None, [CENTER, LEFT, LEFT, LEFT, CENTER, LEFT, CENTER])
    ws_r.row_dimensions[rr].height = 40
ws_r.freeze_panes = "A5"

# =====================================================================
# 经营行动清单
# =====================================================================
ws_a = wb.create_sheet("经营行动清单")
title(ws_a, "经营行动清单（基于 00–06 已确认口径，可编辑状态）",
      "白色/浅橙列为可编辑分派区：执行状态、负责人、完成/复核日期、备注/证据；数据依据与动作范围来自 07_结果分析/04_业务落地方案.md，不改变对账真值。", 11)
header_row(ws_a, 4, ["编号", "优先级", "时间窗口", "业务动作", "数据依据 / 触发线", "负责角色", "复盘指标", "执行状态", "负责人", "完成/复核日期", "备注 / 证据"],
           [8, 8, 14, 46, 48, 18, 30, 11, 10, 14, 26], height=32)
actions = [
    ("A01", "P0-1", "第 1 周起每日", "门店每日开店与 16:30 前检查 A 类 9 品在售/售罄；缺品记录原因与预计恢复时间；推荐位优先前五产品。",
     "A 类 9 品贡献 77.14% 金额；前五产品合计 61.39%；8/9 覆盖 79/79 店。", "店长 / 区域运营", "A 类在售率、缺货记录数、A 类金额与销量"),
    ("A02", "P0-1", "7 日内", "核查张家港万达店、绍兴万达店爆芋泥波波冰缺失原因：停售、未上架、原料不足、设备限制或采集遗漏，分别处理并留痕。",
     "爆芋泥波波冰为 A 类，覆盖 77/79 店，仅缺 2 店。", "区域运营 / 数据", "2 家门店处理结论、7 日内恢复或限制说明"),
    ("A03", "P0-2", "每个普通周末前 1 天", "按“同店近 4 个同星期周末 + 普通工作日基准 × 1.92”预估排班与备料；门店按自身近 4 周调整。",
     "普通周末 89 天日均 6,894.29 元，为普通工作日 3,593.70 元的 1.92 倍。", "店长 / 排班负责人", "周末日均金额、售罄次数、加班时长"),
    ("A04", "P0-2", "6 月下旬起 / 每日", "锁定 7–8 月排班与关键原料；每日 16:30 前完成晚高峰备料，17–19 时避免集中休息、盘点与长时清洁。",
     "7–8 月占全年 27.03%；按主口径 day_type，17–19 时约占普通工作日/普通周末金额 29.13%/29.19%，15–20 时约占 54.76%/54.96%。", "店长 / 区域运营", "7–8 月日均、17–19 时占比、缺货记录、库存余量（补数后）"),
    ("A05", "P0-2", "节前 3 日 / 节中 8 日 / 节后 3 日", "春节按三段窗口准备；其他节日先按同星期普通日基线排班，前 1–2 日实际高于同店同星期基线后再临时加人/补货。",
     "春节匹配指数 1.39 / 1.96 / 1.46；其他节日节中仅 0.74–0.83；普通周末日均高于法定节假日整体 5,222.57 元。", "区域运营 / 店长", "节日日均、同星期匹配指数、临时补货次数"),
    ("A06", "P0-3", "每周", "五渠道分别维护 Top5 产品清单与平台上下架/门店库存一致；堂食、美团、小程序、京东、饿了么按各自 Top5 陈列与备货。",
     "各渠道 Top5 占本渠道金额 55.09%–65.23%；渠道×产品 Cramér's V=0.2077。", "渠道运营 / 店长", "平台上下架一致率、渠道 Top5 占比、渠道记录均金额"),
    ("A07", "P0-3", "持续（复盘/考核前）", "渠道综合评分只作梯队讨论，不进入淘汰、佣金系数或人员考核；考核使用金额、记录数、均价代理等直接指标。",
     "仅 5 个渠道，多套权重名次不稳定；美团/饿了么得分 95% CI 重叠。", "运营负责人 / 数据", "渠道考核表、周月报口径"),
    ("A08", "P0-4", "2 周内", "核对浙江全量 22 店、3 家短活跃门店缺失日期原因；补齐前不纳入门店排名、不做关店决定。",
     "浙江全量 22 店活跃中位 198 天（有效 19 店 225 天）；湖州东吴银泰城店 3 天、台州银泰城店 26 天、金华万达店 87 天。", "数据 / IT / 区域运营", "缺失日期补齐率、有效门店数、覆盖核对记录"),
    ("A09", "P0-4", "第 5–8 周（4 周试点）", "6 家高效率低宽度门店各选 1–2 个“同城其他门店在售、非限定款”的标准 SKU 试铺 4 周，不同时调价和排班。",
     "上海环贸iapm、上海世纪汇广场、上海松江万达、苏州观前街、南京景枫中心、南京仙林金鹰均覆盖 A 类，产品宽度 17–18。", "店长 / 商品运营", "试点 SKU 金额、门店总金额/销量、A 类缺货率"),
    ("A10", "P0-4", "第 2 周核查 / 第 5–8 周试点", "21 家低效率高宽度门店先核漏采、停业、平台未接通；确认完整后每家试 1–2 个低产非 A 标准 SKU 缩减/下架，变差回滚。",
     "21 家（江苏 16、浙江 5），宽度中位 19、全部覆盖 A 类，活跃日日均中位 39.32 元。", "区域运营 / 店长", "门店总金额、活跃日日均、A 类缺货率、测试 SKU 金额"),
    ("A11", "P0-4", "第 1–2 周（7 天观察）", "选 2–3 家 Top10 上海门店做现场观察：17–19 时 A 类在售、上下架、产品宽度与排班；区分可复制与不可复制动作。",
     "活跃日日均 Top10 全为上海门店，Top1 上海迪士尼小镇店 241.16 元/日；Top10 宽度 19–23、渠道 4–5。", "区域运营 / 数据", "现场观察记录、可复制动作清单、试点验证计划"),
    ("A12", "P0-5", "每周", "周报分列单杯/多杯均价与占比；堂食先做多人托盘、取杯动线与座位指引；套餐或折扣需补成本/标价数据后小范围对照。",
     "多杯占记录 9.20%、销量 20.93%、金额 17.87%；单杯均价 15.72 元 vs 多杯 12.92 元（低 17.80%）；堂食多杯记录占比 11.51% 最高。", "数据 / 运营", "单杯/多杯均价、多杯占比、堂食试点反馈"),
    ("A13", "P0-6", "持续 / 发布前", "周报月报统一写销售记录数、推定订单数、行均金额、成交均价代理；71 组同键多行交数据方确认并留痕，不删除原始记录。",
     "订单ID不可作年度唯一主键；71 组同键 2 行、142 行、金额占 0.1507%。", "数据 / 分析", "口径检查记录、同键异常跟进表"),
    ("A14", "P0-6", "每次发布前", "低样本与 IQR 异常只作复核/敏感性；低样本不用于头部排名与铺货矩阵切分，不用价格异常直接调价或处罚门店。",
     "16 条低样本；IQR 标记 1,804 行（记录 1.88%、金额 2.61%），主口径保留全量；不足 30 行细胞不标记。", "数据 / 分析", "真值漂移校验 PASS、发布记录、异常复核表"),
]
dv_act = DataValidation(type="list", formula1='"未开始,进行中,已完成,暂不执行"', allow_blank=True)
ws_a.add_data_validation(dv_act)
for i, (no, prio, window, act, basis, owner_role, kpi) in enumerate(actions):
    rr = 5 + i
    vals = [no, prio, window, act, basis, owner_role, kpi, "未开始", "", "", ""]
    for j, v in enumerate(vals, 1):
        ws_a.cell(row=rr, column=j, value=v)
    dv_act.add(ws_a.cell(row=rr, column=8))
    style_row(ws_a, rr, 11, None, [CENTER, CENTER, CENTER, LEFT, LEFT, LEFT, LEFT, CENTER, CENTER, CENTER, LEFT])
    ws_a.cell(row=rr, column=8).fill = FILL_WARN
    for j in (9, 10, 11):
        ws_a.cell(row=rr, column=j).fill = FILL_WARN
    ws_a.row_dimensions[rr].height = 52
ws_a.auto_filter.ref = f"A4:K{4 + len(actions)}"
ws_a.freeze_panes = "A5"
summary_row = 5 + len(actions) + 2
ws_a.cell(row=summary_row, column=1, value="状态汇总").font = F_BOLD
ws_a.cell(row=summary_row, column=1).fill = FILL_LIGHT
ws_a.merge_cells(start_row=summary_row, start_column=1, end_row=summary_row, end_column=2)
for j, label in enumerate(["未开始", "进行中", "已完成", "暂不执行"], 3):
    c = ws_a.cell(row=summary_row, column=j, value=f'="{label}："&COUNTIF(H5:H{4 + len(actions)},"{label}")')
    c.font = F_BOLD
    c.alignment = CENTER
    c.fill = FILL_LIGHT
    c.border = BORDER
ws_a.cell(row=summary_row + 1, column=1,
          value="说明：完成/复核日期填 YYYY-MM-DD；备注/证据可填群记录、看板截图路径或复盘结论；执行状态下拉选择。").font = F_SUB
ws_a.merge_cells(start_row=summary_row + 1, start_column=1, end_row=summary_row + 1, end_column=11)

# =====================================================================
# 门店核查名单
# =====================================================================
df_st = pd.read_csv(LISTS / "一维_门店效率.csv", encoding="utf-8-sig")
df_sp = pd.read_csv(LISTS / "二维_门店x产品.csv", encoding="utf-8-sig")
df_p_all = pd.read_csv(LISTS / "一维_产品.csv", encoding="utf-8-sig")
st_valid = df_st.copy()
st_valid["store_name"] = st_valid["store_name"].astype(str)
A_names = set(df_p_all.loc[df_p_all["abc_main"] == "A", "product_name"])
have_byname = {name: set(g["product_name"]) for name, g in df_sp.groupby("store_name")}
have_byprod = {prod: set(g["store_name"]) for prod, g in df_sp.groupby("product_name")}
store_tags: dict[str, list[str]] = {}
def add_tag(name, tag):
    store_tags.setdefault(name, [])
    if tag not in store_tags[name]:
        store_tags[name].append(tag)

# A 类缺品：以爆芋泥波波冰实际缺失门店为准
for name in st_valid.loc[~st_valid["store_name"].isin(have_byprod.get("爆芋泥波波冰", set())), "store_name"]:
    add_tag(str(name), "A类缺品")
for name in st_valid.loc[st_valid["active_days"] < 90, "store_name"]:
    add_tag(str(name), "短活跃<90天")
for name in st_valid.loc[st_valid["province"] == "浙江", "store_name"]:
    add_tag(str(name), "浙江采集覆盖")
for name in st_valid.loc[st_valid["quadrant"] == "低效率·高宽度", "store_name"]:
    add_tag(str(name), "低效率·高宽度")
for name in st_valid.loc[st_valid["quadrant"] == "高效率·低宽度", "store_name"]:
    add_tag(str(name), "高效率·低宽度")
for name in st_valid.sort_values("avg_daily_amount", ascending=False).head(10)["store_name"]:
    add_tag(str(name), "Top10标杆")

tag_actions = {
    "A类缺品": "7 日内核查停售/未上架/原料/设备/采集；恢复或记录限制原因",
    "短活跃<90天": "核对营业状态与缺失日期；补齐前不纳入门店排名/不做关店判断",
    "浙江采集覆盖": "核对缺失日期为停业/无销售/闭店改造/未采集；补齐后再比较区域表现",
    "低效率·高宽度": "先核采集完整性；确认后每家试 1–2 个低产非 A 标准 SKU 缩减/下架，4 周复盘",
    "高效率·低宽度": "每家试铺 1–2 个同城在售非限定标准 SKU，4 周复盘",
    "Top10标杆": "7 天现场观察 17–19 时 A 类在售、上下架、产品宽度与排班，区分可复制动作",
}
tag_order = ["A类缺品", "短活跃<90天", "浙江采集覆盖", "低效率·高宽度", "高效率·低宽度", "Top10标杆"]

ws_s = wb.create_sheet("门店核查名单")
title(ws_s, "门店核查名单（按门店合并事项，可编辑状态）",
      "同门店涉及多个事项时合并为一行；「关键数据」仅来自 out/lists/一维_门店效率.csv 与二维_门店x产品.csv；状态、负责人、复核日期、备注可编辑，不改变真值。", 11)
header_row(ws_s, 4, ["序号", "门店", "省", "市", "涉及名单", "关键数据", "建议核查动作", "状态", "负责人", "复核日期", "备注"],
           [6, 22, 8, 10, 26, 50, 52, 11, 10, 12, 24], height=32)
dv_store = DataValidation(type="list", formula1='"待核查,核查中,已确认,无需动作"', allow_blank=True)
ws_s.add_data_validation(dv_store)
st_map = st_valid.set_index("store_name").to_dict("index")
ordered_names = sorted(store_tags, key=lambda n: min(tag_order.index(t) for t in store_tags[n]))
for i, name in enumerate(ordered_names):
    rr = 5 + i
    row = st_map.get(name, {})
    tags = sorted(store_tags[name], key=tag_order.index)
    have = have_byname.get(name, set())
    missing_a = sorted(A_names - have)
    key_data = (f"金额 {int(row.get('amount', 0)):,.2f} 元；活跃 {int(row.get('active_days', 0))} 天；"
                f"活跃日日均 {float(row.get('avg_daily_amount', 0)):.2f} 元；产品宽度 {int(row.get('product_width', 0))}；"
                f"渠道 {int(row.get('channel_count', 0))}")
    key_data += "；A 类全覆盖" if not missing_a else "；A 类缺：" + "、".join(missing_a)
    acts = "；".join(tag_actions[t] for t in tags)
    vals = [i + 1, name, row.get("province", ""), row.get("city", ""), " / ".join(tags), key_data, acts, "待核查", "", "", ""]
    for j, v in enumerate(vals, 1):
        ws_s.cell(row=rr, column=j, value=v)
    dv_store.add(ws_s.cell(row=rr, column=8))
    style_row(ws_s, rr, 11, None, [CENTER, LEFT, CENTER, CENTER, LEFT, LEFT, LEFT, CENTER, CENTER, CENTER, LEFT])
    ws_s.cell(row=rr, column=8).fill = FILL_WARN
    for j in (9, 10, 11):
        ws_s.cell(row=rr, column=j).fill = FILL_WARN
    ws_s.row_dimensions[rr].height = 46
ws_s.auto_filter.ref = f"A4:K{4 + len(ordered_names)}"
ws_s.freeze_panes = "A5"

# =====================================================================
# 保存与自检
# =====================================================================
wb.calculation.fullCalcOnLoad = True
out_path = HERE / "对账与评审模板.xlsx"
wb.save(out_path)
print("saved", out_path, "bytes", out_path.stat().st_size)
print("sheets:", wb.sheetnames)