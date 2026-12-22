#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""项目 14 单一真值漂移只读校验。

用途：
1. 校验 out/01–04 JSON 与 out/lists 派生真值中的关键指标未发生变化；
2. 扫描 README、口径说明、报告、Notebook、PBIX 与 HTML 预览文案，
   核对关键数字与低样本/样本口径表述，拦截旧文案与旧数值漂移；
3. 检查“纯工作日”只出现在否定语境中；
4. 若本地存在 06_BI看板/喜茶经营分析.pbix，校验其包内 DataModel、6 页报表定义与 81 个视觉对象。

默认只读文本与生成产物，不修改任何文件。
若对账与评审模板.xlsx 正在 Excel/WPS 中打开，请先关闭并保存；之后可加 --include-xlsx 一并校验磁盘上的最新版本。

用法：
    python 09_交付文档/check_truth_drift.py
    python 09_交付文档/check_truth_drift.py --include-xlsx
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"

LOW_RULE = "不参与四象限与铺货矩阵切分"
LOW_RANK = "不用于头部排名结论"
ABC_RULE = "ABC 全量列示"
AB_RULE = "影响 A/B 阈值"
ZJ_RULE = "浙江全量 22 店活跃天数中位 198 天（有效 19 店 225 天）"

# 每项：路径、必须出现的表述/数字、是否只检查 HTML 可见正文（剔除 script/style 与标签）
ARTIFACT_RULES = [
    ("README.md", [
        "1.094", "1.166", "15.43", "36.78%", "46.70%", "98.73%", "1,804",
        "198", "225", "15/15", "18/18", "04_业务落地方案.md", "recalc_excel_cache.ps1",
        LOW_RULE, LOW_RANK, ABC_RULE, AB_RULE,
    ], False),
    ("00_需求与数据契约/口径与边界说明.md", [
        "1.0941", "1.1661", "15.43", "98.73%", "23,894", "55.76",
        "198", "225", "318", "321", "29.13%", "54.76%", "15/15", "18/18",
        "记录级 iid", LOW_RULE, LOW_RANK, ABC_RULE, AB_RULE,
    ], False),
    ("07_结果分析/01_数据质量报告.md", ["23,894", "318", "198", "225", "全量"], False),
    ("07_结果分析/02_异常清单与处理说明.md", [
        LOW_RULE, LOW_RANK, "ABC 仍全量列示 24 个产品", AB_RULE,
    ], False),
    ("07_结果分析/03_分析报告.md", [
        "1.094", "1.166", "15.43", "36.78%", "46.70%", "98.73%", "1,804",
        "23,894", "55.76", "198", "225", "318", "321", "04_业务落地方案.md",
        "29.13%", "29.19%", "54.76%", "54.96%", "15/15", "18/18",
        "记录级 iid", LOW_RULE, LOW_RANK, ABC_RULE, AB_RULE,
    ], False),
    ("07_结果分析/04_业务落地方案.md", [
        "77.14%", "61.39%", "6,894.29", "1.92", "27.03%", "1,804",
        "29.13%", "29.19%", "54.76%", "54.96%",
        "南京景枫中心店未出现多肉车厘/杨枝甘露", "南京仙林金鹰店未出现多肉车厘",
        "39.32", "4 周", "经营行动清单", "门店核查名单",
    ], False),
    ("09_交付文档/Excel对账模板说明.md", [
        "Microsoft Excel", "QUARTILE.INC", "PERCENTRANK.INC", "recalc_excel_cache.ps1",
        LOW_RULE, LOW_RANK, ABC_RULE,
    ], False),
    ("09_交付文档/BI看板需求说明.md", [
        "本地浏览器", "23/23", "17 个汇总视图", "活跃日日均金额", "2026-12-22",
        "23 个小时段", LOW_RULE, LOW_RANK, ABC_RULE, AB_RULE,
    ], False),
    ("08_分析过程/build_notebook.py", [
        "15.43", "36.78%", "46.70%", "98.73%", "1,804",
        "198", "225", "318", "321", "29.13%", "29.19%", "54.76%", "54.96%",
        "15/15", "18/18", LOW_RULE, LOW_RANK, ABC_RULE, AB_RULE,
    ], False),
    ("08_分析过程/江浙沪喜茶订单经营分析.ipynb", [
        "1.0941", "1.1661", "15.43", "36.78%", "46.70%", "98.73%", "1,804",
        "23,894", "55.76", "198", "225", "318", "321",
        "29.13%", "29.19%", "54.76%", "54.96%", "15/15", "18/18", "记录级 iid",
        LOW_RULE, LOW_RANK, ABC_RULE, AB_RULE,
    ], False),
    ("08_分析过程/江浙沪喜茶订单经营分析.html", [
        "1.0941", "1.1661", "15.43", "36.78%", "46.70%", "98.73%", "1,804",
        "23,894", "55.76", "198", "225", "318", "321",
        "29.13%", "29.19%", "54.76%", "54.96%", "15/15", "18/18", "记录级 iid",
        LOW_RULE, LOW_RANK, ABC_RULE, AB_RULE,
    ], False),
    ("06_BI看板/喜茶经营分析_PBIX预览.html", [
        "198", "225", LOW_RULE, LOW_RANK, ABC_RULE, AB_RULE,
    ], True),
    ("09_交付文档/make_excel_template.py", [
        "29.13%/29.19%", "54.76%/54.96%",
        "15 元在 24 个产品均价中的相对位置（PERCENTRANK）",
        LOW_RULE, LOW_RANK, "产品 ABC 全量列示 24 个产品", AB_RULE,
        "经营行动清单", "门店核查名单",
    ], False),
    ("03_聚合分析/s3_总览与一二级聚合.py", [
        "不参与四象限与铺货矩阵切分", "产品 ABC 仍全量列示", "peak_share_by_day_type",
    ], False),
]

# 仅检查正文中“浙江 198 / 318 / 321”样本标注的文档（避免把 Notebook 计算输出误判为正文）
SAMPLE_CONTEXT_FILES = [
    "README.md",
    "00_需求与数据契约/口径与边界说明.md",
    "07_结果分析/01_数据质量报告.md",
    "07_结果分析/03_分析报告.md",
    "07_结果分析/04_业务落地方案.md",
    "08_分析过程/build_notebook.py",
    "06_BI看板/喜茶经营分析_PBIX预览.html",
]

BANNED_PATTERNS = [
    (re.compile(r"不参与排名"), "旧表述「不参与排名」"),
    (re.compile(r"低铺货\s*[·•]\s*高贡献"), "旧标签「低铺货·高贡献」"),
    (re.compile(r"(?<![\d.,])55\.74\s*元"), "旧值「55.74 元」"),
    (re.compile(r"(?<![\d.,])1,810\s*行"), "旧值「1,810 行」"),
    (re.compile(r"(?<![\d.,])69\s*/\s*118"), "旧值「69/118」"),
    (re.compile(r"05_探索建模"), "已移除的 05_探索建模 引用"),
    (re.compile(r"探索附页"), "旧表述「探索附页」"),
    (re.compile(r"\bP2\b"), "旧表述「P2」"),
    (re.compile(r"多杯识别"), "已移除的探索模型「多杯识别」"),
    (re.compile(r"日销预测|门店日销预测|日销售预测"), "已移除的探索模型「门店日销预测」"),
    (re.compile(r"ModelMultiCup|ModelForecast"), "Power BI 已移除模型表"),
    (re.compile(r"fig13_模型评价"), "已移除的图 13"),
    (re.compile(r"口径与探索"), "旧页签名「口径与探索」"),
    (re.compile(r"06_可视化|07_BI看板|08_结果分析|09_分析过程|10_交付文档"), "旧目录编号"),
    (re.compile(r"ECharts 离线看板|喜茶经营看板\.html|build_dashboard\.py|template\.html"), "已移除的 ECharts 看板链路"),
    (re.compile(r"build_powerbi\.py|PowerBI/screenshots|06_BI看板/PowerBI/|PBIP/PBIR/TMDL"), "已移除的 PBIP 工程引用"),
    (re.compile(r"29\.03%|29\.22%|54\.68%|54\.99%"), "旧高峰时段占比（is_weekend 口径）"),
    (re.compile(r"南京两店未出现"), "南京缺品旧表述"),
    (re.compile(r"shot\.py"), "无效的预览验证脚本引用"),
    (re.compile(r"15 元以下产品占比（PERCENTRANK"), "A33 旧标签（PERCENTRANK 相对位置非占比）"),
    (re.compile(r"报告与 Notebook (中)?(展示)?的?比例|报告/Notebook 的比例"), "Bootstrap CI 展示位置旧表述"),
    (re.compile(r"24 小时全量"), "小时矩阵旧表述（实际 23 个有销售小时段）"),
]
PURE_WEEKDAY = re.compile(r"纯工作日")
PURE_WEEKDAY_NEGATIONS = (
    "不称", "不能称", "不再称", "非", "不是", "并非",
    "含法定节假日", "含节假日", "含调休",
)


class Checker:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.checks = 0

    def ok(self, n: int = 1) -> None:
        self.checks += n

    def fail(self, message: str) -> None:
        self.failures.append(message)


def load_json(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def eq(c: Checker, label: str, actual, expected, tol: float | None = None) -> None:
    if tol is None:
        good = actual == expected
    else:
        good = actual is not None and abs(float(actual) - float(expected)) <= tol
    c.checks += 1
    if not good:
        c.fail(f"真值不变量失败：{label} 实际={actual!r}，期望={expected!r}")


def check_truth(c: Checker) -> None:
    d1 = load_json("01_数据质量与数据契约.json")
    d2 = load_json("02_SQL对账.json")
    d3 = load_json("03_总览与一二级聚合.json")
    d4 = load_json("04_专题分析与检验.json")

    ov = d3["overview"]
    cov = d1["coverage"]
    eq(c, "records", ov["records"], 96027)
    eq(c, "qty", ov["qty"], 110275)
    eq(c, "amount", ov["amount"], 1668952.42, 1e-6)
    eq(c, "avg_record_amount", ov["avg_record_amount"], 17.38, 1e-9)
    eq(c, "avg_unit_price", ov["avg_unit_price"], 15.13, 1e-9)
    eq(c, "est_orders", ov["est_orders"], 95956)
    eq(c, "stores", ov["stores"], 82)
    eq(c, "valid_stores", ov["valid_stores"], 79)
    eq(c, "active_store_days", cov["active_store_days"], 23894)
    eq(c, "avg_store_calendar_daily_amount", ov["avg_store_calendar_daily_amount"], 55.76, 1e-9)

    eq(c, "store_active_days_min", cov["store_active_days_min"], 3)
    eq(c, "store_active_days_max", cov["store_active_days_max"], 365)
    eq(c, "store_active_days_median(all)", cov["store_active_days_median"], 318.0, 1e-9)
    eq(c, "stores_active_lt90", cov["stores_active_lt90"], 3)
    eq(c, "store.summary.active_days_median(valid)", d3["store"]["summary"]["active_days_median"], 321.0, 1e-9)

    day = {r["day_type"]: r for r in d3["time"]["day_type"]}
    for name, days, avg in [
        ("普通工作日", 243, 3593.70),
        ("普通周末", 89, 6894.29),
        ("法定节假日", 28, 5222.57),
        ("调休上班", 5, 7172.04),
    ]:
        eq(c, f"day_type[{name}].days", day[name]["days"], days)
        eq(c, f"day_type[{name}].avg_daily_amount", day[name]["avg_daily_amount"], avg, 1e-9)

    pk = d3["time"]["peak_share_by_day_type"]
    eq(c, "peak_share[普通工作日].17_19", pk["普通工作日"]["17_19_amount_share"], 0.2913, 1e-9)
    eq(c, "peak_share[普通工作日].15_20", pk["普通工作日"]["15_20_amount_share"], 0.5476, 1e-9)
    eq(c, "peak_share[普通周末].17_19", pk["普通周末"]["17_19_amount_share"], 0.2919, 1e-9)
    eq(c, "peak_share[普通周末].15_20", pk["普通周末"]["15_20_amount_share"], 0.5496, 1e-9)

    hol = d3["time"]["holiday"]
    eq(c, "holiday.normal_day_avg_amount", hol["normal_day_avg_amount"], 4478.49, 1e-9)
    eq(c, "holiday.holiday_expected_avg_weekday_matched", hol["holiday_expected_avg_weekday_matched"], 4773.59, 1e-9)
    eq(c, "holiday.holiday_avg_amount", hol["holiday_avg_amount"], 5222.57, 1e-9)
    eq(c, "holiday_index_weekday_matched", hol["holiday_index_weekday_matched"], 1.0941, 1e-9)
    eq(c, "holiday_index_vs_normal", hol["holiday_index_vs_normal"], 1.1661, 1e-9)
    blocks = {b["name"]: b for b in hol["blocks"]}
    eq(c, "春节.pre.index_weekday_matched", blocks["春节"]["pre"]["index_weekday_matched"], 1.3854, 1e-9)
    eq(c, "春节.mid.index_weekday_matched", blocks["春节"]["mid"]["index_weekday_matched"], 1.9640, 1e-9)
    eq(c, "春节.post.index_weekday_matched", blocks["春节"]["post"]["index_weekday_matched"], 1.4568, 1e-9)

    qd = d3["product"]["quadrant"]
    eq(c, "quadrant.cut_x", qd["cut_x"], 0.0313, 1e-9)
    eq(c, "quadrant.cut_y", qd["cut_y"], 15.43, 1e-9)
    qs = {q["quadrant"]: q for q in qd["quadrants"]}
    eq(c, "高贡献·高均价.n", qs["高贡献·高均价"]["n"], 6)
    eq(c, "高贡献·高均价.amount_share", qs["高贡献·高均价"]["amount_share"], 0.3678, 1e-9)
    eq(c, "高贡献·低均价.n", qs["高贡献·低均价"]["n"], 5)
    eq(c, "高贡献·低均价.amount_share", qs["高贡献·低均价"]["amount_share"], 0.4670, 1e-9)
    eq(c, "低贡献·高均价.n", qs["低贡献·高均价"]["n"], 5)
    eq(c, "低贡献·高均价.amount_share", qs["低贡献·高均价"]["amount_share"], 0.0541, 1e-9)
    eq(c, "低贡献·低均价.n", qs["低贡献·低均价"]["n"], 6)
    eq(c, "低贡献·低均价.amount_share", qs["低贡献·低均价"]["amount_share"], 0.1061, 1e-9)

    cm = d3["product"]["coverage_matrix"]
    eq(c, "coverage_matrix.cut_x", cm["cut_x"], 0.9873, 1e-9)
    eq(c, "coverage_matrix.cut_coverage_stores", cm["cut_coverage_stores"], 78.0, 1e-9)
    groups = {g["group"]: g for g in cm["groups"]}
    for gname, n in [
        ("铺货率≥中位·贡献≥中位", 10),
        ("铺货率≥中位·贡献<中位", 2),
        ("铺货率<中位·贡献≥中位", 1),
        ("铺货率<中位·贡献<中位", 9),
    ]:
        eq(c, f"coverage_matrix[{gname}].n", groups[gname]["n"], n)
    eq(c, "低铺货·高贡献组仅爆芋泥波波冰", groups["铺货率<中位·贡献≥中位"]["products"], ["爆芋泥波波冰"])

    prods = d3["product"]["list"]
    eq(c, "产品总数", len(prods), 24)
    low_prods = {p["product_name"]: p for p in prods if p["is_low_sample"]}
    eq(c, "低样本产品名单", sorted(low_prods), ["清爽绿妍", "纯绿妍"])
    for name in ("清爽绿妍", "纯绿妍"):
        p = low_prods[name]
        eq(c, f"{name}.abc_main", p["abc_main"], "C")
        eq(c, f"{name}.quadrant", p["quadrant"], "低样本·不参与")
        eq(c, f"{name}.coverage_quadrant", p["coverage_quadrant"], "低样本·不参与")
    eq(c, "清爽绿妍.rank_amount", low_prods["清爽绿妍"]["rank_amount"], 21)
    eq(c, "纯绿妍.rank_amount", low_prods["纯绿妍"]["rank_amount"], 24)
    abc_main = {x["class"]: x for x in d3["product"]["abc"]["main"]}
    eq(c, "ABC 主口径列示产品数", sum(x["products"] for x in abc_main.values()), 24)
    eq(c, "ABC A 类产品数", abc_main["A"]["products"], 9)
    eq(c, "ABC A 类金额占比", abc_main["A"]["amount_share"], 0.7714, 1e-9)
    eq(c, "ABC C 类包含全部低样本产品", sorted(set(abc_main["C"]["product_names"]) & set(low_prods)), ["清爽绿妍", "纯绿妍"])

    provs = {p["province"]: p for p in d3["region"]["provinces"]}
    for name, stores, med_all, med_valid, mean_valid in [
        ("上海", 28, 357.5, 357.5, 6.05),
        ("江苏", 32, 312.0, 312.0, 2.83),
        ("浙江", 22, 198.0, 225.0, 1.67),
    ]:
        p = provs[name]
        eq(c, f"{name}.stores", p["stores"], stores)
        eq(c, f"{name}.active_days_median_all", p["active_days_median_all"], med_all, 1e-9)
        eq(c, f"{name}.active_days_median_valid", p["active_days_median_valid"], med_valid, 1e-9)
        eq(c, f"{name}.store_level_records_per_active_day_valid_mean",
           p["store_level_records_per_active_day_valid_mean"], mean_valid, 1e-9)
    zj = provs["浙江"]
    eq(c, "浙江.valid_stores", zj["valid_stores"], 19)
    eq(c, "浙江.valid_median", zj["store_level_records_per_active_day_valid_median"], 1.68, 1e-9)
    eq(c, "浙江.all_mean", zj["store_level_records_per_active_day_all_mean"], 1.59, 1e-9)
    eq(c, "浙江.all_median", zj["store_level_records_per_active_day_all_median"], 1.60, 1e-9)

    po = d4["sensitivity"]["price_outlier"]
    eq(c, "IQR.eligible_cells", po["eligible_cells"], 106)
    eq(c, "IQR.total_cells", po["total_cells"], 118)
    eq(c, "IQR.excluded_small_cell_flags", po["excluded_small_cell_flags"], 6)
    eq(c, "IQR.flagged_records", po["flagged_records"], 1804)
    eq(c, "IQR.flagged_record_share", po["flagged_record_share"], 0.0188, 1e-9)
    eq(c, "IQR.flagged_amount_share", po["flagged_amount_share"], 0.0261, 1e-9)
    eq(c, "IQR.flagged_cells", po["flagged_cells"], 65)
    eq(c, "price Spearman", po["product_price_spearman_full_vs_ex"], 0.9983, 1e-9)

    eq(c, "SQL.all_ok", d2.get("all_ok"), True)
    eq(c, "SQL.views_verified_count", d2.get("views_verified_count"), 23)
    eq(c, "SQL.views_created_count", d2.get("views_created_count"), 23)


def visible_text(path: Path, text: str) -> str:
    if path.suffix.lower() != ".html":
        return text
    t = re.sub(r"(?is)<script\b.*?</script>", " ", text)
    t = re.sub(r"(?is)<style\b.*?</style>", " ", t)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    return html.unescape(t)


def check_artifacts(c: Checker) -> list[tuple[str, str]]:
    scanned: list[tuple[str, str]] = []
    for rel, required, visible_only in ARTIFACT_RULES:
        p = ROOT / rel
        if not p.exists():
            c.fail(f"缺少产物或源文件：{rel}")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        scanned.append((rel, text))
        scoped = visible_text(p, text) if visible_only else text
        missing = [x for x in required if x not in scoped]
        c.checks += 1
        if missing:
            c.fail(f"{rel} 缺少关键数字/口径表述：{missing}")

    # 全局禁用旧表述与旧数值
    for rel, text in scanned:
        for pattern, desc in BANNED_PATTERNS:
            c.checks += 1
            m = pattern.search(text)
            if m:
                snippet = text[max(0, m.start() - 20):m.end() + 20].replace("\n", " ")
                c.fail(f"{rel} 出现{desc}：…{snippet}…")

    # “纯工作日”只允许出现在否定说明语境
    for rel, text in scanned:
        for m in PURE_WEEKDAY.finditer(text):
            window = text[max(0, m.start() - 32):m.end() + 32]
            c.checks += 1
            if not any(tok in window for tok in PURE_WEEKDAY_NEGATIONS):
                snippet = window.replace("\n", " ")
                c.fail(f"{rel} 出现未被否定的「纯工作日」：…{snippet}…")

    # 文本正文中 浙江 198 / 318 / 321 必须带样本标注
    for rel in SAMPLE_CONTEXT_FILES:
        p = ROOT / rel
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for no, line in enumerate(text.splitlines(), 1):
            if "浙江" in line and "198" in line and "225" not in line:
                c.fail(f"{rel}:{no} 浙江 198 天未同时标注有效 19 店 225 天：{line.strip()[:120]}")
            if "318" in line and ("中位" in line or "活跃" in line) and "全量" not in line:
                c.fail(f"{rel}:{no} 中位 318 天未标注全量样本：{line.strip()[:120]}")
            if "321" in line and ("中位" in line or "活跃" in line) and "有效" not in line:
                c.fail(f"{rel}:{no} 中位 321 天未标注有效门店样本：{line.strip()[:120]}")
            c.checks += 1
    return scanned


def check_pbix(c: Checker) -> bool:
    """校验本地 PBIX（不入库）：含数据模型、6 页报表与 81 个视觉对象。"""
    p = ROOT / "06_BI看板" / "喜茶经营分析.pbix"
    if not p.exists():
        return False
    expected_pages = [
        ("overview", "总览", 16),
        ("time", "时间分析", 15),
        ("product", "产品分析", 15),
        ("region", "区域与门店", 13),
        ("channel", "渠道分析", 15),
        ("appendix", "口径与质量", 7),
    ]
    try:
        with zipfile.ZipFile(p) as z:
            names = set(z.namelist())
            c.checks += 1
            if "DataModel" not in names or z.getinfo("DataModel").file_size < 1_000_000:
                c.fail("PBIX 缺少数据模型 DataModel 或体积异常")
            pages_meta_raw = z.read("Report/definition/pages/pages.json").decode("utf-8-sig")
            page_order = json.loads(pages_meta_raw).get("pageOrder", [])
            eq(c, "PBIX.页签顺序", page_order, [slug for slug, _, _ in expected_pages])

            report_texts = [pages_meta_raw]
            total_visuals = 0
            for slug, display_name, expected_n in expected_pages:
                page_path = f"Report/definition/pages/{slug}/page.json"
                page_obj = json.loads(z.read(page_path).decode("utf-8-sig"))
                eq(c, f"PBIX.{slug}.displayName", page_obj.get("displayName"), display_name)
                report_texts.append(json.dumps(page_obj, ensure_ascii=False))
                visual_paths = sorted(
                    n for n in names
                    if n.startswith(f"Report/definition/pages/{slug}/visuals/") and n.endswith("/visual.json")
                )
                eq(c, f"PBIX.{slug}.visuals", len(visual_paths), expected_n)
                total_visuals += len(visual_paths)
                for vp in visual_paths:
                    try:
                        visual_obj = json.loads(z.read(vp).decode("utf-8-sig"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        c.checks += 1
                        c.fail(f"PBIX 视觉对象定义不可解析：{vp}（{exc}）")
                        continue
                    report_texts.append(json.dumps(visual_obj, ensure_ascii=False))
            eq(c, "PBIX.视觉对象总数", total_visuals, 81)

            for extra in sorted(n for n in names if n.startswith("Report/definition/") and n.endswith(".json")):
                if "/pages/" in extra:
                    continue
                obj = json.loads(z.read(extra).decode("utf-8-sig"))
                report_texts.append(json.dumps(obj, ensure_ascii=False))
            blob = "\n".join(report_texts)
            for req in [
                "低样本清单（16 条；不参与四象限与铺货矩阵切分，不用于头部排名结论）",
                "低样本产品（不参与四象限与铺货矩阵切分）",
                "关键边界与待确认口径",
                "活跃日日均金额",
            ]:
                c.checks += 1
                if req not in blob:
                    c.fail(f"PBIX 报表定义缺少口径标题或字段：{req!r}")
            for vp_slug in ("tbl_store_detail", "tbl_observed_stores"):
                vp = f"Report/definition/pages/region/visuals/{vp_slug}/visual.json"
                visual_obj = json.loads(z.read(vp).decode("utf-8-sig"))
                c.checks += 1
                if '"Property": "活跃日日均金额"' not in json.dumps(visual_obj, ensure_ascii=False):
                    c.fail(f"PBIX 区域与门店页 {vp_slug} 未使用「活跃日日均金额」字段")
            for pattern, desc in [
                (re.compile(r"ModelMultiCup|ModelForecast"), "Power BI 已移除模型表"),
                (re.compile(r"多杯识别|门店日销预测"), "已移除的探索模型"),
            ]:
                c.checks += 1
                if pattern.search(blob):
                    c.fail(f"PBIX 报表定义出现{desc}")
    except (zipfile.BadZipFile, KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        c.checks += 1
        c.fail(f"PBIX 无法读取或结构异常：{exc}")
    return True


def check_xlsx(c: Checker) -> None:
    p = ROOT / "09_交付文档" / "对账与评审模板.xlsx"
    if not p.exists():
        c.fail("缺少 09_交付文档/对账与评审模板.xlsx")
        return
    try:
        from openpyxl import load_workbook
    except ImportError:
        c.fail("未安装 openpyxl，无法校验 xlsx")
        return
    wb = load_workbook(p, read_only=True, data_only=False)
    wb_val = load_workbook(p, read_only=True, data_only=True)
    try:
        sheet_names = list(wb.sheetnames)
        c.checks += 1
        missing_sheets = [s for s in ("经营行动清单", "门店核查名单") if s not in sheet_names]
        if missing_sheets:
            c.fail(f"对账与评审模板.xlsx 缺少行动工作表：{missing_sheets}")
        texts: list[tuple[str, str]] = []
        formula_count = 0
        missing_cached: list[str] = []
        formula_errors: list[str] = []
        for ws in wb.worksheets:
            ws_val = wb_val[ws.title]
            for row in ws.iter_rows():
                for cell in row:
                    v = cell.value
                    if isinstance(v, str) and v.startswith("="):
                        formula_count += 1
                        cached = ws_val[cell.coordinate].value
                        if cached is None and v != '=""':
                            missing_cached.append(f"{ws.title}!{cell.coordinate}")
                        if isinstance(cached, str) and cached.startswith("#"):
                            formula_errors.append(f"{ws.title}!{cell.coordinate}={cached}")
                    elif isinstance(v, str):
                        texts.append((ws.title, v))
    finally:
        wb.close()
        wb_val.close()
    c.checks += 1
    if formula_count == 0:
        c.fail("对账与评审模板.xlsx 未发现任何公式，可能已丢失计算列")
    c.checks += 1
    if missing_cached:
        c.fail(f"对账与评审模板.xlsx 有 {len(missing_cached)} 个公式缺少缓存计算值（需在 Excel/WPS 中重算保存）：{missing_cached[:8]}")
    c.checks += 1
    if formula_errors:
        c.fail(f"对账与评审模板.xlsx 存在公式错误值：{formula_errors[:8]}")
    joined = "\n".join(v for _, v in texts)
    for req in [LOW_RULE, LOW_RANK, "产品 ABC 全量列示 24 个产品", AB_RULE, "29.13%/29.19%", "54.76%/54.96%"]:
        c.checks += 1
        if req not in joined:
            c.fail(f"对账与评审模板.xlsx 缺少口径表述或主口径数字：{req!r}")
    for sheet, v in texts:
        if "不参与排名" in v:
            c.fail(f"对账与评审模板.xlsx[{sheet}] 残留旧表述：{v[:120]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="项目 14 单一真值漂移只读校验")
    parser.add_argument("--include-xlsx", action="store_true", help="同时校验已保存的 对账与评审模板.xlsx")
    args = parser.parse_args()

    c = Checker()
    check_truth(c)
    check_artifacts(c)
    pbix_checked = check_pbix(c)
    if args.include_xlsx:
        check_xlsx(c)

    if c.failures:
        print(f"[FAIL] 单一真值漂移校验失败：{len(c.failures)} 项 / 共 {c.checks} 项检查")
        for msg in c.failures:
            print(" -", msg)
        return 1

    print(f"[PASS] 单一真值漂移校验通过：{c.checks} 项检查，0 项漂移")
    if pbix_checked:
        print("说明：已校验本地 06_BI看板/喜茶经营分析.pbix 内部 PBIX 结构（不入库）。")
    else:
        print("说明：当前副本未找到本地 PBIX（按数据合规约定不入库），已跳过 PBIX 内部校验。")
    if not args.include_xlsx:
        print("说明：已跳过 对账与评审模板.xlsx；保存后可用 --include-xlsx 追加校验。")
    return 0


if __name__ == "__main__":
    sys.exit(main())