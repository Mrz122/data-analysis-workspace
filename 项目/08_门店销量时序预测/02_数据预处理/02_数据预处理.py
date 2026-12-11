# -*- coding: utf-8 -*-
"""阶段 2 · 数据预处理

把原始 CSV 变成可直接建模的三份中间件，后续所有阶段只读它们：
  02_panel.parquet     完整网格（日期 × 门店 × 品类），含补 0 标记与停业标记
  02_calendar.parquet  日级外生表（油价、假日及其前后窗口）
  02_stores.parquet    门店静态属性
  02_split.json        训练 / 评估 / 预测三段的时间边界

口径见 out/01_EDA报告.md §八。本脚本不建模、不改口径。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, HORIZON, CLOSED_DAYS
import data as D
import metrics as M

import numpy as np
import pandas as pd

buf = []


def p(s=""):
    buf.append(s)
    print(s)


raw = D.load_all()
tr, te, st = raw["train"], raw["test"], raw["stores"]
oil, hd = raw["oil"], raw["holidays"]

p("# 02 数据预处理报告 · 门店销量时序预测")
p()
p("> 全部数字由 `02_数据预处理/02_数据预处理.py` 实测生成。产出 4 个中间件落到 `out/`。")
p()

# ------------------------------------------------------------------ 一、清洗
p("## 一、原始表清洗")
p()
n_raw = len(tr)
dup = int(tr.duplicated(subset=["date", "store_nbr", "family"]).sum())
tr2 = tr.copy()
tr2["date"] = pd.to_datetime(tr2["date"])

panel = D.build_panel(tr, st)
n_grid = len(panel)
n_fill = int(panel.is_filled.sum())
n_store, n_fam = tr.store_nbr.nunique(), tr.family.nunique()
n_day = (tr2.date.max() - tr2.date.min()).days + 1

p(M.md(pd.DataFrame([
    {"环节": "原始 train 行数", "行数": f"{n_raw:,}", "说明": "CSV 原样"},
    {"环节": "重复键（date+store+family）", "行数": str(dup), "说明": "本版无重复，聚合逻辑仍保留作护栏"},
    {"环节": "完整网格", "行数": f"{n_grid:,}", "说明": f"{n_day} 天 × {n_store} 店 × {n_fam} 品类"},
    {"环节": "补 0 行（is_filled=1）", "行数": f"{n_fill:,}", "说明": f"占网格 {n_fill / n_grid:.2%}，全部来自 4 个停业日"},
    {"环节": "停业日标记（is_closed=1）", "行数": f"{int(panel.is_closed.sum()):,}", "说明": f"{len(CLOSED_DAYS)} 天 × {n_store * n_fam} 序列"},
]), "{:,}"))
p()
assert n_grid == n_day * n_store * n_fam
assert n_fill == len(CLOSED_DAYS) * n_store * n_fam, "补 0 行数与停业日不匹配，需排查缺行是否还有其它来源"
p(f"**断言通过**：补 0 行数 = {len(CLOSED_DAYS)} 个停业日 × {n_store * n_fam} 序列，"
  "说明缺口**只**来自停业，不含其它原因的缺失。")
p()

# ------------------------------------------------------------------ 二、促销缺失
p("## 二、促销字段缺失检验")
p()
chk = D.promo_nan_check(tr)
p(M.md(chk, "{:,.4f}"))
p()
n_nan = int(tr.onpromotion.isna().sum())
p(f"- `onpromotion` 缺失 **{n_nan}** 个 → {'无需填充' if n_nan == 0 else '需按 §三规则填充'}")
p(f"- 网格中因补 0 产生的促销位（is_filled=1）按 0 处理，共 {n_fill:,} 行；当日是否真在促已不可知，属数据缺陷。")
p()

# ------------------------------------------------------------------ 三、外生表
p("## 三、外生表日化")
p()
oil_d = D.oil_daily(oil)
hday = D.holiday_daily(hd)
spill = D.holiday_spill(hday, lead=1, lag=1)
cal = (oil_d[["date", "oil", "oil_filled"]]
       .merge(hday[["date", "is_holiday", "n_holiday", "h_locale", "h_type"]], on="date", how="left")
       .merge(spill[["date", "holiday_lead1", "holiday_lag1"]], on="date", how="left"))
cal["is_holiday"] = cal["is_holiday"].fillna(0).astype(int)
cal["n_holiday"] = cal["n_holiday"].fillna(0).astype(int)
for c in ("holiday_lead1", "holiday_lag1"):
    cal[c] = cal[c].fillna(0).astype(int)

_nan_in_tab = int(oil.dcoilwtico.isna().sum())
_n_day_gap = len(cal) - len(oil)
p(M.md(pd.DataFrame([
    {"项": "油价序列天数（补全后）", "值": f"{len(cal):,}", "说明": f"{cal.date.min().date()} ~ {cal.date.max().date()}"},
    {"项": "原始表内 NaN", "值": f"{_nan_in_tab}", "说明": "有行无值"},
    {"项": "原始表缺日期", "值": f"{_n_day_gap}", "说明": "周末与假日不报油价（只记交易日）"},
    {"项": "需前向填充合计", "值": f"{int(cal.oil_filled.sum())}", "说明": f"占 {cal.oil_filled.mean():.2%}"},
    {"项": "假日天数（去重后）", "值": f"{int(cal.is_holiday.sum())}", "说明": f"占 {cal.is_holiday.mean():.1%}"},
    {"项": "假日前后窗口列", "值": "2", "说明": "holiday_lead1 / holiday_lag1，对应促销与客流的位移"},
]), "{:,}"))
p()
_n_fill_total = int(cal.oil_filled.sum())
p(f"> 油价缺失要分两种：表内 NaN {_nan_in_tab} 个 + 表内根本没有的日期 {_n_day_gap} 天（原油只在交易日报价），"
  f"合计 {_n_fill_total} 天需前向填充。**只报其中一个数会造成前后对不上**"
  f"（01 报告只报表内 NaN {_nan_in_tab}、本报告报合计 {_n_fill_total}）。")
_moved = int(hd.transferred.sum())
p(f"- 假日表 {len(hd)} 行，其中 transferred=True 的 {_moved} 行表示假期被移走：该日按普通日处理，"
  "真正的庆祝日记录在 type == 'Transfer' 那一行。压缩到日级后剩 "
  f"{int(cal.is_holiday.sum())} 个假日。")
p(f"- 油价覆盖 {cal.date.min().date()} ~ {cal.date.max().date()}，**覆盖到预测期** → 可作特征；"
  f"缺 {int(cal.oil_filled.sum())} 天按前向填充，并保留 `oil_filled` 标记供误差分析。")
p()

# ------------------------------------------------------------------ 四、切分
p("## 四、时间切分：训练 / 评估 / 预测")
p()
dates = pd.date_range(tr2.date.min(), tr2.date.max(), freq="D")
T = dates[-HORIZON - 1]
ev_start, ev_end = dates[-HORIZON], dates[-1]
te_start, te_end = te.date.min(), te.date.max()

p(M.md(pd.DataFrame([
    {"段": "训练可用期", "起": str(dates[0].date()), "止": str(T.date()), "天数": f"{len(dates) - HORIZON}",
     "用途": "构造训练样本（起点 ≤ T-16）"},
    {"段": "评估窗（holdout）", "起": str(ev_start.date()), "止": str(ev_end.date()), "天数": str(HORIZON),
     "用途": "全部模型对比与调优的评测量尺"},
    {"段": "预测期（test）", "起": str(te_start.date()), "止": str(te_end.date()), "天数": str(te.date.nunique()),
     "用途": "无标签，仅用于最终出数；不参与任何评估"},
]), "{:,}"))
p()
p(f"**为什么要自造 holdout**：test 段（{te_start.date()} ~ {te_end.date()}）只有特征没有 `sales`，"
  "无法算任何指标。因此把 train 末尾 16 天留出作评估窗，长度与 test 完全一致（HORIZON = 16），"
  "保证「评估时一天不多、一天不少」，与线上提交口径一致。")
p()
p(f"**边界纪律**：预测起点 T = **{T.date()}**，此后 16 天为评估窗。"
  "所有特征只允许使用 ≤ T 的信息；训练起点最大为 T-16，其 16 天窗口全部落在 T 之前 → 训练与评估严格不相交。")
p()

# ------------------------------------------------------------------ 五、落盘
p("## 五、产出中间件")
p()
st_out = st[["store_nbr", "city", "state", "type", "cluster"]].copy()
panel_out = panel[["date", "store_nbr", "family", "sales", "onpromotion",
                   "is_filled", "is_closed"]].copy()
for c, dt in [("store_nbr", "int16"), ("sales", "float64"), ("onpromotion", "int16"),
              ("is_filled", "int8"), ("is_closed", "int8")]:
    panel_out[c] = panel_out[c].astype(dt)

panel_out.to_parquet(OUT / "02_panel.parquet", index=False)
cal.to_parquet(OUT / "02_calendar.parquet", index=False)
st_out.to_parquet(OUT / "02_stores.parquet", index=False)
split = {"T": str(T.date()), "ev_start": str(ev_start.date()), "ev_end": str(ev_end.date()),
         "test_start": str(te_start.date()), "test_end": str(te_end.date()),
         "horizon": HORIZON, "n_seq": n_store * n_fam,
         "n_days": len(dates), "n_rows": len(panel_out)}
(OUT / "02_split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")

for f, desc in [("02_panel.parquet", f"{len(panel_out):,} 行 × {panel_out.shape[1]} 列"),
                ("02_calendar.parquet", f"{len(cal):,} 行 × {cal.shape[1]} 列"),
                ("02_stores.parquet", f"{len(st_out)} 行"),
                ("02_split.json", f"T={T.date()}，评估 {ev_start.date()}~{ev_end.date()}")]:
    p(f"- `{f}` —— {desc}")
p()
p("> 依赖关系：`03_特征工程` 起全部改为读上述中间件，不再直接解析 CSV；"
  "任一预处理口径变更只需重跑本脚本，下游自动跟随。")
p()

(OUT / "02_数据预处理报告.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
print(f"\n[OK] {OUT / '02_数据预处理报告.md'}")
