# -*- coding: utf-8 -*-
"""S2c 漏斗口径与 RF 活跃分层（不含 M）。

- 漏斗：offline 领券 → 有核销记录 → 15 日内核销；online Action 仅作事件构成（非用户级串联漏斗）。
- RF：以 2016-05-20 为截止日，用 1/1–5/20 的消费历史计算 R（距最近消费天数）与 F（消费天数），
  在验证窗 5/21–6/15 的领券行上观察核销率；无 M（无金额字段），不称 RFM。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT  # noqa: E402
from data import load_offline, build_coupon_base  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
off = load_offline()
cp = build_coupon_base(off)
biz = json.load(open(OUT / "02_业务分析.json", encoding="utf-8"))

# ---------- 1. offline 漏斗 ----------
issued = int(len(cp))
has_date = int(cp["Date"].notna().sum())
redeemed_15d = int(cp["label"].sum())
out_window = int(cp["out_of_window"].sum())
funnel_steps = [
    {"步骤": "领券", "口径": "offline 中 Coupon_id 非空的领券行", "rows": issued,
     "占领券比例": 1.0, "相对上一步转化率": None},
    {"步骤": "有核销记录", "口径": "Date 非空（任意时间消费）", "rows": has_date,
     "占领券比例": round(has_date / issued, 4), "相对上一步转化率": round(has_date / issued, 4)},
    {"步骤": "15日内核销", "口径": "0 <= Date - Date_received <= 15", "rows": redeemed_15d,
     "占领券比例": round(redeemed_15d / issued, 4), "相对上一步转化率": round(redeemed_15d / has_date, 4)},
]
funnel_offline = {
    "steps": funnel_steps,
    "out_of_window": {"rows": out_window, "share_of_issued": round(out_window / issued, 4)},
    "note": "窗外核销（gap>15）计负例，不计入「15日内核销」；领券止于 6/15、消费止于 6/30，窗口完整无截断。",
}

# ---------- 2. online Action 事件构成（背景，不是严格漏斗） ----------
on = biz["online"]
action_map = {"0": "浏览/点击", "1": "购买", "2": "领券"}
counts = {k: int(v) for k, v in on["action_rows"].items()}
on_total = int(sum(counts.values()))
online_events = [
    {"Action": k, "行为": action_map.get(k, k), "events": v,
     "share": round(v / on_total, 4)}
    for k, v in sorted(counts.items(), key=lambda x: int(x[0]))
]
online_composition = {
    "rows_total": int(on["rows"]),
    "events": online_events,
    "ratios_vs_browse": {
        "购买_相对_浏览": round(counts.get("1", 0) / counts.get("0", 1), 4),
        "领券_相对_浏览": round(counts.get("2", 0) / counts.get("0", 1), 4),
    },
    "coupon_fixed_rows": int(on["coupon_fixed_rows"]),
    "note": "online 表无 session/无用户级路径串联，且以事件计数呈现；只能说明行为构成，不能当作严格的浏览→购买→领券用户漏斗。",
}

# ---------- 3. RF 活跃分层（不含 M） ----------
CUTOFF = 20160520
VALID_START, VALID_END = 20160521, 20160615
cutoff_dt = pd.Timestamp("2016-05-20")
consume = off[off["Date"].notna() & (off["Date"] <= CUTOFF)].copy()
consume["consume_dt"] = pd.to_datetime(consume["Date"].astype("int64").astype(str), format="%Y%m%d")
rf = consume.groupby("User_id").agg(last_dt=("consume_dt", "max"),
                                    F=("consume_dt", "nunique")).reset_index()
rf["R"] = (cutoff_dt - rf["last_dt"]).dt.days.astype("int64")

valid = cp[(cp["Date_received"] >= VALID_START) & (cp["Date_received"] <= VALID_END)].copy()
valid = valid.merge(rf[["User_id", "R", "F"]], on="User_id", how="left")
valid["F"] = valid["F"].fillna(0).astype("int64")
valid["R"] = valid["R"].fillna(-1).astype("int64")
valid_rows = int(len(valid))
valid_pos = int(valid["label"].sum())
valid_rate = float(valid["label"].mean())


def seg_label(r, f):
    if f == 0:
        return "无消费记录"
    if r <= 30 and f >= 5:
        return "高频近期（R≤30天，F≥5天）"
    if r <= 30:
        return "近期低频（R≤30天，F1–4天）"
    if r <= 90:
        return "中期沉默（31–90天）"
    return "长期沉默（>90天）"


valid["rf_segment"] = [seg_label(int(r), int(f)) for r, f in zip(valid["R"], valid["F"])]
seg_order = ["高频近期（R≤30天，F≥5天）", "近期低频（R≤30天，F1–4天）",
             "中期沉默（31–90天）", "长期沉默（>90天）", "无消费记录"]
segments = []
for name in seg_order:
    sub = valid[valid["rf_segment"] == name]
    rate = float(sub["label"].mean()) if len(sub) else None
    segments.append({
        "分层": name,
        "rows": int(len(sub)),
        "row_share": round(len(sub) / valid_rows, 4),
        "positives": int(sub["label"].sum()),
        "positive_share": round(float(sub["label"].sum() / valid_pos), 4),
        "rate": round(rate, 4) if rate is not None else None,
        "lift_vs_valid": round(rate / valid_rate, 2) if rate is not None else None,
    })

r_bucket = pd.cut(valid["R"], bins=[-2, -1, 7, 30, 90, 1e9],
                  labels=["无消费", "≤7天", "8-30天", "31-90天", ">90天"])
r_tab = []
for name in ["无消费", "≤7天", "8-30天", "31-90天", ">90天"]:
    sub = valid[r_bucket == name]
    rate = float(sub["label"].mean()) if len(sub) else None
    r_tab.append({
        "R": name, "rows": int(len(sub)), "row_share": round(len(sub) / valid_rows, 4),
        "rate": round(rate, 4) if rate is not None else None,
        "lift_vs_valid": round(rate / valid_rate, 2) if rate is not None else None,
    })

f_bucket = pd.cut(valid["F"], bins=[-1, 0, 1, 4, 9, 1e9],
                  labels=["0天", "1天", "2-4天", "5-9天", "≥10天"])
f_tab = []
for name in ["0天", "1天", "2-4天", "5-9天", "≥10天"]:
    sub = valid[f_bucket == name]
    rate = float(sub["label"].mean()) if len(sub) else None
    f_tab.append({
        "F": name, "rows": int(len(sub)), "row_share": round(len(sub) / valid_rows, 4),
        "rate": round(rate, 4) if rate is not None else None,
        "lift_vs_valid": round(rate / valid_rate, 2) if rate is not None else None,
    })

# 供图表/BI 导出验证窗明细
valid[["User_id", "Merchant_id", "Coupon_id", "Date_received", "label", "R", "F", "rf_segment"]].to_csv(
    OUT / "data" / "valid_rf_segments.csv", index=False, encoding="utf-8-sig"
)

rep = {
    "funnel_offline": funnel_offline,
    "online_action_composition": online_composition,
    "rf_segmentation": {
        "cutoff_date": CUTOFF,
        "observation_window": "20160101-20160520",
        "valid_window": f"{VALID_START}-{VALID_END}",
        "valid_rows": valid_rows,
        "valid_positives": valid_pos,
        "valid_rate": round(valid_rate, 4),
        "segments": segments,
        "r_buckets": r_tab,
        "f_buckets": f_tab,
        "notes": [
            "只做 RF 不做 M：数据无订单金额/GMV/毛利，无法计算 Monetary，不称 RFM。",
            "R = 截止日 2016-05-20 减最近一次消费日（天）；F = 2016-01-01~05-20 内去重消费日数（含领券核销与普通消费行，Date 非空）。",
            "所有 RF 均来自验证窗前（≤05-20），在验证窗（05-21~06-15）领券行上评估，不存在未来信息泄漏；分层仅作描述/分层投放参考，lift 为预测性关联而非因果。",
        ],
    },
}

save_json(rep, OUT / "09_漏斗与RF分层.json")
print("saved 09_漏斗与RF分层.json in %.1fs" % (time.time() - t0))
print("funnel", [(s["步骤"], s["rows"], s["相对上一步转化率"]) for s in funnel_steps])
print("online", [(e["行为"], e["events"], e["share"]) for e in online_events])
print("rf valid", valid_rows, valid_pos, round(valid_rate, 4))
for s in segments:
    print(" ", s["分层"], s["rows"], s["rate"], s["lift_vs_valid"])
