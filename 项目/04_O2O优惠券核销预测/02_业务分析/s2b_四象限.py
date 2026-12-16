# -*- coding: utf-8 -*-
"""S2b 四象限分析：商户 / 券模板「发券规模 × 核销率」四象限。

阈值固定为业务可解释值：发券行数 >= 100 记为规模大；核销率 >= 全样本领券核销率（6.11%）记为高效率。
同时导出实体级明细到 out/data/ 供图表与 BI 使用；数字真值源为 out/08_四象限.json。
"""
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA  # noqa: E402
from data import load_offline, build_coupon_base  # noqa: E402
from util import save_json  # noqa: E402

t0 = time.time()
off = load_offline()
cp = build_coupon_base(off)
overall_rate = float(cp["label"].mean())
SCALE_ROWS = 100
total_rows = len(cp)
total_pos = int(cp["label"].sum())


def quadrant_table(df, key, out_csv):
    g = df.groupby(key).agg(rows=("label", "size"), positives=("label", "sum"),
                            rate=("label", "mean")).reset_index()
    g["is_large"] = g["rows"] >= SCALE_ROWS
    g["is_efficient"] = g["rate"] >= overall_rate
    name_map = {
        (True, True): "规模大·高效率",
        (True, False): "规模大·低效率",
        (False, True): "规模小·高效率",
        (False, False): "规模小·低效率",
    }
    g["quadrant"] = [name_map[(bool(a), bool(b))] for a, b in zip(g["is_large"], g["is_efficient"])]
    g.to_csv(DATA / out_csv, index=False, encoding="utf-8-sig")

    quads = []
    for (large, eff), sub in g.groupby(["is_large", "is_efficient"]):
        rows = int(sub["rows"].sum())
        pos = int(sub["positives"].sum())
        quads.append({
            "象限": name_map[(bool(large), bool(eff))],
            "规模大": bool(large),
            "高效率": bool(eff),
            "实体数": int(len(sub)),
            "发券行数": rows,
            "发券行占比": round(rows / total_rows, 4),
            "正例数": pos,
            "正例占比": round(pos / total_pos, 4),
            "行加权核销率": round(pos / rows, 4) if rows else None,
            "实体核销率简单平均": round(float(sub["rate"].mean()), 4),
        })
    quads.sort(key=lambda x: (-int(x["规模大"]), -int(x["高效率"])))

    small_eff = g[g["quadrant"] == "规模小·高效率"]
    small_n = int((g["rows"] < 10).sum())
    return {
        "n_entities": int(len(g)),
        "median_rows_per_entity": float(g["rows"].median()),
        "small_sample_entities_lt10": small_n,
        "small_sample_row_share": round(float(g.loc[g["rows"] < 10, "rows"].sum() / total_rows), 4),
        "small_eff_lt10_entities": int((small_eff["rows"] < 10).sum()),
        "small_eff_lt10_row_share_of_group": round(
            float(small_eff.loc[small_eff["rows"] < 10, "rows"].sum() / small_eff["rows"].sum()), 4
        ) if len(small_eff) else None,
        "quadrants": quads,
    }


rep = {
    "thresholds": {
        "scale_rows": SCALE_ROWS,
        "rate_threshold": round(overall_rate, 4),
        "scale_rule": "实体全周期发券行数 >= 100 记为规模大，否则规模小",
        "rate_rule": "实体全周期行加权核销率 >= 全样本领券核销率记为高效率，否则低效率",
    },
    "base": {
        "coupon_rows": total_rows,
        "positives": total_pos,
        "overall_rate": round(overall_rate, 4),
    },
    "merchant": quadrant_table(cp, "Merchant_id", "quadrant_merchant.csv"),
    "coupon_template": quadrant_table(cp, "Coupon_id", "quadrant_coupon_template.csv"),
}

rep["notes"] = [
    "规模与效率切分阈值取业务可解释值（100 行 / 全样本核销率 6.11%），非按分位数事后挑选；阈值变化会改变象限边界。",
    "规模小·高效率象限含大量小样本实体（发券 <10 行），核销率波动大，不能仅凭核销率直接排名或作为投放依据，需结合最小样本门槛或平滑后的后验核销率。",
    "商户数 5,599、券模板数 9,738 为「领券行」口径去重结果，少于 offline 全表（含普通消费行）的 8,415 商户。",
]

save_json(rep, OUT / "08_四象限.json")
print("saved 08_四象限.json in %.1fs" % (time.time() - t0))
for scope in ("merchant", "coupon_template"):
    print(scope, [(q["象限"], q["实体数"], q["发券行占比"], q["行加权核销率"], q["正例占比"])
                  for q in rep[scope]["quadrants"]])
