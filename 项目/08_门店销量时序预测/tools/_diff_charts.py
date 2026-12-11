# -*- coding: utf-8 -*-
"""临时诊断：打印指定卡片的旧 option 与新 builder 生成值的差异"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_p8_charts as B

PREFIX = {"01": "p8s01", "02": "p8s02"}


def old_opt(prefix):
    p = ROOT / "12_交互可视化" / f"{prefix}_*.html"
    f = list(ROOT.glob(f"12_交互可视化/{prefix}_*.html"))
    if not f:
        f = list(ROOT.glob(f"12_交互可视化/{prefix}*.html"))
    txt = f[0].read_text(encoding="utf-8")
    m = re.search(r"var chartOption\s*=\s*(\{.*?\});\s*\n", txt, re.S) or re.search(r"var chartOption\s*=\s*(\{.*\})\s*;", txt, re.S)
    return json.loads(m.group(1))


def brief(o):
    xa = o.get("xAxis") or {}
    if isinstance(xa, list):
        xa = xa[0]
    out = {"x": xa.get("data")}
    out["series"] = []
    for s in o.get("series", []):
        d = s.get("data", [])
        vals = []
        for it in d:
            vals.append(it.get("value") if isinstance(it, dict) else it)
        out["series"].append((s.get("name"), s.get("type"), vals))
    return out


for key in sys.argv[1:]:
    num = key.replace("s", "")
    prefix = f"p8s{num}"
    fn = getattr(B, f"s{num}")
    new = fn()
    old = old_opt(prefix)
    print("=" * 70)
    print(prefix, "OLD:")
    o = brief(old)
    print(" x:", o["x"])
    for n, t, v in o["series"]:
        print(f"  [{n}|{t}] {v}")
    print(prefix, "NEW:")
    print(" x:", new["x"])
    for s in new["series"]:
        print(f"  [{s.get('name')}|{s.get('type')}] {s['data']}")
