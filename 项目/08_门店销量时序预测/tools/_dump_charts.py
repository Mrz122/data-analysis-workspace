# -*- coding: utf-8 -*-
"""临时诊断 2：打印旧卡片的坐标轴与 series 骨架"""
import json, re, sys, io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARD_DIR = ROOT / "12_交互可视化"

for arg in sys.argv[1:]:
    prefix = "p8s" + arg.replace("s", "")
    f = sorted(CARD_DIR.glob(prefix + "*.html"))[0]
    s = io.open(f, encoding="utf-8").read()
    m = re.search(r"var chartOption = (\{.*?\});\s*</script>", s, re.S)
    o = json.loads(m.group(1))
    print("=" * 60)
    print(prefix, f.name)
    for k in ("xAxis", "yAxis", "grid", "legend", "title"):
        if k in o:
            v = o[k]
            if isinstance(v, list):
                v = [{kk: (vv if kk != "data" else f"<{len(vv)} items> {vv[:4]}") for kk, vv in d.items()} for d in v]
            else:
                v = {kk: (vv if kk != "data" else f"<{len(vv)} items> {vv[:4]}") for kk, vv in v.items()}
            print(f"  {k}: {json.dumps(v, ensure_ascii=False)[:600]}")
    for i, se in enumerate(o.get("series", [])):
        d = se.get("data") or []
        vals = [x.get("value") if isinstance(x, dict) else x for x in d]
        print(f"  series{i} name={se.get('name')} type={se.get('type')} n={len(d)} vals={vals[:8]}")
