# -*- coding: utf-8 -*-
"""v1.7 线上复验：上传运营商数据 → 建模 → 采阶段流 → 拉报告/日志。"""
import json, time, sys, pathlib
import requests

HERE = pathlib.Path(__file__).resolve().parent
BASE = "https://automl-studio.app.workbuddy.host"
SHARE = "QUV4ZX3EPN"
CSV = HERE / "train" / "train_mobile24.csv"
OUT = HERE / "artifacts"
OUT.mkdir(parents=True, exist_ok=True)

s = requests.Session()
r = s.get(f"{BASE}/?sharecode={SHARE}", timeout=30)
print("gate:", r.status_code, "cookies:", list(s.cookies.keys()))

with open(CSV, "rb") as f:
    r = s.post(f"{BASE}/api/upload", files={"files": (CSV.name, f, "text/csv")}, timeout=180)
print("upload:", r.status_code, r.text[:300])
up = r.json()
job = up["job_id"]

r = s.post(f"{BASE}/api/run", json={"job_id": job, "mode": "balanced", "seed": 42}, timeout=60)
print("run:", r.status_code, r.text[:300])

t0 = time.time()
last = None
seq = []
regress = []
maxp = 0
early_auto = None
while time.time() - t0 < 420:
    st = s.get(f"{BASE}/api/status/{job}", timeout=30).json()
    cur = (st.get("stage"), st.get("progress"), st.get("state"))
    p = st.get("progress") or 0
    if p < maxp - 0.01:
        regress.append((round(time.time()-t0,1), cur))
    maxp = max(maxp, p)
    if cur != last:
        seq.append((round(time.time()-t0,1), cur))
        last = cur
    if early_auto is None and (st.get("stage") or "").lower().startswith("autogluon") and p < 60:
        early_auto = (round(time.time()-t0,1), cur)
    if st.get("state") in ("done", "failed"):
        print("final:", json.dumps(st, ensure_ascii=False)[:400])
        break
    time.sleep(1.2)

print("\n=== 阶段序列（时间, stage/progress/state）===")
for x in seq:
    print(x)
print("进度回退次数:", len(regress), regress[:3])
print("早期 AutoGluon 误标:", early_auto)

rep = s.get(f"{BASE}/api/report/{job}", timeout=60)
(OUT / "v17_verify_report.md").write_text(rep.text, encoding="utf-8")
log = s.get(f"{BASE}/api/log/{job}", timeout=60)
(OUT / "v17_verify_server.log").write_text(log.text, encoding="utf-8")
print("\nreport bytes:", len(rep.text), "log bytes:", len(log.text))
print("job:", job)
