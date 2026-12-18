# -*- coding: utf-8 -*-
"""v1.7 真实数据验证：移动客户画像原始表（50,000×30，含 ID 列与连续目标）。

流程：上传 → 体检轮询 → 建模（可指定 target）→ 采阶段流 → 归档报告/日志/指标。
用法：
  python 08_线上建模/12_verify_mobile_raw.py            # 自动识别目标
  python 08_线上建模/12_verify_mobile_raw.py 信用分      # 指定目标列
"""
import json, sys, time, pathlib
import requests

BASE = "https://automl-studio.app.workbuddy.host"
SHARE = "QUV4ZX3EPN"
CSV = pathlib.Path(__file__).resolve().parents[1] / "data" / "mobile_fujian_train.csv"
ART = pathlib.Path(__file__).resolve().parents[1] / "_v17_verify"
ART.mkdir(parents=True, exist_ok=True)

target = sys.argv[1] if len(sys.argv) > 1 else None
tag = "raw_" + (target or "auto")

s = requests.Session()
r = s.get(f"{BASE}/?sharecode={SHARE}", timeout=30)
print("gate:", r.status_code)

with open(CSV, "rb") as f:
    r = s.post(f"{BASE}/api/upload", files={"files": (CSV.name, f, "text/csv")}, timeout=180)
print("upload:", r.status_code, r.text[:200])
job = r.json()["job_id"]

# 体检轮询（v1.1 起异步）
prof = {}
t0 = time.time()
while time.time() - t0 < 180:
    d = s.get(f"{BASE}/api/profile/{job}", timeout=30).json()
    if d.get("ready"):
        prof = d.get("profile") or {}
        break
    time.sleep(1.5)
sm = prof.get("summary") or {}
print(f"profile: verdict={sm.get('verdict')} rows={sm.get('total_rows')} cols={sm.get('total_cols')} "
      f"findings={len(prof.get('findings') or [])}")
(ART / f"{tag}_profile.json").write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")

payload = {"job_id": job, "mode": "balanced", "seed": 42}
if target:
    payload["target"] = target
r = s.post(f"{BASE}/api/run", json=payload, timeout=60)
print("run:", r.status_code, r.text[:200])
if r.status_code != 200:
    sys.exit(1)

seq, last, maxp, regress, early_auto = [], None, 0, [], None
t0 = time.time()
while time.time() - t0 < 420:
    st = s.get(f"{BASE}/api/status/{job}", timeout=30).json()
    cur = (st.get("stage"), st.get("progress"), st.get("state"))
    p = st.get("progress") or 0
    if p < maxp - 0.01:
        regress.append((round(time.time()-t0, 1), cur))
    maxp = max(maxp, p)
    if cur != last:
        seq.append((round(time.time()-t0, 1), cur)); last = cur
    if early_auto is None and (st.get("stage") or "").lower().startswith("autogluon") and p < 60:
        early_auto = (round(time.time()-t0, 1), cur)
    if st.get("state") in ("done", "failed"):
        print("final:", json.dumps({k: st.get(k) for k in ("state","stage","progress","error","exit_code")}, ensure_ascii=False))
        break
    time.sleep(1.2)

print("\n=== 阶段序列 ===")
for x in seq:
    print(x)
print("回退次数:", len(regress), regress[:3], "| 早期 AutoGluon:", early_auto)

res = s.get(f"{BASE}/api/result/{job}", timeout=60)
if res.status_code == 200:
    (ART / f"{tag}_result.json").write_text(json.dumps(res.json(), ensure_ascii=False, indent=2), encoding="utf-8")
    m = res.json().get("metrics") or {}
    print("\nfinal_model:", m.get("final_model"), "| target:", m.get("target"), "| task:", m.get("task"))
    for c in sorted(m.get("leaderboard") or [], key=lambda x: x.get("rank") or 99):
        print("  ", c.get("rank"), c.get("model"), c.get("metrics"))
    bl = m.get("blend")
    if bl:
        print("blend:", {k: bl.get(k) for k in ("names","weights","score","insample_score","holdout_best","adopted","score_kind")})
for name, ep in (("report.md", "report"), ("server.log", "log")):
    rr = s.get(f"{BASE}/api/{ep}/{job}", timeout=60)
    if rr.status_code == 200:
        (ART / f"{tag}_{name}").write_text(rr.text, encoding="utf-8")
print("job:", job, "| artifacts:", ART)
