# -*- coding: utf-8 -*-
"""线上 AutoML Studio 驱动：上传 → 轮询监控 → 归档产物。

用法示例：
  python 10_run_online.py --csv train/train_mobile24.csv --tag run2_noblend \
      --mode balanced --seed 42 --no-blend
"""
import argparse
import json
import pathlib
import sys
import time

import requests

BASE = "https://automl-studio.app.workbuddy.host"
SHARE = "QUV4ZX3EPN"
HERE = pathlib.Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)


def session() -> requests.Session:
    s = requests.Session()
    r = s.get(f"{BASE}/?sharecode={SHARE}", timeout=30)
    r.raise_for_status()
    return s


def upload(s: requests.Session, csv: pathlib.Path) -> dict:
    with open(csv, "rb") as f:
        r = s.post(f"{BASE}/api/upload", files={"files": (csv.name, f, "text/csv")}, timeout=180)
    r.raise_for_status()
    return r.json()


def wait_profile(s: requests.Session, job: str, timeout=120) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        d = s.get(f"{BASE}/api/profile/{job}", timeout=30).json()
        if d.get("ready"):
            return d["profile"]
        time.sleep(1.5)
    return {}


def wait_run(s: requests.Session, job: str, timeout=900, verbose=True) -> dict:
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        d = s.get(f"{BASE}/api/status/{job}", timeout=30).json()
        cur = (d.get("state"), d.get("stage"), d.get("progress"))
        if verbose and cur != last:
            print(f"   [{time.time()-t0:5.1f}s] {cur[0]} | {cur[1]} | {cur[2]}%", flush=True)
            last = cur
        if d.get("state") in ("done", "failed"):
            d["_wall"] = round(time.time() - t0, 1)
            return d
        time.sleep(2)
    return {"state": "timeout", "_wall": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", default="balanced")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target", default="label")
    ap.add_argument("--no-blend", action="store_true")
    ap.add_argument("--drop-pattern", default=None)
    ap.add_argument("--reuse-job", default=None, help="复用已上传任务，只跑新一轮")
    args = ap.parse_args()

    s = session()
    if args.reuse_job:
        job = args.reuse_job
        print(f"[reuse] job={job}")
    else:
        up = upload(s, pathlib.Path(args.csv))
        job = up["job_id"]
        print(f"[upload] job={job} files={up['files']} unpack={up.get('unpack')}")
        prof = wait_profile(s, job)
        if prof:
            sm = prof.get("summary") or {}
            print(f"[profile] verdict={sm.get('verdict')} rows={sm.get('total_rows')} "
                  f"cols={sm.get('total_cols')} findings={len(prof.get('findings') or [])}")
            (ART / f"{args.tag}_profile.json").write_text(
                json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {"job_id": job, "mode": args.mode, "seed": args.seed, "target": args.target}
    if args.no_blend:
        payload["no_blend"] = True
    if args.drop_pattern:
        payload["drop_pattern"] = args.drop_pattern
    r = s.post(f"{BASE}/api/run", json=payload, timeout=60)
    print(f"[run] {r.status_code} {r.text[:120]}")
    r.raise_for_status()

    st = wait_run(s, job)
    print(f"[state] {st.get('state')} wall={st.get('_wall')}s exit={st.get('exit_code')} "
          f"err={st.get('error')}")

    res = s.get(f"{BASE}/api/result/{job}", timeout=60).json()
    (ART / f"{args.tag}_result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, ep in (("report.md", "report"), ("server.log", "log")):
        rr = s.get(f"{BASE}/api/{ep}/{job}", timeout=60)
        if rr.status_code == 200:
            (ART / f"{args.tag}_{name}").write_text(rr.text, encoding="utf-8")

    m = res.get("metrics") or {}
    print(f"[final] model={m.get('final_model')}")
    for c in sorted(m.get("leaderboard") or [], key=lambda x: x.get("rank") or 99):
        met = c.get("metrics") or {}
        print(f"   {c.get('rank')}. {c.get('model'):10s} auc={met.get('roc_auc')} "
              f"acc={met.get('accuracy')} f1={met.get('f1_macro')}")
    bl = m.get("blend")
    if bl:
        print(f"[blend] {bl.get('names')} w={bl.get('weights')} score={bl.get('score')} adopted={bl.get('adopted')}")
    if res.get("sanity"):
        print("[sanity]")
        for f in res["sanity"]:
            print(f"   [{f.get('severity')}] {f.get('title')} :: {str(f.get('detail'))[:160]}")
    else:
        print("[sanity] 无发现")
    print(f"[artifacts] {ART}/{args.tag}_*")


if __name__ == "__main__":
    sys.exit(main())
