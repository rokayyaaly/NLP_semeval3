"""Check the deployed system end to end: health, one prediction, cache hit, a bulk job, and the model kill switch."""
import json, sys, time
from pathlib import Path

import requests

sec = json.loads(Path(__file__).with_name("secrets.local.json").read_text())
G, KEY, ADMIN = sec["GATEWAY_URL"], sec["API_KEYS"][0], sec["ADMIN_TOKEN"]
H = {"X-API-Key": KEY}
ITEM = {"word": "motiv", "text": "Konstnären valde ett ovanligt motiv för sin nya tavla.", "start": 30, "end": 35}

for _ in range(60):   # wait for the gateway to see healthy replicas
    h = requests.get(f"{G}/health", timeout=30).json()
    print("gateway health:", h)
    if h.get("healthy_replicas"):
        break
    time.sleep(10)

r = requests.post(f"{G}/v1/predict", json={"items": [ITEM]}, headers=H, timeout=60).json()
print("predict:", r)
r2 = requests.post(f"{G}/v1/predict", json={"items": [ITEM]}, headers=H, timeout=60).json()
print("again (should come from the cache):", r2["results"][0]["source"])

job = requests.post(f"{G}/v1/jobs", json={"items": [ITEM] * 50}, headers=H, timeout=60).json()
print("job submitted:", job)
for _ in range(30):
    st = requests.get(f"{G}/v1/jobs/{job['job_id']}", headers=H, timeout=60).json()
    if st["status"] == "done":
        print("job done:", {k: st[k] for k in ("items", "done", "fallback_items", "seconds")})
        break
    time.sleep(2)

if "--kill-test" in sys.argv:
    print("switching the model OFF:", requests.post(f"{G}/admin/model", json={"enabled": False}, headers={"X-Admin-Token": ADMIN}, timeout=60).json())
    time.sleep(8)
    ITEM2 = dict(ITEM, text=ITEM["text"] + " Igen.")
    print("predict while model is off:", requests.post(f"{G}/v1/predict", json={"items": [ITEM2]}, headers=H, timeout=60).json())
    print("switching the model ON:", requests.post(f"{G}/admin/model", json={"enabled": True}, headers={"X-Admin-Token": ADMIN}, timeout=60).json())
print("OK")
