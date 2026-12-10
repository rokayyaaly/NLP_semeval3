"""Live demo of SenseTrack for the screen recording (press Enter to advance each step).

    $env:VERCEL_TOKEN = "<token>"        # only needed for the failure step (switching the model off/on)
    python bonus/demo/demo.py            # press Enter to advance each step
    python bonus/demo/demo.py --auto     # runs every step by itself (best for recording)

Steps: 1 health of all services  2 a prediction (model) and the same one again (cache)  3 live traffic ticker
4 FAILURE TEST: model switched off on both deployments while traffic runs -> fallback answers, 0 errors
5 model switched back on -> model answers return  6 load-test results.
"""
import json, os, subprocess, sys, threading, time, random, webbrowser
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sec = json.loads((ROOT / "vercel" / "secrets.local.json").read_text())
G, KEY, LOADKEY = sec["GATEWAY_URL"], sec["API_KEYS"][0], sec["LOADTEST_KEYS"][0]
B, R, GRN, Y, C, X = "\033[1m", "\033[91m", "\033[92m", "\033[93m", "\033[96m", "\033[0m"
os.system("")  # enable ANSI colours on Windows terminals


AUTO = "--auto" in sys.argv
BROWSER = os.getenv("NO_BROWSER") != "1"


def step(title, pause=4):
    if AUTO:
        time.sleep(pause)
    else:
        input(f"\n{Y}--- press Enter: {title} ---{X}")
    print(f"\n{B}{C}=== {title} ==={X}")


def show(r):
    print(json.dumps(r, indent=2, ensure_ascii=False))


ITEM = {"word": "motiv", "text": "Konstnären valde ett ovanligt motiv för sin nya tavla.", "start": 30, "end": 35}

if not os.getenv("VERCEL_TOKEN"):
    print(f"{R}VERCEL_TOKEN is not set: the failure test (model off/on) will be skipped.{X}")
    print('Set it first, with quotes:  $env:VERCEL_TOKEN = "vcp_..."')
print(f"{B}SenseTrack live demo{X}  gateway: {G}")
print("models:", ", ".join(sec["MODEL_URLS"]))

step("1. Health of the gateway and both model deployments (Frankfurt + Washington)")
show(requests.get(f"{G}/health", timeout=30).json())

step("2. A prediction through the gateway")
show(requests.post(f"{G}/v1/predict", json={"items": [ITEM]}, headers={"X-API-Key": KEY}, timeout=30).json())
step("2b. The same request again -> served from the cache")
show(requests.post(f"{G}/v1/predict", json={"items": [ITEM]}, headers={"X-API-Key": KEY}, timeout=30).json())
step("2c. Security: a request without an API key is rejected")
r = requests.post(f"{G}/v1/predict", json={"items": [ITEM]}, timeout=30)
print("HTTP", r.status_code, r.text)

# ---------------------------------------------------------------- live traffic ticker
stats, lock, running = Counter(), threading.Lock(), threading.Event()


def worker():
    s = requests.Session()
    while running.is_set():
        it = dict(ITEM, text=f"({random.randint(1, 10**9)}) " + ITEM["text"])
        it["start"], it["end"] = it["text"].index("motiv"), it["text"].index("motiv") + 5
        t0 = time.time()
        try:
            r = s.post(f"{G}/v1/predict", json={"items": [it]}, headers={"X-API-Key": LOADKEY, "Cache-Control": "no-cache"}, timeout=30)
            key = r.json()["results"][0]["source"] if r.status_code == 200 else f"HTTP {r.status_code}"
        except Exception as e:
            key = "error " + type(e).__name__
        with lock:
            stats[key] += 1; stats["_lat"] += time.time() - t0
        time.sleep(0.5)


def ticker(stop):
    while not stop.is_set():
        time.sleep(3)
        with lock:
            snap = dict(stats); stats.clear()
        n = sum(v for k, v in snap.items() if k != "_lat")
        if not n:
            continue
        errs = sum(v for k, v in snap.items() if k not in ("model", "cache", "fallback", "_lat"))
        fb = snap.get("fallback", 0)
        colour = R if fb else GRN
        print(f"  {time.strftime('%H:%M:%S')}  {n / 3:5.1f} req/s | model {snap.get('model', 0):3d} | "
              f"{colour}fallback {fb:3d}{X} | errors {R if errs else GRN}{errs}{X} | mean latency {1000 * snap['_lat'] / n:5.0f} ms")


step("3. Start live traffic: 20 simulated users (ticker every 3 s)")
running.set()
for _ in range(20):
    threading.Thread(target=worker, daemon=True).start()
stop_tick = threading.Event()
threading.Thread(target=ticker, args=(stop_tick,), daemon=True).start()
print("Open the status page too:", G)
if BROWSER:
    webbrowser.open(G)

deploy = [sys.executable, str(ROOT / "vercel" / "deploy_vercel.py"), "model"]
step("4. FAILURE TEST: switch the model OFF on both deployments (redeploy with MODEL_ENABLED=0, ~1 min)", pause=20)
if not os.getenv("VERCEL_TOKEN"):
    print(f"{R}VERCEL_TOKEN is not set: cannot switch the model off.{X}")
else:
    subprocess.run(deploy + ["--off"])
    print(f"{R}{B}Models are OFF. Watch: fallback answers replace model answers, errors stay 0; status page shows DOWN.{X}")
    print("(the redeploy goes live within ~30 s)")

step("5. Switch the model back ON", pause=45)
if os.getenv("VERCEL_TOKEN"):
    subprocess.run(deploy + ["--on"])
    print(f"{GRN}{B}Models are ON. Within ~30 s (redeploy + circuit-breaker cool-down) answers come from the model again.{X}")

step("6. Stop traffic and show the load-test results", pause=50)
running.clear(); stop_tick.set()
res = sorted((ROOT / "loadtest" / "results").glob("*/*.png"))
for p in res:
    print("opening", p.relative_to(ROOT))
    if BROWSER:
        webbrowser.open(p.as_uri())
print(f"\n{B}Demo finished.{X} After the presentation: python bonus/vercel/deploy_vercel.py teardown")
