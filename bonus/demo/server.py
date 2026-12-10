"""SenseTrack demo dashboard: a local web app for the live demo and the screen recording.

    $env:VERCEL_TOKEN = "<token>"      # needed only for the model OFF/ON buttons (failure test)
    python bonus/demo/server.py         # then open http://127.0.0.1:8765

The server runs on your machine only (127.0.0.1). It calls the deployed gateway with the API keys in
bonus/vercel/secrets.local.json, generates the live traffic, and switches the model off/on by
running deploy_vercel.py. Keys and the token never reach the browser.
"""
import csv, json, os, random, subprocess, sys, threading, time, webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "loadtest" / "results"
sec = json.loads((ROOT / "vercel" / "secrets.local.json").read_text())
GATEWAY, KEY, LOADKEY = sec["GATEWAY_URL"].rstrip("/"), sec["API_KEYS"][0], sec["LOADTEST_KEYS"][0]
MODELS = [u.rstrip("/") for u in sec["MODEL_URLS"]]
PORT = int(os.getenv("PORT", "8765"))

TEXTS = [
    ("motiv", "Konstnären valde ett ovanligt motiv för sin nya tavla."),
    ("motiv", "Polisen undersöker vilket motiv gärningsmannen kan ha haft."),
    ("grepp", "Hon tog ett nytt grepp om problemet och löste det snabbt."),
    ("grepp", "Klätterlärare visade hur man håller ett säkert grepp om repet."),
    ("ström", "En stark ström drog båten mot klipporna."),
    ("ström", "Under stormen försvann all ström i hela kvarteret."),
]

# ------------------------------------------------------------------ live traffic generator
lock = threading.Lock()
events = deque(maxlen=40000)            # (t, source, latency_ms)
traffic = {"running": False, "users": 0, "stop": threading.Event()}
marks = []                              # [{"t": epoch, "label": str}]
switch = {"state": "idle", "log": "", "target": None}


def one_request(session, item, key, nocache=True):
    headers = {"X-API-Key": key} if key else {}
    if nocache:
        headers["Cache-Control"] = "no-cache"
    t0 = time.time()
    r = session.post(f"{GATEWAY}/v1/predict", json={"items": [item]}, headers=headers, timeout=30)
    return r, 1000 * (time.time() - t0)


def worker(stop):
    s = requests.Session()
    while not stop.is_set():
        word, text = random.choice(TEXTS)
        text = f"({random.randint(1, 10 ** 9)}) {text}"
        i = text.index(word)
        try:
            r, ms = one_request(s, {"word": word, "text": text, "start": i, "end": i + len(word)}, LOADKEY)
            src = r.json()["results"][0]["source"] if r.status_code == 200 else "error"
        except Exception:
            src, ms = "error", 30000.0
        with lock:
            events.append((time.time(), src, ms))
        stop.wait(0.5)


def start_traffic(users):
    stop_traffic()
    stop = threading.Event()
    traffic.update(running=True, users=users, stop=stop)
    for _ in range(users):
        threading.Thread(target=worker, args=(stop,), daemon=True).start()
    marks.append({"t": time.time(), "label": f"traffic start ({users} users)"})


def stop_traffic():
    traffic["stop"].set()
    if traffic["running"]:
        marks.append({"t": time.time(), "label": "traffic stop"})
    traffic.update(running=False, users=0)


def series(window=120):
    now = time.time()
    t_end = int(now) - 1                # last complete second
    t0 = t_end - window + 1
    b = {t: {"model": 0, "cache": 0, "fallback": 0, "error": 0, "lat": []} for t in range(t0, t_end + 1)}
    with lock:
        ev = [e for e in events if e[0] >= t0]
    for t, src, ms in ev:
        k = int(t)
        if k in b:
            b[k][src if src in ("model", "cache", "fallback") else "error"] += 1
            b[k]["lat"].append(ms)
    out = []
    for t in range(t0, t_end + 1):
        d = b[t]
        lat = sorted(d.pop("lat"))
        d["t"] = t
        d["mean_ms"] = round(sum(lat) / len(lat), 1) if lat else None
        out.append(d)
    last = [e for e in ev if e[0] >= now - 10]
    lats = sorted(e[2] for e in last)
    n = len(last)
    kpi = {
        "rps": round(n / 10, 1),
        "model_share": round(sum(e[1] == "model" for e in last) / n, 3) if n else None,
        "fallback_share": round(sum(e[1] == "fallback" for e in last) / n, 3) if n else None,
        "p95_ms": round(lats[int(0.95 * (n - 1))]) if n else None,
    }
    with lock:
        allev = list(events)
    totals = {"requests": len(allev), "errors": sum(e[1] == "error" for e in allev),
              "fallback": sum(e[1] == "fallback" for e in allev), "model": sum(e[1] == "model" for e in allev)}
    return {"now": now, "series": out, "kpi": kpi, "totals": totals, "running": traffic["running"],
            "users": traffic["users"], "marks": [m for m in marks if m["t"] >= t0], "switch": switch}


# ------------------------------------------------------------------ model off/on (redeploy)
def run_switch(on):
    if not os.getenv("VERCEL_TOKEN"):
        switch.update(state="error", log="VERCEL_TOKEN is not set in the terminal that started server.py")
        return
    switch.update(state="switching_on" if on else "switching_off", log="redeploying both model services ...",
                  target="on" if on else "off")
    marks.append({"t": time.time(), "label": "model ON requested" if on else "model OFF requested"})
    r = subprocess.run([sys.executable, str(ROOT / "vercel" / "deploy_vercel.py"), "model", "--on" if on else "--off"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    ok = r.returncode == 0
    marks.append({"t": time.time(), "label": ("model ON live" if on else "model OFF live") if ok else "switch failed"})
    switch.update(state=("on" if on else "off") if ok else "error", log=(r.stdout + r.stderr)[-400:])


# ------------------------------------------------------------------ status and results
def health():
    out = {"gateway": None, "models": []}
    try:
        r = requests.get(f"{GATEWAY}/health", timeout=8)
        out["gateway"] = {"status": r.status_code, "body": r.json()}
    except Exception as e:
        out["gateway"] = {"status": 0, "error": type(e).__name__}
    for u in MODELS:
        try:
            r = requests.get(f"{u}/health", timeout=8)
            out["models"].append({"url": u, "status": r.status_code})
        except Exception as e:
            out["models"].append({"url": u, "status": 0, "error": type(e).__name__})
    return out


def results():
    out = {"step": None, "failure": None, "images": []}
    step_dirs = sorted(RESULTS.glob("step_*/step_summary.csv"))
    if step_dirs:
        best = max(step_dirs, key=lambda p: len(p.read_text().splitlines()))
        with best.open() as f:
            out["step"] = {"run": best.parent.name, "rows": list(csv.DictReader(f)),
                           "summary": json.loads((best.parent / "summary.json").read_text())}
    fails = sorted(RESULTS.glob("failure_*/summary.json"))
    if fails:
        out["failure"] = {"run": fails[-1].parent.name, "summary": json.loads(fails[-1].read_text())}
    for p in sorted(RESULTS.glob("*/*.png")):
        out["images"].append(f"/results/{p.parent.name}/{p.name}")
    return out


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/api/config":
            return self.send(200, {"gateway": GATEWAY, "models": MODELS, "token": bool(os.getenv("VERCEL_TOKEN")),
                                   "examples": [{"word": w, "text": t} for w, t in TEXTS]})
        if p == "/api/health":
            return self.send(200, health())
        if p == "/api/traffic":
            return self.send(200, series())
        if p == "/api/results":
            return self.send(200, results())
        if p.startswith("/results/"):
            parts = p.split("/")
            f = RESULTS / parts[2] / parts[3] if len(parts) == 4 else None
            if f and f.suffix == ".png" and f.resolve().is_relative_to(RESULTS.resolve()) and f.exists():
                return self.send(200, f.read_bytes(), "image/png")
        return self.send(404, {"error": "not found"})

    def do_POST(self):
        p = self.path
        if p == "/api/predict":
            b = self.body()
            word, text = b.get("word", ""), b.get("text", "")
            i = text.lower().find(word.lower())
            if not word or i < 0:
                return self.send(400, {"error": "the word does not occur in the sentence"})
            item = {"word": word, "text": text, "start": i, "end": i + len(word)}
            try:
                r, ms = one_request(requests, item, None if b.get("nokey") else KEY, nocache=False)
                try:
                    payload = r.json()
                except Exception:
                    payload = {"raw": r.text[:300]}
                return self.send(200, {"http": r.status_code, "client_ms": round(ms, 1), "response": payload,
                                       "source_header": r.headers.get("X-SenseTrack-Source"), "item": item})
            except Exception as e:
                return self.send(200, {"http": 0, "error": type(e).__name__})
        if p == "/api/traffic/start":
            start_traffic(int(self.body().get("users", 20)))
            return self.send(200, {"ok": True})
        if p == "/api/traffic/stop":
            stop_traffic()
            return self.send(200, {"ok": True})
        if p in ("/api/model/off", "/api/model/on"):
            if switch["state"].startswith("switching"):
                return self.send(409, {"error": "a switch is already running"})
            threading.Thread(target=run_switch, args=(p.endswith("/on"),), daemon=True).start()
            return self.send(200, {"ok": True})
        return self.send(404, {"error": "not found"})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"SenseTrack demo dashboard: {url}   (Ctrl+C to stop)")
    if not os.getenv("VERCEL_TOKEN"):
        print('note: VERCEL_TOKEN is not set, so the model OFF/ON buttons will not work. Set it with quotes: $env:VERCEL_TOKEN = "vcp_..."')
    if os.getenv("NO_BROWSER") != "1":
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        stop_traffic()
