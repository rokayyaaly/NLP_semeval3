"""SenseTrack API gateway.

Front door of the system. Implements the resilience and operations features of the design:
  * load balancing over model replicas (least outstanding requests) with active health checks
  * per-request timeout, retry on another replica, per-replica circuit breaker
  * fallback when the model is down or slow: the all-positive rule (label 1), flagged as degraded
  * LRU cache with TTL for repeated (word, text, span, definition) queries
  * asynchronous job queue for large batches (corpus scans), stored in SQLite
  * API keys, per-key rate limiting, input limits
  * metrics, a live dashboard ("/"), and alert rules with an optional webhook

Environment
  REPLICA_URLS      comma-separated model replica base URLs (required)
  API_KEYS          comma-separated customer keys (rate limited); empty = no auth (local testing only)
  LOADTEST_KEYS     comma-separated internal keys, exempt from rate limiting (capacity tests)
  ADMIN_TOKEN       token for /admin/* (also forwarded to replicas for the failure test)
  RATE_LIMIT_RPS    per-key sustained requests per second (default 20, burst 2x)
  MODEL_TIMEOUT_S   timeout per model call (default 4), SLO_P95_MS (default 2000), ALERT_WEBHOOK_URL (optional)
"""
import asyncio, hashlib, json, os, random, sqlite3, tempfile, time, uuid
from collections import OrderedDict, deque
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

REPLICAS = [u.strip().rstrip("/") for u in os.getenv("REPLICA_URLS", "").split(",") if u.strip()]
API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
LOADTEST_KEYS = {k.strip() for k in os.getenv("LOADTEST_KEYS", "").split(",") if k.strip()}
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
RATE_LIMIT_RPS = float(os.getenv("RATE_LIMIT_RPS", "20"))
TIMEOUT_S = float(os.getenv("MODEL_TIMEOUT_S", "4"))
MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS", "2"))            # first try + one retry on another replica
HEALTH_INTERVAL_S = float(os.getenv("HEALTH_INTERVAL_S", "5"))
CB_FAILURES, CB_OPEN_S = 3, 15.0                               # circuit breaker: open after 3 failures, for 15 s
CACHE_SIZE, CACHE_TTL_S = int(os.getenv("CACHE_SIZE", "50000")), float(os.getenv("CACHE_TTL_S", "3600"))
SLO_P95_MS = float(os.getenv("SLO_P95_MS", "2000"))
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")
DATA_DIR = Path(os.getenv("DATA_DIR") or ("/data" if Path("/data").is_dir() and os.access("/data", os.W_OK) else tempfile.gettempdir()))
DB_PATH = DATA_DIR / "sensetrack.db"
MAX_SYNC_ITEMS, MAX_JOB_ITEMS = 32, 5000

app = FastAPI(title="SenseTrack API", version="1.0",
              description="Does this usage of a word express a given sense? Gateway with load balancing, retries, cache, queue and fallback.")
client: httpx.AsyncClient | None = None


# ----------------------------------------------------------------- replicas, health, circuit breaker
class Replica:
    def __init__(self, url):
        self.url, self.healthy, self.inflight = url, False, 0
        self.fails, self.open_until, self.ok, self.err, self.last_check = 0, 0.0, 0, 0, None

    def available(self):
        return self.healthy and time.time() >= self.open_until

    def record(self, ok):
        if ok:
            self.ok += 1; self.fails = 0
        else:
            self.err += 1; self.fails += 1
            if self.fails >= CB_FAILURES:
                self.open_until = time.time() + CB_OPEN_S

    def view(self):
        return {"url": self.url, "healthy": self.healthy, "circuit_open": time.time() < self.open_until,
                "inflight": self.inflight, "ok": self.ok, "errors": self.err, "last_check": self.last_check}


POOL = [Replica(u) for u in REPLICAS]


def pick(exclude):
    cands = [r for r in POOL if r.available() and r not in exclude]
    if not cands:
        return None
    m = min(r.inflight for r in cands)
    return random.choice([r for r in cands if r.inflight == m])


async def health_loop():
    while True:
        async def check(r):
            try:
                resp = await client.get(f"{r.url}/health", timeout=3)
                r.healthy = resp.status_code == 200
            except Exception:
                r.healthy = False
            r.last_check = round(time.time())
        await asyncio.gather(*(check(r) for r in POOL))
        await asyncio.sleep(HEALTH_INTERVAL_S)


async def call_model(items):
    """Returns (results, replica_url) or (None, reason). Tries up to MAX_ATTEMPTS distinct replicas."""
    tried, reason = [], "no healthy replica"
    for _ in range(MAX_ATTEMPTS):
        r = pick(tried)
        if r is None:
            break
        tried.append(r); r.inflight += 1
        try:
            resp = await client.post(f"{r.url}/predict", json={"items": items}, timeout=TIMEOUT_S)
            if resp.status_code == 200:
                r.record(True)
                return resp.json()["results"], r.url
            reason = f"replica returned {resp.status_code}"
            r.record(resp.status_code == 422)        # a client error is not the replica's fault
            if resp.status_code == 422:
                raise HTTPException(422, resp.json().get("detail", "invalid item"))
        except httpx.TimeoutException:
            reason = "model timeout"; r.record(False)
        except httpx.HTTPError as e:
            reason = f"model unreachable ({type(e).__name__})"; r.record(False)
        finally:
            r.inflight -= 1
    return None, reason


# ----------------------------------------------------------------- cache
class TTLCache:
    def __init__(self, size, ttl):
        self.d, self.size, self.ttl, self.hits, self.misses = OrderedDict(), size, ttl, 0, 0

    def get(self, k):
        v = self.d.get(k)
        if v is None or time.time() - v[0] > self.ttl:
            self.misses += 1
            return None
        self.d.move_to_end(k); self.hits += 1
        return v[1]

    def put(self, k, val):
        self.d[k] = (time.time(), val); self.d.move_to_end(k)
        while len(self.d) > self.size:
            self.d.popitem(last=False)


CACHE = TTLCache(CACHE_SIZE, CACHE_TTL_S)


def cache_key(it):
    raw = json.dumps([it["word"], it["text"], it["start"], it["end"], it.get("definition") or ""], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


# ----------------------------------------------------------------- auth, rate limiting
BUCKETS = {}


def authorize(key):
    if not API_KEYS and not LOADTEST_KEYS:
        return "anonymous"
    if key in LOADTEST_KEYS:
        return "loadtest"
    if key not in API_KEYS:
        raise HTTPException(401, "missing or invalid X-API-Key")
    tokens, last = BUCKETS.get(key, (2 * RATE_LIMIT_RPS, time.time()))
    now = time.time()
    tokens = min(2 * RATE_LIMIT_RPS, tokens + (now - last) * RATE_LIMIT_RPS)
    if tokens < 1:
        BUCKETS[key] = (tokens, now)
        raise HTTPException(429, "rate limit exceeded")
    BUCKETS[key] = (tokens - 1, now)
    return "customer:" + hashlib.sha256(key.encode()).hexdigest()[:8]


def check_admin(token):
    if not ADMIN_TOKEN or token != ADMIN_TOKEN:
        raise HTTPException(401, "bad admin token")


# ----------------------------------------------------------------- metrics, history, alerts
EVENTS = deque(maxlen=200_000)    # (ts, latency_ms, status_code, source)  source: model | cache | fallback | mixed
HISTORY = deque(maxlen=720)       # one snapshot every 5 s = last hour
ALERTS = {"active": [], "log": deque(maxlen=100)}
TOTALS = {"requests": 0, "items": 0, "fallback_items": 0, "errors_5xx": 0, "rejected_4xx": 0}


def window_stats(seconds=60):
    now = time.time()
    ev = [e for e in EVENTS if now - e[0] <= seconds]
    n = len(ev)
    lat = [e[1] for e in ev if e[2] < 400]
    return {"window_s": seconds, "requests": n, "rps": round(n / seconds, 2),
            "p50_ms": round(float(np.percentile(lat, 50)), 1) if lat else None,
            "p95_ms": round(float(np.percentile(lat, 95)), 1) if lat else None,
            "p99_ms": round(float(np.percentile(lat, 99)), 1) if lat else None,
            "error_rate": round(sum(e[2] >= 500 for e in ev) / n, 4) if n else 0.0,
            "fallback_rate": round(sum(e[3] in ("fallback", "mixed") for e in ev) / n, 4) if n else 0.0,
            "cache_hit_rate": round(sum(e[3] == "cache" for e in ev) / n, 4) if n else 0.0}


async def notify(msg):
    ALERTS["log"].appendleft({"ts": round(time.time()), "message": msg})
    print("ALERT:", msg, flush=True)
    if ALERT_WEBHOOK_URL:
        try:
            await client.post(ALERT_WEBHOOK_URL, json={"content": msg, "text": msg}, timeout=5)
        except Exception:
            pass


async def monitor_loop():
    while True:
        await asyncio.sleep(5)
        s = window_stats(60)
        healthy = sum(r.available() for r in POOL)
        HISTORY.append({"ts": round(time.time()), **{k: s[k] for k in ("rps", "p50_ms", "p95_ms", "error_rate", "fallback_rate", "cache_hit_rate")},
                        "healthy_replicas": healthy, "queue_jobs": JOBQ.qsize() if JOBQ else 0})
        rules = {"error rate above 1%": s["error_rate"] > 0.01,
                 f"p95 latency above {SLO_P95_MS:.0f} ms": (s["p95_ms"] or 0) > SLO_P95_MS,
                 "fallback rate above 5% (model degraded)": s["fallback_rate"] > 0.05,
                 f"only {healthy}/{len(POOL)} replicas healthy": healthy < len(POOL)}
        active = [name for name, on in rules.items() if on]
        for name in set(active) - set(ALERTS["active"]):
            await notify(f"[SenseTrack] FIRING: {name}")
        for name in set(ALERTS["active"]) - set(active):
            await notify(f"[SenseTrack] RESOLVED: {name}")
        ALERTS["active"] = active


# ----------------------------------------------------------------- storage (SQLite) and request log
LOGBUF = []


def sql(query, params=(), many=False, fetch=False):
    """Run one statement on a short-lived connection (thread-safe; call via asyncio.to_thread)."""
    con = sqlite3.connect(DB_PATH, timeout=10)
    try:
        cur = con.executemany(query, params) if many else con.execute(query, params)
        rows = cur.fetchall() if fetch else None
        con.commit()
        return rows
    finally:
        con.close()


def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, client TEXT, status TEXT, created REAL, finished REAL,"
                    " n INTEGER, done INTEGER, fallback INTEGER, items TEXT, results TEXT)")
        con.execute("CREATE TABLE IF NOT EXISTS requests (ts REAL, client TEXT, n_items INTEGER, source TEXT, status INTEGER, latency_ms REAL)")


async def log_flush_loop():
    while True:
        await asyncio.sleep(2)
        if LOGBUF:
            rows, LOGBUF[:] = LOGBUF[:], []
            await asyncio.to_thread(sql, "INSERT INTO requests VALUES (?,?,?,?,?,?)", rows, True)


# ----------------------------------------------------------------- request models
class Item(BaseModel):
    word: str = Field(..., min_length=1, max_length=100)
    text: str = Field(..., min_length=1, max_length=4000)
    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    definition: str | None = Field(None, max_length=1000)


class PredictRequest(BaseModel):
    items: list[Item] = Field(..., min_length=1, max_length=MAX_SYNC_ITEMS)


class JobRequest(BaseModel):
    items: list[Item] = Field(..., min_length=1, max_length=MAX_JOB_ITEMS)


def validate(items):
    for i, it in enumerate(items):
        if not (it.start < it.end <= len(it.text)):
            raise HTTPException(422, f"item {i}: need start < end <= len(text)")
    return [it.model_dump() for it in items]


async def predict_items(items, use_cache=True):
    """Core path shared by the sync API and the job worker. Returns (results, source)."""
    out, miss_idx, keys = [None] * len(items), [], [cache_key(it) for it in items]
    for i, k in enumerate(keys):
        hit = CACHE.get(k) if use_cache else None
        if hit is not None:
            out[i] = {**hit, "source": "cache"}
        else:
            miss_idx.append(i)
    if miss_idx:
        res, info = await call_model([items[i] for i in miss_idx])
        for j, i in enumerate(miss_idx):
            if res is not None:
                out[i] = {**res[j], "source": "model"}
                CACHE.put(keys[i], res[j])
            else:   # fallback: all-positive rule (0.47 positive-class F1 on the SemEval dev set; never an error)
                out[i] = {"probability": None, "label": 1, "source": "fallback", "reason": info}
    sources = {o["source"] for o in out}
    source = sources.pop() if len(sources) == 1 else ("mixed" if "fallback" in sources else "model")
    return out, source


# ----------------------------------------------------------------- API
@app.post("/v1/predict")
async def v1_predict(req: PredictRequest, request: Request, x_api_key: str = Header("")):
    t0 = time.perf_counter()
    try:
        who = authorize(x_api_key)
        items = validate(req.items)
    except HTTPException as e:
        TOTALS["rejected_4xx"] += 1
        EVENTS.append((time.time(), (time.perf_counter() - t0) * 1000, e.status_code, "rejected"))
        raise
    no_cache = "no-cache" in request.headers.get("cache-control", "")
    results, source = await predict_items(items, use_cache=not no_cache)
    ms = (time.perf_counter() - t0) * 1000
    n_fb = sum(r["source"] == "fallback" for r in results)
    TOTALS["requests"] += 1; TOTALS["items"] += len(items); TOTALS["fallback_items"] += n_fb
    EVENTS.append((time.time(), ms, 200, source))
    LOGBUF.append((time.time(), who, len(items), source, 200, round(ms, 1)))
    return {"results": results, "degraded": n_fb > 0, "latency_ms": round(ms, 1)}


JOBQ: asyncio.Queue | None = None


@app.post("/v1/jobs", status_code=202)
async def v1_jobs(req: JobRequest, x_api_key: str = Header("")):
    who = authorize(x_api_key)
    items = validate(req.items)
    jid = uuid.uuid4().hex
    await asyncio.to_thread(sql, "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (jid, who, "queued", time.time(), None, len(items), 0, 0, json.dumps(items), None))
    await JOBQ.put(jid)
    return {"job_id": jid, "status": "queued", "items": len(items), "position": JOBQ.qsize()}


@app.get("/v1/jobs/{jid}")
async def v1_job(jid: str, x_api_key: str = Header("")):
    authorize(x_api_key)
    rows = await asyncio.to_thread(sql, "SELECT status, n, done, fallback, created, finished, results FROM jobs WHERE id=?", (jid,), False, True)
    if not rows:
        raise HTTPException(404, "unknown job")
    st, n, done, fb, created, finished, res = rows[0]
    return {"job_id": jid, "status": st, "items": n, "done": done, "fallback_items": fb,
            "seconds": round((finished or time.time()) - created, 1), "results": json.loads(res) if res else None}


async def job_worker():
    """Bulk jobs run in chunks and yield to interactive traffic: they wait while replicas are busy."""
    while True:
        jid = await JOBQ.get()
        rows = await asyncio.to_thread(sql, "SELECT items FROM jobs WHERE id=?", (jid,), False, True)
        if not rows:
            continue
        items, results, fb = json.loads(rows[0][0]), [], 0
        await asyncio.to_thread(sql, "UPDATE jobs SET status='running' WHERE id=?", (jid,))
        for i in range(0, len(items), MAX_SYNC_ITEMS):
            while sum(r.inflight for r in POOL) >= 2 * max(1, len(POOL)):   # back-pressure: interactive requests first
                await asyncio.sleep(0.2)
            res, _ = await predict_items(items[i:i + MAX_SYNC_ITEMS])
            results += res; fb += sum(r["source"] == "fallback" for r in res)
            done = len(results)
            await asyncio.to_thread(sql, "UPDATE jobs SET done=?, fallback=? WHERE id=?", (done, fb, jid))
        await asyncio.to_thread(sql, "UPDATE jobs SET status='done', finished=?, results=? WHERE id=?",
                                (time.time(), json.dumps(results), jid))


@app.get("/health")
def health():
    return {"status": "ok", "healthy_replicas": sum(r.available() for r in POOL), "replicas": len(POOL)}


@app.get("/metrics")
def metrics():
    return {"window_60s": window_stats(60), "window_10s": window_stats(10), "totals": TOTALS,
            "cache": {"entries": len(CACHE.d), "hits": CACHE.hits, "misses": CACHE.misses},
            "replicas": [r.view() for r in POOL], "jobs_queued": JOBQ.qsize() if JOBQ else 0,
            "alerts_active": ALERTS["active"], "alert_log": list(ALERTS["log"])[:20]}


@app.get("/metrics/history")
def metrics_history():
    return list(HISTORY)


class AdminModel(BaseModel):
    enabled: bool = True
    slow_ms: int = Field(0, ge=0, le=30000)


@app.post("/admin/model")
async def admin_model(body: AdminModel, x_admin_token: str = Header("")):
    """Failure test: switch the model off (or slow it down) on every replica."""
    check_admin(x_admin_token)
    async def one(r):
        try:
            resp = await client.post(f"{r.url}/admin/model", json=body.model_dump(), headers={"X-Admin-Token": ADMIN_TOKEN}, timeout=10)
            return {"replica": r.url, "status": resp.status_code}
        except Exception as e:
            return {"replica": r.url, "error": type(e).__name__}
    res = await asyncio.gather(*(one(r) for r in POOL))
    await notify(f"[SenseTrack] admin set model enabled={body.enabled} slow_ms={body.slow_ms}")
    return {"replicas": res}


@app.post("/admin/cache/clear")
def admin_cache_clear(x_admin_token: str = Header("")):
    check_admin(x_admin_token)
    CACHE.d.clear()
    return {"cleared": True}


@app.on_event("startup")
async def startup():
    global client, JOBQ
    client = httpx.AsyncClient(limits=httpx.Limits(max_connections=400, max_keepalive_connections=100))
    JOBQ = asyncio.Queue()
    init_db()
    for t in (health_loop(), monitor_loop(), log_flush_loop(), job_worker()):
        asyncio.get_running_loop().create_task(t)
    # re-queue unfinished jobs after a restart
    for (jid,) in sql("SELECT id FROM jobs WHERE status != 'done' ORDER BY created", fetch=True):
        await JOBQ.put(jid)


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD_HTML


DASHBOARD_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>SenseTrack - live operations</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:20px;background:#f6f7f9;color:#1d2330}
h1{font-size:20px;margin:0 0 4px}.sub{color:#5b6475;margin-bottom:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:14px}
.tile{background:#fff;border-radius:8px;padding:10px 12px;box-shadow:0 1px 2px #0001}
.tile b{display:block;font-size:22px}.tile span{color:#5b6475;font-size:12px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:10px}
canvas{background:#fff;border-radius:8px;box-shadow:0 1px 2px #0001;width:100%;height:170px}
table{border-collapse:collapse;background:#fff;width:100%;margin-top:12px;font-size:13px}td,th{padding:6px 8px;border-bottom:1px solid #eee;text-align:left}
.ok{color:#137333}.bad{color:#b3261e}.alert{background:#fde8e7;color:#b3261e;padding:8px 10px;border-radius:6px;margin:4px 0}
</style></head><body>
<h1>SenseTrack &mdash; live operations dashboard</h1>
<div class="sub">Gateway metrics over the last 60 s, refreshed every 2 s. History: one point per 5 s.</div>
<div id="alerts"></div>
<div class="grid" id="tiles"></div>
<div class="charts"><canvas id="c_rps"></canvas><canvas id="c_p95"></canvas><canvas id="c_fb"></canvas></div>
<table id="reps"></table>
<script>
function tile(v,l){return `<div class="tile"><b>${v}</b><span>${l}</span></div>`}
function pct(x){return (x==null?'-':(100*x).toFixed(1)+'%')}
function draw(id,title,xs,series,colors,fmt){
 const c=document.getElementById(id),r=window.devicePixelRatio||1;c.width=c.clientWidth*r;c.height=c.clientHeight*r;
 const g=c.getContext('2d');g.scale(r,r);const W=c.clientWidth,H=c.clientHeight,L=44,B=18,T=22;
 g.fillStyle='#1d2330';g.font='12px system-ui';g.fillText(title,L,14);
 let mx=1e-9;series.forEach(s=>s.forEach(v=>{if(v!=null&&v>mx)mx=v}));mx*=1.15;
 g.strokeStyle='#e6e8ec';g.fillStyle='#5b6475';
 for(let i=0;i<=3;i++){const y=T+(H-T-B)*i/3;g.beginPath();g.moveTo(L,y);g.lineTo(W-6,y);g.stroke();g.fillText(fmt(mx*(1-i/3)),2,y+4)}
 series.forEach((s,k)=>{g.strokeStyle=colors[k];g.lineWidth=2;g.beginPath();let st=false;
  s.forEach((v,i)=>{if(v==null)return;const x=L+(W-L-6)*i/Math.max(1,s.length-1),y=T+(H-T-B)*(1-v/mx);st?g.lineTo(x,y):g.moveTo(x,y);st=true});g.stroke()})}
async function tick(){
 try{const m=await (await fetch('metrics')).json(),h=await (await fetch('metrics/history')).json(),w=m.window_60s;
 const hr=m.replicas.filter(r=>r.healthy&&!r.circuit_open).length;
 document.getElementById('tiles').innerHTML=tile(w.rps,'requests/s')+tile(w.p50_ms??'-','p50 latency (ms)')+tile(w.p95_ms??'-','p95 latency (ms)')
  +tile(pct(w.error_rate),'5xx error rate')+tile(pct(w.fallback_rate),'fallback rate')+tile(pct(w.cache_hit_rate),'cache hit rate')
  +tile(hr+'/'+m.replicas.length,'healthy replicas')+tile(m.jobs_queued,'queued jobs');
 document.getElementById('alerts').innerHTML=m.alerts_active.map(a=>`<div class="alert">ALERT: ${a}</div>`).join('');
 document.getElementById('reps').innerHTML='<tr><th>replica</th><th>health</th><th>circuit</th><th>in flight</th><th>ok</th><th>errors</th></tr>'+
  m.replicas.map(r=>`<tr><td>${r.url}</td><td class="${r.healthy?'ok':'bad'}">${r.healthy?'healthy':'DOWN'}</td><td>${r.circuit_open?'<span class=bad>open</span>':'closed'}</td><td>${r.inflight}</td><td>${r.ok}</td><td>${r.errors}</td></tr>`).join('');
 draw('c_rps','requests/s',h,[h.map(p=>p.rps)],['#3b5bdb'],v=>v.toFixed(1));
 draw('c_p95','p95 latency (ms)',h,[h.map(p=>p.p95_ms)],['#e8590c'],v=>v.toFixed(0));
 draw('c_fb','fallback rate (red) / error rate (black)',h,[h.map(p=>p.fallback_rate),h.map(p=>p.error_rate)],['#c92a2a','#1d2330'],v=>(100*v).toFixed(0)+'%');
 }catch(e){console.log(e)}}
tick();setInterval(tick,2000);
</script></body></html>"""
