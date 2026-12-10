"""SenseTrack API gateway on Vercel (serverless).

Vercel provides the load balancer, TLS and autoscaling (one function instance per burst of traffic). This function adds
the application-level resilience:
  * two model deployments in different regions (fra1, iad1); preferred = lowest recent latency, the other is the backup
  * per-call timeout, retry on the other deployment, circuit breaker per deployment (state kept in each warm instance)
  * fallback when no model answers in time: the all-positive rule (label 1), flagged "degraded"
  * LRU cache per warm instance, API keys, per-instance rate limit, input validation, metrics

Env: MODEL_URLS (comma-separated), API_KEYS, LOADTEST_KEYS, TIMEOUT_S (default 3), RATE_LIMIT_RPS (default 20)
"""
import hashlib, json, os, random, time, uuid
from collections import OrderedDict, deque

import httpx
from fastapi import APIRouter, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

MODEL_URLS = [u.strip().rstrip("/") for u in os.getenv("MODEL_URLS", "").split(",") if u.strip()]
API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
LOADTEST_KEYS = {k.strip() for k in os.getenv("LOADTEST_KEYS", "").split(",") if k.strip()}
TIMEOUT_S = float(os.getenv("TIMEOUT_S", "3"))
RATE_LIMIT_RPS = float(os.getenv("RATE_LIMIT_RPS", "20"))
CB_FAILURES, CB_OPEN_S = 3, 15.0
REGION = os.getenv("VERCEL_REGION", "local")
INSTANCE = uuid.uuid4().hex[:8]

client = httpx.Client(timeout=TIMEOUT_S, limits=httpx.Limits(max_connections=200, max_keepalive_connections=50))


class Backend:
    def __init__(self, url):
        self.url, self.fails, self.open_until, self.ok, self.err = url, 0, 0.0, 0, 0
        self.lat = deque(maxlen=50)

    def available(self):
        return time.time() >= self.open_until

    def ewma(self):
        return sum(self.lat) / len(self.lat) if self.lat else 0.0

    def record(self, ok, ms=None):
        if ok:
            self.ok += 1; self.fails = 0; self.lat.append(ms)
        else:
            self.err += 1; self.fails += 1
            if self.fails >= CB_FAILURES:
                self.open_until = time.time() + CB_OPEN_S


BACKENDS = [Backend(u) for u in MODEL_URLS]
CACHE, CACHE_MAX = OrderedDict(), 20000
BUCKETS = {}
STATS = {"requests": 0, "model": 0, "cache": 0, "fallback": 0, "started": time.time()}


def ordered_backends():
    avail = [b for b in BACKENDS if b.available()]
    avail.sort(key=lambda b: (b.ewma(), random.random()))
    return avail


def call_model(items):
    reason = "no model deployment available (circuit open)"
    for b in ordered_backends()[:2]:                  # first choice + one retry on the other deployment
        t0 = time.perf_counter()
        try:
            r = client.post(f"{b.url}/predict", json={"items": items})
            if r.status_code == 200:
                b.record(True, (time.perf_counter() - t0) * 1000)
                return r.json()["results"], b.url
            if r.status_code == 422:
                raise HTTPException(422, r.json().get("detail", "invalid item"))
            reason = f"model returned {r.status_code}"; b.record(False)
        except httpx.TimeoutException:
            reason = "model timeout"; b.record(False)
        except httpx.HTTPError as e:
            reason = f"model unreachable ({type(e).__name__})"; b.record(False)
    return None, reason


def authorize(key):
    if not API_KEYS and not LOADTEST_KEYS:
        return "anonymous"
    if key in LOADTEST_KEYS:
        return "loadtest"
    if key not in API_KEYS:
        raise HTTPException(401, "missing or invalid X-API-Key")
    now = time.time()
    tokens, last = BUCKETS.get(key, (2 * RATE_LIMIT_RPS, now))
    tokens = min(2 * RATE_LIMIT_RPS, tokens + (now - last) * RATE_LIMIT_RPS)
    if tokens < 1:
        BUCKETS[key] = (tokens, now)
        raise HTTPException(429, "rate limit exceeded")
    BUCKETS[key] = (tokens - 1, now)
    return "customer"


def ckey(it):
    return hashlib.sha256(json.dumps([it["word"], it["text"], it["start"], it["end"], it.get("definition") or ""],
                                     ensure_ascii=False).encode()).hexdigest()


class Item(BaseModel):
    word: str = Field(..., min_length=1, max_length=100)
    text: str = Field(..., min_length=1, max_length=4000)
    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    definition: str | None = Field(None, max_length=1000)


class PredictRequest(BaseModel):
    items: list[Item] = Field(..., min_length=1, max_length=32)


r = APIRouter()


@r.post("/v1/predict")
def predict(req: PredictRequest, request: Request, response: Response, x_api_key: str = Header("")):
    t0 = time.perf_counter()
    authorize(x_api_key)
    items = [it.model_dump() for it in req.items]
    for i, it in enumerate(items):
        if not (it["start"] < it["end"] <= len(it["text"])):
            raise HTTPException(422, f"item {i}: need start < end <= len(text)")
    use_cache = "no-cache" not in request.headers.get("cache-control", "")
    keys = [ckey(it) for it in items]
    out, miss = [None] * len(items), []
    for i, k in enumerate(keys):
        hit = CACHE.get(k) if use_cache else None
        if hit is not None:
            CACHE.move_to_end(k); out[i] = {**hit, "source": "cache"}
        else:
            miss.append(i)
    backend = None
    if miss:
        res, info = call_model([items[i] for i in miss])
        for j, i in enumerate(miss):
            if res is not None:
                out[i] = {**res[j], "source": "model"}
                CACHE[keys[i]] = res[j]
                if len(CACHE) > CACHE_MAX:
                    CACHE.popitem(last=False)
            else:
                out[i] = {"probability": None, "label": 1, "source": "fallback", "reason": info}
        backend = info if res is not None else None
    sources = {o["source"] for o in out}
    source = "fallback" if "fallback" in sources else ("model" if "model" in sources else "cache")
    STATS["requests"] += 1; STATS[source] += 1
    response.headers["X-SenseTrack-Source"] = source
    return {"results": out, "degraded": source == "fallback", "backend": backend,
            "gateway": {"region": REGION, "instance": INSTANCE}, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


@r.get("/health")
def health():
    checks = []
    for b in BACKENDS:
        try:
            s = client.get(f"{b.url}/health", timeout=3).status_code
        except Exception:
            s = None
        checks.append({"url": b.url, "status": s, "circuit_open": not b.available()})
    healthy = sum(c["status"] == 200 for c in checks)
    return {"status": "ok" if healthy else "degraded (fallback active)", "healthy_models": healthy, "models": checks,
            "gateway": {"region": REGION, "instance": INSTANCE}}


@r.get("/metrics")
def metrics():
    return {"instance": INSTANCE, "region": REGION, "uptime_s": round(time.time() - STATS["started"]), **STATS,
            "cache_entries": len(CACHE),
            "backends": [{"url": b.url, "ok": b.ok, "errors": b.err, "circuit_open": not b.available(),
                          "mean_latency_ms": round(b.ewma(), 1)} for b in BACKENDS],
            "note": "per warm serverless instance; platform-wide metrics are in Vercel Observability"}


@r.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html><html><head><meta charset="utf-8"><title>SenseTrack API</title>
<style>body{font-family:system-ui,Segoe UI,Arial;margin:32px;max-width:860px;color:#1d2330}code,pre{background:#f1f3f5;padding:2px 5px;border-radius:4px}
.ok{color:#137333}.bad{color:#b3261e}td,th{padding:4px 10px;text-align:left}</style></head><body>
<h1>SenseTrack API</h1><p>Is this word, in this text, used in this sense? Gateway on Vercel with two model deployments
(Frankfurt and Washington), retries, circuit breakers, cache and an all-positive fallback.</p>
<h3>Live status</h3><table id="t"><tr><td>loading...</td></tr></table>
<h3>Try it</h3><pre>curl -X POST https://&lt;this-host&gt;/v1/predict -H "X-API-Key: &lt;key&gt;" -H "Content-Type: application/json" \\
 -d '{"items":[{"word":"motiv","text":"Hon målade ett motiv från skärgården.","start":15,"end":20}]}'</pre>
<p>Interactive API docs: <a href="docs">/docs</a> · Code: <a href="https://github.com/rokayyaaly/NLP_semeval3/tree/main/bonus">GitHub</a></p>
<script>
async function tick(){const h=await (await fetch('health')).json();
document.getElementById('t').innerHTML='<tr><th>model deployment</th><th>health</th><th>circuit</th></tr>'+
h.models.map(m=>`<tr><td>${m.url}</td><td class="${m.status==200?'ok':'bad'}">${m.status==200?'healthy':'DOWN ('+m.status+')'}</td><td>${m.circuit_open?'open':'closed'}</td></tr>`).join('')+
`<tr><td colspan=3><b>${h.status}</b> · gateway ${h.gateway.region}/${h.gateway.instance}</td></tr>`}
tick();setInterval(tick,5000);</script></body></html>"""


api_app = FastAPI(title="SenseTrack API", version="1.0",
              description="Sense classification API: does this usage of a word express a given sense?")
api_app.include_router(r)


class RestorePath:
    """Vercel rewrites every path to /api/index?__path=<original>; give the app its original path back."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            from urllib.parse import parse_qsl, urlencode
            qs = parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
            orig = next((v for k, v in qs if k == "__path"), None)
            if orig is not None or scope["path"].startswith("/api/index"):
                path = "/" + (orig or "").lstrip("/")
                scope = dict(scope, path=path, raw_path=path.encode(),
                             query_string=urlencode([(k, v) for k, v in qs if k != "__path"]).encode())
        await self.inner(scope, receive, send)


app = RestorePath(api_app)
