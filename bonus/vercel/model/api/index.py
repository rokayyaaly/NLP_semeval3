"""SenseTrack model service on Vercel (serverless Python): small TF-IDF + logistic-regression sense classifier.

GET  /health    200 while MODEL_ENABLED=1, 503 when the model is switched off (failure test)
POST /predict   {"items": [{"word", "text", "start", "end", "definition"?}]} -> probability + label per item
GET  /info      model card: name, cross-validated scores, threshold, region
"""
import json, os, sys, time, uuid

sys.path.insert(0, os.path.dirname(__file__))
from _features import score  # noqa: E402

from fastapi import APIRouter, FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

with open(os.path.join(os.path.dirname(__file__), "_model.json"), encoding="utf-8") as fh:
    MODEL = json.load(fh)
ENABLED = os.getenv("MODEL_ENABLED", "1") == "1"
REPLICA = os.getenv("REPLICA_NAME", "model")
REGION = os.getenv("VERCEL_REGION", "local")
INSTANCE = uuid.uuid4().hex[:8]            # one id per warm serverless instance
STATS = {"requests": 0, "items": 0, "started": time.time()}


class Item(BaseModel):
    word: str = Field(..., min_length=1, max_length=100)
    text: str = Field(..., min_length=1, max_length=4000)
    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    definition: str | None = Field(None, max_length=1000)   # accepted; this model is word-specific and does not use it


class PredictRequest(BaseModel):
    items: list[Item] = Field(..., min_length=1, max_length=64)


r = APIRouter()


@r.get("/health")
def health():
    if not ENABLED:
        raise HTTPException(503, "model disabled")
    return {"status": "ok", "replica": REPLICA, "region": REGION, "instance": INSTANCE, "model": MODEL["name"]}


@r.get("/info")
def info():
    return {"replica": REPLICA, "region": REGION, "instance": INSTANCE, "enabled": ENABLED, "model": MODEL["name"],
            "features": MODEL["features"], "threshold": MODEL["threshold"], "cv": MODEL["cv"], "stats": STATS}


@r.post("/predict")
def predict(req: PredictRequest):
    if not ENABLED:
        raise HTTPException(503, "model disabled")
    t0 = time.perf_counter()
    out = []
    for i, it in enumerate(req.items):
        if not (it.start < it.end <= len(it.text)):
            raise HTTPException(422, f"item {i}: need start < end <= len(text)")
        p = score(MODEL, it.word, it.text, it.start, it.end)
        out.append({"probability": round(p, 5), "label": int(p >= MODEL["threshold"])})
    STATS["requests"] += 1
    STATS["items"] += len(out)
    return {"replica": REPLICA, "region": REGION, "instance": INSTANCE, "model": MODEL["name"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "results": out}


api_app = FastAPI(title="SenseTrack model service", version="1.0")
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
