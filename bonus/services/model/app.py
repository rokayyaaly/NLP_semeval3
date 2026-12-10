"""SenseTrack model replica: serves the fine-tuned XLM-R sense classifier with dynamic micro-batching.

Endpoints
  GET  /health          200 when the model is loaded and enabled, 503 otherwise (used by the gateway health checks)
  POST /predict         {"items": [{"word", "text", "start", "end", "definition"?}, ...]} -> probabilities and labels
  GET  /metrics         request counts, latency percentiles, batch sizes, queue depth
  POST /admin/model     {"enabled": bool, "slow_ms": int}  (header X-Admin-Token) -> switch the model off/on or slow it down
"""
import asyncio, os, time, threading
from collections import deque

import numpy as np
import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = os.getenv("MODEL_ID", "Rokayya/xlmr-semeval2027-task3-subtask2-sv")
WINDOW, MAX_LEN = 300, 256                      # same as training (format F1_sent_marked)
START_TOK, END_TOK = "<TGT>", "</TGT>"
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))
MAX_BATCH = int(os.getenv("MAX_BATCH", "16"))
MAX_WAIT_MS = float(os.getenv("MAX_WAIT_MS", "15"))
MAX_QUEUE = int(os.getenv("MAX_QUEUE", "512"))  # load shedding: beyond this the replica answers 503
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
REPLICA_NAME = os.getenv("REPLICA_NAME", os.getenv("SPACE_ID", "local"))
torch.set_num_threads(int(os.getenv("TORCH_THREADS", str(os.cpu_count() or 2))))

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).eval()
if os.getenv("QUANTIZE", "0") == "1":           # optional int8 dynamic quantization (faster on CPU, small accuracy change)
    model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
END_ID = tok.convert_tokens_to_ids(END_TOK)
assert END_ID != tok.unk_token_id and tok.convert_tokens_to_ids(START_TOK) != tok.unk_token_id, "target markers missing from tokenizer"

STATE = {"enabled": True, "slow_ms": 0}
STATS = {"requests": 0, "items": 0, "rejected": 0, "errors": 0, "started": time.time()}
LAT = deque(maxlen=5000)       # (timestamp, latency_ms) per request
BATCHES = deque(maxlen=2000)   # batch sizes


def encode(word, text, start, end):
    """Training-identical encoding: crop to WINDOW characters around the target, wrap it in <TGT> ... </TGT>,
    halve the window until the closing marker survives truncation."""
    w = WINDOW
    if not (0 <= start < end <= len(text)):
        raise ValueError("start/end must satisfy 0 <= start < end <= len(text)")
    for _ in range(6):
        a, b = max(0, start - w), min(len(text), end + w)
        s, s0, s1 = text[a:b], start - a, end - a
        marked = f"{s[:s0]}{START_TOK} {s[s0:s1]} {END_TOK}{s[s1:]}"
        ids = tok(marked, truncation=True, max_length=MAX_LEN)["input_ids"]
        if END_ID in ids:
            return ids
        w = max(10, w // 2)
    return ids


def infer(batch_ids):
    enc = tok.pad({"input_ids": batch_ids}, return_tensors="pt")
    with torch.inference_mode():
        return model(**enc).logits.softmax(-1)[:, 1].tolist()


class MicroBatcher:
    """Collects concurrent requests for up to MAX_WAIT_MS and runs them as one forward pass (max MAX_BATCH)."""

    def __init__(self):
        self.q = None
        self.lock = threading.Lock()

    def start(self):
        self.q = asyncio.Queue(maxsize=MAX_QUEUE)
        asyncio.get_running_loop().create_task(self.run())

    async def submit(self, ids):
        fut = asyncio.get_running_loop().create_future()
        try:
            self.q.put_nowait((ids, fut))
        except asyncio.QueueFull:
            raise HTTPException(503, "replica overloaded")
        return await fut

    async def run(self):
        while True:
            first = await self.q.get()
            batch, deadline = [first], time.perf_counter() + MAX_WAIT_MS / 1000
            while len(batch) < MAX_BATCH:
                left = deadline - time.perf_counter()
                if left <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.q.get(), left))
                except asyncio.TimeoutError:
                    break
            BATCHES.append(len(batch))
            try:
                probs = await asyncio.to_thread(infer, [b[0] for b in batch])
                for (_, f), p in zip(batch, probs):
                    if not f.done():
                        f.set_result(p)
            except Exception as e:  # never leave a caller waiting
                for _, f in batch:
                    if not f.done():
                        f.set_exception(e)


batcher = MicroBatcher()
app = FastAPI(title="SenseTrack model replica", version="1.0")


@app.on_event("startup")
async def _startup():
    batcher.start()
    infer([encode("motiv", "Hon målade ett motiv från skärgården.", 15, 20)])  # warm-up


class Item(BaseModel):
    word: str = Field(..., max_length=100)
    text: str = Field(..., max_length=4000)
    start: int
    end: int
    definition: str | None = Field(None, max_length=1000)  # accepted for API compatibility; this model does not use it


class PredictRequest(BaseModel):
    items: list[Item] = Field(..., min_length=1, max_length=64)


@app.get("/health")
def health():
    if not STATE["enabled"]:
        raise HTTPException(503, "model disabled")
    return {"status": "ok", "replica": REPLICA_NAME, "model": MODEL_ID}


@app.post("/predict")
async def predict(req: PredictRequest):
    t0 = time.perf_counter()
    if not STATE["enabled"]:
        STATS["rejected"] += 1
        raise HTTPException(503, "model disabled")
    if STATE["slow_ms"]:
        await asyncio.sleep(STATE["slow_ms"] / 1000)
    try:
        ids = [encode(i.word, i.text, i.start, i.end) for i in req.items]
    except ValueError as e:
        raise HTTPException(422, str(e))
    try:
        probs = await asyncio.gather(*(batcher.submit(x) for x in ids))
    except HTTPException:
        STATS["rejected"] += 1
        raise
    except Exception as e:
        STATS["errors"] += 1
        raise HTTPException(500, f"inference failed: {type(e).__name__}")
    ms = (time.perf_counter() - t0) * 1000
    STATS["requests"] += 1
    STATS["items"] += len(ids)
    LAT.append((time.time(), ms))
    return {"replica": REPLICA_NAME, "model": MODEL_ID, "threshold": THRESHOLD, "latency_ms": round(ms, 1),
            "results": [{"probability": round(p, 5), "label": int(p >= THRESHOLD)} for p in probs]}


@app.get("/metrics")
def metrics():
    now = time.time()
    recent = [ms for t, ms in LAT if now - t <= 60]
    pct = lambda q: round(float(np.percentile(recent, q)), 1) if recent else None
    return {"replica": REPLICA_NAME, "enabled": STATE["enabled"], "slow_ms": STATE["slow_ms"], **STATS,
            "uptime_s": round(now - STATS["started"]), "rps_60s": round(len(recent) / 60, 2),
            "p50_ms_60s": pct(50), "p95_ms_60s": pct(95), "queue_depth": batcher.q.qsize() if batcher.q else 0,
            "mean_batch": round(float(np.mean(BATCHES)), 2) if BATCHES else None}


class AdminModel(BaseModel):
    enabled: bool = True
    slow_ms: int = Field(0, ge=0, le=30000)


@app.post("/admin/model")
def admin_model(body: AdminModel, x_admin_token: str = Header("")):
    if not ADMIN_TOKEN or x_admin_token != ADMIN_TOKEN:
        raise HTTPException(401, "bad admin token")
    STATE.update(enabled=body.enabled, slow_ms=body.slow_ms)
    return {"replica": REPLICA_NAME, **STATE}
