---
title: SenseTrack API Gateway
emoji: 🧭
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# SenseTrack API gateway

SenseTrack is a hypothetical startup. Its API answers one question: *is this word used in this sense in this text?* Dictionary publishers and digital archives use it to date sense changes and to pick citations.

This Space is the front door of the system. Its main page is a **live operations dashboard**. The API is documented at `/docs`.

The gateway does the following:
- **Load balancing:** spreads requests across the model replicas, with health checks every 5 s.
- **Failure handling:**
  - timeouts, a retry on a second replica, and a circuit breaker for each replica;
  - when the model is down or slow, a **fallback** to the all-positive rule.
- **Caching:** an LRU cache with a time-to-live.
- **Bulk jobs:** an asynchronous job queue for large requests, stored in SQLite.
- **Security:** API keys and rate limits.
- **Monitoring:** metrics, alerts and the dashboard.

Source code and the design document: https://github.com/rokayyaaly/NLP_semeval3/tree/main/bonus

## API

```bash
curl -X POST https://<gateway>/v1/predict -H "X-API-Key: <key>" -H "Content-Type: application/json" \
  -d '{"items":[{"word":"motiv","text":"Hon målade ett motiv från skärgården.","start":15,"end":20}]}'
```

Each result has a `probability`, a `label` (0 or 1) and a `source`. The source is one of:
- `model`: the model answered;
- `cache`: the answer came from the cache;
- `fallback`: the model was unavailable and the all-positive rule answered.

When any item in a request used the fallback, the response is marked `"degraded": true`.
