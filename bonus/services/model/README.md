---
title: SenseTrack Model Replica
emoji: 🔎
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# SenseTrack model replica

This replica serves the fine-tuned XLM-R sense classifier [`Rokayya/xlmr-semeval2027-task3-subtask2-sv`](https://huggingface.co/Rokayya/xlmr-semeval2027-task3-subtask2-sv). It uses dynamic micro-batching.

It is one replica behind the SenseTrack gateway. Clients should call the gateway, not this Space. Source code is at https://github.com/rokayyaaly/NLP_semeval3/tree/main/bonus.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Health check: 200 while the model is enabled, 503 while it is switched off |
| POST | `/predict` | Batch prediction: `{"items": [{"word", "text", "start", "end"}]}` |
| GET | `/metrics` | Live request metrics |
| POST | `/admin/model` | Switches the model off or on, or adds artificial delay for the failure test. Requires the `X-Admin-Token` header |
