# Bonus: Dalala — cloud deployment and startup system design

Dalala (Arabic for "semantic meaning") is a hypothetical startup. Its live services keep the original project names (`sensetrack-*`). It tells dictionary publishers and archives which usages of a word express a given sense. The model from our SemEval system is the classifier inside its cloud pipeline.

- **Design document:** [`design/design_document.tex`](design/design_document.tex), compiled as [`design/design_document.pdf`](design/design_document.pdf). It covers the architecture diagram, design decisions, failure handling, load-test results, cost and the business plan.
- **Raw load-test data:** [`loadtest/results/`](loadtest/results/).

## Live deployment (Vercel, free Hobby plan)

| Component | URL | Region |
|---|---|---|
| **Demo dashboard** (live status, predictions, browser-generated traffic, recorded results) | https://sensetrack-dashboard.vercel.app | Frankfurt (fra1) |
| API gateway (status page, `/docs`, `/v1/predict`) | https://sensetrack-gateway.vercel.app | Frankfurt (fra1) |
| Model service A | https://sensetrack-model-fra.vercel.app | Frankfurt (fra1) |
| Model service B | https://sensetrack-model-iad.vercel.app | Washington DC (iad1) |

**Served model.** It is a small TF-IDF + logistic regression sense classifier, trained on the SemEval Swedish data by [`vercel/train_small_model.py`](vercel/train_small_model.py).
- **Size:** 0.29 MB. Inference is pure Python, so cold starts are fast.
- **Quality on unseen words** (word-grouped CV): per-word AUC 0.549. With a cross-fitted threshold, positive-class F1 is 0.464, against 0.472 for all-positive.
- **Why not the bigger models:** our fine-tuned XLM-R (1.1 GB) and Qwen2.5-14B system (0.61 F1) do not fit serverless functions. In the design they are a GPU batch tier, which is not deployed.

## Layout

```
bonus/
  vercel/                 DEPLOYED version (serverless)
    model/                model service: api/index.py, _features.py, _model.json, vercel.json
    gateway/              API gateway: two model deployments (2 regions), timeout, retry, circuit breaker,
                          all-positive fallback, cache, API keys, rate limit, status page
    train_small_model.py  trains/exports the small model (word-grouped CV, parity check vs scikit-learn)
    deploy_vercel.py      deploy | model --off/--on (failure test) | teardown
  loadtest/               locustfile.py, run_tests.py (step + failure tests), analyze.py (graphs, summary)
    results/              raw data: step_20261210_073343 (up to 600 users), step_20261210_074439 (breaking point),
                          failure_20261210_080049 (model off on both deployments)
  demo/                   web dashboard for the live demo (server.py + index.html), terminal demo, recording guide
  design/                 design_document.pdf (+ LaTeX source) and figures
```

## Reproduce

```powershell
pip install -r bonus/loadtest/requirements.txt scikit-learn
$env:VERCEL_TOKEN = "<Vercel access token>"            # environment only, never committed
python bonus/vercel/train_small_model.py data           # optional: model.json is already in the repo
python bonus/vercel/deploy_vercel.py deploy             # 3 projects; writes vercel/secrets.local.json (git-ignored)
python bonus/loadtest/run_tests.py step                 # step load test until failure (STEP_USERS, STEP_SECONDS, MAX_USERS)
python bonus/loadtest/run_tests.py failure              # model switched off on both deployments mid-run
python bonus/vercel/deploy_vercel.py dashboard          # public demo dashboard (read-only: no model switch)
python bonus/vercel/deploy_vercel.py teardown           # delete everything after the demo
```

## Live demo script

**Web dashboard (used for the recorded demo).** Set `$env:VERCEL_TOKEN = "..."` (with quotes), then run `python bonus/demo/server.py` and open http://127.0.0.1:8765. It shows:
- live health of the gateway and both regions;
- a prediction form;
- live traffic with a per-second chart of model, cache, fallback and error answers;
- buttons that switch the model off and on;
- the recorded load-test results.

The script is in [`demo/RECORDING_GUIDE.md`](demo/RECORDING_GUIDE.md).

**By hand:**

1. Open https://sensetrack-gateway.vercel.app. The status page shows both model deployments as healthy.
2. Send a request from `/docs`. The `source` field says `model`. Send the same request again and it says `cache`.
3. Run `python bonus/vercel/deploy_vercel.py model --off`. Within about a minute the status page shows both models DOWN. Requests still return HTTP 200, with `source: fallback` and `degraded: true`.
4. Run `python bonus/vercel/deploy_vercel.py model --on`. Answers come from the model again.
5. After the demo, run `python bonus/vercel/deploy_vercel.py teardown`.

## Notes

- **Cost:** everything runs on Vercel's free Hobby plan, so nothing is charged.
- **Test data:** the load tests use synthetic Swedish sentences, not the SemEval data, and they target only our own deployment.
