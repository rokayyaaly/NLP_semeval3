# Bonus: SenseTrack — cloud deployment and startup system design

SenseTrack is a hypothetical startup. It tells dictionary publishers and archives which usages of a word express a given sense. The SemEval model is the classifier inside its cloud pipeline. The full design document, with the architecture diagram, design decisions, failure handling, load tests, cost and business plan, is [`design/design_document.tex`](design/design_document.tex). Compile it on Overleaf to get the PDF.

```
bonus/
  services/model/     model replica: FastAPI + XLM-R with micro-batching, /health, /metrics, admin switch (one HF Space each)
  services/gateway/   API gateway: load balancing, health checks, retries, circuit breaker, cache, job queue,
                      fallback, API keys + rate limit, metrics, live dashboard, alerts (one HF Space)
  deploy/             deploy_spaces.py, smoke_test.py, teardown_spaces.py
  loadtest/           locustfile.py (step + constant shapes), run_tests.py (runs a test and keeps raw data), analyze.py (graphs)
  design/             design_document.tex (+ figures/ after the load tests)
```

## Runbook

All commands run from the repository root, on your own machine. Deployment and load tests cost nothing on the free tier.

### 0. Setup (once)

```powershell
pip install -r bonus/loadtest/requirements.txt
$env:HF_TOKEN = "<new Hugging Face token with WRITE access>"   # never commit it
```

On Hugging Face, under Settings → Billing, keep the spending limit at $0. The free CPU Spaces never charge.

### 1. Deploy (about 10 minutes of build time)

```powershell
python bonus/deploy/deploy_spaces.py --replicas 2
```

This creates three public Spaces under your account:
- `sensetrack-model-1`
- `sensetrack-model-2`
- `sensetrack-gateway`

It also sets their secrets and variables, and writes `bonus/deploy/secrets.local.json`, which holds the gateway URL, the API keys and the admin token. That file is git-ignored; don't share it.

Wait until all three Spaces show **Running** on huggingface.co. The first build downloads PyTorch and the model, which takes a few minutes. Then run:

```powershell
python bonus/deploy/smoke_test.py --kill-test
```

The smoke test checks health, a prediction, a cache hit, a bulk job, and the model kill switch with the fallback.

Open the gateway URL in a browser. Its main page is the **live dashboard**.

### 2. Load tests (about 30 to 40 minutes)

```powershell
python bonus/loadtest/run_tests.py step       # +10 users every 60 s until the system fails (stops by itself)
python bonus/loadtest/run_tests.py failure    # 20 users for 240 s; the model is switched OFF at 60 s and ON at 150 s
```

While each test runs, take **dashboard screenshots**:
- **Step test:** at a passing level and at the first failing level.
- **Failure test:** before the outage, during it (fallback rate high, errors at 0) and after it.

Save the screenshots in the test's results folder.

Everything goes to `bonus/loadtest/results/<test>_<time>/`:
- raw Locust CSVs and the HTML report;
- gateway metrics every 5 s;
- `summary.json`;
- `step_test.png` or `failure_timeline.png`.

These files are the raw load-test data deliverable. Commit them.

To push the step test further, raise its limits:

```powershell
$env:MAX_USERS="500"; $env:STEP_USERS="20"; python bonus/loadtest/run_tests.py step
```

The free tier gives each replica 2 vCPUs. The most effective way to get more capacity is more replicas: `deploy_spaces.py --replicas 3` or 4.

### 3. Fill in the design document

1. Copy the two PNGs into `bonus/design/figures/`.
2. In `design_document.tex`, replace the red `\TBD{...}` macros at the top with the values from the two `summary.json` files:
   - the maximum number of users, its requests/s, p95 latency and error rate;
   - the first failing level;
   - the fallback share during the outage and the client error rate;
   - the recovery time;
   - the cost per 1,000 requests and the fast-tier margin.
3. Compile on Overleaf.

**Cost per 1,000 requests:** `0.03 / (3.6 × r)`, where `r` is the requests/s at the maximum level divided by the number of replicas.

**Fast-tier margin:** `100 × (1 − cost / 1.50)`.

### 4. Live demo

1. Show the dashboard and send a request through `/docs`.
2. Run `python bonus/deploy/smoke_test.py --kill-test`. Alternatively, run the failure test live and point at the fallback rate rising while errors stay at 0.

### 5. Shut everything down after the demo (assignment rule)

```powershell
python bonus/deploy/teardown_spaces.py            # pause all Spaces
python bonus/deploy/teardown_spaces.py --delete   # or delete them
```

## Notes

- **The served model** is the released XLM-R classifier ([`Rokayya/xlmr-semeval2027-task3-subtask2-sv`](https://huggingface.co/Rokayya/xlmr-semeval2027-task3-subtask2-sv)). It is small enough for free CPU serving. The more accurate Qwen2.5-14B system needs a GPU, so it appears in the design as a batch tier and is not deployed.
- **The load tests use synthetic Swedish sentences**, not the SemEval data, and they test only our own deployment.
