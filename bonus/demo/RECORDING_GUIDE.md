# Recording the SenseTrack demo (about 5–6 minutes)

## Before you record

1. **Recorder.** Press **Win + Alt + R** to use the Xbox Game Bar, which is built into Windows. It records one window. To record the browser and the terminal together, use **OBS Studio** (free) with a "Display capture" source.
2. **Set up in advance:**
   - **Terminal:** open it in `D:\Projects\nlp`, set a large font (Ctrl + mouse wheel), and run `$env:VERCEL_TOKEN = "<token>"` there before recording (the quotes are required).
   - **Browser:** open https://sensetrack-gateway.vercel.app and https://sensetrack-gateway.vercel.app/docs in two tabs.
   - **Design document:** open the PDF at the architecture diagram.
3. **Warm up.** Run `curl https://sensetrack-gateway.vercel.app/health` once, so the first request on camera isn't a cold start.

## Script

| Time | Show | Say (roughly) |
|---|---|---|
| 0:00 | Design document, title page | "SenseTrack is a startup idea for dictionary publishers. Our SemEval model decides whether a word in a text is used in a given sense." |
| 0:30 | Architecture diagram | Walk through the request path: client, Vercel edge (load balancing, TLS, autoscaling), gateway, then the two model deployments in Frankfurt and Washington. Point out the fallback, and the GPU batch tier that is designed but not deployed. |
| 1:15 | Browser: status page | "This is live on Vercel's free plan. Both model deployments are healthy." |
| 1:30 | Browser: `/docs`, then *Try it out* on `/v1/predict` | Send a request: `source: model`. Send the same one again: `source: cache`. |
| 2:00 | Terminal: `python bonus/demo/demo.py --auto` (runs every step by itself, about 4 min; without `--auto` press Enter for each step) | Steps 1–2c: health, a prediction, the cache, and a request without an API key rejected with 401. |
| 2:45 | demo.py step 3 | "Twenty simulated users are sending traffic. Every answer comes from the model, with no errors." |
| 3:15 | demo.py step 4, **failure test** | "Now we switch the model off on both deployments." Wait about a minute: the ticker turns red with **fallback** answers, while **errors stay 0**. Switch to the browser: the status page shows both models **DOWN**. "The gateway retries, opens the circuit breaker and answers with the all-positive rule, which scores 0.47 on the leaderboard. Users get a degraded answer, never an error." |
| 4:30 | demo.py step 5 | "We switch the model back on." The ticker returns to model answers. |
| 5:00 | demo.py step 6, the graphs | **Step test:** "Raising the load in steps, the system sustained 500 concurrent users under the strict rule, and up to 1,100 users at 1,006 requests/s with p95 490 ms and 0% errors." **Failure test graph:** fallback replaces model answers, with zero errors. |
| 5:40 | Design document, cost and business plan | "On the free tier this costs nothing. Our estimated cloud cost is about $C per 1,000 requests, against a price of $1.50." |

Read X, Y, Z and C from the design document. They come from the load tests.

## After recording

Commit the video, or upload it (e.g. unlisted on YouTube or Google Drive) and put the link in `bonus/README.md`. Then shut everything down:

```powershell
python bonus/vercel/deploy_vercel.py teardown
```

Do the teardown only after the graded demo or presentation.
