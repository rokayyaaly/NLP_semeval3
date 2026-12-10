# Recording the SenseTrack demo (about 5 minutes)

The demo is a web dashboard ([`index.html`](index.html)) served by a small local server ([`server.py`](server.py)).
- **What the server does:** it calls the live gateway on Vercel, generates the test traffic, and switches the model off and on.
- **Security:** the API keys and the Vercel token stay in the terminal and never reach the browser.

A terminal version, [`demo.py`](demo.py), also exists (`python bonus/demo/demo.py --auto`).

## Setup (before recording)

1. Open PowerShell in `D:\Projects\nlp` and set the token. The quotes are required:
   ```
   $env:VERCEL_TOKEN = "vcp_..."
   python bonus/demo/server.py
   ```
   The dashboard opens at http://127.0.0.1:8765. Leave the terminal running.
2. Put the browser in full screen (F11) and zoom to about 90% if the page does not fit.
3. Start recording: **Win + Alt + R** (Xbox Game Bar) or OBS. Stop with the same keys.

## Script

| Time | Do | Say |
|---|---|---|
| 0:00 | Top of the page | "SenseTrack tells dictionary publishers whether a word in a text is used in a given sense. The classifier was trained on the SemEval-2027 Task 3 data, and it runs in the cloud on Vercel." |
| 0:20 | **Live architecture** | "Clients call an API gateway in Frankfurt. The gateway checks keys and rate limits, caches answers, and calls one of two model services, in Frankfurt and Washington. If one fails it retries the other, and if both fail it answers with a fallback rule. All three are green: everything is up." |
| 0:50 | **Try it**: click **Predict** | "A prediction: the probability of the sense, the decision threshold, which region answered and how long it took." |
| 1:10 | Click **Same request again (cache)** | "The same request again comes from the gateway's cache, in well under a millisecond." |
| 1:20 | Click **Without API key** | "Without an API key the gateway rejects the request with 401, before it reaches the model." |
| 1:35 | **Start traffic (20 users)** | "Twenty simulated users now send requests continuously. Blue bars are answers from the model: about 30 requests per second, zero errors." Wait about 20 s. |
| 2:00 | **Switch model OFF (both regions)** | "Now the failure test: we switch the model off in both regions. This is a real redeploy, so it takes about 30 seconds." When the bars turn **orange**: "Both model services are down, shown in red at the top. The gateway answers every request with the fallback, which is the all-positive baseline at 0.47 F1. The error counter stays at **zero**. Users get a degraded answer, never an error." |
| 3:15 | **Switch model ON** | "We switch the model back on." After about 30 s the bars turn **blue** again and the green banner appears. "The model is back, with zero errors during the whole outage." |
| 4:00 | **Stop**, then scroll to **Load-test results** | "Our Locust load tests: we raised the load by 100 users every 40 seconds. Under our strict rule, p95 under 2 seconds and less than 1% errors at every level, the system holds 500 users. It kept passing up to 1,100 users at about 1,000 requests per second with p95 under half a second. At 1,300 users Vercel's DDoS protection blocked our single test machine. The recorded failure test had 0 errors in 5,808 requests." |
| 4:45 | The two graphs | "All raw data, the graphs and the design document with the cost and business plan are in our GitHub repository." |

## After recording

```
python bonus/vercel/deploy_vercel.py teardown
```
This deletes the three Vercel projects, as the bonus rules require. Then revoke the tokens that were shared during the project: GitHub, Hugging Face and Vercel.
