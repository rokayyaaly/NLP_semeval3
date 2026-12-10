"""Turn raw load-test data into the tables and graphs for the design document.

    python bonus/loadtest/analyze.py bonus/loadtest/results/<folder>

Step test   -> step_summary.csv (one row per user level), step_test.png, summary.json with the maximum number of
               concurrent users sustained at p95 <= SLO_P95_MS and < 1% errors (all lower steps must also pass).
Failure test -> failure_timeline.png, summary.json (fallback and error rates before / during / after the outage).
"""
import json, os, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SLO_P95_MS = float(os.getenv("SLO_P95_MS", "2000"))
WARMUP_S = 15   # ignore the first seconds of every step while users ramp up


def load_history(folder):
    h = pd.read_csv(folder / "locust_stats_history.csv")
    h = h[h["Name"] == "Aggregated"].copy()
    for c in h.columns:
        if c not in ("Type", "Name"):
            h[c] = pd.to_numeric(h[c], errors="coerce")
    h["t"] = h["Timestamp"] - h["Timestamp"].min()
    return h


def step_test(folder, h):
    rows = []
    for users, g in h[h["User Count"] > 0].groupby("User Count"):
        g = g[g["t"] >= g["t"].min() + WARMUP_S]
        if len(g) < 3:
            continue
        req = g["Total Request Count"].iloc[-1] - g["Total Request Count"].iloc[0]
        fail = g["Total Failure Count"].iloc[-1] - g["Total Failure Count"].iloc[0]
        rows.append({"users": int(users), "seconds": round(g["t"].iloc[-1] - g["t"].iloc[0]), "requests": int(req),
                     "rps": round(req / max(1, g["t"].iloc[-1] - g["t"].iloc[0]), 2),
                     "p50_ms": round(g["50%"].median()), "p95_ms": round(g["95%"].median()), "p99_ms": round(g["99%"].median()),
                     "error_rate": round(fail / req, 4) if req else 0.0})
    if not rows:
        summary = {"test": "step", "aborted": True, "note": "no user level ran long enough to measure (stopped by the safety rule)"}
        return summary
    s = pd.DataFrame(rows).sort_values("users")
    s["passes"] = (s.p95_ms <= SLO_P95_MS) & (s.error_rate < 0.01)
    max_users = 0
    for _, r in s.iterrows():
        if not r.passes:
            break
        max_users = int(r.users)
    s.to_csv(folder / "step_summary.csv", index=False)
    best = s[s.users == max_users].iloc[0].to_dict() if max_users else {}
    summary = {"test": "step", "slo_p95_ms": SLO_P95_MS, "max_error_rate": 0.01, "max_concurrent_users": max_users,
               "at_that_level": best, "first_failing_level": s[~s.passes].iloc[0].to_dict() if (~s.passes).any() else None}
    fig, ax = plt.subplots(3, 1, figsize=(8, 8.5), sharex=True)
    ax[0].plot(s.users, s.rps, "o-", color="#3b5bdb"); ax[0].set_ylabel("throughput (req/s)")
    ax[1].plot(s.users, s.p95_ms, "o-", color="#e8590c", label="p95"); ax[1].plot(s.users, s.p50_ms, "o--", color="#adb5bd", label="p50")
    ax[1].axhline(SLO_P95_MS, color="k", lw=1, ls=":", label=f"SLO {SLO_P95_MS:.0f} ms"); ax[1].set_ylabel("latency (ms)"); ax[1].legend()
    ax[2].plot(s.users, 100 * s.error_rate, "o-", color="#c92a2a"); ax[2].axhline(1, color="k", lw=1, ls=":")
    ax[2].set_ylabel("errors (%)"); ax[2].set_xlabel("concurrent users (1 request per user per second + response time)")
    for a in ax:
        a.grid(alpha=.3)
        if max_users:
            a.axvline(max_users, color="#2b8a3e", lw=1.5, alpha=.7)
    ax[0].set_title(f"Step load test: max {max_users} concurrent users at p95 <= {SLO_P95_MS:.0f} ms and < 1% errors")
    fig.tight_layout(); fig.savefig(folder / "step_test.png", dpi=160)
    return summary


def failure_test(folder, h):
    """Uses the client-side (Locust) record of every answer's source: model / cache / fallback."""
    ev = json.loads((folder / "events.json").read_text())
    t0 = next(e["start_epoch"] for e in ev if e["event"] == "end")
    off = next(e["t"] for e in ev if e["event"] == "model OFF")
    on = next(e["t"] for e in ev if e["event"] == "model ON")
    off_req = next((e["t"] for e in ev if e["event"] == "model OFF requested"), off)
    on_req = next((e["t"] for e in ev if e["event"] == "model ON requested"), on)
    raw = pd.read_csv(folder / "locust_stats_history.csv")
    for c in raw.columns:
        if c not in ("Type", "Name"):
            raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw["t"] = raw["Timestamp"] - t0
    per = raw[raw["Name"] != "Aggregated"].copy()
    per["source"] = per["Name"].str.extract(r"\[(\w+)\]")[0].fillna("other")
    # cumulative counts per source -> answers per second (5 s rolling)
    cum = per.pivot_table(index="t", columns="source", values="Total Request Count", aggfunc="last").sort_index().ffill().fillna(0)
    rate = cum.diff().clip(lower=0).rolling(5, min_periods=1).sum()
    for c in ("model", "fallback", "cache"):
        if c not in rate:
            rate[c] = 0.0
    tot = rate[["model", "fallback", "cache"]].sum(axis=1).replace(0, float("nan"))
    tl = pd.DataFrame({"t": rate.index, "fallback_share": (rate["fallback"] / tot).values, "model_share": (rate["model"] / tot).values})
    agg = raw[raw["Name"] == "Aggregated"].sort_values("t")
    tl.to_csv(folder / "failure_timeline.csv", index=False)
    phase = lambda t: "before" if t < off_req else ("outage" if off + 10 <= t < on_req else ("after" if t >= on + 30 else "transition"))
    tl["phase"] = tl.t.map(phase)
    rec = tl[(tl.t > on) & (tl.fallback_share < 0.05)]
    req, fail = agg["Total Request Count"].iloc[-1], agg["Total Failure Count"].iloc[-1]
    summary = {"test": "failure", "model_off_requested_s": off_req, "model_off_live_s": off, "model_on_requested_s": on_req,
               "model_on_live_s": on, "client_requests": int(req), "client_failures": int(fail),
               "client_error_rate": round(fail / req, 4) if req else None,
               "fallback_share_by_phase": tl.groupby("phase")["fallback_share"].mean().round(4).to_dict(),
               "recovery_s_after_model_on": round(float(rec.t.iloc[0] - on), 1) if len(rec) else None,
               "p95_ms_by_phase": agg.assign(phase=agg.t.map(phase)).groupby("phase")["95%"].median().to_dict()}
    fig, ax = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    ax[0].plot(agg.t, agg["Requests/s"], color="#3b5bdb", label="requests/s"); ax[0].plot(agg.t, agg["Failures/s"], color="#c92a2a", label="failures/s (errors)")
    ax[0].set_ylabel("client req/s"); ax[0].legend(loc="lower left")
    ax[1].plot(tl.t, 100 * tl.fallback_share, color="#c92a2a", label="fallback answers"); ax[1].plot(tl.t, 100 * tl.model_share, color="#2b8a3e", label="model answers")
    ax[1].set_ylabel("% of answers (5 s)"); ax[1].set_ylim(-3, 103); ax[1].legend(loc="center left")
    ax[2].plot(agg.t, agg["95%"], color="#e8590c", label="p95 latency (client)"); ax[2].plot(agg.t, agg["50%"], color="#adb5bd", label="p50")
    ax[2].set_ylabel("ms"); ax[2].legend(loc="upper left"); ax[2].set_xlabel("seconds since start")
    for a in ax:
        a.axvspan(off, on, color="#ffe3e3", alpha=.7); a.axvline(off_req, color="#c92a2a", ls=":", lw=1); a.axvline(on_req, color="#2b8a3e", ls=":", lw=1)
        a.grid(alpha=.3)
    ax[0].set_title("Failure test: model off on both deployments (shaded) -> fallback answers")
    fig.tight_layout(); fig.savefig(folder / "failure_timeline.png", dpi=160)
    return summary


def main(folder):
    folder = Path(folder)
    h = load_history(folder)
    ev = json.loads((folder / "events.json").read_text())
    summary = failure_test(folder, h) if any(e["event"] == "model OFF" for e in ev) else step_test(folder, h)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
