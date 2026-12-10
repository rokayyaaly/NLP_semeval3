"""Run the SenseTrack load tests against the deployed gateway and keep all raw data.

    python bonus/loadtest/run_tests.py step       # step test: find the maximum number of concurrent users
    python bonus/loadtest/run_tests.py failure    # failure test: model switched off mid-run, then back on
    python bonus/loadtest/run_tests.py both

Raw data goes to bonus/loadtest/results/<test>_<timestamp>/:
  locust_stats.csv, locust_stats_history.csv, locust_failures.csv, locust_report.html   (client side)
  gateway_metrics.jsonl (gateway /metrics every 5 s), gateway_history.json, events.json  (server side)
Then run analyze.py on the folder to get the tables and graphs.
"""
import json, os, subprocess, sys, threading, time
from datetime import datetime
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
VERCEL_SECRETS = HERE.parent / "vercel" / "secrets.local.json"
sec = json.loads((VERCEL_SECRETS if VERCEL_SECRETS.exists() else HERE.parent / "deploy" / "secrets.local.json").read_text())
PLATFORM = sec.get("PLATFORM", "hf-spaces")
GATEWAY, LOAD_KEY, ADMIN = sec["GATEWAY_URL"], sec["LOADTEST_KEYS"][0], sec.get("ADMIN_TOKEN", "")


def poll_metrics(out, stop):
    with open(out, "a", encoding="utf-8") as f:
        while not stop.is_set():
            try:
                m = requests.get(f"{GATEWAY}/metrics", timeout=10).json()
                f.write(json.dumps({"ts": time.time(), **m}) + "\n"); f.flush()
            except Exception as e:
                f.write(json.dumps({"ts": time.time(), "poll_error": str(e)}) + "\n")
            stop.wait(5)


def admin_model(enabled):
    if PLATFORM == "vercel":   # serverless: switch the model off/on by redeploying both model services
        r = subprocess.run([sys.executable, str(HERE.parent / "vercel" / "deploy_vercel.py"), "model", "--on" if enabled else "--off"],
                           capture_output=True, text=True)
        return {"returncode": r.returncode, "output": r.stdout[-300:]}
    r = requests.post(f"{GATEWAY}/admin/model", json={"enabled": enabled}, headers={"X-Admin-Token": ADMIN}, timeout=30)
    return r.json()


def run(test):
    folder = HERE / "results" / f"{test}_{datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True)
    if PLATFORM != "vercel":
        requests.post(f"{GATEWAY}/admin/cache/clear", headers={"X-Admin-Token": ADMIN}, timeout=30)
        admin_model(True)
    env = dict(os.environ, SENSETRACK_KEY=LOAD_KEY)
    if test == "step":
        env.setdefault("LOAD_SHAPE", "step")
        env.setdefault("STEP_USERS", "10"); env.setdefault("STEP_SECONDS", "60"); env.setdefault("MAX_USERS", "300")
    else:
        env.update(LOAD_SHAPE="constant", CONSTANT_USERS=env.get("CONSTANT_USERS", "20"), RUN_SECONDS=env.get("RUN_SECONDS", "240"))
    stop, events = threading.Event(), []
    poller = threading.Thread(target=poll_metrics, args=(folder / "gateway_metrics.jsonl", stop), daemon=True)
    poller.start()
    cmd = [sys.executable, "-m", "locust", "-f", str(HERE / "locustfile.py"), "--headless", "--host", GATEWAY,
           "--csv", str(folder / "locust"), "--csv-full-history", "--html", str(folder / "locust_report.html"),
           "--only-summary"]
    t0 = time.time()
    events.append({"t": 0, "event": "start", "test": test, "env": {k: env[k] for k in env if k in (
        "LOAD_SHAPE", "STEP_USERS", "STEP_SECONDS", "MAX_USERS", "CONSTANT_USERS", "RUN_SECONDS", "THINK_TIME_S")}})
    proc = subprocess.Popen(cmd, env=env)
    if test == "failure":
        off_at, on_at = float(env.get("KILL_AT_S", "60")), float(env.get("RESTORE_AT_S", "150"))
        while time.time() - t0 < off_at:
            time.sleep(1)
        events.append({"t": round(time.time() - t0, 1), "event": "model OFF requested"})
        events.append({"t": round(time.time() - t0, 1), "event": "model OFF", "response": admin_model(False)})
        print(">>> model switched OFF on all replicas")
        while time.time() - t0 < on_at:
            time.sleep(1)
        events.append({"t": round(time.time() - t0, 1), "event": "model ON requested"})
        events.append({"t": round(time.time() - t0, 1), "event": "model ON", "response": admin_model(True)})
        print(">>> model switched ON again")
    proc.wait()
    events.append({"t": round(time.time() - t0, 1), "event": "end", "start_epoch": t0})
    time.sleep(6)
    stop.set(); poller.join()
    try:
        (folder / "gateway_history.json").write_text(json.dumps(requests.get(f"{GATEWAY}/metrics/history", timeout=30).json()))
    except Exception:
        pass   # the serverless gateway keeps no cross-instance history
    (folder / "events.json").write_text(json.dumps(events, indent=2))
    print("raw data in", folder)
    subprocess.run([sys.executable, str(HERE / "analyze.py"), str(folder)])
    return folder


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    for t in (["step", "failure"] if which == "both" else [which]):
        run(t)
