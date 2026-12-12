"""Deploy SenseTrack to Vercel (free Hobby plan): two model deployments in different regions + one gateway.

    $env:VERCEL_TOKEN = "<token>"
    python bonus/vercel/deploy_vercel.py deploy              # build + deploy everything, write secrets.local.json
    python bonus/vercel/deploy_vercel.py model --off         # failure test: redeploy both models with MODEL_ENABLED=0
    python bonus/vercel/deploy_vercel.py model --on
    python bonus/vercel/deploy_vercel.py dashboard           # public demo dashboard (read-only, no model switch)
    python bonus/vercel/deploy_vercel.py teardown            # delete all projects after the demo

The token is read from the environment only. secrets.local.json (URLs, API keys) is git-ignored.
"""
import json, os, secrets, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
BUILD = HERE / ".build"
SECRETS = HERE / "secrets.local.json"
TOKEN = os.environ.get("VERCEL_TOKEN", "")
MODELS = [("sensetrack-model-fra", "fra1", "model-fra"), ("sensetrack-model-iad", "iad1", "model-iad")]
GATEWAY = ("sensetrack-gateway", "fra1")
DASHBOARD = ("sensetrack-dashboard", "fra1")
NPX = "npx.cmd" if os.name == "nt" else "npx"


def vercel(args, cwd):
    cmd = [NPX, "-y", "vercel@latest", *args, "--token", TOKEN, "--yes"]
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"vercel {' '.join(args[:2])} failed:\n{(r.stdout + r.stderr).replace(TOKEN, '***')[-2000:]}")
    return r.stdout.strip()


def api(path, method="GET"):
    req = Request(f"https://api.vercel.com{path}", method=method, headers={"Authorization": f"Bearer {TOKEN}"})
    with urlopen(req, timeout=60) as r:
        body = r.read()
        return json.loads(body) if body else {}


def production_url(project):
    doms = api(f"/v9/projects/{project}/domains").get("domains", [])
    names = sorted((d["name"] for d in doms if d["name"].endswith(".vercel.app")), key=len)
    return f"https://{names[0]}" if names else None


def stage(src, project, region):
    dst = BUILD / project
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", ".vercel"))
    cfg = json.loads((dst / "vercel.json").read_text())
    cfg["regions"] = [region]
    (dst / "vercel.json").write_text(json.dumps(cfg, indent=2))
    return dst


def deploy_one(src, project, region, env):
    d = stage(src, project, region)
    vercel(["link", "--project", project], cwd=d)
    try:   # production deployments of these projects must be public (no Vercel Authentication wall)
        req = Request(f"https://api.vercel.com/v9/projects/{project}", method="PATCH", data=json.dumps({"ssoProtection": None}).encode(),
                      headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"})
        urlopen(req, timeout=60).read()
    except Exception as e:
        print("  (could not change deployment protection:", e, ")")
    args = ["deploy", "--prod"]
    for k, v in env.items():
        args += ["--env", f"{k}={v}"]
    vercel(args, cwd=d)
    url = production_url(project)
    print(f"  {project} ({region}) -> {url}")
    return url


def load():
    return json.loads(SECRETS.read_text()) if SECRETS.exists() else {}


def deploy_models(enabled):
    with ThreadPoolExecutor(len(MODELS)) as ex:
        return list(ex.map(lambda m: deploy_one(HERE / "model", m[0], m[1], {"MODEL_ENABLED": "1" if enabled else "0", "REPLICA_NAME": m[2]}), MODELS))


def build_dashboard():
    """Stage the public dashboard: the page from bonus/demo, plus the recorded results and graphs (bundled, read-only)."""
    import csv
    src = BUILD / "_dashboard_src"
    shutil.rmtree(src, ignore_errors=True)
    shutil.copytree(HERE / "dashboard", src, ignore=shutil.ignore_patterns("__pycache__", ".vercel", "_static"))
    static = src / "api" / "_static"
    static.mkdir(parents=True)
    shutil.copy(HERE.parent / "demo" / "index.html", static / "index.html")
    res_dir = HERE.parent / "loadtest" / "results"
    out = {"step": None, "failure": None, "images": []}
    steps = sorted(res_dir.glob("step_*/step_summary.csv"))
    if steps:
        best = max(steps, key=lambda p: len(p.read_text().splitlines()))
        with best.open() as f:
            out["step"] = {"run": best.parent.name, "rows": list(csv.DictReader(f)),
                           "summary": json.loads((best.parent / "summary.json").read_text())}
    fails = sorted(res_dir.glob("failure_*/summary.json"))
    if fails:
        out["failure"] = {"run": fails[-1].parent.name, "summary": json.loads(fails[-1].read_text())}
    for p in sorted(res_dir.glob("*/*.png")):
        shutil.copy(p, static / f"{p.parent.name}__{p.name}")
        out["images"].append(f"/results/{p.parent.name}/{p.name}")
    (static / "results.json").write_text(json.dumps(out), encoding="utf-8")
    return src


def main():
    if not TOKEN:
        sys.exit("Set VERCEL_TOKEN first.")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "deploy"
    sec = load()
    if cmd == "deploy":
        sec.setdefault("API_KEYS", ["st_demo_" + secrets.token_hex(8)])
        sec.setdefault("LOADTEST_KEYS", ["st_load_" + secrets.token_hex(8)])
        print("Deploying model services ...")
        urls = deploy_models(True)
        print("Deploying gateway ...")
        gw = deploy_one(HERE / "gateway", GATEWAY[0], GATEWAY[1], {"MODEL_URLS": ",".join(urls), "API_KEYS": ",".join(sec["API_KEYS"]),
                                                                    "LOADTEST_KEYS": ",".join(sec["LOADTEST_KEYS"])})
        sec.update(PLATFORM="vercel", GATEWAY_URL=gw, MODEL_URLS=urls, PROJECTS=[m[0] for m in MODELS] + [GATEWAY[0]])
        SECRETS.write_text(json.dumps(sec, indent=2))
        print("\nGateway:", gw, "\nSecrets (API keys, URLs) saved to", SECRETS)
    elif cmd == "model":
        on = "--on" in sys.argv
        deploy_models(on)
        print("models", "ENABLED" if on else "DISABLED")
    elif cmd == "dashboard":
        print("Deploying the public dashboard ...")
        url = deploy_one(build_dashboard(), DASHBOARD[0], DASHBOARD[1], {
            "GATEWAY_URL": sec["GATEWAY_URL"], "MODEL_URLS": ",".join(sec["MODEL_URLS"]), "API_KEY": sec["API_KEYS"][0]})
        sec["DASHBOARD_URL"] = url
        if DASHBOARD[0] not in sec.get("PROJECTS", []):
            sec["PROJECTS"] = sec.get("PROJECTS", []) + [DASHBOARD[0]]
        SECRETS.write_text(json.dumps(sec, indent=2))
        print("\nDashboard:", url)
    elif cmd == "teardown":
        for p in sec.get("PROJECTS", []):
            try:
                api(f"/v9/projects/{p}", method="DELETE"); print("deleted", p)
            except Exception as e:
                print("could not delete", p, e)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
