"""Deploy SenseTrack to Hugging Face Spaces (free CPU tier): N model replicas + 1 gateway.

Usage (PowerShell):
    $env:HF_TOKEN = "<a Hugging Face token with WRITE access>"
    python bonus/deploy/deploy_spaces.py --replicas 2

Generated secrets (admin token, API keys) are written to bonus/deploy/secrets.local.json, which is git-ignored.
Re-running the script redeploys the code and keeps the existing secrets.
"""
import argparse, json, os, secrets, sys, time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
SECRETS_FILE = Path(__file__).with_name("secrets.local.json")


def space_url(api, repo_id):
    try:
        host = getattr(api.space_info(repo_id), "host", None)
        if host:
            return host.rstrip("/")
    except Exception:
        pass
    owner, name = repo_id.split("/")
    return f"https://{owner.lower()}-{name.lower().replace('_', '-').replace('.', '-')}.hf.space"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="sensetrack")
    ap.add_argument("--replicas", type=int, default=2)
    ap.add_argument("--alert-webhook", default=os.getenv("ALERT_WEBHOOK_URL", ""), help="optional Discord/Slack webhook for alerts")
    a = ap.parse_args()

    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit("Set HF_TOKEN (Write access) first.")
    api = HfApi(token=token)
    user = api.whoami()["name"]

    sec = json.loads(SECRETS_FILE.read_text()) if SECRETS_FILE.exists() else {}
    sec.setdefault("ADMIN_TOKEN", secrets.token_urlsafe(24))
    sec.setdefault("API_KEYS", ["st_demo_" + secrets.token_hex(8)])
    sec.setdefault("LOADTEST_KEYS", ["st_load_" + secrets.token_hex(8)])

    replica_urls = []
    for i in range(1, a.replicas + 1):
        rid = f"{user}/{a.prefix}-model-{i}"
        api.create_repo(rid, repo_type="space", space_sdk="docker", exist_ok=True)
        api.add_space_secret(rid, "ADMIN_TOKEN", sec["ADMIN_TOKEN"])
        api.add_space_variable(rid, "REPLICA_NAME", f"model-{i}")
        api.upload_folder(repo_id=rid, repo_type="space", folder_path=str(ROOT / "services" / "model"),
                          commit_message="Deploy SenseTrack model replica")
        replica_urls.append(space_url(api, rid))
        print("model replica:", rid, "->", replica_urls[-1])

    gid = f"{user}/{a.prefix}-gateway"
    api.create_repo(gid, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_variable(gid, "REPLICA_URLS", ",".join(replica_urls))
    api.add_space_secret(gid, "ADMIN_TOKEN", sec["ADMIN_TOKEN"])
    api.add_space_secret(gid, "API_KEYS", ",".join(sec["API_KEYS"]))
    api.add_space_secret(gid, "LOADTEST_KEYS", ",".join(sec["LOADTEST_KEYS"]))
    if a.alert_webhook:
        api.add_space_secret(gid, "ALERT_WEBHOOK_URL", a.alert_webhook)
    api.upload_folder(repo_id=gid, repo_type="space", folder_path=str(ROOT / "services" / "gateway"),
                      commit_message="Deploy SenseTrack gateway")
    gateway = space_url(api, gid)

    sec.update(GATEWAY_URL=gateway, REPLICA_URLS=replica_urls,
               SPACES=[f"{user}/{a.prefix}-model-{i}" for i in range(1, a.replicas + 1)] + [gid])
    SECRETS_FILE.write_text(json.dumps(sec, indent=2))
    print("\nGateway:", gateway, "  (dashboard at /, API docs at /docs)")
    print("Secrets saved to", SECRETS_FILE, "(git-ignored). Spaces take a few minutes to build;")
    print("check the build logs on huggingface.co, then run:  python bonus/deploy/smoke_test.py")


if __name__ == "__main__":
    main()
