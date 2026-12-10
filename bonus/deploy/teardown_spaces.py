"""Shut SenseTrack down after the demo (assignment rule): pause every Space, or delete them with --delete."""
import json, os, sys
from pathlib import Path

from huggingface_hub import HfApi

sec = json.loads(Path(__file__).with_name("secrets.local.json").read_text())
api = HfApi(token=os.environ["HF_TOKEN"])
for rid in sec["SPACES"]:
    if "--delete" in sys.argv:
        api.delete_repo(rid, repo_type="space", missing_ok=True); print("deleted", rid)
    else:
        api.pause_space(rid); print("paused", rid)
