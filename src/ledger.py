"""ledger.py — experiment ledger, per frozen protocol requirement."""
import json
import subprocess
import datetime
import os

LEDGER_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "experiment_ledger.jsonl")


def code_version():
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=os.path.dirname(__file__),
                                     stderr=subprocess.DEVNULL).decode().strip()
        return h
    except Exception:
        return "no-git-repo (standalone reconstruction, no VCS initialized)"


def log_entry(**kwargs):
    entry = {
        "timestamp_utc": datetime.datetime.utcnow().isoformat(),
        "code_version": code_version(),
    }
    entry.update(kwargs)
    os.makedirs(os.path.dirname(LEDGER_PATH), exist_ok=True)
    with open(LEDGER_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry
