"""Refresh a sample of public workflow metadata. No tokens or usernames stored."""

from pathlib import Path
import json
import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = "https://api.github.com/repos/scikit-learn/scikit-learn/actions/workflows"
FIELDS = [
    "id",
    "name",
    "event",
    "created_at",
    "updated_at",
    "status",
    "conclusion",
    "run_attempt",
]


def collect(cache=None):
    rows = []
    for workflow in [176496170, 1878380]:
        for page in range(1, 5):
            if cache:
                payload = json.loads((cache / f"{workflow}-{page}").read_text())
            else:
                response = httpx.get(
                    f"{BASE}/{workflow}/runs",
                    params={"per_page": 100, "page": page},
                    timeout=60,
                )
                payload = response.raise_for_status().json()
            for run in payload["workflow_runs"]:
                rows.append({key: run[key] for key in FIELDS})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    collect().to_csv(ROOT / "data/fresh.csv", index=False)
