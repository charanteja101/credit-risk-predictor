"""Generate prediction traffic (optionally with drift) to exercise the API and the monitoring loop.

    # against a running API (docker compose up, or uvicorn src.serving.api:app)
    python scripts/simulate_traffic.py --url http://localhost:8000 --n 2000
    python scripts/simulate_traffic.py --url http://localhost:8000 --n 2000 --drift     # shifted population

    # no API needed: score locally with the model bundle and write the same prediction log
    python scripts/simulate_traffic.py --offline --n 2000 --drift

Then:  python -m src.monitoring.drift
Also writes a labels file (reference_id, actual_default) for:  python -m src.monitoring.performance --labels <file>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data import RAW_FEATURES, TARGET  # noqa: E402
from src.data_engineering.store import read_table, table_path  # noqa: E402


def sample_borrowers(cfg, n, seed, drift):
    bronze = read_table(table_path(cfg["paths"]["bronze"], "borrowers", cfg))
    df = bronze[bronze["age"].between(18, 100)].sample(n=n, random_state=seed, replace=n > len(bronze)).reset_index(drop=True)
    if drift:  # a plausible population shift: younger, much more heavily utilised borrowers
        df["RevolvingUtilizationOfUnsecuredLines"] = (df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=1.5) * 0.4 + 0.9)
        df["age"] = (df["age"] * 0.6).clip(lower=18).round()
        df["NumberOfTime30-59DaysPastDueNotWorse"] = df["NumberOfTime30-59DaysPastDueNotWorse"].clip(upper=20) + 1
    df["reference_id"] = df["borrower_id"].astype(str)
    return df


def post(url, payload, api_key=None):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **({"X-API-Key": api_key} if api_key else {})})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--offline", action="store_true", help="score locally and write the prediction log directly")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--drift", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--labels-out", default=None)
    args = ap.parse_args()

    cfg = load_config(smoke=args.smoke)
    df = sample_borrowers(cfg, args.n, args.seed, args.drift)
    labels_out = Path(args.labels_out or Path(cfg["paths"]["reports"]) / "monitoring" / "labels.csv")
    labels_out.parent.mkdir(parents=True, exist_ok=True)
    df[["reference_id", TARGET]].rename(columns={TARGET: "actual_default"}).to_csv(labels_out, index=False)

    if args.offline:
        from src.monitoring.logger import log_predictions
        from src.serving.loader import load_bundle
        from src.serving.service import predict_records

        bundle = load_bundle(models_dir=cfg["paths"]["models"] if args.smoke else None)
        recs = json.loads(df[RAW_FEATURES].to_json(orient="records"))
        preds = predict_records(bundle, recs)
        log_predictions(cfg["paths"]["prediction_log"], "offline-sim", bundle.version, recs, preds, df["reference_id"].tolist())
        print(f"Scored {len(df):,} borrowers offline -> {cfg['paths']['prediction_log']}")
    else:
        key = os.getenv("API_KEY")
        sent = 0
        for i in range(0, len(df), args.batch):
            chunk = df.iloc[i:i + args.batch]
            rows = json.loads(chunk[RAW_FEATURES + ["reference_id"]].to_json(orient="records"))
            post(f"{args.url}/predict/batch", {"borrowers": rows}, key)
            sent += len(rows)
        print(f"Sent {sent:,} borrowers to {args.url}  (predictions are logged by the API)")
    print(f"Labels for the performance check: {labels_out}")


if __name__ == "__main__":
    main()
