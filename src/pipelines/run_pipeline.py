"""Run the whole pipeline, or any part of it, with per-stage timing and a run report.

    python -m src.pipelines.run_pipeline                    # all stages on the real dataset
    python -m src.pipelines.run_pipeline --smoke            # whole chain on synthetic data in .smoke/ (~1 min)
    python -m src.pipelines.run_pipeline --stages ingest,clean,validate
    python -m src.pipelines.run_pipeline --from-stage features
    python -m src.pipelines.run_pipeline --no-mlflow        # skip tracking and registry

Stages
  1 Data engineering : ingest -> clean -> validate -> transform -> store
  2 ML development   : features -> split -> train        (train = model selection, training, evaluation)
  3 MLOps            : register                          (tracking happens inside train; serving and monitoring run separately)

A stage failure stops the run (e.g. a failed validation gate means no model is trained on bad data).
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

from ..config import load_config
from ..data_engineering.clean import run_clean
from ..data_engineering.ingest import run_ingest
from ..data_engineering.store import log_pipeline_run, utcnow
from ..data_engineering.transform import run_transform
from ..data_engineering.validate import run_validate
from ..data_engineering.warehouse import run_store
from ..features import run_features
from ..mlops.registry import register_and_promote
from ..mlops.tracking import Tracker
from ..split import run_split
from ..train import train

ORDER = ["ingest", "clean", "validate", "transform", "store", "features", "split", "train", "register"]
GROUPS = {"ingest": "1 data engineering", "clean": "1 data engineering", "validate": "1 data engineering",
          "transform": "1 data engineering", "store": "1 data engineering",
          "features": "2 ml development", "split": "2 ml development", "train": "2 ml development",
          "register": "3 mlops"}


def run_pipeline(cfg: dict, stages: list[str], use_mlflow: bool = True) -> dict:
    run_id = uuid.uuid4().hex[:8]
    results, started = [], utcnow()
    mlflow_on = use_mlflow and cfg["mlflow"].get("enabled", True)

    def run_train():
        with Tracker(cfg, run_name=f"pipeline-{run_id}", enabled=mlflow_on) as tracker:
            return train(cfg, tracker)

    def run_register():
        if not mlflow_on:
            print("[register] skipped (MLflow disabled)")
            return {"skipped": True}
        return register_and_promote(cfg)

    actions = {
        "ingest": lambda: run_ingest(cfg), "clean": lambda: run_clean(cfg),
        "validate": lambda: run_validate(cfg), "transform": lambda: run_transform(cfg),
        "store": lambda: run_store(cfg), "features": lambda: run_features(cfg),
        "split": lambda: run_split(cfg), "train": run_train, "register": run_register,
    }

    print(f"=== pipeline run {run_id} | stages: {', '.join(stages)} | {'SMOKE' if cfg['smoke'] else 'full'} ===")
    status = "success"
    for stage in stages:
        t0, t_iso = time.time(), utcnow()
        print(f"\n--- [{GROUPS[stage]}] {stage} ---")
        try:
            actions[stage]()
            res = {"stage": stage, "status": "success"}
        except Exception as exc:
            res = {"stage": stage, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            status = "failed"
        res["duration_s"] = round(time.time() - t0, 2)
        results.append(res)
        try:  # lineage in the warehouse is best-effort and must never mask the real error
            if stage != "ingest" or Path(cfg["paths"]["warehouse_db"]).parent.exists():
                log_pipeline_run(cfg["paths"]["warehouse_db"], run_id, stage, res["status"], t_iso,
                                 res["duration_s"], res.get("error", ""))
        except Exception:
            pass
        if res["status"] == "failed":
            print(f"\nSTAGE FAILED: {stage}\n{res['error']}")
            break

    report = {"run_id": run_id, "status": status, "started_at": started, "finished_at": utcnow(),
              "smoke": cfg["smoke"], "stages": results}
    out = Path(cfg["paths"]["reports"]) / f"pipeline_run_{run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\n=== run {run_id}: {status} | report: {out} ===")
    return report


def main():
    ap = argparse.ArgumentParser(description="Run the credit-risk pipeline")
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true", help="synthetic data, tiny search, outputs under .smoke/")
    ap.add_argument("--stages", default=None, help=f"comma-separated subset of: {','.join(ORDER)}")
    ap.add_argument("--from-stage", default=None, choices=ORDER)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, smoke=args.smoke)
    if args.stages:
        stages = [s.strip() for s in args.stages.split(",")]
        bad = [s for s in stages if s not in ORDER]
        if bad:
            ap.error(f"unknown stage(s): {bad}")
    else:
        stages = ORDER[ORDER.index(args.from_stage):] if args.from_stage else ORDER
    report = run_pipeline(cfg, stages, use_mlflow=not args.no_mlflow)
    raise SystemExit(0 if report["status"] == "success" else 1)


if __name__ == "__main__":
    main()
