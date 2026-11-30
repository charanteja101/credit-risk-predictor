"""Model registry: register the trained model and promote it to ``champion`` through a quality gate.

    python -m src.mlops.registry register          # register latest run, gate vs current champion
    python -m src.mlops.registry promote --version 3   # manual promotion / rollback
    python -m src.mlops.registry status

Flow: every trained model becomes a new registry version tagged ``challenger``. It becomes
``champion`` (the alias the API serves) only if its test metric is not worse than the current
champion's by more than ``mlflow.promotion.min_delta``. Rollback = point ``champion`` at an older version.
"""

from __future__ import annotations

import argparse

from ..config import load_config
from ..data_engineering.store import read_json


def should_promote(new_metric: float | None, champion_metric: float | None, min_delta: float) -> tuple[bool, str]:
    """Pure gate logic (unit-tested without MLflow)."""
    if new_metric is None:
        return False, "new model has no logged metric"
    if champion_metric is None:
        return True, "no champion yet"
    diff = new_metric - champion_metric
    if diff >= min_delta:
        return True, f"metric {new_metric:.4f} vs champion {champion_metric:.4f} (delta {diff:+.4f} >= {min_delta:+.4f})"
    return False, f"metric {new_metric:.4f} vs champion {champion_metric:.4f} (delta {diff:+.4f} < {min_delta:+.4f})"


def _client(cfg):
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    return mlflow, MlflowClient()


def _champion(client, name, alias):
    try:
        return client.get_model_version_by_alias(name, alias)
    except Exception:  # alias not set yet
        return None


def register_and_promote(cfg: dict) -> dict:
    m = cfg["mlflow"]
    info = read_json(cfg["paths"]["models"] / "run_info.json")
    if not info.get("model_uri"):
        print("[registry] no MLflow run recorded for the last training (tracking was off): nothing to register")
        return {"registered": False}
    mlflow, client = _client(cfg)
    name, metric = m["registered_model"], m["promotion"]["metric"]

    mv = mlflow.register_model(info["model_uri"], name)
    version = str(mv.version)
    client.set_model_version_tag(name, version, "data_sha256", info.get("data_sha256", ""))
    client.set_model_version_tag(name, version, "threshold", str(info["threshold"]))
    client.set_registered_model_alias(name, m["challenger_alias"], version)

    champ = _champion(client, name, m["champion_alias"])
    new_metric = client.get_run(info["run_id"]).data.metrics.get(metric)
    champ_metric = client.get_run(champ.run_id).data.metrics.get(metric) if champ else None
    ok, reason = should_promote(new_metric, champ_metric, m["promotion"]["min_delta"])
    if ok:
        client.set_registered_model_alias(name, m["champion_alias"], version)
    print(f"[registry] {name} v{version} registered | promoted to '{m['champion_alias']}': {ok} | {reason}")
    return {"registered": True, "version": version, "promoted": ok, "reason": reason,
            "previous_champion": champ.version if champ else None}


def promote_version(cfg: dict, version: str) -> None:
    m = cfg["mlflow"]
    _, client = _client(cfg)
    client.set_registered_model_alias(m["registered_model"], m["champion_alias"], str(version))
    print(f"[registry] {m['registered_model']} v{version} is now '{m['champion_alias']}'")


def status(cfg: dict) -> None:
    m = cfg["mlflow"]
    _, client = _client(cfg)
    name = m["registered_model"]
    versions = client.search_model_versions(f"name='{name}'")
    aliases = {}
    for a in (m["champion_alias"], m["challenger_alias"]):
        mv = _champion(client, name, a)
        aliases[a] = mv.version if mv else None
    print(f"{name}: {len(versions)} version(s) | aliases: {aliases}")


def main():
    ap = argparse.ArgumentParser(description="Model registry operations")
    ap.add_argument("action", choices=["register", "promote", "status"])
    ap.add_argument("--version")
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, smoke=args.smoke)
    if args.action == "register":
        register_and_promote(cfg)
    elif args.action == "promote":
        if not args.version:
            ap.error("--version is required for promote")
        promote_version(cfg, args.version)
    else:
        status(cfg)


if __name__ == "__main__":
    main()
