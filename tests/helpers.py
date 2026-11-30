"""Shared helpers for the test-suite."""

from pathlib import Path

from src.config import ROOT, SMOKE_DIR, load_config


def storage_format():
    """parquet when pyarrow is installed (CI, Docker), csv otherwise, so tests run anywhere."""
    try:
        import pyarrow  # noqa: F401

        return "parquet"
    except ImportError:
        return "csv"


def make_cfg(root, rows=6000, **overrides):
    """A smoke-profile config whose every output path lives under ``root`` (a tmp dir)."""
    ov = {"storage": {"format": storage_format()}, "synthetic_rows": rows,
          "training": {"candidate": "hist_gb", "n_iter": 2, "cv_folds": 3, "bootstrap_resamples": 20},
          "mlflow": {"enabled": False}, "validation": {"min_rows": 500}, "monitoring": {"min_rows": 200}}
    for k, v in overrides.items():
        ov.setdefault(k, {}).update(v) if isinstance(v, dict) else ov.__setitem__(k, v)
    cfg = load_config(smoke=True, overrides=ov)
    smoke_root = ROOT / SMOKE_DIR
    for key, p in list(cfg["paths"].items()):
        if key != "source_csv":
            cfg["paths"][key] = Path(root) / Path(p).relative_to(smoke_root)
    return cfg
