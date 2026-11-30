import pytest

from src.pipelines.run_pipeline import ORDER, run_pipeline

from .helpers import make_cfg


@pytest.fixture(scope="session")
def smoke_run(tmp_path_factory):
    """Run the whole pipeline once on synthetic data; reused by the serving / monitoring tests."""
    cfg = make_cfg(tmp_path_factory.mktemp("smoke"))
    report = run_pipeline(cfg, ORDER, use_mlflow=False)
    return cfg, report
