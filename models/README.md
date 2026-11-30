# models/

Saved models and evaluation outputs from the committed run.

| Item | Content |
|---|---|
| `xgb_credit_risk.joblib` | Tuned XGBoost model (loaded by `src/predict.py`) |
| `logreg_baseline.joblib` | Tuned Logistic Regression baseline pipeline (impute, scale, classifier) |
| `metrics.json` | Test-set metrics, confidence intervals, threshold, confusion matrix, best hyper-parameters. The app's *Model performance* tab shows this file |
| `figures/` | EDA overview, ROC, precision-recall, confusion matrix and feature importance plots. The app shows every PNG here |

## Reproduce

```bash
pip install -r requirements.txt
python -m src.pipelines.run_pipeline
```

- Random seed: 42 (split, cross-validation, search and bootstrap).
- Defaults: 25 randomised-search iterations x 5-fold CV for XGBoost; 4-value grid x 5-fold CV for Logistic Regression. Set `training.n_iter` in `configs/config.yaml` for more tuning.
- Run time: depends on your CPU. The XGBoost search alone is 25 x 5 = 125 model fits at the default settings, and the script prints the total time when it finishes. Use `--smoke` for a quick synthetic-data run in `.smoke/`.
- Writes `metrics.json`, `figures/` and both `.joblib` files here, and `dashboard/powerbi_data/scored_test.csv`.

## Compatibility note

`.joblib` files are pickles, so they must be loaded with a similar scikit-learn and XGBoost version to the one that created them. If loading fails after upgrading libraries, re-run the training command above.

## New files written by the pipeline

`serving_config.json` (threshold, feature list, data version), `reference_stats.json` (training distribution used for drift monitoring) and `run_info.json` (MLflow run). The committed model predates these; the API falls back to `metrics.json` for the threshold.
