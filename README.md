# Credit Risk Predictor

Predicts whether a borrower will become seriously delinquent (90+ days past due) within two years, using the Kaggle **Give Me Some Credit** dataset (150,000 borrowers).

## Problem and objective

Lenders need to rank borrowers by default risk. Only 6.7% of borrowers in this dataset default, so the target is imbalanced and accuracy alone is misleading. The objective is to build a leakage-safe pipeline that ranks borrowers well (ROC-AUC and PR-AUC), compare a tuned XGBoost model with a tuned Logistic Regression baseline, and expose the result through SQL analysis, a Power BI dashboard and a Streamlit app.

## Approach

1. **Cleaning:** remove invalid ages (outside 18-100) and 609 duplicate rows, treat the 96/98 placeholder codes in the past-due columns as missing (keeping a flag), cap extreme outliers. 150,000 rows become 148,452.
2. **Features:** the 10 raw features plus 7 engineered ones (placeholder-code flag, missing-income flag, total past-due count, log income, log debt ratio, income per dependent, over-limit flag), 17 in total.
3. **Split:** stratified 80/20 train/test split (118,761 / 29,691 rows); the test set is used once at the end.
4. **Models:** class-weighted Logistic Regression (C tuned by grid search) as a fair baseline, and XGBoost tuned with randomised search (25 iterations) and 5-fold stratified cross-validation on ROC-AUC.
5. **Threshold:** the F1-optimal threshold (0.210) is chosen on out-of-fold training predictions, never on the test set.
6. **Evaluation:** ROC-AUC, PR-AUC, confusion matrix and paired bootstrap 95% confidence intervals (300 resamples of the test set).

## Findings

All numbers are on the held-out test set (29,691 borrowers, 1,997 defaults, base rate 6.7%).

| Metric | XGBoost | Logistic Regression |
|---|---|---|
| ROC-AUC (95% CI) | **0.867** (0.859 to 0.876) | 0.857 (0.849 to 0.866) |
| PR-AUC | **0.415** | 0.392 |
| 5-fold CV ROC-AUC (train) | 0.866 | 0.856 |

<p>
<img src="models/figures/roc_curve.png" width="420" alt="ROC curve">
<img src="models/figures/pr_curve.png" width="420" alt="Precision-recall curve">
</p>

- **Relative ROC-AUC lift of XGBoost over the baseline: 1.1%** (95% CI 0.8% to 1.5%). The improvement is consistent but small: a well-engineered linear model is already close to what XGBoost achieves on this data.
- **No sign of overfitting:** cross-validated AUC (0.866) and test AUC (0.867) agree.
- **Strongest default drivers** (XGBoost gain importance): `total_past_due` (about 0.45), `NumberOfTimes90DaysLate` (about 0.17) and `RevolvingUtilizationOfUnsecuredLines` (about 0.11), followed by the 30-59 and 60-89 day past-due counts. `total_past_due` is the sum of the three past-due columns, so importance is shared between correlated features. Read the ranking as "past delinquency matters most", not as exact per-feature effects.
- **Threshold 0.210:** the model flags 2,507 borrowers (8.4% of the test set). Of those, 40.2% really default (precision, about 6x the 6.7% base rate) and 50.5% of all defaulters are caught (recall). F1 is 0.448.

  | | Predicted no default | Predicted default |
  |---|---|---|
  | **Actual no default** | 26,196 | 1,498 |
  | **Actual default** | 988 | 1,009 |

- **Accuracy is 91.6%, lower than the 93.3% obtained by always predicting "no default".** It is reported only to show why it is the wrong metric here.

<p>
<img src="models/figures/feature_importance.png" width="420" alt="Feature importance">
<img src="models/figures/confusion_matrix.png" width="340" alt="Confusion matrix">
</p>

### What the SQL analysis shows (raw data, 150,000 rows)

| Segment | Default rate |
|---|---|
| Utilisation under 10% / over the limit | 1.8% / 37.2% |
| Never late / 3+ late events | 2.7% / 44.6% |
| Age 25-34 / 65+ | 11.3% / 2.5% |
| Lowest / highest income quartile | 9.2% / 4.6% |
| Over limit and previously 90+ days late (age 35+) | 60.6% |
| Rows with 96/98 placeholder codes (269 rows) | 54.6% |

### Model lift by risk decile (held-out test set)

Borrowers are ranked by predicted probability and split into ten equal groups (`sql/07_model_lift_by_decile.sql`).

| Risk decile (1 = riskiest) | Borrowers | Defaults | Default rate | Lift vs average | Cumulative share of all defaults caught |
|---|---|---|---|---|---|
| 1 | 2,970 | 1,097 | 36.94% | 5.49x | 54.9% |
| 2 | 2,969 | 369 | 12.43% | 1.85x | 73.4% |
| 3 | 2,969 | 191 | 6.43% | 0.96x | 83.0% |
| 4 | 2,969 | 111 | 3.74% | 0.56x | 88.5% |
| 5 | 2,969 | 82 | 2.76% | 0.41x | 92.6% |
| 6 | 2,969 | 48 | 1.62% | 0.24x | 95.0% |
| 7 | 2,969 | 41 | 1.38% | 0.21x | 97.1% |
| 8 | 2,969 | 28 | 0.94% | 0.14x | 98.5% |
| 9 | 2,969 | 19 | 0.64% | 0.10x | 99.4% |
| 10 | 2,969 | 11 | 0.37% | 0.06x | 100.0% |

The default rate falls at every step from decile 1 to decile 10 (36.9% to 0.4%). The riskiest 10% of borrowers contain 55% of all defaults, and the riskiest 30% contain 83%. The safest half of the portfolio holds only 7% of defaults (deciles 6 to 10: 147 of 1,997).

### What the results do and do not show

- They show the model ranks borrowers well (AUC 0.87) and that most of the signal comes from payment history and credit utilisation.
- They do not show the model would perform this well on current lending: the data is from 2011 and the split is random, not time-based.
- Bootstrap intervals reflect test-set sampling noise only, not variation from retraining or from the tuning search.
- Because the hyper-parameter search picked values at the edge of the grid (`learning_rate` 0.01, `n_estimators` 600, `min_child_weight` 20), a wider search might add a little more, but the CV-to-test agreement suggests large gains are unlikely.

## Dashboard

Two report pages built from the scored held-out test set: portfolio risk (default rate by age and utilisation, borrowers by risk band) and model performance (precision, recall, lift, default rate by risk band, prediction outcomes). The images are generated by `dashboard/build_dashboard.py` with the same logic as the Power BI measures in `dashboard/measures.dax`; `dashboard/README.md` explains how to build the interactive Power BI version.

<p>
<img src="dashboard/screenshots/page1_portfolio_risk.png" width="480" alt="Dashboard page 1: portfolio risk">
<img src="dashboard/screenshots/page2_model_performance.png" width="480" alt="Dashboard page 2: model performance">
</p>

## Streamlit app

Score one borrower, score a CSV, or review model performance.

<p>
<img src="docs/app_single.png" width="480" alt="Single borrower scoring">
<img src="docs/app_performance.png" width="480" alt="Model performance tab">
</p>

## End-to-end architecture

The project is organised as three stages. Each stage has a gate: bad data stops the pipeline before training, and a worse model is not promoted to serving.

```mermaid
flowchart LR
    subgraph DE["1. Data engineering"]
        A[cs-training.csv] --> B[ingest<br/>schema check + SHA-256]
        B --> C[(bronze)]
        C --> D[clean]
        D --> E{validate<br/>13 quality gates}
        E -->|pass| F[transform<br/>bands, dtypes]
        F --> G[(silver)]
        G --> H[(SQLite warehouse)]
    end
    subgraph ML["2. ML development"]
        G --> I[features<br/>17 features]
        I --> J[(gold)]
        J --> K[stratified split]
        K --> L[tune LogReg + XGBoost<br/>threshold on OOF]
        L --> M[evaluate<br/>AUC, PR-AUC, bootstrap CI]
    end
    subgraph OPS["3. MLOps"]
        M --> N[MLflow tracking]
        N --> O{registry gate<br/>vs champion}
        O -->|promote| P[champion alias]
        P --> Q[FastAPI + Docker]
        Q --> R[prediction log + /metrics]
        R --> S[drift PSI, performance]
        S -.->|retrain recommended| B
    end
```

| Stage | Step | Code | Output |
|---|---|---|---|
| 1 | Ingest | `src/data_engineering/ingest.py` | `data/bronze/`, manifest with the **data version** (SHA-256) |
| 1 | Clean | `clean.py` (rules in `src/data.py`) | `data/staging/`, `reports/cleaning_report.json` |
| 1 | Validate | `validate.py` | `reports/validation/*.json`; errors stop the run |
| 1 | Transform | `transform.py` | `data/silver/` (types, age and utilisation bands) |
| 1 | Store | `warehouse.py`, `store.py` | `borrowers_clean` + `pipeline_runs` tables in `sql/credit_risk.db` |
| 2 | Features, split | `src/features.py`, `src/split.py` | `data/gold/` features, train and test tables |
| 2 | Train, evaluate | `src/train.py` | `models/` bundle, `metrics.json`, figures, `scored_test.csv`, drift reference |
| 3 | Track, register | `src/mlops/` | MLflow run (params, metrics, figures, model, data version) and a registry version |
| 3 | Serve | `src/serving/` | FastAPI app, Docker image |
| 3 | Monitor | `src/monitoring/` | prediction log, drift and performance reports, Prometheus metrics |

Design decisions:

- **One definition of every transformation.** Cleaning and feature code in `src/data.py` is shared by training and serving. A test pushes raw rows through the serving path and requires the result to equal the training feature table.
- **Lineage.** The SHA-256 of the source file travels through every layer into the model's MLflow tags, `serving_config.json` and the warehouse, so a served model can be traced to its data.
- **Smoke profile.** `--smoke` runs everything on synthetic data under `.smoke/` and cannot overwrite real data or models.
- **Reproducibility.** The new pipeline reproduces the committed run exactly: the same 148,452 cleaned rows and the same 118,761 / 29,691 split, and the test rows are identical (in order) to the committed `scored_test.csv`.

## Repository structure

| Path | Content |
|---|---|
| `README.md` | This file |
| `configs/config.yaml` | Paths, validation rules, training settings, MLflow, serving and monitoring thresholds |
| `data/` | Dataset instructions; pipeline layers `bronze/ staging/ silver/ gold/` are generated and git-ignored |
| `src/data_engineering/` | Stage 1: ingest, clean, validate, transform, store |
| `src/` | `data.py`, `models.py`, `evaluate.py`, `risk.py`, `features.py`, `split.py`, `train.py`, `predict.py`, `export_scores.py` |
| `src/mlops/` | MLflow tracking wrapper and the model registry with a promotion gate |
| `src/serving/` | Model loader (local bundle or registry), scoring service, schemas, FastAPI app |
| `src/monitoring/` | Reference snapshot, PSI drift, prediction log, performance check |
| `src/pipelines/` | `run_pipeline.py`: orchestrates all stages with timing and a run report |
| `scripts/` | `simulate_traffic.py` generates normal or drifted traffic for the API |
| `models/` | Serving bundle (model, threshold, reference stats) and figures from the committed run |
| `notebooks/` | `01_eda.ipynb` and `02_experiments.ipynb` |
| `sql/` | Schema, SQLite loader and 7 analysis queries |
| `dashboard/` | Dashboard image generator, Power BI data contract, DAX measures, screenshots |
| `tests/` | Unit and integration tests for every stage, including API tests |
| `Dockerfile`, `docker-compose.yml`, `monitoring/` | API and pipeline images; MLflow, API, Prometheus and Streamlit stack |
| `Makefile` | Shortcuts (`make help`) |
| `.github/workflows/ci.yml` | Lint, tests, pipeline smoke run, Docker build and test, image publish on tags |
| `app.py` | Streamlit app |

## How to run

Run every command from the repository root.

```bash
pip install -r requirements-dev.txt        # or: make install

# 0. data: download cs-training.csv into data/ (see data/README.md)

# 1. try the whole chain without the dataset (synthetic data, about a minute, outputs in .smoke/)
make smoke

# 2. real run: ingest -> clean -> validate -> transform -> store -> features -> split -> train -> register
make pipeline                              # python -m src.pipelines.run_pipeline
#    or one stage group at a time:  make data  |  make train  |  make register
#    resume from a stage:           python -m src.pipelines.run_pipeline --from-stage features

# 3. experiment tracking UI
make mlflow-ui                             # http://localhost:5000

# 4. serve
make serve                                 # http://localhost:8000/docs
python -m streamlit run app.py             # Streamlit app (same model)

# 5. monitor
make simulate                              # send traffic to the API (add --drift via make simulate-drift)
make drift                                 # PSI report; exit code 2 means retraining is recommended

# 6. tests
make test
```

### With Docker

```bash
docker compose up -d --build mlflow api               # MLflow :5000, API :8000
docker compose --profile train run --rm pipeline       # run the pipeline; model is tracked and registered in MLflow
echo "MODEL_URI=models:/credit-risk-model@champion" > .env && docker compose up -d api   # serve the registry champion
docker compose --profile monitoring up -d              # Prometheus :9090 scrapes the API
```

The repository already contains a trained model, so the API image works without retraining.

### API

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "revolving_utilization": 0.3, "age": 45, "past_due_30_59": 0, "debt_ratio": 0.35,
  "monthly_income": 5400, "open_credit_lines": 8, "times_90_late": 0,
  "real_estate_loans": 1, "past_due_60_89": 0, "dependents": 1, "reference_id": "loan-42"}'
# {"request_id": "...", "default_probability": 0.04, "risk_band": "Low", "flagged_high_risk": false,
#  "model_version": "...", "threshold": 0.21}
```

`/predict/batch`, `/health` (liveness), `/ready` (model loaded), `/model/info`, `/metrics` (Prometheus) and `/model/reload` are also available. Input is validated (age 18-100, non-negative amounts; unknown income may be `null`). Set `API_KEY` to require an `X-API-Key` header on prediction endpoints.

### Model lifecycle

1. `train` logs params, metrics, figures, data version and the model to MLflow.
2. `register` creates a registry version tagged `challenger`. It becomes `champion` only if its test AUC is within `mlflow.promotion.min_delta` of the current champion or better.
3. The API serves `models:/credit-risk-model@champion` (when `MODEL_URI` is set); `POST /model/reload` picks up a new champion without a redeploy.
4. Rollback: `python -m src.mlops.registry promote --version <n>`.

### Monitoring

- **Input and score drift:** the training run stores decile bin edges per feature; `src.monitoring.drift` computes the Population Stability Index against the logged predictions (below 0.1 stable, above 0.25 major shift). Retraining is recommended if the score distribution alerts or at least two features alert.
- **Performance:** credit outcomes arrive months later. Send `reference_id` with each request, then `python -m src.monitoring.performance --labels labels.csv` joins outcomes to predictions and alerts if AUC falls 0.03 below the training test AUC.
- **Service health:** Prometheus metrics for request latency, prediction counts per risk band and the score distribution.

## Limitations and next steps

- The split is random, not time-based, and the data is from 2011, so results may not carry over to current lending.
- A threshold based on F1 ignores the different costs of a missed default and a rejected good borrower.
- The Logistic Regression baseline uses `class_weight="balanced"`, so its probabilities are inflated and only comparable to XGBoost on ranking metrics (AUC, PR-AUC), which is how they are compared here. The decision threshold is applied to XGBoost only.
- No probability calibration or fairness analysis is included. Monitoring covers drift and delayed performance, not model fairness. The model uses age, which is a legally restricted attribute in credit decisions in many jurisdictions, so it would need review before any real use.
- `DebtRatio` is above 5 for about 20% of rows, mostly where income is missing, and is capped at 5 (see `data/README.md`).
- Orchestration is a plain Python runner; for scheduled production runs, wrap the same stage functions in Airflow or Prefect. Data and model artifacts are not versioned with DVC.
- Possible next steps: calibration, SHAP explanations, LightGBM or CatBoost comparison, a cost-based threshold, and a time-based validation.

## Disclaimer

Portfolio project for learning purposes. It is not a real credit decision tool. Please follow the dataset's licence and competition rules on Kaggle.
