
# End-to-End Credit Risk Prediction Platform

An end-to-end machine learning and MLOps project for predicting **serious delinquency within two years** using the [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) dataset (~150K borrowers).

The project demonstrates a complete ML engineering workflow, covering exploratory data analysis, data validation, feature engineering, model optimization, ensemble learning, experiment tracking, explainability, model governance, API development, containerization, and cloud deployment.

## Model Performance

The final model is a **50/50 soft-voting ensemble of CatBoost and LightGBM**, selected after evaluating individual models and experimenting with different ensemble weighting schemes.

| Metric | Result |
|---|---:|
| ROC-AUC | **0.871** |
| PR-AUC | **0.403** |
| Recall | **75%** |
| Decision Threshold | **0.54** |

The final ensemble achieved a ROC-AUC of 0.871 and PR-AUC of 0.403.

The classification threshold was set to **0.54** to meet the business requirement of at least 75% recall while maximizing precision and F1-score within that constraint.

Individual CatBoost, XGBoost, and LightGBM models were also optimized using Optuna, achieving ROC-AUC scores of approximately 0.866.

## Key Features

- **Data validation:** Pandera
- **Preprocessing:** Scikit-learn pipelines and KNN imputation
- **Feature engineering:** WoE/IV binning, ratio features, and interaction features
- **Models:** CatBoost, XGBoost, LightGBM
- **Hyperparameter optimization:** Optuna
- **Ensemble learning:** 50/50 CatBoost + LightGBM soft voting
- **Experiment tracking:** MLflow
- **Data versioning:** DVC + DagsHub
- **Configuration:** YAML-based parameters
- **Explainability:** SHAP
- **Model governance:** Metric-based model promotion checks
- **Model serving:** Asynchronous FastAPI
- **Input validation:** Pydantic v2
- **Prediction telemetry:** SQLAlchemy + SQLite (local execution only)
- **Rate limiting:** SlowAPI
- **Containerization:** Docker + Docker Compose
- **Testing:** Pytest
- **CI:** GitHub Actions
- **Deployment:** Render

## Architecture

```text
Raw Dataset (~150K borrowers)
          ↓
   Pandera Validation
          ↓
   Exploratory Data Analysis
          ↓
 Preprocessing & Feature Engineering
          ↓
    Model Training
      ├── CatBoost
      ├── XGBoost
      └── LightGBM
          ↓
 Hyperparameter Optimization
        (Optuna)
          ↓
 Evaluation & Ensemble Selection
          ↓
  Final Soft-Voting Ensemble
          ↓
   Model Governance Gate
          ↓
    MLflow Experiment Tracking
          ↓
      Model Artifacts
          ↓
     FastAPI Application
          ↓
   Input Validation (Pydantic)
          ↓
   Credit Risk Prediction
          ↓
   Prediction Telemetry (SQLite)
```

## Experiment Tracking & Data Versioning

- **MLflow:** Tracks model experiments, parameters, and evaluation metrics.
- **DVC:** Versions datasets and tracks data dependencies.
- **DagsHub:** Provides remote experiment and data versioning integration.
- **Optuna:** Optimizes individual model hyperparameters.
- **SHAP:** Explains model predictions and feature contributions.

## Model Governance

A metric-based governance gate checks model evaluation results before promotion. This helps prevent models that fail predefined performance requirements from being approved.

## Configuration

Model and pipeline parameters are centralized in:

```text
config/params.yaml
```

Configuration includes dataset paths, preprocessing settings, model hyperparameters, ensemble settings, and prediction thresholds.

## API

The FastAPI application provides:

| Endpoint | Description |
|---|---|
| `GET /` | Web interface |
| `GET /health` | API and model health |
| `POST /predict` | Credit-risk prediction |

Predictions include:

- Estimated probability of serious delinquency.
- Configured classification threshold.
- Final binary prediction.

Prediction information is also recorded in the SQLite telemetry database when running locally.

## Project Structure

```text
├── config/          # YAML configuration
├── data/            # Dataset
├── models/          # Model artifacts
├── notebooks/       # EDA and experiments
├── scripts/         # Utility scripts
├── src/
│   ├── api/         # FastAPI + database
│   ├── data/        # Data loading + validation
│   ├── features/    # Feature engineering
│   ├── models/      # Training + explainability
│   ├── governance/  # Model approval logic
│   ├── monitoring/  # Prometheus + Evidently components
│   └── utils/       # Configuration
├── tests/           # Automated tests
├── Dockerfile
├── docker-compose.yml
├── data.dvc
└── requirements.txt
```

## Run Locally

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the models:

```bash
python -m src.models.train
```

Start the API:

```bash
uvicorn src.api.main:app --reload
```

Open the application:

```text
http://127.0.0.1:8000
```

## Deployment

The API is deployed on Render.

**Live Demo:** [Credit Risk Prediction Platform](https://end-to-end-credit-risk-platform.onrender.com)

## Current Implementation Status

The core **ML training → evaluation → model serving → prediction** workflow is implemented and deployed.

SQLite prediction logging is available during local execution. Prometheus, Evidently, governance, and PostgreSQL/Docker components are also present as building blocks for extending the platform.

These components are not currently presented as a fully automated production monitoring, drift detection, or model retraining system.

---

**Repository:** `simple-end-to-end-credit-risk-platform`
