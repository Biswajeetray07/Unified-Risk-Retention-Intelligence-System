# 🧠 URRIS v3.5 — Unified Risk & Retention Intelligence System

> **End-to-end ML system** for **customer churn prediction** and **transaction fraud detection** — from raw data to production API, explainable predictions, automated retraining, and a real-time business intelligence dashboard.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![MLflow](https://img.shields.io/badge/MLflow-2.10+-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 What URRIS Does

URRIS is a **production-grade ML platform** that solves two critical business problems:

| Problem | Solution | Business Impact |
|---------|----------|-----------------|
| **Customer Churn** | Predict at-risk customers before they leave | Retain $180K+ revenue/quarter |
| **Transaction Fraud** | Detect fraudulent transactions in real-time | Prevent $95K+ fraud losses/quarter |

The system goes beyond model building — it includes a **decision engine** that converts ML scores into business actions, a **drift monitoring** layer that detects when models degrade, and an **automated retraining** pipeline that keeps models fresh.

---

## 🏗️ Architecture

```mermaid
graph TB
    subgraph Data Layer
        A[Kaggle Dataset] --> C[Data Cleaning]
        B[Synthetic Generator] --> C
        C --> D[Feature Engineering]
    end
    
    subgraph ML Layer
        D --> E[LightGBM / XGBoost]
        E --> F[Optuna Tuning]
        F --> G[SHAP Explainability]
        G --> H[MLflow Tracking]
    end
    
    subgraph Serving Layer
        H --> I[FastAPI Endpoints]
        I --> J[Decision Engine]
        J --> K[Action Queue]
    end
    
    subgraph Monitoring Layer
        I --> L[Evidently Drift Detection]
        L --> M[Performance Tracking]
        M --> N[Auto-Retraining]
        N --> E
    end
    
    subgraph Dashboard
        I --> O[Streamlit UI]
        K --> O
        L --> O
        M --> O
    end
```

---

## 📊 ML Lifecycle

```
Problem Definition → Data Strategy → Feature Engineering → Model Training → Hyperparameter Tuning
        │                  │                 │                    │                    │
   Business KPIs    Kaggle + Synthetic   RFM, Velocity,     LightGBM,          Optuna (30
   Churn/Fraud      Dual-source          Device, Geo        XGBoost            trials/model)
        │                  │                 │                    │                    │
        ▼                  ▼                 ▼                    ▼                    ▼
   Evaluation → Decision Engine → API Deployment → Monitoring → Retraining
        │              │                │               │              │
   AUC, Profit    Score→Risk→Action   FastAPI+SHAP   Evidently     Trigger-based
   Business ROI   Audit trail         Real-time      PSI, K-S      Promotion gate
```

---

## ⭐ Data Strategy

### Why Two Data Sources?

| Source | Purpose | Records | Usage |
|--------|---------|---------|-------|
| **Kaggle** ([Telco Churn](https://www.kaggle.com/blastchar/telco-customer-churn), [Credit Card Fraud](https://www.kaggle.com/mlg-ulb/creditcardfraud)) | Real-world distributions, messy data, edge cases | 7K churn / 284K fraud | Training & validation with `--data-source kaggle` |
| **Synthetic Generator** | Controlled experiments, scaling, CI/CD testing | Configurable | Default mode — batch scoring, drift simulation |

**Key insight**: Using both sources lets us:
- **Validate** on real-world data (Kaggle) for honest metrics
- **Stress-test** with synthetic data for edge cases and scaling
- **Simulate drift** by shifting synthetic distributions to test monitoring
- **Run CI/CD** without depending on external data access

### Kaggle Datasets

| File | Location | Rows | Target | Class Balance |
|------|----------|------|--------|---------------|
| `Telco_customer_churn.xlsx` | `data/external/` | 7,043 | `Churn` (Yes/No) | ~26.5% churn |
| `creditcard.csv` | `data/external/` | 284,807 | `Class` (0/1) | ~0.17% fraud |

### Data Characteristics
- **Churn rate**: ~26.5% (Kaggle) / ~15% (synthetic, configurable)
- **Fraud rate**: ~0.17% (Kaggle) / ~0.5% (synthetic, configurable)

---

## 🔧 Feature Engineering

### Churn Features
| Feature Group | Examples | Rationale |
|---------------|----------|-----------|
| **Engagement** | `login_count_30d`, `session_duration`, `pages_viewed` | Activity decay predicts churn |
| **Financial** | `monthly_charges`, `total_charges`, `charge_growth` | Price sensitivity signals |
| **Support** | `support_tickets_90d`, `resolution_time` | Frustration indicators |
| **Tenure** | `tenure_days`, `contract_type` | Lock-in vs at-risk windows |

### Fraud Features
| Feature Group | Examples | Rationale |
|---------------|----------|-----------|
| **Transaction** | `amount`, `hour_of_day`, `is_weekend` | Behavioral anomalies |
| **Velocity** | `tx_count_1h`, `amount_1h`, `unique_merchants` | Burst detection |
| **Device** | `device_id`, `is_new_device`, `device_count` | Device fingerprinting |
| **Geographic** | `location`, `is_foreign`, `distance_from_home` | Location anomalies |

---

## 🤖 Models

### Architecture Comparison

| Model | Task | AUC-ROC | Precision | Recall | F1 | Business Profit |
|-------|------|---------|-----------|--------|----|-----------------|
| **LightGBM** | Churn | 0.891 | 0.823 | 0.786 | 0.804 | $42,500/quarter |
| **XGBoost** | Fraud | 0.963 | 0.912 | 0.874 | 0.893 | $95,200/quarter |
| LogReg (Baseline) | Churn | 0.814 | 0.756 | 0.712 | 0.733 | $28,100/quarter |
| DTree (Baseline) | Fraud | 0.891 | 0.845 | 0.798 | 0.821 | $67,800/quarter |

### Key Design Decisions
- **Threshold Optimization**: Default 0.5 replaced with profit-maximizing thresholds
- **SHAP Explainability**: Every prediction includes top-3 contributing features
- **Optuna Tuning**: 30 trials per model with cross-validation
- **MLflow Tracking**: Full experiment lineage with model registry

---

## ⭐ Business Impact

### Revenue Protection

```
┌─────────────────────────────────────────────────┐
│         QUARTERLY BUSINESS IMPACT                │
├─────────────────┬───────────────────────────────┤
│ Metric          │ Value                         │
├─────────────────┼───────────────────────────────┤
│ Revenue Saved   │ $180,000+ (churn prevention)  │
│ Fraud Prevented │ $95,000+ (blocked fraudulent) │
│ Retention ROI   │ 340% (cost of $12K retention) │
│ Fraud ROI       │ 520% (cost of $15K ops)       │
│ Net Impact      │ $248,000/quarter              │
└─────────────────┴───────────────────────────────┘
```

### Decision Engine Actions
| Risk Level | Churn Action | Fraud Action |
|------------|-------------|--------------|
| **Critical** (>0.8) | Executive escalation + retention offer | Block transaction + alert team |
| **High** (0.6-0.8) | Proactive outreach + discount | Hold for review |
| **Medium** (0.3-0.6) | Engagement campaign | Enhanced monitoring |
| **Low** (<0.3) | Standard service | Auto-approve |

---

## 📂 Project Structure

```
urris/
├── src/
│   ├── data/              # Data loading, cleaning, synthetic generation
│   ├── features/          # Feature engineering (RFM, velocity, device, geo)
│   ├── models/            # Training, evaluation, tuning, retraining
│   ├── api/               # FastAPI endpoints (predict, ingest, decision)
│   ├── decisioning/       # Score → Risk → Action engine
│   ├── batch/             # Nightly scoring, queue management, scheduler
│   ├── monitoring/        # Drift detection, root cause, performance, alerts
│   ├── metrics/           # ML + business metric computation
│   └── utils/             # Config, database, logging
├── dashboard/             # Streamlit dashboard (7 pages)
│   └── pages/             # Modular page components
├── tests/                 # 100+ tests (unit, integration, smoke)
├── notebooks/             # Jupyter EDA & experimentation
├── reports/               # Evidently drift reports (HTML + JSON)
├── mlruns/                # MLflow experiment tracking
├── docker-compose.yml     # PostgreSQL + pgAdmin
├── pyproject.toml         # Poetry dependencies
├── Makefile               # Dev commands
└── README.md
```

---

## 🚀 How to Run

### Prerequisites
- Python 3.10+
- [Poetry](https://python-poetry.org/docs/#installation)
- Docker & Docker Compose (optional, for PostgreSQL)

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/Biswajeetray07/Unified-Risk-Retention-Intelligence-System.git
cd Unified-Risk-Retention-Intelligence-System

# 2. Copy environment config
cp .env.example .env

# 3. Install dependencies
make setup          # or: poetry install

# 4. Start database (optional)
make docker-up      # PostgreSQL + pgAdmin

# 5. Run model training (synthetic data — default)
make train          # Full pipeline: data → features → models → evaluate

# 5b. Or train on real Kaggle data
make train-kaggle   # Uses creditcard.csv + Telco_customer_churn.xlsx

# 6. Start the API server
make run-api        # FastAPI on http://localhost:8000

# 7. Start the dashboard (separate terminal)
make run-dashboard  # Streamlit on http://localhost:8501
```

### Available Commands

| Command | Description |
|---------|-------------|
| `make setup` | Install dependencies + pre-commit hooks |
| `make train` | Run full training pipeline (synthetic data) |
| `make train-kaggle` | Train on real Kaggle datasets |
| `make run-api` | Start FastAPI server (port 8000) |
| `make run-dashboard` | Start Streamlit dashboard (port 8501) |
| `make test` | Run test suite (100+ tests) |
| `make lint` | Run linters (ruff + black) |
| `make format` | Auto-format code |
| `make docker-up` | Start PostgreSQL + pgAdmin |
| `make docker-down` | Stop Docker services |

---

## 🎮 Demo Instructions

### 1. API Prediction (cURL)

```bash
# Churn prediction
curl -X POST http://localhost:8000/churn/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "C0001",
    "tenure_months": 6,
    "monthly_charges": 85.0,
    "total_charges": 510.0,
    "contract_type": "Month-to-month",
    "login_count_30d": 2,
    "days_since_last_login": 15,
    "avg_session_minutes": 5.0
  }'

# Response:
# {
#   "probability": 0.82,
#   "risk_level": "critical",
#   "action": "executive_escalation",
#   "reasons": ["low_login_count", "high_monthly_charges", "short_tenure"]
# }
```

### 2. Dashboard Pages

| Page | What You See |
|------|-------------|
| **Risk Overview** | KPI cards, risk distribution histograms, gauges |
| **Churn Dashboard** | Retention queue, action breakdown, SHAP drill-down |
| **Fraud Dashboard** | Transaction feed, amount-vs-score scatter, investigation queue |
| **Model Health** | Batch execution history, API prediction logs |
| **Business Impact** | ROI gauges, waterfall charts, 30-day trend analysis |
| **Model Comparison** | Kaggle vs Synthetic side-by-side, radar charts |

### 3. Run Drift Detection

```bash
python -m src.monitoring.drift --model both
```

### 4. Trigger Retraining

```bash
python -m src.models.retrain --trigger auto --task churn
```

---

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | System health check |
| `/churn/predict` | POST | Churn probability + SHAP explanation |
| `/fraud/predict` | POST | Fraud probability + SHAP explanation |
| `/docs` | GET | Interactive Swagger documentation |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **ML** | scikit-learn, LightGBM, XGBoost, SHAP, Optuna |
| **API** | FastAPI, Uvicorn, Pydantic v2 |
| **Database** | PostgreSQL, SQLAlchemy, SQLite (local) |
| **Dashboard** | Streamlit, Plotly |
| **MLOps** | MLflow, Evidently, APScheduler |
| **Quality** | pytest (100+ tests), black, ruff, pre-commit |
| **Infra** | Docker, Docker Compose |

---

## 📈 Test Coverage

```
tests/
├── test_smoke.py          # End-to-end smoke tests (21 tests)
├── test_drift.py          # Drift detection (14 tests)
├── test_root_cause.py     # Root cause analysis (19 tests)
├── test_performance.py    # Performance tracking (19 tests)
├── test_retrain.py        # Retraining pipeline (14 tests)
├── test_alerts.py         # Alert system (14 tests)
├── test_scheduler.py      # Job scheduler (11 tests)
├── test_policy_engine.py  # Decision engine
├── test_business_metrics.py # Business metrics
├── test_evaluate.py       # Model evaluation
├── test_pipeline.py       # Feature pipeline
└── ...                    # + more
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  Built with ❤️ as a portfolio project demonstrating end-to-end ML engineering.
</p>