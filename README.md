# DEPI Multi-Domain Churn Intelligence Platform

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-FF6600?style=for-the-badge&logo=xgboost&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Azure](https://img.shields.io/badge/Azure-Cloud-0078D4?style=for-the-badge&logo=microsoftazure&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Helm-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-Integration-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)
![WebSocket](https://img.shields.io/badge/WebSocket-Real--time-010101?style=for-the-badge&logo=socket.io&logoColor=white)

[![Build Status](https://img.shields.io/github/actions/workflow/status/depi-team/churn-prediction/ci.yml?branch=main&style=flat-square)](https://github.com/depi-team/churn-prediction/actions)
[![Coverage](https://img.shields.io/badge/coverage-85%25-brightgreen?style=flat-square)](https://github.com/depi-team/churn-prediction)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat-square)](CONTRIBUTING.md)

**A comprehensive multi-domain AI platform for predicting churn across government ministries and enterprises.**

[Features](#-features) • [Quick Start](#-quick-start) • [Domains](#-supported-domains) • [Architecture](#-architecture) • [API](#-api-reference) • [Dashboard](#-dashboard) • [Deployment](#-deployment)

</div>

---

## 📋 Table of Contents

- [Features](#-features)
- [Project Overview](#-project-overview)
- [Architecture](#-architecture)
- [Quick Start](#-quick-start)
- [Installation](#-installation)
- [Usage](#-usage)
- [API Reference](#-api-reference)
- [Dashboard](#-dashboard)
- [Deployment](#-deployment)
- [Monitoring](#-monitoring)
- [Testing](#-testing)
- [Project Structure](#-project-structure)
- [Team](#-team)
- [Contributing](#-contributing)
- [License](#-license)

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 🤖 Machine Learning
- **XGBoost** classifier for high accuracy
- **Deep Learning** (PyTorch) neural network
- **Ensemble** model combining multiple algorithms
- **AutoML** with Optuna hyperparameter tuning
- **SHAP** explainability for model interpretation

</td>
<td width="50%">

### ☁️ Cloud & DevOps
- **Azure** full cloud integration
- **Docker** containerization
- **Kubernetes** with Helm charts
- **CI/CD** with GitHub Actions
- **MLflow** experiment tracking

</td>
</tr>
<tr>
<td width="50%">

### 🔌 API & Integration
- **FastAPI** REST endpoints
- **WebSocket** real-time updates
- **OData Feed** for Power BI
- Batch processing
- Prometheus metrics

</td>
<td width="50%">

### 📊 Dashboard & Reporting
- **Streamlit** interactive dashboard
- **Power BI** integration
- **Grafana** monitoring
- PDF report generation
- Real-time visualizations

</td>
</tr>
<tr>
<td width="50%">

### 📱 Notifications
- **Email** alerts (SMTP)
- **SMS** via Twilio/Vonage
- Intelligent alert rules engine
- Bilingual support (EN/AR)
- Threshold-based triggers

</td>
<td width="50%">

### 🏢 Multi-Domain Support
- **Telecom** - Customer churn
- **Education** - Student dropout
- **Health** - Treatment discontinuation
- **Supply** - Card inactivity
- **Electricity** - Payment default

</td>
</tr>
</table>

---

## 🎯 Project Overview

This project creates an intelligent data pipeline that integrates AI models to predict customer churn for telecom services. By combining technical datasets with business data, the system identifies at-risk customers before they leave, enabling proactive retention strategies.

### Key Metrics Achieved

| Metric | Value |
|--------|-------|
| **Model Accuracy** | 99.17% |
| **ROC-AUC Score** | 99.17% |
| **API Response Time** | < 50ms |
| **Test Coverage** | 85%+ |

---

## 🏗 Architecture

```mermaid
flowchart TB
    subgraph DataSources[Data Sources]
        CSV[CSV Files]
        AzureBlob[Azure Blob Storage]
        EventHub[Azure Event Hub]
    end

    subgraph Preprocessing[Data Preprocessing]
        Cleaner[Data Cleaner]
        Engineer[Feature Engineer]
        Pipeline[Processing Pipeline]
    end

    subgraph Models[ML Models]
        XGBoost[XGBoost]
        DL[Deep Learning]
        Ensemble[Ensemble]
    end

    subgraph Tracking[MLflow]
        Experiments[Experiments]
        Registry[Model Registry]
    end

    subgraph Services[Services]
        API[FastAPI]
        Dashboard[Streamlit]
        Airflow[Apache Airflow]
    end

    subgraph Monitoring[Monitoring]
        Prometheus[Prometheus]
        Grafana[Grafana]
        Drift[Drift Detection]
    end

    DataSources --> Preprocessing
    Preprocessing --> Models
    Models --> Tracking
    Models --> Services
    Services --> Monitoring
```

### Data Flow

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Technical Data │    │ Behavioral Data │    │Transaction Data │
└────────┬────────┘    └────────┬────────┘    └────────┬────────┘
         │                      │                      │
         └──────────────────────┼──────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │   Feature Extraction  │
                    │      (SQL + Python)   │
                    └───────────┬───────────┘
                                │
                    ┌───────────▼───────────┐
                    │   Data Preprocessing  │
                    │   (Cleaning, Scaling) │
                    └───────────┬───────────┘
                                │
                    ┌───────────▼───────────┐
                    │     ML Models         │
                    │  (XGBoost + DL)       │
                    └───────────┬───────────┘
                                │
         ┌──────────────────────┼──────────────────────┐
         │                      │                      │
┌────────▼────────┐  ┌──────────▼──────────┐  ┌───────▼────────┐
│   FastAPI REST  │  │  Airflow Pipeline   │  │   Streamlit    │
│      API        │  │    (Automation)     │  │   Dashboard    │
└─────────────────┘  └─────────────────────┘  └────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Docker & Docker Compose
- Git

### One-Command Setup

```bash
# Clone repository
git clone https://github.com/depi-team/churn-prediction.git
cd churn-prediction

# Start with Docker Compose
docker-compose -f docker-compose.full.yml up -d
```

Access the services:
- **API**: http://localhost:8000
- **Dashboard**: http://localhost:8501
- **Airflow**: http://localhost:8080
- **Grafana**: http://localhost:3000

---

## 📦 Installation

### Option 1: Local Development

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate environment
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run preprocessing
python -m src.preprocessing.pipeline

# 5. Train model
python -m src.models.train

# 6. Start API server
uvicorn src.api.main:app --reload --port 8000

# 7. Launch dashboard (new terminal)
streamlit run dashboard/app.py
```

### Option 2: Docker

```bash
# Build images
docker build -t churn-api:latest .
docker build -f Dockerfile.dashboard -t churn-dashboard:latest .

# Run containers
docker run -d -p 8000:8000 churn-api:latest
docker run -d -p 8501:8501 churn-dashboard:latest
```

### Option 3: Kubernetes

```bash
# Add Helm repo (if using external charts)
helm repo add bitnami https://charts.bitnami.com/bitnami

# Install with Helm
helm install churn-prediction ./kubernetes/helm/churn-prediction \
  --namespace churn \
  --create-namespace
```

---

## 💻 Usage

### Data Preparation

Place your raw datasets in `data/raw/`:

| File | Description |
|------|-------------|
| `technical_data.csv` | Network/service technical metrics |
| `behavioral_data.csv` | Customer usage patterns |
| `transaction_data.csv` | Billing and payment history |

### Running the Pipeline

```bash
# Step 1: Preprocess data
python -m src.preprocessing.pipeline

# Step 2: Train XGBoost model
python -m src.models.train

# Step 3: Train Deep Learning model (optional)
python -m src.models.deep_learning

# Step 4: Evaluate models
python -m src.models.evaluate

# Step 5: Run ensemble comparison
python -m src.models.ensemble
```

### Making Predictions

```python
from src.models.predict import ChurnPredictor

# Initialize predictor
predictor = ChurnPredictor()

# Single prediction
result = predictor.predict({
    'customer_id': 'CUST001',
    'tenure': 24,
    'monthly_charges': 70.5,
    'total_charges': 1692.0,
    'usage_frequency': 45,
    'complaints_count': 2,
    'payment_delays': 1,
    # ... other features
})

print(f"Churn Probability: {result['churn_probability']:.2%}")
print(f"Risk Level: {result['risk_level']}")
```

---

## 📡 API Reference

### Base URL

```
http://localhost:8000
```

### Endpoints

#### Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-01-15T10:30:00Z"
}
```

#### Single Prediction
```http
POST /predict
Content-Type: application/json
```

**Request:**
```json
{
  "customer_id": "CUST001",
  "tenure": 24,
  "monthly_charges": 70.5,
  "total_charges": 1692.0,
  "usage_frequency": 45,
  "complaints_count": 2,
  "payment_delays": 1,
  "satisfaction_score": 3.5,
  "support_tickets": 3,
  "last_interaction_days": 15,
  "avg_call_duration": 12.5,
  "data_usage_gb": 45.0
}
```

**Response:**
```json
{
  "customer_id": "CUST001",
  "churn_probability": 0.73,
  "prediction": 1,
  "prediction_label": "Churn",
  "risk_level": "High",
  "confidence": 0.73,
  "retain_probability": 0.27
}
```

#### Batch Prediction
```http
POST /batch-predict
Content-Type: application/json
```

**Request:**
```json
{
  "customers": [
    { "customer_id": "CUST001", ... },
    { "customer_id": "CUST002", ... }
  ]
}
```

#### Model Information
```http
GET /model-info
```

### API Examples

<details>
<summary><b>cURL Examples</b></summary>

```bash
# Health check
curl -X GET http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST001",
    "tenure": 24,
    "monthly_charges": 70.5,
    "total_charges": 1692.0,
    "usage_frequency": 45,
    "complaints_count": 2,
    "payment_delays": 1,
    "satisfaction_score": 3.5,
    "support_tickets": 3,
    "last_interaction_days": 15,
    "avg_call_duration": 12.5,
    "data_usage_gb": 45.0,
    "avg_payment_delay_days": 5,
    "revenue_per_month": 70.5,
    "total_issues": 5,
    "data_per_usage": 1.0,
    "service_count": 3,
    "is_month_to_month": 1,
    "is_electronic_check": 0
  }'
```

</details>

<details>
<summary><b>Python Examples</b></summary>

```python
import requests

# Health check
response = requests.get("http://localhost:8000/health")
print(response.json())

# Single prediction
customer = {
    "customer_id": "CUST001",
    "tenure": 24,
    "monthly_charges": 70.5,
    # ... other features
}
response = requests.post("http://localhost:8000/predict", json=customer)
print(response.json())
```

</details>

---

## 📊 Dashboard

The Streamlit dashboard provides:

### Pages

| Page | Description |
|------|-------------|
| **Overview** | Key metrics, risk distribution, probability charts |
| **Predict** | Real-time single customer prediction |
| **Analysis** | Feature correlations, churn patterns |
| **Monitoring** | System health, prediction volume |
| **Reports** | Generate PDF reports |

### Screenshots

<details>
<summary><b>View Dashboard Screenshots</b></summary>

#### Overview Page
![Overview](docs/screenshots/dashboard-overview.png)

#### Prediction Page
![Prediction](docs/screenshots/dashboard-predict.png)

#### Analysis Page
![Analysis](docs/screenshots/dashboard-analysis.png)

</details>

### Running the Dashboard

```bash
streamlit run dashboard/app.py --server.port 8501
```

---

## 🚢 Deployment

### Azure Deployment

```bash
# Deploy infrastructure with Bicep
cd infrastructure
./deploy.sh prod eastus

# Or using Azure CLI directly
az deployment sub create \
  --location eastus \
  --template-file azure/main.bicep \
  --parameters @azure/parameters.json
```

### Kubernetes Deployment

```bash
# Install with Helm
helm install churn-prediction ./kubernetes/helm/churn-prediction \
  --set api.replicaCount=3 \
  --set dashboard.enabled=true \
  --set ingress.enabled=true \
  --set ingress.hosts[0].host=churn.example.com

# Upgrade
helm upgrade churn-prediction ./kubernetes/helm/churn-prediction

# Uninstall
helm uninstall churn-prediction
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `MODEL_PATH` | Path to trained model | `data/processed/churn_model.joblib` |
| `LOG_LEVEL` | Logging level | `INFO` |
| `API_HOST` | API host address | `0.0.0.0` |
| `API_PORT` | API port | `8000` |
| `MLFLOW_TRACKING_URI` | MLflow server URI | `./mlruns` |

---

## 📈 Monitoring

### Grafana Dashboard

Access Grafana at `http://localhost:3000` (admin/admin)

**Available Metrics:**
- Prediction request rate
- Response latency (p50, p95, p99)
- Model accuracy over time
- Churn rate trends
- System resource usage

### Starting Monitoring Stack

```bash
cd monitoring
docker-compose up -d
```

### Prometheus Metrics

The API exposes metrics at `/metrics`:

```
# Prediction counters
churn_predictions_total{risk_level="high"} 150
churn_predictions_total{risk_level="medium"} 320
churn_predictions_total{risk_level="low"} 530

# Latency histogram
prediction_latency_seconds_bucket{le="0.05"} 980
prediction_latency_seconds_bucket{le="0.1"} 995
```

---

## 🧪 Testing

### Running Tests

```bash
# All tests
pytest tests/ -v

# Unit tests only
pytest tests/test_models.py -v

# Integration tests
pytest tests/test_integration.py -v -m integration

# End-to-end tests
pytest tests/test_e2e.py -v -m e2e

# With coverage
pytest tests/ --cov=src --cov-report=html
```

### Test Categories

| Category | Command | Description |
|----------|---------|-------------|
| Unit | `pytest -m "not integration and not e2e"` | Model/utility tests |
| Integration | `pytest -m integration` | Pipeline tests |
| E2E | `pytest -m e2e` | Full API tests |

---

## 📁 Project Structure

```
DEPI/
├── 📂 airflow/                    # Airflow DAGs
│   ├── dags/
│   │   └── churn_pipeline_dag.py
│   └── docker-compose.yml
│
├── 📂 dashboard/                  # Streamlit dashboard
│   └── app.py
│
├── 📂 data/                       # Data storage
│   ├── raw/                       # Raw datasets
│   ├── processed/                 # Processed data & models
│   └── schemas/                   # Data schemas
│
├── 📂 docs/                       # Documentation
│   ├── API_GUIDE.md
│   ├── ARCHITECTURE.md
│   └── MONITORING.md
│
├── 📂 infrastructure/             # IaC templates
│   ├── azure/                     # Azure Bicep
│   │   ├── main.bicep
│   │   └── modules/
│   └── deploy.sh
│
├── 📂 kubernetes/                 # K8s deployment
│   └── helm/
│       └── churn-prediction/
│
├── 📂 mlflow/                     # MLflow config
│   └── docker-compose.yml
│
├── 📂 monitoring/                 # Grafana + Prometheus
│   ├── grafana/
│   └── prometheus/
│
├── 📂 src/                        # Source code
│   ├── api/                       # FastAPI application
│   │   ├── main.py
│   │   └── metrics.py
│   ├── azure/                     # Azure integrations
│   ├── models/                    # ML models
│   │   ├── train.py
│   │   ├── predict.py
│   │   ├── deep_learning.py
│   │   ├── ensemble.py
│   │   └── explainer.py
│   ├── monitoring/                # Drift detection
│   ├── preprocessing/             # Data processing
│   ├── reports/                   # PDF generation
│   └── streaming/                 # Event Hub
│
├── 📂 tests/                      # Test suite
│   ├── conftest.py
│   ├── test_models.py
│   ├── test_integration.py
│   └── test_e2e.py
│
├── 📄 docker-compose.full.yml     # Full stack compose
├── 📄 Dockerfile                  # API container
├── 📄 Dockerfile.dashboard        # Dashboard container
├── 📄 requirements.txt            # Python dependencies
└── 📄 README.md                   # This file
```

---

## 👥 Team

<table>
<tr>
<td align="center">
<b>Ayman Ibrahim Aly</b><br>
<sub>Data Preprocessing & Feature Engineering</sub>
</td>
<td align="center">
<b>Hossam Elbadry Elneny</b><br>
<sub>Model Training & Validation</sub>
</td>
<td align="center">
<b>Mahmoud Farouk Ali</b><br>
<sub>Pipeline Automation (Airflow)</sub>
</td>
</tr>
<tr>
<td align="center">
<b>Mohamed Hassan Sayed</b><br>
<sub>FastAPI Development</sub>
</td>
<td align="center">
<b>Omar Saeed Ali</b><br>
<sub>Dashboard & Monitoring</sub>
</td>
<td align="center">
<b>DEPI Team</b><br>
<sub>Digital Egypt Pioneers Initiative</sub>
</td>
</tr>
</table>

---

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** changes (`git commit -m 'Add amazing feature'`)
4. **Push** to branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

### Development Setup

```bash
# Install dev dependencies
pip install -r requirements.txt

# Run linting
flake8 src/ tests/
black src/ tests/ --check

# Run tests
pytest tests/ -v
```

### Code Style

- Follow PEP 8 guidelines
- Use type hints
- Write docstrings for all functions
- Maintain test coverage above 80%

---

## 📄 License

This project is developed as part of the **DEPI (Digital Egypt Pioneers Initiative)** program.

```
MIT License

Copyright (c) 2024 DEPI Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

---

<div align="center">

**Built with ❤️ by the DEPI Team**

[⬆ Back to Top](#telecom-ai-enhanced-data-pipeline-for-customer-churn-prediction)

</div>
