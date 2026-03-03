# System Architecture

## Overview

The Telecom Churn Prediction system is designed as a modular, scalable pipeline that integrates data engineering, machine learning, and API services.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           DATA SOURCES                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐                   │
│  │   Technical   │  │  Behavioral   │  │  Transaction  │                   │
│  │     Data      │  │     Data      │  │     Data      │                   │
│  └───────┬───────┘  └───────┬───────┘  └───────┬───────┘                   │
│          │                  │                  │                            │
│          └──────────────────┼──────────────────┘                            │
│                             ▼                                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                        AIRFLOW PIPELINE                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │  Validate   │─▶│   Extract   │─▶│ Preprocess  │─▶│   Predict   │        │
│  │    Data     │  │  Features   │  │    Data     │  │   Churn     │        │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘        │
│                                                              │               │
│                                                              ▼               │
│                                          ┌─────────────┐  ┌─────────────┐   │
│                                          │   Store     │  │   Alert     │   │
│                                          │  Results    │  │   Check     │   │
│                                          └─────────────┘  └─────────────┘   │
├─────────────────────────────────────────────────────────────────────────────┤
│                         ML MODEL LAYER                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                       XGBoost Classifier                              │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                   │  │
│  │  │   Train     │  │   Predict   │  │  Evaluate   │                   │  │
│  │  │   Model     │  │   Churn     │  │   Model     │                   │  │
│  │  └─────────────┘  └─────────────┘  └─────────────┘                   │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
├─────────────────────────────────────────────────────────────────────────────┤
│                          API LAYER                                           │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                        FastAPI Server                                 │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  │  │
│  │  │  /predict   │  │   /batch-   │  │  /health    │  │ /model-info │  │  │
│  │  │             │  │   predict   │  │             │  │             │  │  │
│  │  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘  │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
├─────────────────────────────────────────────────────────────────────────────┤
│                       MONITORING LAYER                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │  Prediction │  │    Drift    │  │   Model     │  │  Streamlit  │        │
│  │   Logger    │  │  Detection  │  │   Metrics   │  │  Dashboard  │        │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Components

### 1. Data Layer

- **Technical Data**: Network metrics, service configurations
- **Behavioral Data**: Usage patterns, customer interactions
- **Transaction Data**: Billing, payments, contracts

### 2. Preprocessing Layer

- **DataCleaner**: Handles missing values, outliers, data types
- **FeatureEngineer**: Creates derived features, scaling, encoding
- **PreprocessingPipeline**: Orchestrates the full preprocessing flow

### 3. ML Model Layer

- **ChurnModelTrainer**: XGBoost training with hyperparameter tuning
- **ChurnPredictor**: Inference engine for predictions
- **ModelEvaluator**: Performance metrics and validation

### 4. API Layer

- **FastAPI Server**: RESTful API for real-time predictions
- **Endpoints**: `/predict`, `/batch-predict`, `/health`, `/model-info`

### 5. Pipeline Automation

- **Apache Airflow**: DAG-based workflow orchestration
- **Tasks**: Data validation, extraction, preprocessing, prediction, alerting

### 6. Monitoring Layer

- **PredictionLogger**: Tracks all predictions
- **DriftDetector**: Monitors feature distribution changes
- **Streamlit Dashboard**: Visual analytics and monitoring

## Data Flow

1. Raw data is loaded from CSV files or databases
2. Airflow DAG triggers daily pipeline execution
3. Data is validated and merged
4. Preprocessing transforms raw data into features
5. XGBoost model generates churn predictions
6. Results are stored and alerts are triggered
7. Dashboard displays real-time analytics

## Technology Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.10+ |
| ML Framework | XGBoost, Scikit-learn |
| API | FastAPI, Uvicorn |
| Orchestration | Apache Airflow |
| Dashboard | Streamlit, Plotly |
| Containerization | Docker, Docker Compose |
| Cloud | Microsoft Azure |

## Scalability Considerations

- Horizontal scaling via containerization
- Batch processing for large datasets
- Caching for frequent predictions
- Database integration for production use
