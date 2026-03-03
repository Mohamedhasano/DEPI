# Monitoring Setup Guide

## Overview

This document describes the monitoring infrastructure for the Telecom Churn Prediction system.

## Components

### 1. Prediction Logging

All predictions are logged to `logs/predictions.jsonl` in JSON Lines format.

**Log Entry Format:**
```json
{
  "timestamp": "2024-01-15T10:30:00.000Z",
  "type": "prediction",
  "customer_id": "CUST001",
  "prediction": 1,
  "churn_probability": 0.75,
  "confidence": 0.75,
  "risk_level": "High"
}
```

### 2. Data Drift Detection

The drift detection system monitors feature distributions for changes.

**Setup:**
```python
from src.monitoring.drift import DriftDetector

# Initialize with baseline data
detector = DriftDetector(baseline_data=train_df, threshold=0.05)

# Check new data for drift
results = detector.detect_drift(new_data)

# View drift summary
print(detector.get_drift_summary(results))
```

**Drift Detection Methods:**
- Kolmogorov-Smirnov test for numeric features
- Chi-square test for categorical features
- Jensen-Shannon divergence for distribution comparison

### 3. Model Performance Monitoring

Track model performance over time.

**Key Metrics:**
- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC

**Monitoring Schedule:**
- Real-time: Prediction latency, error rates
- Daily: Prediction volume, risk distribution
- Weekly: Model performance against labeled data
- Monthly: Full model retraining evaluation

### 4. Alert Configuration

**Alert Types:**

| Alert | Trigger | Severity |
|-------|---------|----------|
| High Churn Rate | Batch churn > 30% | Warning |
| High Risk Count | > 20 high-risk customers | Warning |
| Feature Drift | P-value < 0.05 | Warning |
| Model Degradation | Accuracy drop > 5% | Critical |
| API Error Rate | Errors > 1% | Critical |

**Alert Destinations:**
- Log files (`logs/drift_alerts.log`)
- Email notifications (configure in Airflow)
- Dashboard notifications (Streamlit)

### 5. Streamlit Dashboard

Access the monitoring dashboard:

```bash
streamlit run dashboard/app.py
```

**Dashboard Features:**
- Real-time prediction metrics
- Risk distribution visualization
- Model performance charts
- Alert history

## Log Files

| File | Purpose |
|------|---------|
| `logs/api.log` | API server logs |
| `logs/predictions.log` | Prediction tracking |
| `logs/predictions.jsonl` | Structured prediction data |
| `logs/drift_alerts.log` | Drift detection alerts |
| `logs/monitoring.log` | General monitoring logs |

## Airflow Monitoring

Access Airflow UI at `http://localhost:8080`

**Key DAGs:**
- `telecom_churn_prediction_pipeline`: Main daily pipeline

**Task Monitoring:**
- View task execution times
- Check task logs for errors
- Monitor DAG run history

## Health Checks

**API Health:**
```bash
curl http://localhost:8000/health
```

**Expected Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-01-15T10:30:00.000Z"
}
```

## Troubleshooting

### High Prediction Latency
1. Check model size
2. Review feature preprocessing time
3. Consider model optimization

### Drift Detection Alerts
1. Investigate feature changes
2. Compare current vs baseline distributions
3. Consider model retraining

### API Errors
1. Check `logs/api.log` for stack traces
2. Verify model file exists
3. Check input data validation

## Best Practices

1. **Regular Review**: Check dashboards daily
2. **Alert Response**: Investigate critical alerts within 1 hour
3. **Documentation**: Document all alert resolutions
4. **Retraining**: Schedule monthly model retraining
5. **Backup**: Keep model version history
