# API Usage Guide

## Overview

The Telecom Churn Prediction API provides RESTful endpoints for predicting customer churn probability.

## Base URL

```
http://localhost:8000
```

## Authentication

Currently, the API does not require authentication. For production deployment, implement OAuth2 or API key authentication.

## Endpoints

### 1. Root Endpoint

Get API information.

```http
GET /
```

**Response:**
```json
{
  "name": "Telecom Churn Prediction API",
  "version": "1.0.0",
  "description": "AI-powered customer churn prediction service",
  "endpoints": {
    "predict": "/predict",
    "batch_predict": "/batch-predict",
    "health": "/health",
    "model_info": "/model-info",
    "docs": "/docs"
  }
}
```

### 2. Health Check

Check API and model status.

```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-01-15T10:30:00.000Z"
}
```

### 3. Single Prediction

Predict churn for a single customer.

```http
POST /predict
Content-Type: application/json
```

**Request Body:**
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
  "support_tickets": 2,
  "last_interaction_days": 15,
  "avg_call_duration": 12.5,
  "data_usage_gb": 85.0,
  "avg_payment_delay_days": 5.0,
  "contract_type": "Two year",
  "internet_service": "Fiber optic"
}
```

**Response:**
```json
{
  "customer_id": "CUST001",
  "prediction": 0,
  "prediction_label": "Retain",
  "churn_probability": 0.23,
  "retain_probability": 0.77,
  "confidence": 0.77,
  "risk_level": "Low",
  "predicted_at": "2024-01-15T10:30:00.000Z"
}
```

### 4. Batch Prediction

Predict churn for multiple customers.

```http
POST /batch-predict
Content-Type: application/json
```

**Request Body:**
```json
{
  "customers": [
    {
      "customer_id": "CUST001",
      "tenure": 24,
      "monthly_charges": 70.5,
      "total_charges": 1692.0
    },
    {
      "customer_id": "CUST002",
      "tenure": 6,
      "monthly_charges": 95.0,
      "total_charges": 570.0
    }
  ]
}
```

**Response:**
```json
{
  "predictions": [
    {
      "customer_id": "CUST001",
      "prediction": 0,
      "prediction_label": "Retain",
      "churn_probability": 0.23,
      "confidence": 0.77,
      "risk_level": "Low"
    },
    {
      "customer_id": "CUST002",
      "prediction": 1,
      "prediction_label": "Churn",
      "churn_probability": 0.78,
      "confidence": 0.78,
      "risk_level": "High"
    }
  ],
  "summary": {
    "total_customers": 2,
    "predicted_churn": 1,
    "predicted_retain": 1,
    "churn_rate": 0.5,
    "avg_churn_probability": 0.505,
    "high_risk_count": 1,
    "medium_risk_count": 0,
    "low_risk_count": 1
  }
}
```

### 5. Model Info

Get information about the loaded model.

```http
GET /model-info
```

**Response:**
```json
{
  "model_type": "XGBClassifier",
  "n_features": 18,
  "feature_names": ["tenure", "monthly_charges", ...],
  "trained_at": "2024-01-10T08:00:00.000Z",
  "training_metrics": {
    "accuracy": 0.85,
    "precision": 0.82,
    "recall": 0.78,
    "f1_score": 0.80,
    "roc_auc": 0.89
  }
}
```

## Input Fields Reference

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| customer_id | string | Yes | Unique customer identifier |
| tenure | int | Yes | Months with company (0-100) |
| monthly_charges | float | Yes | Monthly charge amount |
| total_charges | float | Yes | Total charges to date |
| usage_frequency | int | No | Monthly usage frequency (default: 50) |
| complaints_count | int | No | Number of complaints (default: 0) |
| payment_delays | int | No | Late payments count (default: 0) |
| satisfaction_score | float | No | Satisfaction score 1-5 (default: 3.5) |
| support_tickets | int | No | Support tickets opened (default: 0) |
| contract_type | string | No | Contract type (default: "Month-to-month") |
| internet_service | string | No | Internet service type (default: "Fiber optic") |

## Risk Levels

| Level | Probability Range | Action |
|-------|-------------------|--------|
| High | >= 70% | Immediate intervention required |
| Medium | 40% - 69% | Proactive engagement needed |
| Low | < 40% | Standard monitoring |

## Error Codes

| Code | Description |
|------|-------------|
| 200 | Success |
| 400 | Bad Request - Invalid input data |
| 422 | Validation Error - Missing required fields |
| 500 | Internal Server Error |

## cURL Examples

**Single Prediction:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST001",
    "tenure": 24,
    "monthly_charges": 70.5,
    "total_charges": 1692.0
  }'
```

**Health Check:**
```bash
curl "http://localhost:8000/health"
```

## Python Example

```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "customer_id": "CUST001",
        "tenure": 24,
        "monthly_charges": 70.5,
        "total_charges": 1692.0,
        "complaints_count": 2,
        "payment_delays": 1
    }
)

result = response.json()
print(f"Churn Probability: {result['churn_probability']:.1%}")
print(f"Risk Level: {result['risk_level']}")
```

## Rate Limiting

For production deployment, implement rate limiting:
- Single predictions: 100 requests/minute
- Batch predictions: 10 requests/minute
