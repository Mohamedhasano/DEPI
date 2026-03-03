-- Database Initialization Script
-- ===============================
-- Creates tables for churn prediction application

-- Create schema
CREATE SCHEMA IF NOT EXISTS churn;

-- Customers table
CREATE TABLE IF NOT EXISTS churn.customers (
    customer_id VARCHAR(50) PRIMARY KEY,
    tenure INTEGER,
    phone_service VARCHAR(10),
    multiple_lines VARCHAR(20),
    internet_service VARCHAR(20),
    online_security VARCHAR(25),
    online_backup VARCHAR(25),
    device_protection VARCHAR(25),
    tech_support VARCHAR(25),
    streaming_tv VARCHAR(25),
    streaming_movies VARCHAR(25),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Behavioral data table
CREATE TABLE IF NOT EXISTS churn.customer_behavior (
    id SERIAL PRIMARY KEY,
    customer_id VARCHAR(50) REFERENCES churn.customers(customer_id),
    usage_frequency INTEGER,
    avg_call_duration DECIMAL(10,2),
    data_usage_gb DECIMAL(10,2),
    complaints_count INTEGER,
    support_tickets INTEGER,
    last_interaction_days INTEGER,
    satisfaction_score DECIMAL(3,2),
    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Transaction data table
CREATE TABLE IF NOT EXISTS churn.transactions (
    id SERIAL PRIMARY KEY,
    customer_id VARCHAR(50) REFERENCES churn.customers(customer_id),
    contract_type VARCHAR(20),
    payment_method VARCHAR(50),
    paperless_billing VARCHAR(10),
    monthly_charges DECIMAL(10,2),
    total_charges DECIMAL(10,2),
    payment_delays INTEGER,
    avg_payment_delay_days DECIMAL(10,2),
    transaction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Predictions table
CREATE TABLE IF NOT EXISTS churn.predictions (
    id SERIAL PRIMARY KEY,
    customer_id VARCHAR(50) REFERENCES churn.customers(customer_id),
    prediction INTEGER,
    churn_probability DECIMAL(5,4),
    confidence DECIMAL(5,4),
    risk_level VARCHAR(10),
    model_version VARCHAR(50),
    predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Model metadata table
CREATE TABLE IF NOT EXISTS churn.model_registry (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(100),
    model_version VARCHAR(50),
    model_path VARCHAR(500),
    accuracy DECIMAL(5,4),
    precision_score DECIMAL(5,4),
    recall_score DECIMAL(5,4),
    f1_score DECIMAL(5,4),
    roc_auc DECIMAL(5,4),
    trained_at TIMESTAMP,
    deployed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT TRUE
);

-- Drift alerts table
CREATE TABLE IF NOT EXISTS churn.drift_alerts (
    id SERIAL PRIMARY KEY,
    feature_name VARCHAR(100),
    drift_score DECIMAL(10,6),
    baseline_value DECIMAL(10,4),
    current_value DECIMAL(10,4),
    threshold DECIMAL(10,6),
    alert_level VARCHAR(20),
    detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for better query performance
CREATE INDEX idx_predictions_customer ON churn.predictions(customer_id);
CREATE INDEX idx_predictions_date ON churn.predictions(predicted_at);
CREATE INDEX idx_behavior_customer ON churn.customer_behavior(customer_id);
CREATE INDEX idx_transactions_customer ON churn.transactions(customer_id);

-- Create view for unified customer data
CREATE OR REPLACE VIEW churn.vw_customer_features AS
SELECT 
    c.customer_id,
    c.tenure,
    c.internet_service,
    b.usage_frequency,
    b.complaints_count,
    b.satisfaction_score,
    b.support_tickets,
    b.data_usage_gb,
    t.contract_type,
    t.payment_method,
    t.monthly_charges,
    t.total_charges,
    t.payment_delays,
    p.churn_probability,
    p.risk_level,
    p.predicted_at
FROM churn.customers c
LEFT JOIN churn.customer_behavior b ON c.customer_id = b.customer_id
LEFT JOIN churn.transactions t ON c.customer_id = t.customer_id
LEFT JOIN churn.predictions p ON c.customer_id = p.customer_id;

-- Grant permissions (adjust as needed)
GRANT ALL PRIVILEGES ON SCHEMA churn TO churn_user;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA churn TO churn_user;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA churn TO churn_user;
