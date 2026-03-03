-- ============================================================
-- Telecom Churn Prediction - Feature Extraction SQL Queries
-- ============================================================
-- This script contains SQL queries for extracting features from
-- the telecom customer database for churn prediction modeling.
-- ============================================================

-- ============================================================
-- 1. CUSTOMER BASE FEATURES
-- ============================================================

-- Create unified customer view with all features
CREATE VIEW IF NOT EXISTS vw_customer_features AS
SELECT 
    t.customer_id,
    t.tenure,
    t.phone_service,
    t.multiple_lines,
    t.internet_service,
    t.online_security,
    t.online_backup,
    t.device_protection,
    t.tech_support,
    t.streaming_tv,
    t.streaming_movies,
    b.usage_frequency,
    b.avg_call_duration,
    b.data_usage_gb,
    b.complaints_count,
    b.support_tickets,
    b.last_interaction_days,
    b.satisfaction_score,
    tr.contract_type,
    tr.payment_method,
    tr.paperless_billing,
    tr.monthly_charges,
    tr.total_charges,
    tr.payment_delays,
    tr.avg_payment_delay_days,
    tr.churn
FROM technical_data t
LEFT JOIN behavioral_data b ON t.customer_id = b.customer_id
LEFT JOIN transaction_data tr ON t.customer_id = tr.customer_id;


-- ============================================================
-- 2. USAGE FREQUENCY AGGREGATION
-- ============================================================

-- Usage intensity categories
SELECT 
    customer_id,
    usage_frequency,
    CASE 
        WHEN usage_frequency >= 70 THEN 'High'
        WHEN usage_frequency >= 40 THEN 'Medium'
        WHEN usage_frequency >= 20 THEN 'Low'
        ELSE 'Very Low'
    END AS usage_category,
    CASE 
        WHEN data_usage_gb >= 80 THEN 'Heavy Data User'
        WHEN data_usage_gb >= 40 THEN 'Moderate Data User'
        ELSE 'Light Data User'
    END AS data_usage_category
FROM behavioral_data;


-- Average usage metrics by contract type
SELECT 
    tr.contract_type,
    COUNT(*) as customer_count,
    AVG(b.usage_frequency) as avg_usage_frequency,
    AVG(b.data_usage_gb) as avg_data_usage,
    AVG(b.avg_call_duration) as avg_call_duration
FROM transaction_data tr
JOIN behavioral_data b ON tr.customer_id = b.customer_id
GROUP BY tr.contract_type;


-- ============================================================
-- 3. COMPLAINT HISTORY SUMMARIZATION
-- ============================================================

-- Complaint risk scoring
SELECT 
    customer_id,
    complaints_count,
    support_tickets,
    satisfaction_score,
    CASE 
        WHEN complaints_count >= 4 AND satisfaction_score < 2.5 THEN 'Critical'
        WHEN complaints_count >= 3 OR satisfaction_score < 3.0 THEN 'High Risk'
        WHEN complaints_count >= 2 OR satisfaction_score < 3.5 THEN 'Medium Risk'
        ELSE 'Low Risk'
    END AS complaint_risk_level,
    (complaints_count * 2 + support_tickets) as total_issue_score
FROM behavioral_data;


-- Complaint patterns by internet service type
SELECT 
    t.internet_service,
    COUNT(*) as customer_count,
    AVG(b.complaints_count) as avg_complaints,
    AVG(b.support_tickets) as avg_support_tickets,
    AVG(b.satisfaction_score) as avg_satisfaction
FROM technical_data t
JOIN behavioral_data b ON t.customer_id = b.customer_id
GROUP BY t.internet_service;


-- ============================================================
-- 4. PAYMENT PATTERN ANALYSIS
-- ============================================================

-- Payment behavior categorization
SELECT 
    customer_id,
    payment_method,
    payment_delays,
    avg_payment_delay_days,
    CASE 
        WHEN payment_delays = 0 THEN 'Excellent'
        WHEN payment_delays <= 2 AND avg_payment_delay_days <= 5 THEN 'Good'
        WHEN payment_delays <= 3 AND avg_payment_delay_days <= 10 THEN 'Fair'
        ELSE 'Poor'
    END AS payment_behavior,
    CASE 
        WHEN payment_method IN ('Bank transfer (automatic)', 'Credit card (automatic)') THEN 'Automatic'
        ELSE 'Manual'
    END AS payment_type
FROM transaction_data;


-- Payment method effectiveness analysis
SELECT 
    payment_method,
    COUNT(*) as customer_count,
    AVG(payment_delays) as avg_payment_delays,
    AVG(avg_payment_delay_days) as avg_delay_days,
    SUM(CASE WHEN churn = 1 THEN 1 ELSE 0 END) as churned_customers,
    ROUND(100.0 * SUM(CASE WHEN churn = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) as churn_rate
FROM transaction_data
GROUP BY payment_method
ORDER BY churn_rate DESC;


-- ============================================================
-- 5. TENURE AND VALUE ANALYSIS
-- ============================================================

-- Customer lifetime value segments
SELECT 
    customer_id,
    tenure,
    monthly_charges,
    total_charges,
    CASE 
        WHEN tenure >= 48 THEN 'Long-term'
        WHEN tenure >= 24 THEN 'Established'
        WHEN tenure >= 12 THEN 'Growing'
        ELSE 'New'
    END AS tenure_segment,
    CASE 
        WHEN total_charges >= 3000 THEN 'High Value'
        WHEN total_charges >= 1500 THEN 'Medium Value'
        ELSE 'Low Value'
    END AS value_segment,
    ROUND(total_charges / NULLIF(tenure, 0), 2) as avg_monthly_revenue
FROM vw_customer_features;


-- ============================================================
-- 6. CHURN RISK SCORING
-- ============================================================

-- Comprehensive churn risk features
SELECT 
    cf.customer_id,
    cf.tenure,
    cf.monthly_charges,
    cf.complaints_count,
    cf.payment_delays,
    cf.satisfaction_score,
    cf.contract_type,
    
    -- Risk score components
    CASE WHEN cf.tenure < 12 THEN 3 WHEN cf.tenure < 24 THEN 2 ELSE 0 END as tenure_risk,
    CASE WHEN cf.contract_type = 'Month-to-month' THEN 3 WHEN cf.contract_type = 'One year' THEN 1 ELSE 0 END as contract_risk,
    CASE WHEN cf.complaints_count >= 4 THEN 4 WHEN cf.complaints_count >= 2 THEN 2 ELSE 0 END as complaint_risk,
    CASE WHEN cf.payment_delays >= 4 THEN 4 WHEN cf.payment_delays >= 2 THEN 2 ELSE 0 END as payment_risk,
    CASE WHEN cf.satisfaction_score < 2.5 THEN 4 WHEN cf.satisfaction_score < 3.5 THEN 2 ELSE 0 END as satisfaction_risk,
    
    -- Total risk score (0-18 scale)
    (CASE WHEN cf.tenure < 12 THEN 3 WHEN cf.tenure < 24 THEN 2 ELSE 0 END +
     CASE WHEN cf.contract_type = 'Month-to-month' THEN 3 WHEN cf.contract_type = 'One year' THEN 1 ELSE 0 END +
     CASE WHEN cf.complaints_count >= 4 THEN 4 WHEN cf.complaints_count >= 2 THEN 2 ELSE 0 END +
     CASE WHEN cf.payment_delays >= 4 THEN 4 WHEN cf.payment_delays >= 2 THEN 2 ELSE 0 END +
     CASE WHEN cf.satisfaction_score < 2.5 THEN 4 WHEN cf.satisfaction_score < 3.5 THEN 2 ELSE 0 END) as total_risk_score,
    
    cf.churn
FROM vw_customer_features cf;


-- ============================================================
-- 7. FEATURE ENGINEERING FOR ML MODEL
-- ============================================================

-- Final feature dataset for model training
SELECT 
    customer_id,
    
    -- Numerical features
    tenure,
    usage_frequency,
    avg_call_duration,
    data_usage_gb,
    complaints_count,
    support_tickets,
    last_interaction_days,
    satisfaction_score,
    monthly_charges,
    total_charges,
    payment_delays,
    avg_payment_delay_days,
    
    -- Derived numerical features
    ROUND(total_charges / NULLIF(tenure, 0), 2) as revenue_per_month,
    (complaints_count + support_tickets) as total_issues,
    ROUND(data_usage_gb / NULLIF(usage_frequency, 0), 2) as data_per_usage,
    
    -- Categorical features (to be encoded)
    phone_service,
    multiple_lines,
    internet_service,
    online_security,
    online_backup,
    device_protection,
    tech_support,
    streaming_tv,
    streaming_movies,
    contract_type,
    payment_method,
    paperless_billing,
    
    -- Target variable
    churn
FROM vw_customer_features;


-- ============================================================
-- 8. CHURN ANALYSIS QUERIES
-- ============================================================

-- Churn rate by various dimensions
SELECT 
    contract_type,
    internet_service,
    COUNT(*) as total_customers,
    SUM(churn) as churned_customers,
    ROUND(100.0 * SUM(churn) / COUNT(*), 2) as churn_rate
FROM vw_customer_features
GROUP BY contract_type, internet_service
ORDER BY churn_rate DESC;


-- High-risk customer identification
SELECT 
    customer_id,
    tenure,
    contract_type,
    monthly_charges,
    complaints_count,
    satisfaction_score,
    payment_delays
FROM vw_customer_features
WHERE 
    contract_type = 'Month-to-month'
    AND (complaints_count >= 3 OR satisfaction_score < 3.0)
    AND tenure < 24
ORDER BY complaints_count DESC, satisfaction_score ASC;


-- Monthly charges distribution by churn status
SELECT 
    churn,
    MIN(monthly_charges) as min_charges,
    AVG(monthly_charges) as avg_charges,
    MAX(monthly_charges) as max_charges,
    COUNT(*) as customer_count
FROM vw_customer_features
GROUP BY churn;
