"""
Churn Prediction Pipeline DAG
=============================
Apache Airflow DAG for automated churn prediction pipeline.

This DAG orchestrates:
1. Data extraction and validation
2. Feature preprocessing
3. Batch predictions
4. Results storage and alerting

Schedule: Daily at 6:00 AM UTC
"""

from datetime import datetime, timedelta
import os
import sys
import json

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.dummy import DummyOperator
from airflow.operators.email import EmailOperator
from airflow.models import Variable
from airflow.utils.task_group import TaskGroup

# Default arguments for the DAG
default_args = {
    'owner': 'data-engineering-team',
    'depends_on_past': False,
    'email': ['alerts@company.com'],
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
    'execution_timeout': timedelta(hours=1),
}

# Project paths - can be overridden by Airflow Variables
PROJECT_PATH = Variable.get('PROJECT_PATH', default_var='/opt/airflow/project')
DATA_PATH = Variable.get('DATA_PATH', default_var='/opt/airflow/project/data')


# ============================================================
# Task Functions
# ============================================================

def validate_data_sources(**context):
    """
    Task 1: Validate that all required data sources are available.
    """
    import pandas as pd
    
    raw_dir = os.path.join(DATA_PATH, 'raw')
    required_files = ['technical_data.csv', 'behavioral_data.csv', 'transaction_data.csv']
    
    validation_results = {
        'timestamp': datetime.now().isoformat(),
        'status': 'success',
        'files_validated': [],
        'errors': []
    }
    
    for filename in required_files:
        filepath = os.path.join(raw_dir, filename)
        
        if os.path.exists(filepath):
            # Check file is readable and has data
            try:
                df = pd.read_csv(filepath)
                validation_results['files_validated'].append({
                    'file': filename,
                    'rows': len(df),
                    'columns': len(df.columns)
                })
                print(f"✓ Validated {filename}: {len(df)} rows, {len(df.columns)} columns")
            except Exception as e:
                validation_results['status'] = 'warning'
                validation_results['errors'].append(f"Error reading {filename}: {str(e)}")
        else:
            validation_results['status'] = 'error'
            validation_results['errors'].append(f"File not found: {filename}")
    
    # Push validation results to XCom
    context['ti'].xcom_push(key='validation_results', value=validation_results)
    
    if validation_results['status'] == 'error':
        raise ValueError(f"Data validation failed: {validation_results['errors']}")
    
    return validation_results


def extract_features(**context):
    """
    Task 2: Extract and merge features from raw data sources.
    """
    import pandas as pd
    
    raw_dir = os.path.join(DATA_PATH, 'raw')
    
    print("Loading raw datasets...")
    technical = pd.read_csv(os.path.join(raw_dir, 'technical_data.csv'))
    behavioral = pd.read_csv(os.path.join(raw_dir, 'behavioral_data.csv'))
    transaction = pd.read_csv(os.path.join(raw_dir, 'transaction_data.csv'))
    
    print(f"Technical: {technical.shape}")
    print(f"Behavioral: {behavioral.shape}")
    print(f"Transaction: {transaction.shape}")
    
    # Merge datasets
    print("Merging datasets...")
    df = technical.merge(behavioral, on='customer_id', how='inner')
    df = df.merge(transaction, on='customer_id', how='inner')
    
    print(f"Merged dataset: {df.shape}")
    
    # Save intermediate result
    extracted_path = os.path.join(DATA_PATH, 'processed', 'extracted_features.csv')
    os.makedirs(os.path.dirname(extracted_path), exist_ok=True)
    df.to_csv(extracted_path, index=False)
    
    extraction_stats = {
        'total_records': len(df),
        'total_features': len(df.columns),
        'output_path': extracted_path
    }
    
    context['ti'].xcom_push(key='extraction_stats', value=extraction_stats)
    
    return extraction_stats


def preprocess_data(**context):
    """
    Task 3: Clean and preprocess the extracted data.
    """
    import pandas as pd
    import numpy as np
    
    # Add project path to sys.path
    sys.path.insert(0, os.path.join(PROJECT_PATH, 'src'))
    
    from preprocessing.pipeline import PreprocessingPipeline
    
    # Load extracted data
    extracted_path = os.path.join(DATA_PATH, 'processed', 'extracted_features.csv')
    df = pd.read_csv(extracted_path)
    
    print(f"Preprocessing {len(df)} records...")
    
    # Initialize and run pipeline
    pipeline = PreprocessingPipeline(data_dir=DATA_PATH)
    
    # Check if pipeline already fitted
    pipeline_path = os.path.join(DATA_PATH, 'processed', 'preprocessing_pipeline.joblib')
    
    if os.path.exists(pipeline_path):
        print("Loading existing preprocessing pipeline...")
        pipeline = PreprocessingPipeline.load_pipeline(pipeline_path)
        df_processed = pipeline.transform(df)
    else:
        print("Fitting new preprocessing pipeline...")
        df_processed = pipeline.fit_transform(df)
        pipeline.save_pipeline()
    
    # Save processed data
    processed_path = os.path.join(DATA_PATH, 'processed', 'batch_processed.csv')
    df_processed.to_csv(processed_path, index=False)
    
    preprocessing_stats = {
        'input_records': len(df),
        'output_records': len(df_processed),
        'output_features': len(df_processed.columns),
        'output_path': processed_path
    }
    
    context['ti'].xcom_push(key='preprocessing_stats', value=preprocessing_stats)
    
    print(f"Preprocessing complete: {len(df_processed)} records")
    
    return preprocessing_stats


def run_predictions(**context):
    """
    Task 4: Run batch predictions on processed data.
    """
    import pandas as pd
    
    sys.path.insert(0, os.path.join(PROJECT_PATH, 'src'))
    
    from models.predict import ChurnPredictor
    
    # Load processed data
    processed_path = os.path.join(DATA_PATH, 'processed', 'batch_processed.csv')
    df = pd.read_csv(processed_path)
    
    print(f"Running predictions on {len(df)} customers...")
    
    # Initialize predictor
    model_path = os.path.join(DATA_PATH, 'processed', 'churn_model.joblib')
    predictor = ChurnPredictor(model_path)
    
    # Run batch prediction
    results = predictor.predict(df)
    
    # Save predictions
    predictions_df = pd.DataFrame(results['predictions'])
    predictions_path = os.path.join(DATA_PATH, 'processed', 'batch_predictions.csv')
    predictions_df.to_csv(predictions_path, index=False)
    
    # Summary stats
    summary = results['summary']
    
    context['ti'].xcom_push(key='prediction_summary', value=summary)
    
    print(f"Predictions complete:")
    print(f"  Total customers: {summary['total_customers']}")
    print(f"  Predicted churn: {summary['predicted_churn']}")
    print(f"  Churn rate: {summary['churn_rate']:.2%}")
    print(f"  High risk: {summary['high_risk_count']}")
    
    return summary


def store_results(**context):
    """
    Task 5: Store prediction results and update tracking.
    """
    import pandas as pd
    
    # Get summary from previous task
    ti = context['ti']
    summary = ti.xcom_pull(task_ids='run_predictions', key='prediction_summary')
    
    # Load predictions
    predictions_path = os.path.join(DATA_PATH, 'processed', 'batch_predictions.csv')
    predictions_df = pd.read_csv(predictions_path)
    
    # Create daily report
    report = {
        'run_date': datetime.now().strftime('%Y-%m-%d'),
        'run_timestamp': datetime.now().isoformat(),
        'summary': summary,
        'high_risk_customers': predictions_df[
            predictions_df['risk_level'] == 'High'
        ]['customer_id'].tolist()
    }
    
    # Save report
    reports_dir = os.path.join(DATA_PATH, 'reports')
    os.makedirs(reports_dir, exist_ok=True)
    
    report_path = os.path.join(
        reports_dir, 
        f"prediction_report_{datetime.now().strftime('%Y%m%d')}.json"
    )
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"Report saved to: {report_path}")
    
    context['ti'].xcom_push(key='report_path', value=report_path)
    
    return report


def check_alerts(**context):
    """
    Task 6: Check for alert conditions and trigger notifications.
    """
    ti = context['ti']
    summary = ti.xcom_pull(task_ids='run_predictions', key='prediction_summary')
    
    alerts = []
    
    # Check churn rate threshold
    if summary['churn_rate'] > 0.3:
        alerts.append({
            'type': 'high_churn_rate',
            'message': f"Churn rate {summary['churn_rate']:.2%} exceeds 30% threshold",
            'severity': 'warning'
        })
    
    # Check high risk count
    if summary['high_risk_count'] > 20:
        alerts.append({
            'type': 'high_risk_customers',
            'message': f"{summary['high_risk_count']} high-risk customers detected",
            'severity': 'warning'
        })
    
    if alerts:
        print("ALERTS TRIGGERED:")
        for alert in alerts:
            print(f"  [{alert['severity'].upper()}] {alert['message']}")
    else:
        print("No alerts triggered - all metrics within normal range")
    
    context['ti'].xcom_push(key='alerts', value=alerts)
    
    return alerts


def generate_report(**context):
    """
    Task 7: Generate final pipeline execution report.
    """
    ti = context['ti']
    
    # Gather all stats from previous tasks
    validation_results = ti.xcom_pull(task_ids='validate_data_sources', key='validation_results')
    extraction_stats = ti.xcom_pull(task_ids='extract_features', key='extraction_stats')
    preprocessing_stats = ti.xcom_pull(task_ids='preprocess_data', key='preprocessing_stats')
    prediction_summary = ti.xcom_pull(task_ids='run_predictions', key='prediction_summary')
    alerts = ti.xcom_pull(task_ids='check_alerts', key='alerts')
    
    # Compile final report
    final_report = {
        'pipeline_run': {
            'dag_id': context['dag'].dag_id,
            'run_id': context['run_id'],
            'execution_date': str(context['execution_date']),
            'completed_at': datetime.now().isoformat()
        },
        'validation': validation_results,
        'extraction': extraction_stats,
        'preprocessing': preprocessing_stats,
        'predictions': prediction_summary,
        'alerts': alerts,
        'status': 'success'
    }
    
    # Save final report
    reports_dir = os.path.join(DATA_PATH, 'reports')
    final_report_path = os.path.join(
        reports_dir,
        f"pipeline_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    
    with open(final_report_path, 'w') as f:
        json.dump(final_report, f, indent=2)
    
    print("\n" + "=" * 60)
    print("PIPELINE EXECUTION COMPLETE")
    print("=" * 60)
    print(f"Total records processed: {preprocessing_stats['input_records']}")
    print(f"Predictions generated: {prediction_summary['total_customers']}")
    print(f"Churn rate: {prediction_summary['churn_rate']:.2%}")
    print(f"Report saved to: {final_report_path}")
    print("=" * 60)
    
    return final_report


# ============================================================
# DAG Definition
# ============================================================

with DAG(
    dag_id='telecom_churn_prediction_pipeline',
    default_args=default_args,
    description='Daily churn prediction pipeline for telecom customers',
    schedule_interval='0 6 * * *',  # Daily at 6:00 AM UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=['churn', 'ml', 'prediction', 'telecom'],
    doc_md=__doc__
) as dag:
    
    # Start task
    start = DummyOperator(task_id='start')
    
    # Data validation and extraction group
    with TaskGroup(group_id='data_ingestion') as data_ingestion:
        validate_task = PythonOperator(
            task_id='validate_data_sources',
            python_callable=validate_data_sources,
            provide_context=True
        )
        
        extract_task = PythonOperator(
            task_id='extract_features',
            python_callable=extract_features,
            provide_context=True
        )
        
        validate_task >> extract_task
    
    # Preprocessing task
    preprocess_task = PythonOperator(
        task_id='preprocess_data',
        python_callable=preprocess_data,
        provide_context=True
    )
    
    # Prediction task
    predict_task = PythonOperator(
        task_id='run_predictions',
        python_callable=run_predictions,
        provide_context=True
    )
    
    # Post-processing group
    with TaskGroup(group_id='post_processing') as post_processing:
        store_task = PythonOperator(
            task_id='store_results',
            python_callable=store_results,
            provide_context=True
        )
        
        alert_task = PythonOperator(
            task_id='check_alerts',
            python_callable=check_alerts,
            provide_context=True
        )
        
        report_task = PythonOperator(
            task_id='generate_report',
            python_callable=generate_report,
            provide_context=True
        )
        
        [store_task, alert_task] >> report_task
    
    # End task
    end = DummyOperator(task_id='end')
    
    # Define task dependencies
    start >> data_ingestion >> preprocess_task >> predict_task >> post_processing >> end
