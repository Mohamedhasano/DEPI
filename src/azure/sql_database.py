"""
Azure SQL Database Integration
==============================
Client for Azure SQL Database operations.
"""

import os
from typing import Optional, List, Dict, Any
from datetime import datetime
import pandas as pd

try:
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import Engine
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False

try:
    import pyodbc
    PYODBC_AVAILABLE = True
except ImportError:
    PYODBC_AVAILABLE = False


class AzureSQLDatabase:
    """
    Azure SQL Database client for churn prediction data.
    
    Features:
        - Store customer data
        - Save prediction results
        - Query historical predictions
        - Model registry management
    """
    
    def __init__(self, server: Optional[str] = None,
                 database: Optional[str] = None,
                 username: Optional[str] = None,
                 password: Optional[str] = None,
                 connection_string: Optional[str] = None):
        """
        Initialize Azure SQL Database client.
        
        Args:
            server: Azure SQL server name
            database: Database name
            username: Database username
            password: Database password
            connection_string: Full connection string (alternative)
        """
        if not SQLALCHEMY_AVAILABLE:
            raise ImportError("SQLAlchemy not installed. Run: pip install sqlalchemy")
        
        # Get credentials from environment if not provided
        self.server = server or os.getenv('AZURE_SQL_SERVER')
        self.database = database or os.getenv('AZURE_SQL_DATABASE')
        self.username = username or os.getenv('AZURE_SQL_USERNAME')
        self.password = password or os.getenv('AZURE_SQL_PASSWORD')
        self.connection_string = connection_string or os.getenv('AZURE_SQL_CONNECTION_STRING')
        
        self.engine: Optional[Engine] = None
        self._connect()
    
    def _connect(self) -> None:
        """Establish database connection."""
        if self.connection_string:
            self.engine = create_engine(self.connection_string)
        elif all([self.server, self.database, self.username, self.password]):
            # Build connection string for Azure SQL
            conn_str = (
                f"mssql+pyodbc://{self.username}:{self.password}@"
                f"{self.server}.database.windows.net:1433/{self.database}"
                f"?driver=ODBC+Driver+18+for+SQL+Server"
                f"&Encrypt=yes&TrustServerCertificate=no"
            )
            self.engine = create_engine(conn_str)
        else:
            raise ValueError(
                "Provide either connection_string or server, database, username, and password"
            )
    
    def execute_query(self, query: str, params: Optional[Dict] = None) -> pd.DataFrame:
        """
        Execute a SQL query and return results as DataFrame.
        
        Args:
            query: SQL query string
            params: Query parameters
            
        Returns:
            Query results as DataFrame
        """
        with self.engine.connect() as conn:
            result = pd.read_sql(text(query), conn, params=params)
        return result
    
    def execute_statement(self, statement: str, params: Optional[Dict] = None) -> int:
        """
        Execute a SQL statement (INSERT, UPDATE, DELETE).
        
        Args:
            statement: SQL statement
            params: Statement parameters
            
        Returns:
            Number of affected rows
        """
        with self.engine.connect() as conn:
            result = conn.execute(text(statement), params or {})
            conn.commit()
            return result.rowcount
    
    def save_customer(self, customer_data: Dict[str, Any]) -> bool:
        """
        Save or update customer data.
        
        Args:
            customer_data: Customer information dictionary
            
        Returns:
            Success status
        """
        query = """
        MERGE INTO churn.customers AS target
        USING (SELECT :customer_id AS customer_id) AS source
        ON target.customer_id = source.customer_id
        WHEN MATCHED THEN
            UPDATE SET 
                tenure = :tenure,
                internet_service = :internet_service,
                updated_at = GETDATE()
        WHEN NOT MATCHED THEN
            INSERT (customer_id, tenure, internet_service)
            VALUES (:customer_id, :tenure, :internet_service);
        """
        
        try:
            self.execute_statement(query, customer_data)
            return True
        except Exception as e:
            print(f"Error saving customer: {e}")
            return False
    
    def save_prediction(self, prediction: Dict[str, Any]) -> bool:
        """
        Save a prediction result.
        
        Args:
            prediction: Prediction result dictionary
            
        Returns:
            Success status
        """
        query = """
        INSERT INTO churn.predictions 
        (customer_id, prediction, churn_probability, confidence, risk_level, model_version)
        VALUES 
        (:customer_id, :prediction, :churn_probability, :confidence, :risk_level, :model_version)
        """
        
        try:
            self.execute_statement(query, prediction)
            return True
        except Exception as e:
            print(f"Error saving prediction: {e}")
            return False
    
    def save_predictions_batch(self, predictions: List[Dict[str, Any]]) -> int:
        """
        Save multiple predictions in batch.
        
        Args:
            predictions: List of prediction dictionaries
            
        Returns:
            Number of saved predictions
        """
        df = pd.DataFrame(predictions)
        
        # Add timestamp if not present
        if 'predicted_at' not in df.columns:
            df['predicted_at'] = datetime.now()
        
        try:
            df.to_sql(
                'predictions',
                self.engine,
                schema='churn',
                if_exists='append',
                index=False
            )
            return len(df)
        except Exception as e:
            print(f"Error in batch save: {e}")
            return 0
    
    def get_customer_predictions(self, customer_id: str,
                                  limit: int = 10) -> pd.DataFrame:
        """
        Get prediction history for a customer.
        
        Args:
            customer_id: Customer identifier
            limit: Maximum records to return
            
        Returns:
            DataFrame with prediction history
        """
        query = f"""
        SELECT TOP {limit} *
        FROM churn.predictions
        WHERE customer_id = :customer_id
        ORDER BY predicted_at DESC
        """
        
        return self.execute_query(query, {'customer_id': customer_id})
    
    def get_high_risk_customers(self, threshold: float = 0.7,
                                 limit: int = 100) -> pd.DataFrame:
        """
        Get customers with high churn probability.
        
        Args:
            threshold: Minimum churn probability
            limit: Maximum records to return
            
        Returns:
            DataFrame with high-risk customers
        """
        query = f"""
        SELECT TOP {limit} 
            p.customer_id,
            p.churn_probability,
            p.risk_level,
            p.predicted_at,
            c.tenure,
            t.contract_type,
            t.monthly_charges
        FROM churn.predictions p
        JOIN churn.customers c ON p.customer_id = c.customer_id
        LEFT JOIN churn.transactions t ON p.customer_id = t.customer_id
        WHERE p.churn_probability >= :threshold
        ORDER BY p.churn_probability DESC
        """
        
        return self.execute_query(query, {'threshold': threshold})
    
    def register_model(self, model_info: Dict[str, Any]) -> bool:
        """
        Register a trained model in the registry.
        
        Args:
            model_info: Model metadata dictionary
            
        Returns:
            Success status
        """
        # Deactivate previous models
        self.execute_statement(
            "UPDATE churn.model_registry SET is_active = 0 WHERE is_active = 1"
        )
        
        query = """
        INSERT INTO churn.model_registry 
        (model_name, model_version, model_path, accuracy, precision_score, 
         recall_score, f1_score, roc_auc, trained_at, is_active)
        VALUES 
        (:model_name, :model_version, :model_path, :accuracy, :precision_score,
         :recall_score, :f1_score, :roc_auc, :trained_at, 1)
        """
        
        try:
            self.execute_statement(query, model_info)
            return True
        except Exception as e:
            print(f"Error registering model: {e}")
            return False
    
    def get_active_model(self) -> Optional[Dict[str, Any]]:
        """
        Get the currently active model from registry.
        
        Returns:
            Active model info or None
        """
        query = """
        SELECT TOP 1 *
        FROM churn.model_registry
        WHERE is_active = 1
        ORDER BY deployed_at DESC
        """
        
        df = self.execute_query(query)
        
        if len(df) > 0:
            return df.iloc[0].to_dict()
        return None
    
    def log_drift_alert(self, alert: Dict[str, Any]) -> bool:
        """
        Log a drift detection alert.
        
        Args:
            alert: Drift alert details
            
        Returns:
            Success status
        """
        query = """
        INSERT INTO churn.drift_alerts 
        (feature_name, drift_score, baseline_value, current_value, threshold, alert_level)
        VALUES 
        (:feature_name, :drift_score, :baseline_value, :current_value, :threshold, :alert_level)
        """
        
        try:
            self.execute_statement(query, alert)
            return True
        except Exception as e:
            print(f"Error logging drift alert: {e}")
            return False
    
    def get_prediction_stats(self, days: int = 7) -> Dict[str, Any]:
        """
        Get prediction statistics for recent days.
        
        Args:
            days: Number of days to look back
            
        Returns:
            Statistics dictionary
        """
        query = f"""
        SELECT 
            COUNT(*) as total_predictions,
            AVG(churn_probability) as avg_churn_probability,
            SUM(CASE WHEN risk_level = 'High' THEN 1 ELSE 0 END) as high_risk_count,
            SUM(CASE WHEN risk_level = 'Medium' THEN 1 ELSE 0 END) as medium_risk_count,
            SUM(CASE WHEN risk_level = 'Low' THEN 1 ELSE 0 END) as low_risk_count,
            SUM(prediction) as predicted_churns
        FROM churn.predictions
        WHERE predicted_at >= DATEADD(day, -{days}, GETDATE())
        """
        
        df = self.execute_query(query)
        
        if len(df) > 0:
            return df.iloc[0].to_dict()
        return {}
    
    def close(self) -> None:
        """Close database connection."""
        if self.engine:
            self.engine.dispose()


def get_sql_database() -> AzureSQLDatabase:
    """
    Get Azure SQL Database client from environment variables.
    
    Required environment variables:
        AZURE_SQL_CONNECTION_STRING
        or
        AZURE_SQL_SERVER, AZURE_SQL_DATABASE, AZURE_SQL_USERNAME, AZURE_SQL_PASSWORD
    """
    return AzureSQLDatabase()


if __name__ == "__main__":
    print("Azure SQL Database Module")
    print("=" * 40)
    print("Required environment variables:")
    print("  AZURE_SQL_CONNECTION_STRING")
    print("  or")
    print("  AZURE_SQL_SERVER")
    print("  AZURE_SQL_DATABASE")
    print("  AZURE_SQL_USERNAME")
    print("  AZURE_SQL_PASSWORD")
