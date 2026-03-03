"""
FastAPI REST API for Churn Prediction
=====================================
REST API endpoints for customer churn prediction service.
Now with WebSocket support and OData feed for Power BI.
"""

import os
import sys
import asyncio
from datetime import datetime
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.predict import ChurnPredictor
from api.logging_config import PredictionLogger, setup_logging

# Initialize logging
setup_logging()
logger = PredictionLogger()

# Import WebSocket manager
try:
    from realtime.websocket_server import WebSocketManager, get_websocket_manager
    from realtime.event_broadcaster import EventBroadcaster, get_event_broadcaster
    REALTIME_AVAILABLE = True
except ImportError:
    REALTIME_AVAILABLE = False

# Import OData service
try:
    from powerbi.odata_feed import ODataService
    ODATA_AVAILABLE = True
except ImportError:
    ODATA_AVAILABLE = False

# Initialize app
app = FastAPI(
    title="DEPI Churn Intelligence API",
    description="AI-powered multi-domain churn prediction platform with real-time updates and Power BI integration",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include multi-domain routes
try:
    from api.domain_routes import router as domain_router
    app.include_router(domain_router)
except ImportError:
    pass  # Domain routes not available

# Initialize OData service
odata_service = None
if ODATA_AVAILABLE:
    odata_service = ODataService()

# Initialize predictor (lazy loading)
predictor: Optional[ChurnPredictor] = None


def get_predictor() -> ChurnPredictor:
    """Get or initialize the predictor."""
    global predictor
    if predictor is None:
        predictor = ChurnPredictor()
    return predictor


# ============================================================
# Pydantic Models
# ============================================================

class CustomerFeatures(BaseModel):
    """Input features for a single customer prediction."""
    customer_id: str = Field(..., description="Unique customer identifier")
    tenure: int = Field(..., ge=0, le=100, description="Months with the company")
    monthly_charges: float = Field(..., ge=0, description="Monthly charge amount")
    total_charges: float = Field(..., ge=0, description="Total charges to date")
    usage_frequency: int = Field(default=50, ge=0, description="Monthly usage frequency")
    complaints_count: int = Field(default=0, ge=0, description="Number of complaints")
    payment_delays: int = Field(default=0, ge=0, description="Number of late payments")
    satisfaction_score: float = Field(default=3.5, ge=1, le=5, description="Customer satisfaction")
    support_tickets: int = Field(default=0, ge=0, description="Support tickets opened")
    last_interaction_days: int = Field(default=30, ge=0, description="Days since last interaction")
    avg_call_duration: float = Field(default=10.0, ge=0, description="Average call duration")
    data_usage_gb: float = Field(default=50.0, ge=0, description="Monthly data usage in GB")
    avg_payment_delay_days: float = Field(default=0.0, ge=0, description="Average payment delay")
    contract_type: str = Field(default="Month-to-month", description="Contract type")
    internet_service: str = Field(default="Fiber optic", description="Internet service type")
    
    class Config:
        json_schema_extra = {
            "example": {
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
        }


class BatchPredictionRequest(BaseModel):
    """Request for batch predictions."""
    customers: List[CustomerFeatures]


class PredictionResponse(BaseModel):
    """Response for a single prediction."""
    customer_id: str
    prediction: int
    prediction_label: str
    churn_probability: float
    retain_probability: float
    confidence: float
    risk_level: str
    predicted_at: str


class BatchPredictionResponse(BaseModel):
    """Response for batch predictions."""
    predictions: List[PredictionResponse]
    summary: dict


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    timestamp: str


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_type: str
    n_features: int
    feature_names: List[str]
    trained_at: str
    training_metrics: dict


# ============================================================
# API Endpoints
# ============================================================

@app.get("/", tags=["Info"])
async def root():
    """Root endpoint with API information."""
    return {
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


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    try:
        pred = get_predictor()
        model_loaded = pred.model is not None
    except Exception:
        model_loaded = False
    
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        timestamp=datetime.now().isoformat()
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Info"])
async def get_model_info():
    """Get information about the loaded model."""
    try:
        pred = get_predictor()
        info = pred.get_model_info()
        
        return ModelInfoResponse(
            model_type=info['model_type'],
            n_features=info['n_features'],
            feature_names=info['feature_names'],
            trained_at=info['metadata'].get('trained_at', 'Unknown'),
            training_metrics=info['metadata'].get('training_metrics', {})
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting model info: {str(e)}")


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_single(
    customer: CustomerFeatures,
    background_tasks: BackgroundTasks
):
    """
    Predict churn probability for a single customer.
    
    Returns prediction with probability scores and risk level.
    """
    try:
        pred = get_predictor()
        
        # Prepare features
        features = _prepare_features(customer)
        
        # Get prediction
        result = pred.predict(features)
        
        # Log prediction in background
        background_tasks.add_task(logger.log_prediction, result)
        
        return PredictionResponse(
            customer_id=result['customer_id'],
            prediction=result['prediction'],
            prediction_label=result['prediction_label'],
            churn_probability=result['churn_probability'],
            retain_probability=result['retain_probability'],
            confidence=result['confidence'],
            risk_level=result['risk_level'],
            predicted_at=result['predicted_at']
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/batch-predict", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(
    request: BatchPredictionRequest,
    background_tasks: BackgroundTasks
):
    """
    Predict churn probability for multiple customers.
    
    Returns predictions with summary statistics.
    """
    try:
        pred = get_predictor()
        
        # Prepare features for all customers
        import pandas as pd
        features_list = [_prepare_features(c) for c in request.customers]
        df = pd.DataFrame(features_list)
        
        # Get predictions
        result = pred.predict(df)
        
        # Log batch prediction in background
        background_tasks.add_task(logger.log_batch_prediction, result)
        
        predictions = [
            PredictionResponse(
                customer_id=p['customer_id'],
                prediction=p['prediction'],
                prediction_label=p['prediction_label'],
                churn_probability=p['churn_probability'],
                confidence=p['confidence'],
                risk_level=p['risk_level'],
                retain_probability=1 - p['churn_probability'],
                predicted_at=result['summary']['predicted_at']
            )
            for p in result['predictions']
        ]
        
        return BatchPredictionResponse(
            predictions=predictions,
            summary=result['summary']
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


@app.get("/high-risk-customers", tags=["Analysis"])
async def get_high_risk_customers():
    """
    Get list of high-risk customers from the latest batch prediction.
    
    Note: This is a demo endpoint. In production, you would query a database.
    """
    # Demo data - in production this would come from a database
    return {
        "message": "High-risk customer endpoint",
        "description": "In production, this would return customers with churn probability > 0.7",
        "sample_query": "SELECT * FROM predictions WHERE risk_level = 'High'"
    }


# ============================================================
# Helper Functions
# ============================================================

def _prepare_features(customer: CustomerFeatures) -> dict:
    """Convert CustomerFeatures to feature dictionary for prediction."""
    # Derive additional features
    tenure = customer.tenure if customer.tenure > 0 else 1
    usage_freq = customer.usage_frequency if customer.usage_frequency > 0 else 1
    
    return {
        'customer_id': customer.customer_id,
        'tenure': customer.tenure,
        'monthly_charges': customer.monthly_charges,
        'total_charges': customer.total_charges,
        'usage_frequency': customer.usage_frequency,
        'complaints_count': customer.complaints_count,
        'payment_delays': customer.payment_delays,
        'satisfaction_score': customer.satisfaction_score,
        'support_tickets': customer.support_tickets,
        'last_interaction_days': customer.last_interaction_days,
        'avg_call_duration': customer.avg_call_duration,
        'data_usage_gb': customer.data_usage_gb,
        'avg_payment_delay_days': customer.avg_payment_delay_days,
        # Derived features
        'revenue_per_month': customer.total_charges / tenure,
        'total_issues': customer.complaints_count + customer.support_tickets,
        'data_per_usage': customer.data_usage_gb / usage_freq,
        'service_count': 3,  # Default value
        'is_month_to_month': 1 if customer.contract_type == 'Month-to-month' else 0,
        'is_electronic_check': 0  # Default value
    }


# ============================================================
# Application Startup
# ============================================================

# ============================================================
# WebSocket Endpoints
# ============================================================

if REALTIME_AVAILABLE:
    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket, domain: Optional[str] = None):
        """
        WebSocket endpoint for real-time updates.
        
        Connect to receive live predictions and alerts.
        Optional domain parameter to subscribe to specific domain updates.
        """
        manager = get_websocket_manager()
        client_id = await manager.connect(websocket, domain)
        
        try:
            while True:
                data = await websocket.receive_text()
                
                # Handle incoming messages
                try:
                    import json
                    message = json.loads(data)
                    
                    if message.get('type') == 'subscribe':
                        await manager.subscribe_to_domain(
                            client_id, 
                            message.get('domain_id', '')
                        )
                        await manager.send_personal_message(client_id, {
                            'type': 'subscribed',
                            'domain': message.get('domain_id'),
                            'message': f"Subscribed to {message.get('domain_id')} updates"
                        })
                    
                    elif message.get('type') == 'ping':
                        await manager.send_personal_message(client_id, {
                            'type': 'pong',
                            'timestamp': datetime.now().isoformat()
                        })
                
                except json.JSONDecodeError:
                    pass
                    
        except WebSocketDisconnect:
            await manager.disconnect(client_id)
    
    
    @app.get("/ws/stats", tags=["WebSocket"])
    async def websocket_stats():
        """Get WebSocket connection statistics."""
        manager = get_websocket_manager()
        return manager.get_connection_stats()


# ============================================================
# OData Endpoints for Power BI
# ============================================================

if ODATA_AVAILABLE and odata_service:
    @app.get("/odata", tags=["OData"])
    async def odata_service_document():
        """Get OData service document."""
        return odata_service.get_service_document()
    
    @app.get("/odata/$metadata", tags=["OData"])
    async def odata_metadata():
        """Get OData metadata document."""
        return Response(
            content=odata_service.get_metadata(),
            media_type="application/xml"
        )
    
    @app.get("/odata/{entity_set}", tags=["OData"])
    async def odata_query(entity_set: str, request: Request):
        """Query an OData entity set."""
        params = odata_service.parse_query_params(str(request.query_params))
        return odata_service.query(entity_set, params)


# ============================================================
# Application Startup
# ============================================================

@app.on_event("startup")
async def startup_event():
    """Initialize resources on startup."""
    print("=" * 60)
    print("DEPI CHURN INTELLIGENCE API v2.0")
    print("=" * 60)
    print("Loading model...")
    try:
        get_predictor()
        print("[OK] Model loaded successfully!")
    except Exception as e:
        print(f"[!] Warning: Could not load model: {e}")
        print("    API will start but predictions may fail.")
    
    # Initialize event broadcaster
    if REALTIME_AVAILABLE:
        try:
            broadcaster = get_event_broadcaster()
            await broadcaster.start()
            print("[OK] Real-time event broadcaster started!")
        except Exception as e:
            print(f"[!] Warning: Could not start event broadcaster: {e}")
    
    # Show available features
    print("\nAvailable Features:")
    print(f"  - REST API: Enabled")
    print(f"  - WebSocket: {'Enabled' if REALTIME_AVAILABLE else 'Disabled'}")
    print(f"  - OData Feed: {'Enabled' if ODATA_AVAILABLE else 'Disabled'}")
    
    print("\nAPI is ready.")
    print("=" * 60)


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup resources on shutdown."""
    if REALTIME_AVAILABLE:
        try:
            broadcaster = get_event_broadcaster()
            await broadcaster.stop()
            print("Event broadcaster stopped.")
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
