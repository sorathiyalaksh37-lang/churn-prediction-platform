from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import pandas as pd
import numpy as np
import joblib
import uuid
from datetime import datetime
import os
import traceback

app = FastAPI(title="Customer Churn Prediction API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
model = None
scaler = None
feature_columns = None

print("\n" + "="*60)
print("Loading Models...")
print("="*60)

# Check if models exist
model_path = 'models/churn_model.joblib'
scaler_path = 'models/scaler.joblib'
features_path = 'models/feature_columns.joblib'

if os.path.exists(model_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_columns = joblib.load(features_path)
    print("✅ Models loaded successfully!")
    print(f"✅ Model type: {type(model).__name__}")
    print(f"✅ Features count: {len(feature_columns)}")
    print(f"✅ First 5 features: {feature_columns[:5]}")
else:
    print("❌ Models not found!")
    print("   Please run: python save_model_rf.py")
    print(f"   Looking for: {model_path}")

print("="*60 + "\n")

class CustomerData(BaseModel):
    gender: str
    senior_citizen: int
    partner: str
    dependents: str
    tenure: float
    phone_service: str
    multiple_lines: str
    internet_service: str
    online_security: str
    online_backup: str
    device_protection: str
    tech_support: str
    streaming_tv: str
    streaming_movies: str
    contract: str
    paperless_billing: str
    payment_method: str
    monthly_charges: float
    total_charges: float

class PredictionResponse(BaseModel):
    churn_probability: float
    churn_risk: str
    risk_level: str
    action_recommendation: str
    prediction_id: str
    timestamp: str

def preprocess_input(data: CustomerData):
    """Convert input to model-ready format"""
    try:
        # Create DataFrame
        df = pd.DataFrame({
            'gender': [data.gender],
            'SeniorCitizen': [data.senior_citizen],
            'Partner': [data.partner],
            'Dependents': [data.dependents],
            'tenure': [data.tenure],
            'PhoneService': [data.phone_service],
            'MultipleLines': [data.multiple_lines],
            'InternetService': [data.internet_service],
            'OnlineSecurity': [data.online_security],
            'OnlineBackup': [data.online_backup],
            'DeviceProtection': [data.device_protection],
            'TechSupport': [data.tech_support],
            'StreamingTV': [data.streaming_tv],
            'StreamingMovies': [data.streaming_movies],
            'Contract': [data.contract],
            'PaperlessBilling': [data.paperless_billing],
            'PaymentMethod': [data.payment_method],
            'MonthlyCharges': [data.monthly_charges],
            'TotalCharges': [data.total_charges]
        })
        
        # Binary encoding
        binary_cols = ['Partner', 'Dependents', 'PaperlessBilling']
        for col in binary_cols:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
        
        # One-hot encoding for categorical columns
        categorical_cols = ['gender', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                            'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
                            'StreamingMovies', 'Contract', 'PaymentMethod']
        
        # Apply one-hot encoding
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
        
        # Add engineered features
        df['Avg_Charge_Per_Month'] = df['TotalCharges'] / (df['tenure'] + 1)
        df['High_Usage_Low_Tenure'] = ((df['MonthlyCharges'] > 70) & (df['tenure'] < 29)).astype(int)
        
        # Ensure all required columns exist
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        # Reorder columns to match training
        df = df[feature_columns]
        
        # Scale numerical features
        numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Avg_Charge_Per_Month']
        for col in numerical_cols:
            if col in df.columns:
                df[col] = scaler.transform(df[[col]])
        
        return df
    
    except Exception as e:
        print(f"Preprocessing error: {str(e)}")
        print(traceback.format_exc())
        raise e

@app.get("/")
async def root():
    return {"message": "Customer Churn Prediction API", "status": "running"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy" if model is not None else "degraded",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict")
async def predict_churn(customer: CustomerData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        print(f"\n📊 Received prediction request:")
        print(f"   Customer: {customer.gender}, {customer.contract} contract, {customer.tenure} months")
        
        # Preprocess input
        processed_data = preprocess_input(customer)
        print(f"   Processed data shape: {processed_data.shape}")
        
        # Get prediction
        probability = float(model.predict_proba(processed_data)[0, 1])
        print(f"   Churn probability: {probability:.2%}")
        
        # Determine risk level
        if probability < 0.3:
            risk = "Low Risk"
            level = "LOW"
            action = "✅ Regular check-ins recommended. Customer appears satisfied."
        elif probability < 0.6:
            risk = "Medium Risk"
            level = "MEDIUM"
            action = "📧 Send engagement offers & check satisfaction levels."
        elif probability < 0.75:
            risk = "High Risk"
            level = "HIGH"
            action = "📞 Proactive outreach needed. Offer retention discount."
        else:
            risk = "Critical Risk"
            level = "CRITICAL"
            action = "🚨 IMMEDIATE ACTION: Offer loyalty discount urgently!"
        
        response = {
            "churn_probability": round(probability * 100, 2),
            "churn_risk": risk,
            "risk_level": level,
            "action_recommendation": action,
            "prediction_id": f"pred_{uuid.uuid4().hex[:8]}",
            "timestamp": datetime.now().isoformat()
        }
        
        print(f"   Response: {response['churn_risk']} - {response['churn_probability']}%")
        return response
        
    except Exception as e:
        print(f"❌ Prediction error: {str(e)}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Starting Customer Churn Prediction API")
    print("📍 API URL: http://localhost:8000")
    print("📖 API Docs: http://localhost:8000/docs")
    print("="*60)
    uvicorn.run(app, host="0.0.0.0", port=8000)
