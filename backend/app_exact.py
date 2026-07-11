from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import uuid
from datetime import datetime
import os
import traceback

app = FastAPI(title="Customer Churn Prediction API")

# Enable CORS for all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
print("\n" + "="*60)
print("Loading Models...")
print("="*60)

model = joblib.load('models/churn_model.joblib')
scaler = joblib.load('models/scaler.joblib')
feature_columns = joblib.load('models/feature_columns.joblib')

print(f"✅ Model loaded: {type(model).__name__}")
print(f"✅ Features: {len(feature_columns)}")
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

@app.get("/")
async def root():
    return {"message": "Customer Churn Prediction API", "status": "running"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "features_count": len(feature_columns) if feature_columns else 0,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict")
async def predict_churn(customer: CustomerData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        print(f"\n📊 Processing customer: {customer.gender}, {customer.contract}, {customer.tenure} months")
        
        # Create all 36 features
        data = {
            'SeniorCitizen': customer.senior_citizen,
            'Partner': 1 if customer.partner == 'Yes' else 0,
            'Dependents': 1 if customer.dependents == 'Yes' else 0,
            'tenure': customer.tenure,
            'PhoneService': 1 if customer.phone_service == 'Yes' else 0,
            'MultipleLines': 1 if customer.multiple_lines == 'Yes' else 0,
            'PaperlessBilling': 1 if customer.paperless_billing == 'Yes' else 0,
            'MonthlyCharges': customer.monthly_charges,
            'TotalCharges': customer.total_charges,
            'gender_Male': 1 if customer.gender == 'Male' else 0,
            'InternetService_Fiber optic': 1 if customer.internet_service == 'Fiber optic' else 0,
            'InternetService_No': 1 if customer.internet_service == 'No' else 0,
            'OnlineSecurity_No internet service': 1 if customer.online_security == 'No internet service' else 0,
            'OnlineSecurity_Yes': 1 if customer.online_security == 'Yes' else 0,
            'OnlineBackup_No internet service': 1 if customer.online_backup == 'No internet service' else 0,
            'OnlineBackup_Yes': 1 if customer.online_backup == 'Yes' else 0,
            'DeviceProtection_No internet service': 1 if customer.device_protection == 'No internet service' else 0,
            'DeviceProtection_Yes': 1 if customer.device_protection == 'Yes' else 0,
            'TechSupport_No internet service': 1 if customer.tech_support == 'No internet service' else 0,
            'TechSupport_Yes': 1 if customer.tech_support == 'Yes' else 0,
            'StreamingTV_No internet service': 1 if customer.streaming_tv == 'No internet service' else 0,
            'StreamingTV_Yes': 1 if customer.streaming_tv == 'Yes' else 0,
            'StreamingMovies_No internet service': 1 if customer.streaming_movies == 'No internet service' else 0,
            'StreamingMovies_Yes': 1 if customer.streaming_movies == 'Yes' else 0,
            'Contract_One year': 1 if customer.contract == 'One year' else 0,
            'Contract_Two year': 1 if customer.contract == 'Two year' else 0,
            'PaymentMethod_Credit card (automatic)': 1 if customer.payment_method == 'Credit card (automatic)' else 0,
            'PaymentMethod_Electronic check': 1 if customer.payment_method == 'Electronic check' else 0,
            'PaymentMethod_Mailed check': 1 if customer.payment_method == 'Mailed check' else 0,
            'Avg_Charge_Per_Month': customer.total_charges / (customer.tenure + 1),
            'Is_Monthly_Contract': 1 if customer.contract == 'Month-to-month' else 0,
            'Is_Short_Tenure': 1 if customer.tenure < 12 else 0,
            'Is_Electronic_Payment': 1 if customer.payment_method == 'Electronic check' else 0,
            'Is_High_Charges': 1 if customer.monthly_charges > 70 else 0,
            'High_Churn_Score': (
                (1 if customer.contract == 'Month-to-month' else 0) * 0.4 +
                (1 if customer.tenure < 12 else 0) * 0.3 +
                (1 if customer.payment_method == 'Electronic check' else 0) * 0.2 +
                (1 if customer.monthly_charges > 70 else 0) * 0.1
            ),
            'High_Usage_Low_Tenure': 1 if (customer.monthly_charges > 70 and customer.tenure < 12) else 0
        }
        
        # Create DataFrame
        df = pd.DataFrame([data])
        
        # Ensure all required columns exist
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        # Reorder to match training
        df = df[feature_columns]
        df = df.astype(float)
        
        # Scale numerical features
        numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Avg_Charge_Per_Month', 'High_Churn_Score']
        numerical_data = df[numerical_cols].values
        scaled_data = scaler.transform(numerical_data)
        df[numerical_cols] = scaled_data
        
        # Predict
        probability = float(model.predict_proba(df)[0][1])
        print(f"   ✅ Churn Probability: {probability:.2%}")
        
        # Risk assessment
        if probability < 0.3:
            risk, level, action = "Low Risk", "LOW", "✅ Regular check-ins recommended. Customer appears satisfied."
        elif probability < 0.55:
            risk, level, action = "Medium Risk", "MEDIUM", "📧 Send engagement offers & check satisfaction levels."
        elif probability < 0.75:
            risk, level, action = "High Risk", "HIGH", "📞 Proactive outreach needed. Offer retention discount."
        else:
            risk, level, action = "Critical Risk", "CRITICAL", "🚨 IMMEDIATE ACTION: Offer loyalty discount urgently!"
        
        print(f"   Risk Level: {risk}")
        
        return {
            "churn_probability": round(probability * 100, 2),
            "churn_risk": risk,
            "risk_level": level,
            "action_recommendation": action,
            "prediction_id": f"pred_{uuid.uuid4().hex[:8]}",
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Starting Customer Churn Prediction API")
    print("📍 API URL: http://localhost:8000")
    print("📖 API Docs: http://localhost:8000/docs")
    print("="*60)
    uvicorn.run(app, host="0.0.0.0", port=8000)