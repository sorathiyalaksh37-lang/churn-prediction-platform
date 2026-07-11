import pandas as pd
import joblib
import numpy as np

# Load model
model = joblib.load('models/churn_model.joblib')
scaler = joblib.load('models/scaler.joblib')
feature_columns = joblib.load('models/feature_columns.joblib')

print("="*60)
print("Testing High-Risk Customer Scenarios")
print("="*60)

# Create high-risk customer data
high_risk_customers = [
    {
        "name": "VERY HIGH RISK - Month-to-month, 1 month, Electronic check",
        "data": {
            'gender': 'Male',
            'SeniorCitizen': 0,
            'Partner': 'No',
            'Dependents': 'No',
            'tenure': 1,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'Fiber optic',
            'OnlineSecurity': 'No',
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'Month-to-month',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Electronic check',
            'MonthlyCharges': 89.95,
            'TotalCharges': 89.95
        }
    },
    {
        "name": "HIGH RISK - Month-to-month, 3 months",
        "data": {
            'gender': 'Female',
            'SeniorCitizen': 0,
            'Partner': 'No',
            'Dependents': 'No',
            'tenure': 3,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'Fiber optic',
            'OnlineSecurity': 'No',
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'Yes',
            'StreamingMovies': 'Yes',
            'Contract': 'Month-to-month',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Electronic check',
            'MonthlyCharges': 85.50,
            'TotalCharges': 256.50
        }
    },
    {
        "name": "MEDIUM RISK - One year contract",
        "data": {
            'gender': 'Male',
            'SeniorCitizen': 0,
            'Partner': 'Yes',
            'Dependents': 'No',
            'tenure': 12,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'Fiber optic',
            'OnlineSecurity': 'No',
            'OnlineBackup': 'Yes',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'Yes',
            'StreamingMovies': 'Yes',
            'Contract': 'One year',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Electronic check',
            'MonthlyCharges': 75.00,
            'TotalCharges': 900.00
        }
    },
    {
        "name": "LOW RISK - Two year contract, loyal customer",
        "data": {
            'gender': 'Female',
            'SeniorCitizen': 1,
            'Partner': 'Yes',
            'Dependents': 'Yes',
            'tenure': 48,
            'PhoneService': 'Yes',
            'MultipleLines': 'Yes',
            'InternetService': 'DSL',
            'OnlineSecurity': 'Yes',
            'OnlineBackup': 'Yes',
            'DeviceProtection': 'Yes',
            'TechSupport': 'Yes',
            'StreamingTV': 'Yes',
            'StreamingMovies': 'Yes',
            'Contract': 'Two year',
            'PaperlessBilling': 'No',
            'PaymentMethod': 'Bank transfer (automatic)',
            'MonthlyCharges': 45.50,
            'TotalCharges': 2184.00
        }
    }
]

def preprocess_customer(data):
    # Create DataFrame
    df = pd.DataFrame([data])
    
    # Encode binary columns
    binary_cols = ['Partner', 'Dependents', 'PaperlessBilling', 'PhoneService']
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})
    
    # Encode multiple lines
    df['MultipleLines'] = df['MultipleLines'].map({'Yes': 1, 'No': 0, 'No phone service': 0})
    
    # One-hot encode
    categorical_cols = ['gender', 'InternetService', 'OnlineSecurity', 
                        'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                        'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod']
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Add features
    df['Avg_Charge_Per_Month'] = df['TotalCharges'] / (df['tenure'] + 1)
    df['Is_Monthly_Contract'] = 1 if data['Contract'] == 'Month-to-month' else 0
    df['Is_Short_Tenure'] = 1 if data['tenure'] < 12 else 0
    df['Is_Electronic_Payment'] = 1 if data['PaymentMethod'] == 'Electronic check' else 0
    df['Is_High_Charges'] = 1 if data['MonthlyCharges'] > 70 else 0
    
    df['High_Churn_Score'] = (
        df['Is_Monthly_Contract'] * 0.4 +
        df['Is_Short_Tenure'] * 0.3 +
        df['Is_Electronic_Payment'] * 0.2 +
        df['Is_High_Charges'] * 0.1
    )
    
    df['Tenure_Bracket'] = 0
    df['High_Usage_Low_Tenure'] = ((df['MonthlyCharges'] > 70) & (df['tenure'] < 12)).astype(int)
    df['No_Services_Flag'] = 0
    
    # Add missing columns
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    
    df = df[feature_columns]
    
    # Scale
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Avg_Charge_Per_Month', 'High_Churn_Score']
    existing_num_cols = [col for col in numerical_cols if col in df.columns]
    df[existing_num_cols] = scaler.transform(df[existing_num_cols])
    
    return df

print("\n📊 Prediction Results:")
print("-"*60)

for customer in high_risk_customers:
    processed = preprocess_customer(customer['data'])
    prob = model.predict_proba(processed)[0][1]
    risk_level = "🔴 CRITICAL" if prob > 0.7 else "🟠 HIGH" if prob > 0.5 else "🟡 MEDIUM" if prob > 0.3 else "🟢 LOW"
    print(f"\n{customer['name']}:")
    print(f"   Churn Probability: {prob:.1%}")
    print(f"   Risk Level: {risk_level}")

print("\n" + "="*60)