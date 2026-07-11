import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import os

print("="*60)
print("Training Customer Churn Prediction Model")
print("="*60)

# Load data
print("\n📊 Loading data...")
url = "https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(url)
print(f"   Loaded {df.shape[0]} rows, {df.shape[1]} columns")

# Clean data
print("\n🧹 Cleaning data...")
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna()
df = df.drop('customerID', axis=1)
print(f"   After cleaning: {df.shape[0]} rows")

# Encode target
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
print(f"   Churn rate: {df['Churn'].mean()*100:.1f}%")

# Encode binary columns
binary_cols = ['Partner', 'Dependents', 'PaperlessBilling', 'PhoneService']
for col in binary_cols:
    df[col] = df[col].map({'Yes': 1, 'No': 0})

# Encode multiple lines
df['MultipleLines'] = df['MultipleLines'].map({'Yes': 1, 'No': 0, 'No phone service': 0})

# One-hot encode categorical columns
categorical_cols = ['gender', 'InternetService', 'OnlineSecurity', 
                    'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                    'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod']
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print(f"   After encoding: {df.shape[1]} features")

# Feature engineering
print("\n⚙️ Creating features...")
df['Avg_Charge_Per_Month'] = df['TotalCharges'] / (df['tenure'] + 1)

# Safely create features
df['Is_Monthly_Contract'] = 0
if 'Contract_Month-to-month' in df.columns:
    df['Is_Monthly_Contract'] = df['Contract_Month-to-month']

df['Is_Short_Tenure'] = (df['tenure'] < 12).astype(int)

df['Is_Electronic_Payment'] = 0
if 'PaymentMethod_Electronic check' in df.columns:
    df['Is_Electronic_Payment'] = df['PaymentMethod_Electronic check']

df['Is_High_Charges'] = (df['MonthlyCharges'] > 70).astype(int)

df['High_Churn_Score'] = (
    df['Is_Monthly_Contract'] * 0.4 +
    df['Is_Short_Tenure'] * 0.3 +
    df['Is_Electronic_Payment'] * 0.2 +
    df['Is_High_Charges'] * 0.1
)
df['High_Usage_Low_Tenure'] = ((df['MonthlyCharges'] > 70) & (df['tenure'] < 12)).astype(int)

print("   Added 6 new features")

# Prepare features
X = df.drop('Churn', axis=1)
y = df['Churn']
X = X.astype(float)

print(f"   Final features: {X.shape[1]}")

# Scale features
print("\n📏 Scaling features...")
numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Avg_Charge_Per_Month', 'High_Churn_Score']
existing_num_cols = [col for col in numerical_cols if col in X.columns]
scaler = StandardScaler()
X[existing_num_cols] = scaler.fit_transform(X[existing_num_cols])

# Split data
print("\n✂️ Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"   Training: {X_train.shape[0]} samples")
print(f"   Test: {X_test.shape[0]} samples")

# Train model
print("\n🤖 Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Calibrate
print("🎯 Calibrating model...")
calibrated_model = CalibratedClassifierCV(model, method='sigmoid', cv=5)
calibrated_model.fit(X_train, y_train)

# Evaluate
print("\n📊 Model Performance:")
y_pred = calibrated_model.predict(X_test)
y_pred_proba = calibrated_model.predict_proba(X_test)[:, 1]

print(f"   Accuracy:  {accuracy_score(y_test, y_pred):.2%}")
print(f"   Precision: {precision_score(y_test, y_pred):.2%}")
print(f"   Recall:    {recall_score(y_test, y_pred):.2%}")
print(f"   F1-Score:  {f1_score(y_test, y_pred):.2%}")
print(f"   AUC-ROC:   {roc_auc_score(y_test, y_pred_proba):.3f}")

# Save model
print("\n💾 Saving model...")
os.makedirs('models', exist_ok=True)
joblib.dump(calibrated_model, 'models/churn_model.joblib')
joblib.dump(scaler, 'models/scaler.joblib')
joblib.dump(X.columns.tolist(), 'models/feature_columns.joblib')

print("\n✅ Model saved to models/ directory!")
print("="*60)