# 🔮 Customer Churn Prediction Platform

An end-to-end MLOps system for predicting customer churn in real-time with a modern React dashboard and FastAPI backend.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.95.0-green.svg)
![React](https://img.shields.io/badge/React-18.2.0-blue.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.2.2-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Model Performance](#model-performance)
- [Screenshots](#screenshots)
- [Deployment](#deployment)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project is a **production-ready customer churn prediction system** designed for real-world business use. It helps companies identify customers at risk of churning before they leave, enabling proactive retention strategies.

### Business Impact
- **Early Warning System**: Identify at-risk customers 2-3 months in advance
- **Cost Savings**: Reduce customer acquisition costs by improving retention
- **Actionable Insights**: Get specific recommendations for each customer
- **Real-time Analysis**: Instant predictions for customer support teams

## ✨ Features

### 🧠 Machine Learning
- **Random Forest Classifier** with 200 trees and class balancing
- **Sigmoid Calibration** for accurate probability estimates
- **Feature Importance Analysis** to identify churn drivers
- **78.89% Accuracy** on test data
- **AUC-ROC: 0.828** - Excellent discrimination ability

### 🚀 Backend API (FastAPI)
- **RESTful API** with Swagger documentation
- **Real-time Predictions** (<100ms response time)
- **Batch Predictions** for multiple customers
- **Health Monitoring** endpoint
- **CORS Enabled** for frontend integration

### 🎨 Frontend Dashboard (React)
- **Modern UI** with smooth animations
- **Interactive Form** with all customer features
- **Probability Gauge** with color-coded risk levels
- **Actionable Recommendations** for each prediction
- **Quick Examples** (High/Low risk scenarios)
- **Responsive Design** for all devices

### 📊 36 Features Analyzed
- **Demographics**: Gender, Age, Partner, Dependents
- **Account**: Tenure, Contract Type, Payment Method
- **Services**: Phone, Internet, Security, Backup, Support
- **Streaming**: TV, Movies
- **Billing**: Monthly Charges, Total Charges
- **Engineered Features**: Churn Score, Usage Patterns

## 🛠️ Tech Stack

### Backend
FastAPI - Web framework
Pandas - Data processing
Scikit-learn - Machine Learning
Joblib - Model serialization
Uvicorn - ASGI server


### FrontendReact - UI framework
React - UI framework
CSS3 - Styling with animations
Fetch API - HTTP client

### Machine Learning
RandomForest - Ensemble learning
CalibratedCV - Probability calibration
StandardScaler - Feature scaling
SMOTE - Handling imbalanced data


## 📁 Project Structure
churn-prediction-platform/
├── backend/
│ ├── app.py                  # FastAPI application
│ ├── train_model.py          # Model training script
│ ├── requirements.txt        # Python dependencies
│ └── models/
│ ├── churn_model.joblib      # Trained model
│ ├── scaler.joblib           # Feature scaler
│ └── feature_columns.joblib  # Feature list
├── frontend/
│ ├── src/
│ │ ├── App.js     # Main React component
│ │ ├── App.css    # Styling with animations
│ │ └── index.js   # Entry point
│ ├── public/
│ │ └── index.html
│ └── package.json
├── notebooks/
│ └── model_training.ipynb  # Jupyter notebook
├── README.md
└── LICENSE


## 🚀 Installation

### Prerequisites
- Python 3.9+
- Node.js 16+
- npm or yarn
- Conda (recommended)

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/churn-prediction-platform.git
cd churn-prediction-platform

# Create conda environment
conda create -n churn_prediction python=3.9 -y
conda activate churn_prediction

# Install dependencies
cd backend
pip install -r requirements.txt

# Train the model
python train_model.py

# Start the backend server
python app.py

# Open new terminal
cd frontend
npm install
npm start

Step 4: Access the Application

Frontend Dashboard: http://localhost:3000
API Documentation: http://localhost:8000/docs
Health Check: http://localhost:8000/health

📖 Usage
Making Predictions
1. Using the Web Dashboard:
Navigate to http://localhost:3000
Fill in customer details
Click "Predict Churn Risk"
View probability, risk level, and recommendation

2. Using the API:
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "senior_citizen": 0,
    "partner": "Yes",
    "dependents": "No",
    "tenure": 12,
    "phone_service": "Yes",
    "multiple_lines": "No",
    "internet_service": "Fiber optic",
    "online_security": "No",
    "online_backup": "No",
    "device_protection": "No",
    "tech_support": "No",
    "streaming_tv": "Yes",
    "streaming_movies": "Yes",
    "contract": "Month-to-month",
    "paperless_billing": "Yes",
    "payment_method": "Electronic check",
    "monthly_charges": 85.50,
    "total_charges": 1026.00
  }'

  Response Example
{
  "churn_probability": 65.23,
  "churn_risk": "High Risk",
  "risk_level": "HIGH",
  "action_recommendation": "📞 Proactive outreach needed. Offer retention discount.",
  "prediction_id": "pred_abc12345",
  "timestamp": "2026-07-11T20:10:00.000000"
}

Model Performance
Metric	    Value
Accuracy	78.89%
Precision	63.41%
Recall	    48.66%
F1-Score	55.07%
AUC-ROC	    0.828

Feature Importance

Top 5 features driving churn:
tenure - Short tenure = higher churn
MonthlyCharges - Higher charges = higher risk
Contract Type - Month-to-month = highest risk
TotalCharges - Lower lifetime value = higher risk
Payment Method - Electronic check = higher risk

🔧 Troubleshooting

Common Issues
1. ModuleNotFoundError

bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt
2. Frontend not connecting to backend

bash
# Check if backend is running
curl http://localhost:8000/health

# Update CORS in app.py
allow_origins=["http://localhost:3000"]
3. Model not found

bash
# Retrain the model
python train_model.py
4. Version conflicts

bash
# Use compatible versions
conda create -n churn_prediction python=3.9

📈 Future Improvements  
Add user authentication
Implement model monitoring (drift detection)
Add A/B testing for different models
Create admin dashboard for model metrics
Add CSV upload for batch predictions
Implement email alerts for high-risk customers
Add more advanced features (Deep Learning)
Deploy to cloud (AWS, GCP, Azure)

🤝 Contributing
Fork the repository
Create your feature branch (git checkout -b feature/AmazingFeature)
Commit your changes (git commit -m 'Add some AmazingFeature')
Push to the branch (git push origin feature/AmazingFeature)
Open a Pull Request

📝 License
This project is licensed under the MIT License - see the LICENSE file for details.

🙏 Acknowledgments

IBM for the Telco Customer Churn dataset
Scikit-learn for the amazing ML library
FastAPI for the excellent web framework
React team for the frontend framework

📧 Contact
Your Name - Laksh Sorathiya - sorathiyalaksh37@gmail.com

Project Link: https://github.com/yourusername/churn-prediction-platform

⭐ Show Your Support
If you found this project helpful, please give it a ⭐ on GitHub!
