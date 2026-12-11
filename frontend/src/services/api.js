import axios from "axios";

const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";
const API_KEY = import.meta.env.VITE_API_KEY || "";

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 20000,
  headers: API_KEY ? { "X-API-Key": API_KEY } : {},
});

export async function checkHealth() {
  const { data } = await apiClient.get("/health");
  return data;
}

export async function predictSingle(customerPayload) {
  const { data } = await apiClient.post("/predict", customerPayload);
  return data;
}

export async function predictBatch(customers) {
  const { data } = await apiClient.post("/predict/batch", { customers });
  return data;
}

export async function predictBatchCsv(file) {
  const formData = new FormData();
  formData.append("file", file);
  const { data } = await apiClient.post("/predict/batch-csv", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
}

export async function getAnalytics() {
  const { data } = await apiClient.get("/analytics");
  return data;
}

export async function getMonitoring() {
  const { data } = await apiClient.get("/monitoring");
  return data;
}

export async function getHistory({ page = 1, pageSize = 15, risk = "All", search = "" } = {}) {
  const params = { page, page_size: pageSize };
  if (risk && risk !== "All") {
    params.risk = risk;
  }
  if (search && search.trim()) {
    params.search = search.trim();
  }
  const { data } = await apiClient.get("/history", { params });
  return data;
}

export async function deleteHistoryItem(rowId) {
  const { data } = await apiClient.delete(`/history/${rowId}`);
  return data;
}

export async function clearHistory() {
  const { data } = await apiClient.delete("/history");
  return data;
}

export const HIGH_RISK_PRESET = {
  customer_label: "CUST-HIGH-01",
  gender: "Female",
  SeniorCitizen: 0,
  Partner: "No",
  Dependents: "No",
  tenure: 5,
  PhoneService: "Yes",
  MultipleLines: "No",
  InternetService: "Fiber optic",
  OnlineSecurity: "No",
  OnlineBackup: "No",
  DeviceProtection: "No",
  TechSupport: "No",
  StreamingTV: "No",
  StreamingMovies: "Yes",
  Contract: "Month-to-month",
  PaperlessBilling: "Yes",
  PaymentMethod: "Electronic check",
  MonthlyCharges: 80.0,
  TotalCharges: 412.5,
};

export const LOW_RISK_PRESET = {
  customer_label: "CUST-LOW-02",
  gender: "Male",
  SeniorCitizen: 0,
  Partner: "Yes",
  Dependents: "Yes",
  tenure: 48,
  PhoneService: "Yes",
  MultipleLines: "Yes",
  InternetService: "DSL",
  OnlineSecurity: "Yes",
  OnlineBackup: "Yes",
  DeviceProtection: "Yes",
  TechSupport: "Yes",
  StreamingTV: "No",
  StreamingMovies: "No",
  Contract: "Two year",
  PaperlessBilling: "No",
  PaymentMethod: "Bank transfer (automatic)",
  MonthlyCharges: 64.5,
  TotalCharges: 3100.0,
};

export const SAMPLE_BATCH_CUSTOMERS = [
  HIGH_RISK_PRESET,
  LOW_RISK_PRESET,
  {
    customer_label: "CUST-BATCH-03",
    gender: "Male",
    SeniorCitizen: 1,
    Partner: "No",
    Dependents: "No",
    tenure: 2,
    PhoneService: "Yes",
    MultipleLines: "Yes",
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    TechSupport: "No",
    StreamingTV: "Yes",
    StreamingMovies: "Yes",
    Contract: "Month-to-month",
    PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check",
    MonthlyCharges: 99.65,
    TotalCharges: 199.3,
  },
  {
    customer_label: "CUST-BATCH-04",
    gender: "Female",
    SeniorCitizen: 0,
    Partner: "Yes",
    Dependents: "No",
    tenure: 22,
    PhoneService: "Yes",
    MultipleLines: "No",
    InternetService: "Fiber optic",
    OnlineSecurity: "Yes",
    OnlineBackup: "No",
    DeviceProtection: "Yes",
    TechSupport: "No",
    StreamingTV: "No",
    StreamingMovies: "No",
    Contract: "One year",
    PaperlessBilling: "Yes",
    PaymentMethod: "Credit card (automatic)",
    MonthlyCharges: 79.2,
    TotalCharges: 1742.4,
  },
  {
    customer_label: "CUST-BATCH-05",
    gender: "Male",
    SeniorCitizen: 0,
    Partner: "No",
    Dependents: "Yes",
    tenure: 65,
    PhoneService: "Yes",
    MultipleLines: "No",
    InternetService: "No",
    OnlineSecurity: "No internet service",
    OnlineBackup: "No internet service",
    DeviceProtection: "No internet service",
    TechSupport: "No internet service",
    StreamingTV: "No internet service",
    StreamingMovies: "No internet service",
    Contract: "Two year",
    PaperlessBilling: "No",
    PaymentMethod: "Mailed check",
    MonthlyCharges: 20.15,
    TotalCharges: 1310.0,
  },
  {
    customer_label: "CUST-BATCH-06",
    gender: "Female",
    SeniorCitizen: 1,
    Partner: "Yes",
    Dependents: "No",
    tenure: 11,
    PhoneService: "Yes",
    MultipleLines: "No",
    InternetService: "DSL",
    OnlineSecurity: "No",
    OnlineBackup: "Yes",
    DeviceProtection: "No",
    TechSupport: "No",
    StreamingTV: "Yes",
    StreamingMovies: "No",
    Contract: "Month-to-month",
    PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check",
    MonthlyCharges: 59.8,
    TotalCharges: 657.8,
  },
  {
    customer_label: "CUST-BATCH-07",
    gender: "Female",
    SeniorCitizen: 0,
    Partner: "Yes",
    Dependents: "Yes",
    tenure: 36,
    PhoneService: "No",
    MultipleLines: "No phone service",
    InternetService: "DSL",
    OnlineSecurity: "Yes",
    OnlineBackup: "Yes",
    DeviceProtection: "No",
    TechSupport: "Yes",
    StreamingTV: "No",
    StreamingMovies: "No",
    Contract: "One year",
    PaperlessBilling: "No",
    PaymentMethod: "Bank transfer (automatic)",
    MonthlyCharges: 41.2,
    TotalCharges: 1483.2,
  },
  {
    customer_label: "CUST-BATCH-08",
    gender: "Male",
    SeniorCitizen: 0,
    Partner: "No",
    Dependents: "No",
    tenure: 1,
    PhoneService: "Yes",
    MultipleLines: "No",
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    TechSupport: "No",
    StreamingTV: "No",
    StreamingMovies: "No",
    Contract: "Month-to-month",
    PaperlessBilling: "Yes",
    PaymentMethod: "Mailed check",
    MonthlyCharges: 70.35,
    TotalCharges: 70.35,
  },
];

export { API_BASE_URL };
