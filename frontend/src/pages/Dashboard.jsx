import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart2,
  Database,
  Sparkles,
  Upload,
  UserPlus,
  Users,
} from "lucide-react";
import MetricCard from "../components/MetricCard";
import RiskBadge from "../components/RiskBadge";
import {
  ChurnDistributionChart,
  RiskDistributionChart,
  TopFactorsChart,
} from "../components/ChurnChart";
import {
  getAnalytics,
  getMonitoring,
  predictBatch,
  predictBatchCsv,
  SAMPLE_BATCH_CUSTOMERS,
} from "../services/api";

export default function Dashboard({ onNavigate }) {
  const [analytics, setAnalytics] = useState(null);
  const [monitoring, setMonitoring] = useState(null);
  const [loading, setLoading] = useState(true);
  const [batchLoading, setBatchLoading] = useState(false);
  const [error, setError] = useState("");
  const [statusMessage, setStatusMessage] = useState("");
  const fileInputRef = useRef(null);

  const loadDashboardData = async () => {
    setLoading(true);
    setError("");
    try {
      const [analyticsData, monitoringData] = await Promise.all([
        getAnalytics(),
        getMonitoring(),
      ]);
      setAnalytics(analyticsData);
      setMonitoring(monitoringData);
    } catch (err) {
      setError(
        err?.response?.data?.detail ||
          "Could not connect to FastAPI backend. Make sure uvicorn is running on port 8000."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDashboardData();
  }, []);

  const handleScoreSampleBatch = async () => {
    setBatchLoading(true);
    setError("");
    setStatusMessage("");
    try {
      const res = await predictBatch(SAMPLE_BATCH_CUSTOMERS);
      setStatusMessage(
        `Scored ${res.total_processed} sample customers via /predict/batch (${res.predicted_churners} predicted churners).`
      );
      await loadDashboardData();
    } catch (err) {
      setError(err?.response?.data?.detail || "Batch prediction failed.");
    } finally {
      setBatchLoading(false);
    }
  };

  const handleCsvUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setBatchLoading(true);
    setError("");
    setStatusMessage("");
    try {
      const res = await predictBatchCsv(file);
      setStatusMessage(
        `Scored ${res.total_processed} customers from "${file.name}" (${res.predicted_churners} predicted churners).`
      );
      await loadDashboardData();
    } catch (err) {
      const detail = err?.response?.data?.detail;
      setError(typeof detail === "string" ? detail : "CSV upload validation failed.");
    } finally {
      setBatchLoading(false);
      event.target.value = "";
    }
  };

  if (loading && !analytics) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500">
        Loading live analytics from FastAPI...
      </div>
    );
  }

  const total = analytics?.total_analyzed ?? 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm sm:flex-row sm:items-center">
        <div>
          <h2 className="text-lg font-bold text-slate-900">
            Model Predictions & Business Analytics
          </h2>
          <p className="text-xs text-slate-500">
            {analytics?.analytics_scope_note ||
              "Reflects model predictions on customers scored so far (threshold 0.45), not overall business churn rate."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv"
            onChange={handleCsvUpload}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={batchLoading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <Upload className="h-4 w-4" />
            Upload Batch CSV
          </button>

          <button
            type="button"
            onClick={handleScoreSampleBatch}
            disabled={batchLoading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3.5 py-2 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
          >
            <Sparkles className="h-4 w-4" />
            {batchLoading ? "Scoring..." : "Score Sample Batch (8)"}
          </button>

          <button
            type="button"
            onClick={() => onNavigate("predict")}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
          >
            <UserPlus className="h-4 w-4" />
            Predict Customer
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
          {error}
        </div>
      )}

      {statusMessage && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-sm text-emerald-800">
          {statusMessage}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          title="Total Customers Scored"
          value={total.toLocaleString()}
          subtitle="Persisted model predictions"
          icon={Users}
          accent="indigo"
        />
        <MetricCard
          title="Predicted Churners"
          value={(analytics?.predicted_churners ?? 0).toLocaleString()}
          subtitle={`${analytics?.predicted_churn_rate ?? 0}% predicted at 0.45 cutoff`}
          icon={AlertTriangle}
          accent="rose"
        />
        <MetricCard
          title="High-Risk Customers"
          value={(analytics?.high_risk_count ?? 0).toLocaleString()}
          subtitle="Business risk band: p ≥ 0.45"
          icon={Database}
          accent="amber"
        />
        <MetricCard
          title="Avg Predicted Probability"
          value={`${((analytics?.avg_churn_probability ?? 0) * 100).toFixed(1)}%`}
          subtitle="Across scored customers"
          icon={BarChart2}
          accent="emerald"
        />
      </div>

      {total === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center">
          <h3 className="text-base font-semibold text-slate-900">No Live Predictions Recorded Yet</h3>
          <p className="mx-auto mt-1 max-w-lg text-sm text-slate-500">
            Unlike static historical reports, this dashboard tracks real predictions from your XGBoost API.
            Score an individual customer, upload a CSV batch, or click{" "}
            <span className="font-semibold text-indigo-600">Score Sample Batch (8)</span> above to populate live analytics.
          </p>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
            <ChurnDistributionChart data={analytics.churn_distribution} />
            <RiskDistributionChart data={analytics.risk_distribution} />
            <TopFactorsChart data={analytics.top_churn_factors} />
          </div>

          <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Recent Prediction History</h3>
                <p className="text-xs text-slate-500">Latest 10 customer-level model predictions</p>
              </div>
              <button
                type="button"
                onClick={() => onNavigate("history")}
                className="text-xs font-semibold text-indigo-600 hover:text-indigo-800"
              >
                View Paginated History →
              </button>
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-sm">
                <thead className="bg-slate-50 text-left text-xs font-semibold uppercase text-slate-500">
                  <tr>
                    <th className="px-4 py-3">Customer</th>
                    <th className="px-4 py-3">Contract</th>
                    <th className="px-4 py-3">Tenure</th>
                    <th className="px-4 py-3">Monthly</th>
                    <th className="px-4 py-3">Probability</th>
                    <th className="px-4 py-3">Prediction</th>
                    <th className="px-4 py-3">Risk</th>
                    <th className="px-4 py-3">Top SHAP Driver (Log-Odds)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {analytics.recent_predictions.map((item) => (
                    <tr key={item.id} className="hover:bg-slate-50">
                      <td className="whitespace-nowrap px-4 py-3 font-medium text-slate-900">
                        {item.customer_label}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-slate-600">
                        {item.input_data.Contract}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-slate-600">
                        {item.input_data.tenure} mo
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-slate-600">
                        ${Number(item.input_data.MonthlyCharges).toFixed(2)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 font-semibold text-slate-900">
                        {(item.churn_probability * 100).toFixed(2)}%
                      </td>
                      <td className="whitespace-nowrap px-4 py-3">
                        <span
                          className={`font-semibold ${
                            item.prediction === "Churn" ? "text-rose-600" : "text-emerald-600"
                          }`}
                        >
                          {item.prediction}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3">
                        <RiskBadge risk={item.risk_category} />
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-xs text-slate-600">
                        {item.top_factors?.[0]
                          ? `${item.top_factors[0].label} (${item.top_factors[0].shap_value >= 0 ? "+" : ""}${item.top_factors[0].shap_value})`
                          : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {monitoring && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-semibold text-slate-900">
              API & Input Distribution Monitoring
            </h3>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-3 text-xs sm:grid-cols-3 lg:grid-cols-6">
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-slate-500">API Requests</p>
              <p className="mt-1 font-bold text-slate-900">{monitoring.total_requests}</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-slate-500">Validation Errors</p>
              <p className="mt-1 font-bold text-slate-900">{monitoring.validation_errors}</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-slate-500">Avg Latency</p>
              <p className="mt-1 font-bold text-slate-900">{monitoring.avg_latency_ms} ms</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-slate-500">Scored Avg Tenure</p>
              <p className="mt-1 font-bold text-slate-900">
                {monitoring.feature_drift_baseline?.scored_avg_tenure_months} mo
                <span className="ml-1 font-normal text-slate-400">
                  (ref {monitoring.feature_drift_baseline?.training_ref_avg_tenure_months})
                </span>
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-slate-500">Scored Avg Monthly</p>
              <p className="mt-1 font-bold text-slate-900">
                ${monitoring.feature_drift_baseline?.scored_avg_monthly_charges}
                <span className="ml-1 font-normal text-slate-400">
                  (ref ${monitoring.feature_drift_baseline?.training_ref_avg_monthly_charges})
                </span>
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-slate-500">Month-to-Month %</p>
              <p className="mt-1 font-bold text-slate-900">
                {monitoring.feature_drift_baseline?.scored_month_to_month_pct}%
              </p>
            </div>
          </div>
          <p className="mt-2.5 text-[11px] text-slate-400">
            {monitoring.accuracy_monitoring_note}
          </p>
        </div>
      )}
    </div>
  );
}
