import React, { useState } from "react";
import { ArrowDownRight, ArrowUpRight, Loader2, ShieldAlert, Sparkles } from "lucide-react";
import RiskBadge from "../components/RiskBadge";
import { HIGH_RISK_PRESET, LOW_RISK_PRESET, predictSingle } from "../services/api";

function SelectField({ label, name, value, options, onChange }) {
  return (
    <div>
      <label htmlFor={name} className="block text-xs font-medium text-slate-700">
        {label}
      </label>
      <select
        id={name}
        name={name}
        value={value}
        onChange={onChange}
        className="mt-1 block w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
      >
        {options.map((opt) => (
          <option key={String(opt.value ?? opt)} value={opt.value ?? opt}>
            {opt.label ?? opt}
          </option>
        ))}
      </select>
    </div>
  );
}

export default function PredictCustomer() {
  const [form, setForm] = useState(HIGH_RISK_PRESET);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (e) => {
    const { name, value } = e.target;
    let parsed = value;
    if (name === "SeniorCitizen" || name === "tenure") {
      parsed = value === "" ? "" : parseInt(value, 10);
    } else if (name === "MonthlyCharges" || name === "TotalCharges") {
      parsed = value === "" ? "" : parseFloat(value);
    }
    setForm((prev) => ({ ...prev, [name]: parsed }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      const payload = {
        ...form,
        SeniorCitizen: Number(form.SeniorCitizen),
        tenure: Number(form.tenure),
        MonthlyCharges: Number(form.MonthlyCharges),
        TotalCharges: Number(form.TotalCharges),
      };
      const data = await predictSingle(payload);
      setResult(data);
    } catch (err) {
      const detail = err?.response?.data?.detail;
      setError(
        Array.isArray(detail)
          ? detail.map((d) => `${d.loc?.join(".")}: ${d.msg}`).join("; ")
          : detail || "Prediction request failed. Check that FastAPI is running."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <form
        onSubmit={handleSubmit}
        className="space-y-6 rounded-xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-8"
      >
        <div className="flex flex-col justify-between gap-3 border-b border-slate-200 pb-4 sm:flex-row sm:items-center">
          <div>
            <h2 className="text-lg font-bold text-slate-900">Customer Churn Predictor</h2>
            <p className="text-xs text-slate-500">
              Enter all 19 customer attributes to run live preprocessing, XGBoost scoring, and SHAP explanation.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => {
                setForm(HIGH_RISK_PRESET);
                setResult(null);
                setError("");
              }}
              className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-100"
            >
              Load High-Risk Preset
            </button>
            <button
              type="button"
              onClick={() => {
                setForm(LOW_RISK_PRESET);
                setResult(null);
                setError("");
              }}
              className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-700 hover:bg-emerald-100"
            >
              Load Low-Risk Preset
            </button>
          </div>
        </div>

        {/* Section A: Customer Demographics */}
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            1. Customer Demographics
          </h3>
          <div className="mt-3 grid grid-cols-1 gap-4 sm:grid-cols-2 md:grid-cols-3">
            <div>
              <label htmlFor="customer_label" className="block text-xs font-medium text-slate-700">
                Customer ID / Label (Tracking Only)
              </label>
              <input
                id="customer_label"
                name="customer_label"
                type="text"
                value={form.customer_label || ""}
                onChange={handleChange}
                placeholder="CUST-1001"
                className="mt-1 block w-full rounded-lg border border-slate-300 px-3 py-2 text-sm shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              />
            </div>
            <SelectField
              label="Gender"
              name="gender"
              value={form.gender}
              options={["Female", "Male"]}
              onChange={handleChange}
            />
            <SelectField
              label="Senior Citizen"
              name="SeniorCitizen"
              value={form.SeniorCitizen}
              options={[
                { label: "No (0)", value: 0 },
                { label: "Yes (1)", value: 1 },
              ]}
              onChange={handleChange}
            />
            <SelectField
              label="Partner"
              name="Partner"
              value={form.Partner}
              options={["Yes", "No"]}
              onChange={handleChange}
            />
            <SelectField
              label="Dependents"
              name="Dependents"
              value={form.Dependents}
              options={["Yes", "No"]}
              onChange={handleChange}
            />
          </div>
        </div>

        {/* Section B: Subscription & Billing */}
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            2. Subscription & Billing
          </h3>
          <div className="mt-3 grid grid-cols-1 gap-4 sm:grid-cols-2 md:grid-cols-3">
            <div>
              <label htmlFor="tenure" className="block text-xs font-medium text-slate-700">
                Tenure (Months)
              </label>
              <input
                id="tenure"
                name="tenure"
                type="number"
                min="0"
                required
                value={form.tenure}
                onChange={handleChange}
                className="mt-1 block w-full rounded-lg border border-slate-300 px-3 py-2 text-sm shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              />
            </div>
            <SelectField
              label="Contract"
              name="Contract"
              value={form.Contract}
              options={["Month-to-month", "One year", "Two year"]}
              onChange={handleChange}
            />
            <SelectField
              label="Paperless Billing"
              name="PaperlessBilling"
              value={form.PaperlessBilling}
              options={["Yes", "No"]}
              onChange={handleChange}
            />
            <SelectField
              label="Payment Method"
              name="PaymentMethod"
              value={form.PaymentMethod}
              options={[
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
              ]}
              onChange={handleChange}
            />
            <div>
              <label htmlFor="MonthlyCharges" className="block text-xs font-medium text-slate-700">
                Monthly Charges ($)
              </label>
              <input
                id="MonthlyCharges"
                name="MonthlyCharges"
                type="number"
                step="0.01"
                min="0.01"
                required
                value={form.MonthlyCharges}
                onChange={handleChange}
                className="mt-1 block w-full rounded-lg border border-slate-300 px-3 py-2 text-sm shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              />
            </div>
            <div>
              <label htmlFor="TotalCharges" className="block text-xs font-medium text-slate-700">
                Total Charges ($)
              </label>
              <input
                id="TotalCharges"
                name="TotalCharges"
                type="number"
                step="0.01"
                min="0"
                required
                value={form.TotalCharges}
                onChange={handleChange}
                className="mt-1 block w-full rounded-lg border border-slate-300 px-3 py-2 text-sm shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              />
            </div>
          </div>
        </div>

        {/* Section C: Services */}
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            3. Subscribed Services
          </h3>
          <div className="mt-3 grid grid-cols-1 gap-4 sm:grid-cols-2 md:grid-cols-3">
            <SelectField
              label="Phone Service"
              name="PhoneService"
              value={form.PhoneService}
              options={["Yes", "No"]}
              onChange={handleChange}
            />
            <SelectField
              label="Multiple Lines"
              name="MultipleLines"
              value={form.MultipleLines}
              options={["Yes", "No", "No phone service"]}
              onChange={handleChange}
            />
            <SelectField
              label="Internet Service"
              name="InternetService"
              value={form.InternetService}
              options={["Fiber optic", "DSL", "No"]}
              onChange={handleChange}
            />
            <SelectField
              label="Online Security"
              name="OnlineSecurity"
              value={form.OnlineSecurity}
              options={["Yes", "No", "No internet service"]}
              onChange={handleChange}
            />
            <SelectField
              label="Online Backup"
              name="OnlineBackup"
              value={form.OnlineBackup}
              options={["Yes", "No", "No internet service"]}
              onChange={handleChange}
            />
            <SelectField
              label="Device Protection"
              name="DeviceProtection"
              value={form.DeviceProtection}
              options={["Yes", "No", "No internet service"]}
              onChange={handleChange}
            />
            <SelectField
              label="Tech Support"
              name="TechSupport"
              value={form.TechSupport}
              options={["Yes", "No", "No internet service"]}
              onChange={handleChange}
            />
            <SelectField
              label="Streaming TV"
              name="StreamingTV"
              value={form.StreamingTV}
              options={["Yes", "No", "No internet service"]}
              onChange={handleChange}
            />
            <SelectField
              label="Streaming Movies"
              name="StreamingMovies"
              value={form.StreamingMovies}
              options={["Yes", "No", "No internet service"]}
              onChange={handleChange}
            />
          </div>
        </div>

        {error && (
          <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700">
            {error}
          </div>
        )}

        <div className="flex justify-end border-t border-slate-200 pt-4">
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
            {loading ? "Running XGBoost + SHAP..." : "Predict Churn"}
          </button>
        </div>
      </form>

      {/* Prediction Result Panel */}
      <div className="space-y-4 lg:col-span-4">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">Prediction Result</h3>
          <p className="mt-0.5 text-xs text-slate-500">Classification cutoff: 45.0% (0.45)</p>

          {!result ? (
            <div className="mt-8 flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-200 py-12 text-center">
              <ShieldAlert className="h-8 w-8 text-slate-300" />
              <p className="mt-2 text-sm font-medium text-slate-600">No prediction run yet</p>
              <p className="mt-1 max-w-xs text-xs text-slate-400">
                Submit the customer form to see churn probability, risk tier, and local SHAP drivers.
              </p>
            </div>
          ) : (
            <div className="mt-5 space-y-5">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-xs font-medium text-slate-500">Churn Probability</p>
                  <p className="text-3xl font-extrabold text-slate-900">
                    {(result.churn_probability * 100).toFixed(2)}%
                  </p>
                </div>
                <RiskBadge risk={result.risk_category} />
              </div>

              <div>
                <div className="h-3 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className={`h-full transition-all duration-500 ${
                      result.risk_category === "High"
                        ? "bg-rose-600"
                        : result.risk_category === "Medium"
                          ? "bg-amber-500"
                          : "bg-emerald-500"
                    }`}
                    style={{ width: `${Math.min(100, result.churn_probability * 100)}%` }}
                  />
                </div>
                <div className="mt-1 flex justify-between text-[11px] text-slate-400">
                  <span>0%</span>
                  <span>Threshold (45%)</span>
                  <span>100%</span>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 rounded-lg bg-slate-50 p-3 text-xs">
                <div>
                  <p className="text-slate-500">Predicted Class</p>
                  <p
                    className={`mt-0.5 text-sm font-bold ${
                      result.prediction === "Churn" ? "text-rose-600" : "text-emerald-600"
                    }`}
                  >
                    {result.prediction}
                  </p>
                </div>
                <div>
                  <p className="text-slate-500">Customer Label</p>
                  <p className="mt-0.5 truncate text-sm font-semibold text-slate-800">
                    {result.customer_label}
                  </p>
                </div>
              </div>

              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  SHAP Drivers (Model Log-Odds Space)
                </h4>
                <p className="mt-0.5 text-[11px] text-slate-400">
                  Values show log-odds contributions from the XGBoost explainer, not direct % probability deltas.
                </p>
                <div className="mt-2.5 space-y-2">
                  {result.top_factors?.map((factor) => {
                    const towardChurn = factor.direction === "toward_churn";
                    return (
                      <div
                        key={factor.feature}
                        className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 text-xs"
                      >
                        <div className="flex items-center gap-2">
                          {towardChurn ? (
                            <ArrowUpRight className="h-4 w-4 shrink-0 text-rose-600" />
                          ) : (
                            <ArrowDownRight className="h-4 w-4 shrink-0 text-emerald-600" />
                          )}
                          <span className="font-medium text-slate-800">{factor.label}</span>
                        </div>
                        <span
                          className={`font-semibold ${
                            towardChurn ? "text-rose-600" : "text-emerald-600"
                          }`}
                        >
                          {factor.shap_value >= 0 ? "+" : ""}
                          {factor.shap_value}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
