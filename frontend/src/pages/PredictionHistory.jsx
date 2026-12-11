import React, { useEffect, useState } from "react";
import { ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Search, Trash2 } from "lucide-react";
import RiskBadge from "../components/RiskBadge";
import { clearHistory, deleteHistoryItem, getHistory } from "../services/api";

const RISK_FILTERS = ["All", "High", "Medium", "Low"];
const PAGE_SIZE = 15;

export default function PredictionHistory() {
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [riskFilter, setRiskFilter] = useState("All");
  const [search, setSearch] = useState("");
  const [expandedId, setExpandedId] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadHistory = async (targetPage = page, risk = riskFilter, query = search) => {
    setLoading(true);
    setError("");
    try {
      const data = await getHistory({
        page: targetPage,
        pageSize: PAGE_SIZE,
        risk,
        search: query,
      });
      setItems(data.items || []);
      setTotal(data.total || 0);
      setPage(data.page || 1);
      setTotalPages(data.total_pages || 1);
    } catch (err) {
      setError(err?.response?.data?.detail || "Could not load prediction history.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadHistory(page, riskFilter, search);
  }, [page, riskFilter]);

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    setPage(1);
    loadHistory(1, riskFilter, search);
  };

  const handleDeleteRow = async (rowId) => {
    try {
      await deleteHistoryItem(rowId);
      await loadHistory(page, riskFilter, search);
    } catch (err) {
      setError(err?.response?.data?.detail || "Failed to delete prediction record.");
    }
  };

  const handleClear = async () => {
    try {
      await clearHistory();
      setPage(1);
      await loadHistory(1, riskFilter, "");
    } catch (err) {
      setError(err?.response?.data?.detail || "Failed to clear history.");
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-col justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm md:flex-row md:items-center">
        <div>
          <h2 className="text-lg font-bold text-slate-900">Customer-Level Prediction History</h2>
          <p className="text-xs text-slate-500">
            Server-side paginated predictions ({total.toLocaleString()} total records stored).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <form onSubmit={handleSearchSubmit} className="relative">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search ID, contract (Enter)..."
              className="rounded-lg border border-slate-300 py-1.5 pl-9 pr-3 text-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            />
          </form>

          <div className="flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
            {RISK_FILTERS.map((risk) => (
              <button
                key={risk}
                type="button"
                onClick={() => {
                  setPage(1);
                  setRiskFilter(risk);
                }}
                className={`rounded-md px-3 py-1 text-xs font-semibold transition ${
                  riskFilter === risk
                    ? "bg-white text-indigo-700 shadow-sm"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {risk}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={handleClear}
            disabled={total === 0}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-100 disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear All
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
          {error}
        </div>
      )}

      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        {loading ? (
          <div className="p-10 text-center text-sm text-slate-500">Loading prediction history...</div>
        ) : items.length === 0 ? (
          <div className="p-10 text-center text-sm text-slate-500">
            No prediction records match your current filter.
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-sm">
                <thead className="bg-slate-50 text-left text-xs font-semibold uppercase text-slate-500">
                  <tr>
                    <th className="px-4 py-3">Customer</th>
                    <th className="px-4 py-3">Source</th>
                    <th className="px-4 py-3">Contract</th>
                    <th className="px-4 py-3">Internet</th>
                    <th className="px-4 py-3">Tenure</th>
                    <th className="px-4 py-3">Probability</th>
                    <th className="px-4 py-3">Prediction</th>
                    <th className="px-4 py-3">Risk</th>
                    <th className="px-4 py-3">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {items.map((item) => {
                    const isExpanded = expandedId === item.id;
                    return (
                      <React.Fragment key={item.id}>
                        <tr className="hover:bg-slate-50">
                          <td className="whitespace-nowrap px-4 py-3 font-medium text-slate-900">
                            <div>{item.customer_label}</div>
                            <div className="text-[10px] font-normal text-slate-400">
                              {item.prediction_id?.slice(0, 8)}
                            </div>
                          </td>
                          <td className="whitespace-nowrap px-4 py-3 text-xs text-slate-500">
                            {item.source}
                          </td>
                          <td className="whitespace-nowrap px-4 py-3 text-slate-600">
                            {item.input_data.Contract}
                          </td>
                          <td className="whitespace-nowrap px-4 py-3 text-slate-600">
                            {item.input_data.InternetService}
                          </td>
                          <td className="whitespace-nowrap px-4 py-3 text-slate-600">
                            {item.input_data.tenure} mo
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
                          <td className="whitespace-nowrap px-4 py-3">
                            <div className="flex items-center gap-3">
                              <button
                                type="button"
                                onClick={() => setExpandedId(isExpanded ? null : item.id)}
                                className="inline-flex items-center gap-1 text-xs font-semibold text-indigo-600 hover:text-indigo-800"
                              >
                                {isExpanded ? (
                                  <>
                                    Hide <ChevronUp className="h-3.5 w-3.5" />
                                  </>
                                ) : (
                                  <>
                                    Explain <ChevronDown className="h-3.5 w-3.5" />
                                  </>
                                )}
                              </button>
                              <button
                                type="button"
                                onClick={() => handleDeleteRow(item.id)}
                                className="text-slate-400 hover:text-rose-600"
                                title="Delete record"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          </td>
                        </tr>
                        {isExpanded && (
                          <tr className="bg-slate-50/70">
                            <td colSpan={9} className="px-6 py-4">
                              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                                <div>
                                  <p className="text-xs font-semibold uppercase text-slate-500">
                                    Top SHAP Drivers (Log-Odds Contributions)
                                  </p>
                                  <div className="mt-2 flex flex-wrap gap-2">
                                    {item.top_factors?.map((f) => (
                                      <span
                                        key={f.feature}
                                        className={`rounded-md border px-2.5 py-1 text-xs font-medium ${
                                          f.direction === "toward_churn"
                                            ? "border-rose-200 bg-rose-50 text-rose-700"
                                            : "border-emerald-200 bg-emerald-50 text-emerald-700"
                                        }`}
                                      >
                                        {f.label}: {f.shap_value >= 0 ? "+" : ""}
                                        {f.shap_value}
                                      </span>
                                    ))}
                                  </div>
                                </div>
                                <div className="text-xs text-slate-600">
                                  <p className="font-semibold uppercase text-slate-500">
                                    Customer Summary
                                  </p>
                                  <p className="mt-2">
                                    Payment: <strong>{item.input_data.PaymentMethod}</strong> · Monthly:{" "}
                                    <strong>${Number(item.input_data.MonthlyCharges).toFixed(2)}</strong> ·
                                    Total: <strong>${Number(item.input_data.TotalCharges).toFixed(2)}</strong> ·
                                    TechSupport: <strong>{item.input_data.TechSupport}</strong> ·
                                    OnlineSecurity: <strong>{item.input_data.OnlineSecurity}</strong>
                                  </p>
                                  <p className="mt-1 text-slate-400">
                                    Prediction ID: {item.prediction_id} · Scored at{" "}
                                    {new Date(item.created_at).toLocaleString()}
                                  </p>
                                </div>
                              </div>
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="flex items-center justify-between border-t border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-600">
              <span>
                Page {page} of {totalPages} ({total.toLocaleString()} records)
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  disabled={page <= 1}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium hover:bg-slate-100 disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                  Prev
                </button>
                <button
                  type="button"
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  disabled={page >= totalPages}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium hover:bg-slate-100 disabled:opacity-40"
                >
                  Next
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
