import React from "react";

const RISK_STYLES = {
  High: "bg-rose-100 text-rose-800 border-rose-200",
  Medium: "bg-amber-100 text-amber-800 border-amber-200",
  Low: "bg-emerald-100 text-emerald-800 border-emerald-200",
};

export default function RiskBadge({ risk }) {
  const style = RISK_STYLES[risk] || "bg-slate-100 text-slate-700 border-slate-200";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${style}`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          risk === "High"
            ? "bg-rose-600"
            : risk === "Medium"
              ? "bg-amber-500"
              : "bg-emerald-600"
        }`}
      />
      {risk} Risk
    </span>
  );
}
