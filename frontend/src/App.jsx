import React, { useEffect, useState } from "react";
import Navbar from "./components/Navbar";
import Dashboard from "./pages/Dashboard";
import PredictCustomer from "./pages/PredictCustomer";
import PredictionHistory from "./pages/PredictionHistory";
import { checkHealth } from "./services/api";

export default function App() {
  const [activePage, setActivePage] = useState("dashboard");
  const [health, setHealth] = useState(null);

  useEffect(() => {
    checkHealth()
      .then((data) => setHealth(data))
      .catch(() => setHealth({ model_loaded: false }));
  }, []);

  return (
    <div className="min-h-screen bg-slate-50">
      <Navbar activePage={activePage} onNavigate={setActivePage} health={health} />
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
        {activePage === "dashboard" && <Dashboard onNavigate={setActivePage} />}
        {activePage === "predict" && <PredictCustomer />}
        {activePage === "history" && <PredictionHistory />}
      </main>
    </div>
  );
}
