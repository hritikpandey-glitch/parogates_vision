import { useCallback, useEffect, useState } from "react";
import { AlertCircle, RefreshCw } from "lucide-react";
import { api, ApiError, type ConnectionStatus } from "./api";
import Dashboard from "./components/Dashboard";

export default function App() {
  const [status, setStatus] = useState<ConnectionStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    api.status().then(setStatus).catch((e: ApiError) => setError(e.message));
  }, []);

  useEffect(load, [load]);

  if (error) {
    return (
      <div className="center-screen">
        <div style={{ display: "grid", gap: 12, justifyItems: "center", textAlign: "center", padding: 16 }}>
          <AlertCircle size={28} color="var(--critical)" />
          <div>{error}</div>
          <button className="btn" onClick={load}><RefreshCw size={14} />Try again</button>
        </div>
      </div>
    );
  }
  if (!status) {
    return <div className="center-screen"><RefreshCw className="spin" size={20} /></div>;
  }
  if (!status.connected) {
    window.location.replace(api.setupUrl); // not activated yet: the licence is set up on /setup
    return <div className="center-screen"><RefreshCw className="spin" size={20} />Opening device setup…</div>;
  }
  return <Dashboard onUnlicensed={() => setStatus((s) => (s ? { ...s, connected: false } : s))} />;
}
