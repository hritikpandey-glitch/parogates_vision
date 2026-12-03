import { useEffect, useState } from "react";
import { AlertTriangle, Search } from "lucide-react";
import { api, type LogEntry } from "../api";
import { Card, PageHead, Segmented } from "../components/ui";

const LOG_POLL_MS = 8000;

export default function Logs() {
  const [level, setLevel] = useState<"INFO" | "WARNING" | "ERROR">("INFO");
  const [rows, setRows] = useState<LogEntry[]>([]);
  const [q, setQ] = useState("");
  useEffect(() => {
    let alive = true;
    const load = () => api.logs(level, 400).then((r) => alive && setRows(r)).catch(() => {});
    load();
    const id = setInterval(load, LOG_POLL_MS);
    return () => { alive = false; clearInterval(id); };
  }, [level]);
  const extra = (r: LogEntry) => {
    const skip = new Set(["ts", "level", "logger", "msg"]);
    return Object.entries(r).filter(([k]) => !skip.has(k))
      .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : String(v)}`).join("  ");
  };
  const needle = q.trim().toLowerCase();
  const shown = needle ? rows.filter((r) => `${r.logger} ${r.msg} ${extra(r)}`.toLowerCase().includes(needle)) : rows;
  return (
    <>
      <PageHead title="Activity log" sub="What the AI server has been doing, newest first" />
      <Card title="Service log" sub={`${shown.length} entries`}
        right={
          <div className="filters">
            <Segmented label="Log level" value={level} onChange={setLevel}
              options={[{ value: "INFO", label: "All" }, { value: "WARNING", label: "Warnings" }, { value: "ERROR", label: "Errors" }]} />
            <label className="search"><Search size={14} />
              <input placeholder="Search log…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search log" />
            </label>
          </div>
        }>
        <div className="logs logs-tall">
          {shown.length === 0 && <div className="log-row"><span /><span /><span className="msg">No entries</span></div>}
          {shown.map((r, i) => (
            <div className="log-row" key={`${r.ts}-${i}`} title={`${r.msg}  ${extra(r)}`}>
              <span className="ts">{new Date(r.ts).toLocaleTimeString([], { hour12: false })}</span>
              <span className={`lv ${r.level}`}>
                {r.level !== "INFO" && r.level !== "DEBUG" ? <AlertTriangle size={12} /> : null}{r.level}
              </span>
              <span className="msg"><span className="lg">{r.logger.replace(/^vision\.?/, "") || "vision"}</span>
                {r.msg}<span className="ex">{extra(r)}</span></span>
            </div>
          ))}
        </div>
      </Card>
    </>
  );
}
