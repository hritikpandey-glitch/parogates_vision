import { useMemo, useState } from "react";
import { Bell, Search } from "lucide-react";
import type { Ctx } from "../../components/Dashboard";
import { C, StackedBars } from "../../components/charts";
import { Card, PageHead, Tile } from "../../components/ui";
import { fmtInt, fmtSpan, fmtTime } from "../../format";
import { Snapshot, camName, hourLabel, hourly, today } from "./common";

const SECONDS = new Set(["desk_working_time", "away_from_desk", "mobile_phone_usage"]);

export function valueText(code: string, v: number | null): string {
  if (v == null) return "—";
  return SECONDS.has(code) ? fmtSpan(v) : fmtInt(v);
}

/** Results of the cloud-configured AI events on this device (what the portal receives). */
export default function EngineEvents({ data, results }: Ctx) {
  const [code, setCode] = useState("all");
  const [kind, setKind] = useState<"all" | "alert" | "count">("all");
  const [q, setQ] = useState("");
  const todays = today(results);
  const byCode = useMemo(() => {
    const m = new Map<string, { name: string; n: number; today: number }>();
    for (const r of results) {
      const x = m.get(r.eventCode) ?? { name: r.eventName, n: 0, today: 0 };
      x.n += 1;
      m.set(r.eventCode, x);
    }
    for (const r of todays) m.get(r.eventCode)!.today += 1;
    return [...m.entries()].sort((a, b) => b[1].n - a[1].n);
  }, [results, todays]);
  const perHour = hourly(todays, () => 1).map((r) => ({ t: r.t, events: r.value }));
  const needle = q.trim().toLowerCase();
  const rows = [...results].reverse().filter((r) => (code === "all" || r.eventCode === code) && (kind === "all" || r.kind === kind)
    && (!needle || `${r.eventName} ${camName(data, r.cameraId)} ${JSON.stringify(r.details)}`.toLowerCase().includes(needle))).slice(0, 300);

  return (
    <>
      <PageHead title="Events & alerts" sub="Every result of the AI events switched on in the portal, as sent to the cloud" />
      <div className="kpis kpis-4">
        <Tile icon={<Bell size={14} />} label="Results today" value={fmtInt(todays.length)} sub={`${results.length} kept on the device`} />
        <Tile icon={<Bell size={14} />} label="Alerts today" value={fmtInt(todays.filter((r) => r.kind === "alert").length)} sub="with a picture" />
        <Tile icon={<Bell size={14} />} label="Event types" value={fmtInt(byCode.length)} sub={`${data.licence.events.length} licensed`} />
        <Tile icon={<Bell size={14} />} label="Avg confidence" value={results.length ? `${(results.reduce((a, r) => a + r.confidence, 0) / results.length * 100).toFixed(0)}%` : "—"} sub="model confidence" />
      </div>
      <div className="grid-main">
        <Card title="Events per hour" sub="Today">
          <StackedBars data={perHour} xKey="t" xFmt={hourLabel} labelFmt={(v) => `Hour from ${hourLabel(v)}`}
            series={[{ key: "events", name: "Results", color: C.s1 }]} />
        </Card>
        <Card title="By event">
          {byCode.map(([c, x]) => (
            <div className="mini-row" key={c}><span>{x.name}</span><b>{fmtInt(x.today)} today · {fmtInt(x.n)}</b></div>
          ))}
          {byCode.length === 0 && <span className="muted small">Nothing yet</span>}
        </Card>
      </div>
      <Card title="Results" sub="Newest first"
        right={
          <div className="filters">
            <select className="select" aria-label="Event" value={code} onChange={(e) => setCode(e.target.value)}>
              <option value="all">All events</option>
              {byCode.map(([c, x]) => <option key={c} value={c}>{x.name}</option>)}
            </select>
            <select className="select" aria-label="Kind" value={kind} onChange={(e) => setKind(e.target.value as typeof kind)}>
              <option value="all">Alerts and counts</option><option value="alert">Alerts</option><option value="count">Counts</option>
            </select>
            <label className="search"><Search size={14} />
              <input placeholder="Desk, camera…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search results" />
            </label>
          </div>
        }>
        <div className="table-wrap">
          <table>
            <thead><tr><th></th><th>Time</th><th>Event</th><th>Camera</th><th className="num">Value</th><th>Details</th><th className="num">Confidence</th></tr></thead>
            <tbody>
              {rows.length === 0 && <tr><td colSpan={7}><span className="muted">No results</span></td></tr>}
              {rows.map((r) => (
                <tr key={r.seq}>
                  <td><Snapshot r={r} /></td>
                  <td className="tabular">{fmtTime(r.occurredAt)}</td>
                  <td>{r.kind === "alert" ? <span className="pill pill-warn">{r.eventName}</span> : <span className="pill">{r.eventName}</span>}</td>
                  <td>{camName(data, r.cameraId)}</td>
                  <td className="num">{valueText(r.eventCode, r.value)}</td>
                  <td><span className="muted small">{Object.entries(r.details).filter(([k]) => !["start", "end"].includes(k))
                    .map(([k, v]) => `${k} ${Array.isArray(v) ? v.length : v}`).join(" · ")}</span></td>
                  <td className="num">{(r.confidence * 100).toFixed(0)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
