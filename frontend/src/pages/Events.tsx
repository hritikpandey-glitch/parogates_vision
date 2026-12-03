import { useMemo, useState } from "react";
import {
  AlertTriangle, Bell, CheckCircle2, Pause, Play, Search, ShieldCheck, Sigma, Timer, XCircle,
} from "lucide-react";
import type { VisionEvent } from "../api";
import type { Ctx } from "../components/Dashboard";
import { C, StackedBars } from "../components/charts";
import { Card, Empty, PageHead, Segmented, Tile } from "../components/ui";
import { cameraKey, eventsPerMinute, productName, similarityHistogram } from "../analytics";
import { fmtClock, fmtClockSec, fmtInt, fmtPct } from "../format";

// which licensed event code is backed by which pipeline outcome on this device
const EVENT_SOURCE: Record<string, (e: VisionEvent) => boolean> = {
  product_counting: (e) => e.kind === "item",
  product_rejected: (e) => e.kind === "item" && e.decision === "rejected",
};

export function EventRow({ e, name }: { e: VisionEvent; name: string }) {
  const where = e.cameraId != null ? `camera ${e.cameraId}` : `job ${e.jobId}`;
  return (
    <div className="event-row">
      {e.kind === "alert" ? <span className="ev-icon warn"><AlertTriangle size={14} /></span>
        : e.decision === "accepted" ? <span className="ev-icon good"><CheckCircle2 size={14} /></span>
        : <span className="ev-icon bad"><XCircle size={14} /></span>}
      <span className="grow ev-text">
        {e.kind === "alert"
          ? <><b>{e.code}</b> {e.message}</>
          : e.decision === "accepted" ? <><b>{name}</b> counted</> : <><b>Unregistered item</b> rejected</>}
        <span className="muted"> · {where}{e.similarity != null ? ` · match ${(e.similarity * 100).toFixed(0)}%` : ""}</span>
      </span>
      <span className="muted small tabular">{fmtClockSec(Date.parse(e.at))}</span>
    </div>
  );
}

type Kind = "all" | "accepted" | "rejected" | "alert";

export default function Events({ data, events }: Ctx) {
  const [kind, setKind] = useState<Kind>("all");
  const [camera, setCamera] = useState("all");
  const [q, setQ] = useState("");
  const [paused, setPaused] = useState<VisionEvent[] | null>(null);

  const items = events.filter((e) => e.kind === "item");
  const accepted = items.filter((e) => e.decision === "accepted");
  const rejected = items.length - accepted.length;
  const alerts = events.filter((e) => e.kind === "alert");
  const last5 = events.filter((e) => Date.now() - Date.parse(e.at) < 5 * 60_000).length;
  const sims = accepted.map((e) => e.similarity ?? 0);
  const avgSim = sims.length ? sims.reduce((a, b) => a + b, 0) / sims.length : null;

  const perMin = useMemo(() => eventsPerMinute(events), [events]);
  const bins = 20;
  const hist = useMemo(() => similarityHistogram(events, bins).map((r) => ({ ...r, label: r.from.toFixed(2) })), [events]);
  const threshold = (data.jobs.find((j) => j.status === "running") ?? data.jobs[0])?.acceptThreshold;
  const thresholdBin = threshold != null ? (Math.min(bins - 1, Math.floor(threshold * bins)) / bins).toFixed(2) : null;

  const alertCodes = useMemo(() => {
    const m = new Map<string, { code: string; n: number; last: string; message: string }>();
    for (const a of alerts) {
      const r = m.get(a.code ?? "?") ?? { code: a.code ?? "?", n: 0, last: a.at, message: a.message ?? "" };
      r.n += 1;
      if (a.at >= r.last) { r.last = a.at; r.message = a.message ?? ""; }
      m.set(r.code, r);
    }
    return [...m.values()].sort((a, b) => b.n - a.n);
  }, [alerts]);

  const groups = useMemo(() => {
    const m = new Map<string, typeof data.licence.events>();
    for (const ev of data.licence.events) {
      const g = ev.categoryName ?? ev.category ?? "Other";
      m.set(g, [...(m.get(g) ?? []), ev]);
    }
    return [...m.entries()];
  }, [data.licence.events]);

  const jobCam = new Map(data.jobs.map((j) => [j.jobId, cameraKey(j.source.cameraId, j.source.url)]));
  const cameraOptions = [...new Set(data.jobs.map((j) => cameraKey(j.source.cameraId, j.source.url)))].sort();
  const source = paused ?? events;
  const needle = q.trim().toLowerCase();
  const feed = [...source].reverse().filter((e) =>
    (kind === "all" || (kind === "alert" ? e.kind === "alert" : e.kind === "item" && e.decision === kind))
    && (camera === "all" || jobCam.get(e.jobId) === camera)
    && (!needle || [e.productCode, productName(data.products, e.productId, e.productCode), e.code, e.message, e.jobId,
      e.detectorClass].some((s) => s && String(s).toLowerCase().includes(needle))),
  ).slice(0, 300);

  return (
    <>
      <PageHead title="Event analytics" sub="Everything the AI detected and reported: counted items, rejected items and alerts" />

      <div className="kpis">
        <Tile icon={<Bell size={14} />} label="Events in feed" value={fmtInt(events.length)} sub={`${fmtInt(last5)} in the last 5 minutes`} />
        <Tile icon={<CheckCircle2 size={14} />} label="Accepted items" value={fmtInt(accepted.length)}
          sub={`${fmtPct(items.length ? (accepted.length / items.length) * 100 : null, 1)} of items`} />
        <Tile icon={<XCircle size={14} />} label="Rejected items" value={fmtInt(rejected)} sub="matched no registered product" />
        <Tile icon={<AlertTriangle size={14} />} label="Alerts" value={fmtInt(alerts.length)} sub={`${alertCodes.length} distinct type${alertCodes.length === 1 ? "" : "s"}`} />
        <Tile icon={<Timer size={14} />} label="Event rate" value={`${(last5 / 5).toFixed(1)}/min`} sub="average, last 5 minutes" />
        <Tile icon={<Sigma size={14} />} label="Avg match score" value={avgSim != null ? `${(avgSim * 100).toFixed(1)}%` : "—"} sub="accepted items" />
      </div>

      <Card title="Licensed event types" sub="Detection events your licence enables on this device">
        {groups.length === 0 ? <Empty icon={<ShieldCheck size={22} />} title="No events in the licence" /> : (
          <div className="ev-groups">
            {groups.map(([g, evs]) => (
              <div key={g}>
                <div className="mini-head">{g}</div>
                <div className="ev-types">
                  {evs.map((ev) => {
                    const match = EVENT_SOURCE[ev.code];
                    const n = match ? events.filter(match).length : null;
                    return (
                      <div className="ev-type" key={ev.code}>
                        <div className="ev-type-head">
                          <b>{ev.name}</b>
                          <span className="pill pill-good"><ShieldCheck size={11} />Licensed</span>
                        </div>
                        <div className="muted small">{ev.description ?? ev.code}</div>
                        <div className="ev-type-count">
                          {n != null ? <><span className="v">{fmtInt(n)}</span><span className="muted small">events in feed</span></>
                            : <span className="muted small">Not produced by this device's models yet</span>}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        )}
      </Card>

      <div className="grid-2">
        <Card title="Events per minute" sub="Last 30 minutes, by outcome">
          <StackedBars data={perMin} xKey="t" xFmt={(v) => fmtClock(Number(v))} labelFmt={(v) => `Minute from ${fmtClock(v)}`}
            series={[{ key: "accepted", name: "Accepted", color: C.s1 }, { key: "rejected", name: "Rejected", color: C.s2 },
                     { key: "alerts", name: "Alerts", color: C.s3 }]} />
        </Card>
        <Card title="Match score distribution" sub={`Similarity to the closest product${threshold != null ? ` · accept threshold ${threshold}` : ""}`}>
          <StackedBars data={hist} xKey="label" labelFmt={(v) => `Score ${v}–${(Number(v) + 1 / bins).toFixed(2)}`}
            refX={thresholdBin ? { value: thresholdBin, label: "threshold" } : undefined}
            series={[{ key: "accepted", name: "Accepted", color: C.s1 }, { key: "rejected", name: "Rejected", color: C.s2 }]} />
        </Card>
      </div>

      {alertCodes.length > 0 && (
        <Card title="Alerts by type" sub="Grouped by alert code">
          <div className="table-wrap">
            <table>
              <thead><tr><th>Alert</th><th>Latest message</th><th className="num">Count</th><th>Last seen</th></tr></thead>
              <tbody>
                {alertCodes.map((a) => (
                  <tr key={a.code}>
                    <td><span className="pill pill-warn"><AlertTriangle size={11} />{a.code}</span></td>
                    <td>{a.message}</td>
                    <td className="num">{fmtInt(a.n)}</td>
                    <td>{fmtClockSec(Date.parse(a.last))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      <Card title="Event feed" sub={paused ? `Paused · ${fmtInt(events.length - paused.length)} new events waiting` : "Live, newest first"}
        right={
          <div className="filters">
            <Segmented label="Event kind" value={kind} onChange={setKind}
              options={[{ value: "all", label: "All" }, { value: "accepted", label: "Accepted" },
                        { value: "rejected", label: "Rejected" }, { value: "alert", label: "Alerts" }]} />
            <select className="select" aria-label="Camera" value={camera} onChange={(e) => setCamera(e.target.value)}>
              <option value="all">All cameras</option>
              {cameraOptions.map((c) => <option key={c} value={c}>{c.startsWith("camera:") ? `Camera ${c.slice(7)}` : c.slice(4)}</option>)}
            </select>
            <label className="search"><Search size={14} />
              <input placeholder="Product, alert, job…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search events" />
            </label>
            <button className="btn btn-sm" onClick={() => setPaused(paused ? null : [...events])}>
              {paused ? <><Play size={14} />Resume</> : <><Pause size={14} />Pause</>}
            </button>
          </div>
        }>
        <div className="table-wrap">
          <table>
            <thead><tr>
              <th>Time</th><th>Event</th><th>Product / alert</th><th>Camera</th><th>Job</th>
              <th className="num">Match</th><th>Detector</th><th className="num">Confidence</th>
            </tr></thead>
            <tbody>
              {feed.length === 0 && <tr><td colSpan={8}><span className="muted">{events.length ? "No events match the filters" : "No events yet"}</span></td></tr>}
              {feed.map((e) => (
                <tr key={e.seq}>
                  <td className="tabular">{fmtClockSec(Date.parse(e.at))}</td>
                  <td>{e.kind === "alert" ? <span className="pill pill-warn"><AlertTriangle size={11} />Alert</span>
                    : e.decision === "accepted" ? <span className="pill pill-good"><CheckCircle2 size={11} />Accepted</span>
                    : <span className="pill pill-bad"><XCircle size={11} />Rejected</span>}</td>
                  <td>{e.kind === "alert" ? <><b>{e.code}</b> <span className="muted">{e.message}</span></>
                    : e.decision === "accepted" ? <><b>{productName(data.products, e.productId, e.productCode)}</b>
                      {e.productCode && <span className="muted"> · {e.productCode}</span>}</>
                    : <span className="muted">Unregistered item</span>}</td>
                  <td>{e.cameraId != null ? `Camera ${e.cameraId}` : <span className="muted">{e.sourceType}</span>}</td>
                  <td><span className="muted">{e.jobId}</span></td>
                  <td className="num">{e.similarity != null ? `${(e.similarity * 100).toFixed(1)}%` : "—"}</td>
                  <td>{e.detectorClass ?? "—"}</td>
                  <td className="num">{e.confidence != null ? `${(e.confidence * 100).toFixed(0)}%` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
