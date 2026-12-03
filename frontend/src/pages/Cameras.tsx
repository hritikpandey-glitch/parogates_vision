import { useMemo, useState } from "react";
import { AlertTriangle, Camera, CheckCircle2, Gauge, ScanLine, Trophy, Video, X } from "lucide-react";
import type { Ctx } from "../components/Dashboard";
import { C, HStackedBars, ProductBars, StackedBars, type SeriesDef } from "../components/charts";
import { Card, Empty, PageHead, StatusPill, Tile } from "../components/ui";
import { CAMERA_COLORS, cameraKey, cameraStats, eventsPerMinute, productName, type CameraStat } from "../analytics";
import { fmtAgo, fmtClock, fmtInt, fmtPct, fmtTime } from "../format";
import { EventRow } from "./Events";

const MAX_SERIES = 7; // the 8th slot becomes "Other"

function CameraDetail({ cam, ctx, onClose }: { cam: CameraStat; ctx: Ctx; onClose: () => void }) {
  const { data, events } = ctx;
  const jobIds = new Set(cam.jobs.map((j) => j.jobId));
  const camEvents = events.filter((e) => jobIds.has(e.jobId));
  const perMin = eventsPerMinute(camEvents);
  const products = data.products.map((p) => ({ ...p, count: cam.byProduct[String(p.id)] ?? 0 }));
  const rate = cam.total ? (cam.accepted / cam.total) * 100 : null;
  return (
    <Card className="detail" title={`${cam.label} · details`} sub={`${cam.sourceType.toUpperCase()} · ${cam.url}`}
      right={<button className="btn btn-icon" aria-label="Close camera details" onClick={onClose}><X size={16} /></button>}>
      <div className="kpis kpis-4">
        <Tile icon={<ScanLine size={14} />} label="Counted" value={fmtInt(cam.total)} sub={`${cam.jobs.length} job${cam.jobs.length === 1 ? "" : "s"}`} />
        <Tile icon={<CheckCircle2 size={14} />} label="Acceptance" value={fmtPct(rate, 1)}
          sub={`${fmtInt(cam.accepted)} accepted · ${fmtInt(cam.rejected)} rejected`} />
        <Tile icon={<Gauge size={14} />} label="Speed" value={cam.status === "running" ? `${cam.fps.toFixed(1)} FPS` : "—"}
          sub={`${fmtInt(cam.frames)} frames processed`} />
        <Tile icon={<AlertTriangle size={14} />} label="Alerts" value={fmtInt(cam.alerts)} sub={`last active ${fmtAgo(cam.lastActiveAt)}`} />
      </div>
      <div className="grid-2 inner">
        <div>
          <div className="mini-head">Items per minute (last 30 min)</div>
          <StackedBars data={perMin} xKey="t" xFmt={(v) => fmtClock(Number(v))} labelFmt={(v) => `Minute from ${fmtClock(v)}`}
            series={[{ key: "accepted", name: "Accepted", color: C.s1 }, { key: "rejected", name: "Rejected", color: C.s2 }]} />
        </div>
        <div>
          <div className="mini-head">Products counted on this camera</div>
          <ProductBars products={products} />
        </div>
      </div>
      <div className="grid-2 inner">
        <div>
          <div className="mini-head">Jobs</div>
          <div className="event-list">
            {cam.jobs.map((j) => (
              <div className="event-row" key={j.jobId}>
                <StatusPill status={j.status} />
                <span className="grow">Job <b>{j.jobId}</b> · {fmtInt(j.counts.total)} counted</span>
                <span className="muted small">{fmtTime(j.startedAt)}</span>
              </div>
            ))}
          </div>
        </div>
        <div>
          <div className="mini-head">Recent events</div>
          {camEvents.length ? (
            <div className="event-list">
              {[...camEvents].reverse().slice(0, 8).map((e) =>
                <EventRow key={e.seq} e={e} name={productName(data.products, e.productId, e.productCode)} />)}
            </div>
          ) : <div className="muted small">No events from this camera in the feed</div>}
        </div>
      </div>
    </Card>
  );
}

export default function Cameras(ctx: Ctx) {
  const { data, events } = ctx;
  const [selected, setSelected] = useState<string | null>(null);
  const cams = useMemo(() => cameraStats(data.jobs, events), [data.jobs, events]);
  const { licence } = data;

  // one color per camera, by its stable position (never by rank); cameras past slot 7 fold into "Other"
  const { series, perMin } = useMemo(() => {
    const jobCam = new Map(data.jobs.map((j) => [j.jobId, cameraKey(j.source.cameraId, j.source.url)]));
    const shown = cams.slice(0, cams.length > MAX_SERIES + 1 ? MAX_SERIES : MAX_SERIES + 1);
    const idx = new Map(shown.map((c, i) => [c.key, i]));
    const s: SeriesDef[] = shown.map((c, i) => ({ key: `c${i}`, name: c.label, color: CAMERA_COLORS[i] }));
    if (cams.length > shown.length) s.push({ key: "other", name: "Other cameras", color: "var(--series-other)" });
    const rows = eventsPerMinute(events, 30, (e) => {
      const i = idx.get(jobCam.get(e.jobId) ?? "");
      return i != null ? `c${i}` : "other";
    });
    return { series: s, perMin: rows };
  }, [cams, events, data.jobs]);

  const running = cams.filter((c) => c.status === "running");
  const total = cams.reduce((a, c) => a + c.total, 0);
  const busiest = [...cams].sort((a, b) => b.total - a.total)[0];
  const alerts = cams.reduce((a, c) => a + c.alerts, 0);
  const slotPct = licence.maxCameras ? Math.min(100, (licence.camerasInUse / licence.maxCameras) * 100) : 0;
  const bars = [...cams].sort((a, b) => b.total - a.total)
    .map((c) => ({ name: c.label, accepted: c.accepted, rejected: c.rejected, total: c.total }));
  const sel = cams.find((c) => c.key === selected);

  return (
    <>
      <PageHead title="Camera analytics" sub="Every camera / video source this AI server has processed since the service started" />

      <div className="kpis">
        <Tile icon={<Camera size={14} />} label="Cameras seen" value={fmtInt(cams.length)} sub={`${running.length} processing now`} />
        <Tile icon={<Video size={14} />} label="Licence slots" value={`${licence.camerasInUse}/${licence.maxCameras || "—"}`}
          sub={<span className="meter" role="img" aria-label={`${slotPct.toFixed(0)}% of camera slots in use`}><i style={{ width: `${slotPct}%` }} /></span>} />
        <Tile icon={<ScanLine size={14} />} label="Items counted" value={fmtInt(total)} sub="across all cameras" />
        <Tile icon={<Trophy size={14} />} label="Busiest camera" value={busiest && busiest.total ? busiest.label : "—"}
          sub={busiest && busiest.total ? `${fmtInt(busiest.total)} items` : "nothing counted yet"} />
        <Tile icon={<Gauge size={14} />} label="Combined speed" value={`${running.reduce((a, c) => a + c.fps, 0).toFixed(1)} FPS`}
          sub={`${fmtInt(running.reduce((a, c) => a + c.tracks, 0))} objects tracked`} />
        <Tile icon={<AlertTriangle size={14} />} label="Alerts" value={fmtInt(alerts)} sub="in the event feed" />
      </div>

      {cams.length === 0 ? (
        <Card title="Cameras"><Empty icon={<Camera size={26} />} title="No cameras yet">
          Cameras appear here once the cloud starts a counting job on this device.</Empty></Card>
      ) : (
        <>
          <div className="grid-main">
            <Card title="Items per minute by camera" sub="Counted items, last 30 minutes, stacked by camera">
              <StackedBars data={perMin} xKey="t" series={series} xFmt={(v) => fmtClock(Number(v))}
                labelFmt={(v) => `Minute from ${fmtClock(v)}`} height={220} />
            </Card>
            <Card title="Totals by camera" sub="Accepted vs rejected since service start">
              <HStackedBars data={bars} totalKey="total"
                series={[{ key: "accepted", name: "Accepted", color: C.s1 }, { key: "rejected", name: "Rejected", color: C.s2 }]} />
            </Card>
          </div>

          <Card title="All cameras" sub="Select a camera for its products, jobs and events">
            <div className="table-wrap">
              <table>
                <thead><tr>
                  <th>Camera</th><th>Status</th><th>Source</th><th className="num">Jobs</th><th className="num">Counted</th>
                  <th className="num">Accepted</th><th className="num">Rejected</th><th className="num">Accept rate</th>
                  <th className="num">FPS</th><th className="num">Frames</th><th className="num">Alerts</th><th>Last active</th>
                </tr></thead>
                <tbody>
                  {cams.map((c, i) => (
                    <tr key={c.key} className={`clickable ${selected === c.key ? "selected" : ""}`}
                      onClick={() => setSelected(selected === c.key ? null : c.key)} tabIndex={0}
                      onKeyDown={(e) => e.key === "Enter" && setSelected(selected === c.key ? null : c.key)}>
                      <td><span className="swatch" style={{ background: i < series.length && series[i].key !== "other" ? CAMERA_COLORS[i] : "var(--series-other)" }} /><b>{c.label}</b></td>
                      <td><StatusPill status={c.status} /></td>
                      <td><span className="muted" title={c.url}>{c.sourceType} · {c.url.length > 36 ? `${c.url.slice(0, 36)}…` : c.url}</span></td>
                      <td className="num">{c.jobs.length}</td>
                      <td className="num">{fmtInt(c.total)}</td>
                      <td className="num">{fmtInt(c.accepted)}</td>
                      <td className="num">{fmtInt(c.rejected)}</td>
                      <td className="num">{fmtPct(c.total ? (c.accepted / c.total) * 100 : null, 1)}</td>
                      <td className="num">{c.status === "running" ? c.fps.toFixed(1) : "—"}</td>
                      <td className="num">{fmtInt(c.frames)}</td>
                      <td className="num">{c.alerts ? <span className="pill pill-warn"><AlertTriangle size={11} />{c.alerts}</span> : "0"}</td>
                      <td>{c.status === "running" ? <span className="inline-live"><span className="live-dot" />now</span> : fmtAgo(c.lastActiveAt)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          {sel && <CameraDetail cam={sel} ctx={ctx} onClose={() => setSelected(null)} />}
        </>
      )}
    </>
  );
}
