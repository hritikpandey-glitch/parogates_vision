import { useMemo } from "react";
import { ArrowRight, Bell, Camera, CheckCircle2, Cpu, Gauge, Package, ScanLine, Video, Workflow } from "lucide-react";
import type { Ctx } from "../components/Dashboard";
import { C, HStackedBars, SplitBar, ThroughputChart, TimeChart, Legend } from "../components/charts";
import { Card, Empty, PageHead, Tile } from "../components/ui";
import { cameraStats, productName } from "../analytics";
import { fmtAgo, fmtDuration, fmtInt, fmtPct, fmtTime } from "../format";
import { EventRow } from "./Events";

export default function Overview({ data, history, events, throughput, go }: Ctx) {
  const { health, connection, totals, limits, licence } = data;
  const dev = health.device;
  const running = data.jobs.filter((j) => j.status === "running");
  const queued = data.jobs.filter((j) => j.status === "queued");
  const rate = totals.total ? (totals.accepted / totals.total) * 100 : null;
  const lastMin = throughput.length ? throughput[throughput.length - 1] : null;
  const cams = useMemo(() => cameraStats(data.jobs, events), [data.jobs, events]);
  const camBars = [...cams].sort((a, b) => b.total - a.total).slice(0, 6)
    .map((c) => ({ name: c.label, accepted: c.accepted, rejected: c.rejected, total: c.total }));
  const recent = [...events].reverse().slice(0, 8);
  const alerts = events.filter((e) => e.kind === "alert").length;

  return (
    <>
      <PageHead title="AI server overview"
        sub={<>Cloud {connection.cloudUrl ?? "—"} · licence valid until {fmtTime(connection.expiresAt)} · uptime {fmtDuration(data.uptimeSec)}</>} />

      <div className="kpis">
        <Tile icon={<Workflow size={14} />} label="Pipeline"
          value={running.length ? <span className="inline-live"><span className="live-dot" />Running</span> : "Idle"}
          sub={`${running.length}/${limits.maxConcurrentJobs} jobs running · ${queued.length} queued`} />
        <Tile icon={<Camera size={14} />} label="Cameras in use" value={`${licence.camerasInUse}/${licence.maxCameras || "—"}`}
          sub={`${cams.length} seen since start · licence limit ${licence.maxCameras}`} />
        <Tile icon={<ScanLine size={14} />} label="Items counted" value={fmtInt(totals.total)}
          sub={lastMin ? `${fmtInt(lastMin.accepted + lastMin.rejected)} in the current minute` : "since service start"} />
        <Tile icon={<CheckCircle2 size={14} />} label="Acceptance rate" value={fmtPct(rate, 1)}
          sub={`${fmtInt(totals.accepted)} accepted · ${fmtInt(totals.rejected)} rejected`} />
        <Tile icon={<Gauge size={14} />} label="Processing speed" value={`${totals.fps.toFixed(1)} FPS`}
          sub={`${fmtInt(totals.activeTracks)} objects tracked now`} />
        <Tile icon={<Cpu size={14} />} label="GPU load" value={fmtPct(dev.gpuPct)}
          sub={`CPU ${fmtPct(dev.cpuPct)} · ${dev.tempC ?? "—"} °C`} />
      </div>

      <div className="grid-main">
        <Card title="Items counted per minute" sub="Accepted vs rejected, last 30 minutes"
          now={lastMin ? { v: fmtInt(lastMin.accepted + lastMin.rejected), l: "this minute" } : undefined}>
          <ThroughputChart data={throughput} />
        </Card>
        <Card title="Recognition outcome" sub="All jobs since service start">
          <SplitBar accepted={totals.accepted} rejected={totals.rejected} />
        </Card>
      </div>

      <div className="grid-2">
        <Card title="Counts by camera" sub="Top cameras since service start"
          right={<button className="btn btn-sm" onClick={() => go("cameras")}>Cameras<ArrowRight size={14} /></button>}>
          {camBars.length ? (
            <HStackedBars data={camBars} totalKey="total"
              series={[{ key: "accepted", name: "Accepted", color: C.s1 }, { key: "rejected", name: "Rejected", color: C.s2 }]} />
          ) : <Empty icon={<Video size={22} />} title="No camera has run a job yet" />}
        </Card>
        <Card title="Latest events" sub={`${fmtInt(events.length)} in the feed · ${alerts} alerts`}
          right={<button className="btn btn-sm" onClick={() => go("events")}>All events<ArrowRight size={14} /></button>}>
          {recent.length ? (
            <div className="event-list">
              {recent.map((e) => <EventRow key={e.seq} e={e} name={productName(data.products, e.productId, e.productCode)} />)}
            </div>
          ) : <Empty icon={<Bell size={22} />} title="No events yet">Counted items and alerts appear here as they happen.</Empty>}
        </Card>
      </div>

      <div className="grid-3">
        <Card title="CPU & GPU utilisation" sub="Percent, last 30 minutes">
          <Legend line series={[{ key: "gpuPct", name: "GPU", color: C.s1 }, { key: "cpuPct", name: "CPU", color: C.s2 }]} />
          <TimeChart data={history} domain={[0, 100]} unit="%"
            series={[{ key: "gpuPct", name: "GPU", color: C.s1, unit: "%" },
                     { key: "cpuPct", name: "CPU", color: C.s2, unit: "%", digits: 0 }]} />
        </Card>
        <Card title="Processing speed" sub="Frames per second across running jobs" now={{ v: totals.fps.toFixed(1), l: "FPS now" }}>
          <TimeChart data={history} series={[{ key: "fps", name: "FPS", color: C.s1, digits: 1 }]} />
        </Card>
        <Card title="Catalog" sub={`Version ${health.catalog.version || "—"}`}
          right={<button className="btn btn-sm" onClick={() => go("products")}>Products<ArrowRight size={14} /></button>}>
          <dl className="kv">
            <dt>Products</dt><dd>{fmtInt(health.catalog.products)}</dd>
            <dt>Recognisable</dt><dd>{fmtInt(health.catalog.recognisable)}</dd>
            <dt>Recognition vectors</dt><dd>{fmtInt(health.catalog.galleryVectors)}</dd>
            <dt>Last sync</dt><dd>{health.catalog.syncing ? "syncing…" : fmtAgo(health.catalog.syncedAt)}</dd>
            <dt>Licensed events</dt><dd>{licence.events.length}</dd>
          </dl>
          <div className="mini-head"><Package size={13} />Most counted</div>
          {data.products.filter((p) => p.count > 0).sort((a, b) => b.count - a.count).slice(0, 3).map((p) => (
            <div className="mini-row" key={p.id}><span>{p.name}</span><b>{fmtInt(p.count)}</b></div>
          ))}
          {!data.products.some((p) => p.count > 0) && <div className="muted small">Nothing counted yet</div>}
        </Card>
      </div>
    </>
  );
}
