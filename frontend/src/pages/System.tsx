import { useMemo } from "react";
import { AlertTriangle, CheckCircle2, Cpu, HardDrive, MemoryStick, Thermometer } from "lucide-react";
import type { Ctx } from "../components/Dashboard";
import { C, Legend, TimeChart } from "../components/charts";
import { Card, PageHead, Tile } from "../components/ui";
import { fmtAgo, fmtBytes, fmtDuration, fmtInt, fmtPct } from "../format";

export default function System({ data, history }: Ctx) {
  const { health, limits, connection, totals } = data;
  const dev = health.device;
  const memHistory = useMemo(() => history.map((p) => ({ t: p.t, ramGb: p.ramUsedMb / 1024 })), [history]);
  const backlog = Object.values(health.spoolBacklogBytes).reduce((a, b) => a + b, 0);
  const ramPct = (dev.ramUsedMb / limits.ramTotalMb) * 100;
  return (
    <>
      <PageHead title="System health" sub={`JetPack ${dev.jetpack} · power mode ${dev.powerMode} · uptime ${fmtDuration(data.uptimeSec)}`}
        right={health.status === "ok"
          ? <span className="pill pill-good"><CheckCircle2 size={12} />Healthy</span>
          : <span className="pill pill-warn"><AlertTriangle size={12} />Degraded</span>} />

      <div className="kpis kpis-4">
        <Tile icon={<Cpu size={14} />} label="GPU / CPU" value={`${fmtPct(dev.gpuPct)} / ${fmtPct(dev.cpuPct)}`} sub="utilisation now" />
        <Tile icon={<Thermometer size={14} />} label="Temperature" value={`${dev.tempC ?? "—"} °C`} sub={`overheat limit ${limits.overheatC} °C`} />
        <Tile icon={<MemoryStick size={14} />} label="Memory" value={`${(dev.ramUsedMb / 1024).toFixed(1)} GB`}
          sub={`${ramPct.toFixed(0)}% of ${(limits.ramTotalMb / 1024).toFixed(1)} GB · AI service ${(health.processRamMb / 1024).toFixed(1)} GB`} />
        <Tile icon={<HardDrive size={14} />} label="Disk free" value={`${health.diskFreeGb} GB`} sub={`warning below ${limits.diskLowGb} GB`} />
      </div>

      <div className="grid-2">
        <Card title="CPU & GPU utilisation" sub="Percent, last 30 minutes">
          <Legend line series={[{ key: "gpuPct", name: "GPU", color: C.s1 }, { key: "cpuPct", name: "CPU", color: C.s2 }]} />
          <TimeChart data={history} domain={[0, 100]} unit="%"
            series={[{ key: "gpuPct", name: "GPU", color: C.s1, unit: "%" },
                     { key: "cpuPct", name: "CPU", color: C.s2, unit: "%", digits: 0 }]} />
        </Card>
        <Card title="Temperature" sub="Hottest thermal zone, °C" now={{ v: `${dev.tempC ?? "—"} °C`, l: "now" }}>
          <TimeChart data={history} domain={[20, Math.max(limits.overheatC + 5, 60)]} unit="°"
            threshold={{ value: limits.overheatC, label: `Overheat ${limits.overheatC} °C` }}
            series={[{ key: "tempC", name: "Temperature", color: C.s1, unit: " °C", digits: 1 }]} />
        </Card>
        <Card title="Memory in use" sub={`GB of ${(limits.ramTotalMb / 1024).toFixed(1)} GB`}
          now={{ v: `${(dev.ramUsedMb / 1024).toFixed(1)} GB`, l: "now" }}>
          <TimeChart area data={memHistory} domain={[0, Math.ceil(limits.ramTotalMb / 1024)]}
            series={[{ key: "ramGb", name: "RAM used", color: C.s1, unit: " GB", digits: 2 }]} />
        </Card>
        <Card title="Processing speed & tracking" sub="Frames per second across running jobs" now={{ v: totals.fps.toFixed(1), l: "FPS now" }}>
          <TimeChart data={history} series={[{ key: "fps", name: "FPS", color: C.s1, digits: 1 }]} />
        </Card>
      </div>

      <div className="grid-2">
        <Card title="Device" sub="This AI server">
          <dl className="kv">
            <dt>Device ID</dt><dd title={health.deviceId}>{health.deviceId}</dd>
            <dt>Company</dt><dd>{connection.companyName ?? "—"}</dd>
            <dt>Service version</dt><dd>{health.version}</dd>
            <dt>JetPack</dt><dd>{dev.jetpack}</dd>
            <dt>Power mode</dt><dd>{dev.powerMode}</dd>
            <dt>Max concurrent jobs</dt><dd>{limits.maxConcurrentJobs}</dd>
            <dt>Uptime</dt><dd>{fmtDuration(data.uptimeSec)}</dd>
          </dl>
        </Card>
        <Card title="AI models & data" sub="Loaded on this device">
          <dl className="kv">
            {Object.entries(health.models).map(([k, v]) => (
              <span key={k} style={{ display: "contents" }}><dt style={{ textTransform: "capitalize" }}>{k} model</dt><dd title={v}>{v}</dd></span>
            ))}
            <dt>Catalog version</dt><dd>{health.catalog.version || "—"}</dd>
            <dt>Recognition vectors</dt><dd>{fmtInt(health.catalog.galleryVectors)}</dd>
            <dt>Last catalog sync</dt><dd>{fmtAgo(health.catalog.syncedAt)}</dd>
            <dt>Unsent results</dt><dd>{backlog ? fmtBytes(backlog) : "none"}</dd>
            <dt>AI service RAM</dt><dd>{fmtInt(health.processRamMb)} MB</dd>
          </dl>
        </Card>
      </div>
    </>
  );
}
