import { useState } from "react";
import { CheckCircle2, CircleSlash, ListChecks, PlayCircle, XCircle } from "lucide-react";
import type { Ctx } from "../components/Dashboard";
import { Card, PageHead, Segmented, StatusPill, Tile } from "../components/ui";
import { fmtDuration, fmtInt, fmtTime } from "../format";

type F = "all" | "running" | "queued" | "completed" | "stopped" | "failed";

function duration(start: string | null, end: string | null) {
  if (!start) return "—";
  return fmtDuration(Math.max(0, Math.round(((end ? Date.parse(end) : Date.now()) - Date.parse(start)) / 1000)));
}

export default function Jobs({ data }: Ctx) {
  const [filter, setFilter] = useState<F>("all");
  const jobs = data.jobs;
  const by = (s: string) => jobs.filter((j) => j.status === s).length;
  const rows = jobs.filter((j) => filter === "all" || j.status === filter);
  return (
    <>
      <PageHead title="Jobs" sub="Every counting job this service has run since it started" />
      <div className="kpis kpis-4">
        <Tile icon={<ListChecks size={14} />} label="Total jobs" value={fmtInt(jobs.length)} sub={`${by("queued")} queued`} />
        <Tile icon={<PlayCircle size={14} />} label="Running" value={fmtInt(by("running"))} sub={`limit ${data.limits.maxConcurrentJobs} at once`} />
        <Tile icon={<CheckCircle2 size={14} />} label="Completed" value={fmtInt(by("completed"))} sub={`${by("stopped")} stopped`} />
        <Tile icon={<XCircle size={14} />} label="Failed" value={fmtInt(by("failed"))}
          sub={by("failed") ? "see the error column" : "no failures"} />
      </div>
      <Card title="Job history" sub={`${rows.length} shown`}
        right={<Segmented label="Job status" value={filter} onChange={setFilter}
          options={[{ value: "all", label: "All" }, { value: "running", label: "Running" }, { value: "queued", label: "Queued" },
                    { value: "completed", label: "Completed" }, { value: "stopped", label: "Stopped" }, { value: "failed", label: "Failed" }]} />}>
        <div className="table-wrap">
          <table>
            <thead><tr>
              <th>Job</th><th>Status</th><th>Camera / source</th><th>Mode</th><th>Started</th><th>Duration</th>
              <th className="num">Frames</th><th className="num">Counted</th><th className="num">Accepted</th>
              <th className="num">Rejected</th><th className="num">FPS</th>
            </tr></thead>
            <tbody>
              {rows.length === 0 && <tr><td colSpan={11}><span className="muted"><CircleSlash size={13} style={{ verticalAlign: -2 }} /> No jobs</span></td></tr>}
              {rows.map((j) => (
                <tr key={j.jobId}>
                  <td><b>{j.jobId}</b></td>
                  <td><StatusPill status={j.status} />{j.error && <> <span className="err-text" title={j.error}>{j.error}</span></>}</td>
                  <td>{j.source.cameraId != null ? `Camera ${j.source.cameraId}` : <span className="muted" title={j.source.url}>{j.source.type}</span>}</td>
                  <td><span className="muted">{j.countingMode} · ≥{j.acceptThreshold}</span></td>
                  <td>{fmtTime(j.startedAt)}</td>
                  <td>{duration(j.startedAt, j.endedAt)}</td>
                  <td className="num">{fmtInt(j.framesProcessed)}</td>
                  <td className="num">{fmtInt(j.counts.total)}</td>
                  <td className="num">{fmtInt(j.counts.accepted)}</td>
                  <td className="num">{fmtInt(j.counts.rejected)}</td>
                  <td className="num">{j.status === "running" ? j.fps.toFixed(1) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
