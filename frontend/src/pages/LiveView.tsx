import { useState } from "react";
import { Video, VideoOff } from "lucide-react";
import { api, type JobView } from "../api";
import type { Ctx } from "../components/Dashboard";
import { Card, Empty, PageHead, StatusPill } from "../components/ui";
import { CameraLive } from "./office/common";
import { fmtAgo, fmtInt, fmtPct } from "../format";

export function LiveJob({ job }: { job: JobView }) {
  const [broken, setBroken] = useState(false);
  const rate = job.counts.total ? (job.counts.accepted / job.counts.total) * 100 : null;
  return (
    <div className="job-live">
      <div className="job-preview">
        {job.preview && !broken ? (
          <img src={api.previewUrl(job.jobId)} alt={`Live preview of job ${job.jobId}`} onError={() => setBroken(true)} />
        ) : (
          <div className="no-preview"><VideoOff size={22} />Preview off for this job</div>
        )}
        <span className="badge"><span className="live-dot" />LIVE · {job.fps.toFixed(1)} FPS</span>
      </div>
      <div className="job-live-body">
        <div className="job-live-head">
          <b>{job.source.cameraId != null ? `Camera ${job.source.cameraId}` : `Job ${job.jobId}`}</b>
          <StatusPill status={job.status} />
        </div>
        <div className="job-src" title={job.source.url}>
          Job {job.jobId} · {job.source.type.toUpperCase()} · {job.source.url}
        </div>
        <div className="job-stats">
          <div><div className="k">Counted</div><div className="v">{fmtInt(job.counts.total)}</div></div>
          <div><div className="k">Accepted</div><div className="v">{fmtInt(job.counts.accepted)}</div></div>
          <div><div className="k">Rejected</div><div className="v">{fmtInt(job.counts.rejected)}</div></div>
          <div><div className="k">Accept rate</div><div className="v">{fmtPct(rate)}</div></div>
        </div>
        <div className="job-meta">
          {job.countingMode === "line" ? "Line-crossing" : "Track"} counting · threshold {job.acceptThreshold} ·{" "}
          {fmtInt(job.activeTracks)} objects tracked · {fmtInt(job.framesProcessed)} frames · started {fmtAgo(job.startedAt)}
        </div>
      </div>
    </div>
  );
}

export default function LiveView({ data, licensed }: Ctx) {
  const running = data.jobs.filter((j) => j.status === "running");
  const queued = data.jobs.filter((j) => j.status === "queued");
  const cams = data.engine.cameras;
  const product = licensed("product_counting");
  return (
    <>
      <PageHead title="Live view" sub={`${cams.filter((c) => c.status === "online").length} of ${cams.length} cameras online · the AI's boxes, timers and countdowns are drawn on each frame`} />
      {cams.length > 0 && (
        <div className="cam-grid big">
          {cams.map((c) => (
            <Card key={c.id} title={c.name ?? c.id} sub={c.status === "online" ? `${c.decodeFps.toFixed(0)} fps · ${c.events.length} AI events`
              : c.message ?? c.status}>
              <CameraLive cam={c} />
            </Card>
          ))}
        </div>
      )}
      {cams.length === 0 && !product && (
        <Card title="Live view"><Empty icon={<Video size={26} />} title="No cameras assigned to this device in the portal yet" /></Card>
      )}
      {product && <Card title="What the AI is doing now" sub="Live camera / video jobs with the annotated preview">
        {running.length === 0 ? (
          <Empty icon={<Video size={26} />} title="Idle, waiting for a job">
            Start a counting job from the Parogates cloud. It appears here with a live preview.
          </Empty>
        ) : (
          <div className="jobs-live">{running.map((j) => <LiveJob key={j.jobId} job={j} />)}</div>
        )}
      </Card>}
      {queued.length > 0 && (
        <Card title="Queued" sub="Waiting for a free pipeline slot">
          <div className="event-list">
            {queued.map((j) => (
              <div className="event-row" key={j.jobId}>
                <span className="pill pill-info">queued</span>
                <span className="grow">Job <b>{j.jobId}</b> · {j.source.cameraId != null ? `camera ${j.source.cameraId}` : j.source.url}</span>
                <span className="muted small">{fmtAgo(j.createdAt)}</span>
              </div>
            ))}
          </div>
        </Card>
      )}
    </>
  );
}
