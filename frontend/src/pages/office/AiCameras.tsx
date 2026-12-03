import { AlertTriangle, Camera, Gauge, Video } from "lucide-react";
import type { Ctx } from "../../components/Dashboard";
import { Card, Empty, PageHead, Tile } from "../../components/ui";
import { fmtInt } from "../../format";
import { CameraLive } from "./common";

/** Cameras configured in the portal and how each runs on this device. */
export default function AiCameras({ data }: Ctx) {
  const e = data.engine;
  const names = new Map(data.licence.events.map((x) => [x.code, x.name]));
  const online = e.cameras.filter((c) => c.status === "online");
  return (
    <>
      <PageHead title="Cameras" sub="Cameras and their AI events are set up in the Parogates portal; this device runs them." />
      <div className="kpis kpis-4">
        <Tile icon={<Camera size={14} />} label="Cameras" value={`${online.length}/${e.cameras.length}`} sub="online" />
        <Tile icon={<Video size={14} />} label="Licence" value={`${e.cameras.length}/${data.licence.maxCameras || "—"}`} sub="cameras used" />
        <Tile icon={<Gauge size={14} />} label="AI speed" value={`${e.detector.inferenceMs.toFixed(0)} ms`} sub={`${e.detector.inferencesPerSec} frames analysed / s`} />
        <Tile icon={<AlertTriangle size={14} />} label="Events not running" value={fmtInt(e.unsupported.length)} sub="need a model not installed" />
      </div>
      {e.cameras.length === 0 ? (
        <Card title="Cameras"><Empty icon={<Camera size={24} />} title="No cameras assigned to this device in the portal" /></Card>
      ) : e.cameras.map((c) => (
        <Card key={c.id} title={c.name ?? c.id} sub={c.url}
          right={<span className={`pill ${c.status === "online" ? "pill-good" : c.status === "error" ? "pill-bad" : "pill-warn"}`}>
            {c.status === "online" && <span className="dot" />}{c.status}</span>}>
          <div className="grid-main inner">
            <CameraLive cam={c} />
            <div>
              <dl className="kv">
                <dt>Status</dt><dd>{c.message ?? c.status}</dd>
                <dt>Video</dt><dd>{c.resolution ? `${c.resolution[0]}×${c.resolution[1]}` : "—"} · {c.decodeFps.toFixed(0)} fps</dd>
                <dt>AI analysed</dt><dd>{c.fps.toFixed(1)} fps (target {c.targetFps})</dd>
                <dt>Decoder</dt><dd>{c.backend ?? "—"}</dd>
                <dt>Frames analysed</dt><dd>{fmtInt(c.framesProcessed)}</dd>
                <dt>Skipped (newest frame wins)</dt><dd>{fmtInt(c.droppedFrames)}</dd>
              </dl>
              <div className="mini-head" style={{ marginTop: 14 }}>AI events on this camera</div>
              <div className="chips">
                {c.events.map((x) => <span key={x} className="pill pill-good">{names.get(x) ?? x}</span>)}
                {c.unsupported.map((x) => <span key={x} className="pill" title="Needs a model that is not installed yet">{names.get(x) ?? x} · not yet</span>)}
              </div>
              {Object.keys(c.errors).length > 0 && <p className="err-text" style={{ marginTop: 10 }}>{Object.values(c.errors)[0]}</p>}
            </div>
          </div>
        </Card>
      ))}
    </>
  );
}
