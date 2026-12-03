import { useEffect, useRef, useState } from "react";
import { ImageOff, VideoOff } from "lucide-react";
import { api, type Dashboard, type EngineCamera, type EngineResult } from "../../api";

/** Seconds since the dashboard data last arrived, re-rendering every second, so timers and countdowns tick
 * smoothly between the 3 s polls. */
export function useSinceData(data: Dashboard): number {
  const at = useRef({ data, t: Date.now() });
  if (at.current.data !== data) at.current = { data, t: Date.now() };
  const [, setTick] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setTick((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, []);
  return Math.max(0, (Date.now() - at.current.t) / 1000);
}

export interface Item extends Record<string, any> { cameraId: string; cameraName: string | null }

/** Live state items of one event code across cameras. */
export function stateItems(data: Dashboard, code: string): Item[] {
  return data.engine.office.filter((o) => o.eventCode === code)
    .flatMap((o) => o.items.map((it) => ({ ...it, cameraId: o.cameraId, cameraName: o.cameraName })));
}

export const ofCode = (results: EngineResult[], code: string) => results.filter((r) => r.eventCode === code);

export function startOfToday(): number {
  const d = new Date();
  d.setHours(0, 0, 0, 0);
  return d.getTime();
}

export const today = (results: EngineResult[]) => {
  const t0 = startOfToday();
  return results.filter((r) => Date.parse(r.occurredAt) >= t0);
};

/** Per-hour buckets of today up to now: { t: hour start ms, value }. */
export function hourly(results: EngineResult[], value: (r: EngineResult) => number): { t: number; value: number }[] {
  const t0 = startOfToday();
  const now = Date.now();
  const rows: { t: number; value: number }[] = [];
  for (let t = t0; t <= now; t += 3600_000) rows.push({ t, value: 0 });
  for (const r of results) {
    const ts = Date.parse(r.occurredAt);
    if (ts < t0) continue;
    const i = Math.min(rows.length - 1, Math.floor((ts - t0) / 3600_000));
    rows[i].value += value(r);
  }
  return rows;
}

export const hourLabel = (v: number | string) => new Date(Number(v)).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

export function Snapshot({ r }: { r: EngineResult }) {
  const [broken, setBroken] = useState(false);
  if (!r.hasSnapshot || broken) {
    return <span className="snap snap-empty" title="No picture kept"><ImageOff size={14} /></span>;
  }
  return (
    <a className="snap" href={api.snapshotUrl(r.seq)} target="_blank" rel="noreferrer" title="Open the picture">
      <img src={api.snapshotUrl(r.seq)} alt={`${r.eventName} at ${r.occurredAt}`} loading="lazy" onError={() => setBroken(true)} />
    </a>
  );
}

/** Live MJPEG of a configured camera with the AI drawn on every frame (same drawing as the portal). */
export function CameraLive({ cam, compact }: { cam: EngineCamera; compact?: boolean }) {
  const [broken, setBroken] = useState(false);
  const [key, setKey] = useState(0);
  useEffect(() => {      // reconnect a broken stream (camera back online, service restarted)
    if (!broken) return;
    const id = setTimeout(() => { setBroken(false); setKey((k) => k + 1); }, 3000);
    return () => clearTimeout(id);
  }, [broken]);
  const online = cam.status === "online";
  return (
    <div className={`cam-live ${compact ? "compact" : ""}`}>
      <div className="job-preview">
        {online && !broken ? (
          <img key={key} src={api.engineLiveUrl(cam.id)} alt={`Live view of ${cam.name ?? cam.id}`} onError={() => setBroken(true)} />
        ) : (
          <div className="no-preview"><VideoOff size={22} />{online ? "Connecting…" : cam.message || `Camera ${cam.status}`}</div>
        )}
        {online && <span className="badge"><span className="live-dot" />LIVE · {cam.decodeFps.toFixed(0)} FPS</span>}
      </div>
    </div>
  );
}

export const camName = (data: Dashboard, id: string | null) =>
  (id && data.engine.cameras.find((c) => c.id === id)?.name) || id || "Device";
