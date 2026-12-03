// Derived analytics: per-camera aggregates and per-minute event buckets, computed from the dashboard poll.
import type { JobView, ProductView, VisionEvent } from "./api";

export interface CameraStat {
  key: string;
  cameraId: number | null;
  label: string;
  url: string;
  sourceType: string;
  status: "running" | "queued" | "idle";
  jobs: JobView[];
  total: number;
  accepted: number;
  rejected: number;
  fps: number;
  tracks: number;
  frames: number;
  byProduct: Record<string, number>;
  alerts: number;
  lastActiveAt: string | null;
}

export const cameraKey = (cameraId: number | null, url: string) => (cameraId != null ? `camera:${cameraId}` : `url:${url}`);

function urlLabel(url: string) {
  try {
    const u = new URL(url);
    return u.host || url;
  } catch {
    return url.split("/").pop() || url;
  }
}

export function cameraStats(jobs: JobView[], events: VisionEvent[]): CameraStat[] {
  const map = new Map<string, CameraStat>();
  for (const j of jobs) {
    const key = cameraKey(j.source.cameraId, j.source.url);
    let c = map.get(key);
    if (!c) {
      c = {
        key, cameraId: j.source.cameraId, url: j.source.url, sourceType: j.source.type,
        label: j.source.cameraId != null ? `Camera ${j.source.cameraId}` : urlLabel(j.source.url),
        status: "idle", jobs: [], total: 0, accepted: 0, rejected: 0, fps: 0, tracks: 0, frames: 0,
        byProduct: {}, alerts: 0, lastActiveAt: null,
      };
      map.set(key, c);
    }
    c.jobs.push(j);
    c.total += j.counts.total;
    c.accepted += j.counts.accepted;
    c.rejected += j.counts.rejected;
    c.frames += j.framesProcessed;
    for (const [pid, n] of Object.entries(j.counts.byProduct ?? {})) c.byProduct[pid] = (c.byProduct[pid] ?? 0) + n;
    if (j.status === "running") {
      c.status = "running";
      c.fps += j.fps;
      c.tracks += j.activeTracks;
      c.lastActiveAt = new Date().toISOString();
    } else if (j.status === "queued" && c.status === "idle") {
      c.status = "queued";
    }
    const seen = j.endedAt ?? j.startedAt;
    if (c.status !== "running" && seen && (!c.lastActiveAt || seen > c.lastActiveAt)) c.lastActiveAt = seen;
  }
  const jobCam = new Map(jobs.map((j) => [j.jobId, cameraKey(j.source.cameraId, j.source.url)]));
  for (const e of events) {
    if (e.kind !== "alert") continue;
    const c = map.get(jobCam.get(e.jobId) ?? "");
    if (c) c.alerts += 1;
  }
  // stable order (by id / url) so each camera keeps its color while counts change
  return [...map.values()].sort((a, b) => a.key.localeCompare(b.key, undefined, { numeric: true }));
}

export interface MinuteBucket {
  t: number;
  accepted: number;
  rejected: number;
  alerts: number;
  [series: string]: number;
}

/** Events per minute over the last `minutes`, every minute present (zeros included). */
export function eventsPerMinute(events: VisionEvent[], minutes = 30, splitBy?: (e: VisionEvent) => string | null): MinuteBucket[] {
  const now = Math.floor(Date.now() / 60000) * 60000;
  const start = now - (minutes - 1) * 60000;
  const rows: MinuteBucket[] = [];
  for (let t = start; t <= now; t += 60000) rows.push({ t, accepted: 0, rejected: 0, alerts: 0 });
  for (const e of events) {
    const ts = Date.parse(e.at);
    if (Number.isNaN(ts) || ts < start) continue;
    const row = rows[Math.min(rows.length - 1, Math.floor((ts - start) / 60000))];
    if (e.kind === "alert") row.alerts += 1;
    else if (e.decision === "accepted") row.accepted += 1;
    else row.rejected += 1;
    const s = splitBy?.(e);
    if (s && e.kind === "item") row[s] = (row[s] ?? 0) + 1;
  }
  return rows;
}

/** Similarity histogram (0..1 in `bins` steps), accepted and rejected stacked. */
export function similarityHistogram(events: VisionEvent[], bins = 20) {
  const rows = Array.from({ length: bins }, (_, i) => ({ from: i / bins, to: (i + 1) / bins, accepted: 0, rejected: 0 }));
  for (const e of events) {
    if (e.kind !== "item" || e.similarity == null) continue;
    const i = Math.min(bins - 1, Math.max(0, Math.floor(e.similarity * bins)));
    if (e.decision === "accepted") rows[i].accepted += 1;
    else rows[i].rejected += 1;
  }
  return rows;
}

export function productName(products: ProductView[], id: number | string | null | undefined, code?: string | null) {
  const p = id != null ? products.find((x) => String(x.id) === String(id)) : undefined;
  return p?.name ?? code ?? (id != null ? `#${id}` : "Unregistered item");
}

export const CAMERA_COLORS = Array.from({ length: 8 }, (_, i) => `var(--series-${i + 1})`);
