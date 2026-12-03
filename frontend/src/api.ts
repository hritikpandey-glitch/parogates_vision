// Client for the vision service's local UI API (vision/ui_api.py).

export type LicenceState = "unlicensed" | "active" | "grace" | "expired" | "invalid";

/** Cloud / licence summary (the licence itself is managed on /setup). */
export interface ConnectionStatus {
  connected: boolean;          // false = never activated -> /setup
  licensed: boolean;           // jobs allowed (active or grace)
  state: LicenceState;
  cloudUrl: string | null;
  companyName: string | null;
  deviceId: string;
  cloudReachable: boolean | null;
  lastSyncAt: string | null;   // last successful licence verify
  lastError: string | null;
  hasLogo: boolean;
  expiresAt: string | null;
  maxCameras: number | null;
  graceEndsAt: string | null;
  version?: string;
}

export interface HistoryPoint {
  t: number;
  cpuPct: number | null;
  gpuPct: number | null;
  ramUsedMb: number;
  tempC: number | null;
  fps: number;
  activeTracks: number;
  running: number;
  total: number;
  accepted: number;
  rejected: number;
}

export interface Counts {
  total: number;
  accepted: number;
  rejected: number;
}

/** One entry of the device's event feed: a counted item or an alert. */
export interface VisionEvent {
  seq: number;
  at: string;
  kind: "item" | "alert";
  jobId: string;
  cameraId: number | null;
  sourceType: string;
  decision?: "accepted" | "rejected";
  productId?: number | null;
  productCode?: string | null;
  similarity?: number | null;
  detectorClass?: string | null;
  confidence?: number | null;
  code?: string;
  message?: string;
}

export interface LicensedEvent {
  code: string;
  name: string;
  description?: string;
  category?: string;
  categoryName?: string;
}

/** One result of the cloud-configured AI events (also uploaded to the portal). */
export interface EngineResult {
  seq: number;
  id: string;
  cameraId: string | null;
  cameraName: string | null;
  eventCode: string;
  eventName: string;
  kind: "alert" | "count";
  severity: string;
  occurredAt: string;
  confidence: number;
  value: number | null;
  details: Record<string, unknown>;
  hasSnapshot: boolean;
}

export interface EngineCamera {
  id: string;
  name: string | null;
  status: "online" | "offline" | "error" | string;
  message: string | null;
  url: string;
  backend: string | null;
  resolution: [number, number] | null;
  decodeFps: number;
  fps: number;
  targetFps: number;
  droppedFrames: number;
  framesProcessed: number;
  events: string[];
  unsupported: string[];
  errors: Record<string, string>;
}

export interface SeatState { seat: string; occupied: boolean; trackId?: number; seatedSec?: number; confirmed?: boolean;
  awaySec?: number; thresholdSec?: number; remainingSec?: number; alerted?: boolean; x: number; y: number }
export interface PhoneState { trackId: number; onPhone: boolean; sec: number; evidence: string }

export interface OfficeState {
  cameraId: string;
  cameraName: string | null;
  eventCode: string;
  eventName: string;
  items: Array<Record<string, any>>;
}

export interface ClaudeAudit {
  at: string; latencyMs: number; people_in_frame: number; seated: number; standing_or_walking: number;
  empty_chairs: number; notes: string; phoneUsers: number; groups: number;
}

export interface ClaudeView {
  model: string;
  verify: boolean;
  auditSeconds: number;
  stats: { calls?: number; errors?: number; costUsd?: number; lastError?: string | null; lastLatencyMs?: number | null };
  confirmed: number;
  rejected: number;
  queue: number;
  audits: Record<string, ClaudeAudit>;
  verdicts: { at: string; cameraId: string; eventCode: string; confirmed: boolean; confidence: number; reason: string }[];
}

export interface EngineView {
  running: boolean;
  suspendedReason: string | null;
  cameras: EngineCamera[];
  unsupported: { camera: string; event: string; reason: string }[];
  office: OfficeState[];
  results: EngineResult[];
  resultSeq: number;
  detector: { inferenceMs: number; inferencesPerSec: number; error: string | null };
  timezone: string | null;
  portalWatching: string[];
  claude: ClaudeView | null;
}

export interface LicenceSummary {
  industries: string[];
  events: LicensedEvent[];
  maxCameras: number;
  camerasInUse: number;
  issuedAt: string | null;
  organization: { id?: string; name?: string; email?: string; phone?: string; ownerName?: string } | null;
  nextCheckAt: string | null;
  lastAttemptAt: string | null;
}

export interface JobView {
  jobId: string;
  status: "queued" | "running" | "completed" | "stopped" | "failed" | string;
  error: string | null;
  createdAt: string | null;
  startedAt: string | null;
  endedAt: string | null;
  source: { type: string; url: string; cameraId: number | null };
  countingMode: string;
  acceptThreshold: number;
  preview: boolean;
  fps: number;
  activeTracks: number;
  framesProcessed: number;
  counts: Counts & { byProduct: Record<string, number> };
}

export interface ProductView {
  id: number;
  code: string;
  name: string;
  category: string;
  sku: string;
  recognisable: boolean;
  count: number;
}

export interface Health {
  status: "ok" | "degraded";
  deviceId: string;
  version: string;
  device: {
    jetpack: string;
    gpuPct: number | null;
    cpuPct: number;
    ramUsedMb: number;
    tempC: number | null;
    powerMode: string;
  };
  models: Record<string, string>;
  catalog: {
    version: string;
    products: number;
    recognisable: number;
    galleryVectors: number;
    syncedAt: string | null;
    syncing: boolean;
    lastError: string | null;
  };
  jobs: { running: string[]; queued: string[] };
  spoolBacklogBytes: Record<string, number>;
  processRamMb: number;
  diskFreeGb: number;
}

export interface Dashboard {
  connection: ConnectionStatus;
  health: Health;
  totals: Counts & { fps: number; activeTracks: number };
  products: ProductView[];
  jobs: JobView[];
  history: HistoryPoint[];
  events: VisionEvent[];
  eventSeq: number;
  licence: LicenceSummary;
  engine: EngineView;
  sampleSec: number;
  uptimeSec: number;
  limits: { ramTotalMb: number; maxConcurrentJobs: number; overheatC: number; diskLowGb: number };
}

export interface LogEntry {
  ts: string;
  level: string;
  logger: string;
  msg: string;
  [extra: string]: unknown;
}

export class ApiError extends Error {
  constructor(message: string, public status: number, public step?: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(`/ui/api${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new ApiError("The vision service is not responding", 0);
  }
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new ApiError(body.message ?? `HTTP ${r.status}`, r.status, body.step);
  return body as T;
}

export const api = {
  status: () => request<ConnectionStatus>("/status"),
  verifyLicence: async () => {
    const r = await fetch("/setup/verify", { method: "POST" });
    if (!r.ok) throw new ApiError((await r.json().catch(() => ({}))).message ?? `HTTP ${r.status}`, r.status);
  },
  syncCatalog: () => request<{ status: string }>("/catalog/sync", { method: "POST" }),
  dashboard: (since: number, eventSeq: number, resultSeq: number) =>
    request<Dashboard>(`/dashboard?since=${since}&eventSeq=${eventSeq}&resultSeq=${resultSeq}`),
  engineLiveUrl: (cameraId: string) => `/ui/api/engine/cameras/${encodeURIComponent(cameraId)}/live.mjpg`,
  snapshotUrl: (seq: number) => `/ui/api/engine/snapshots/${seq}.jpg`,
  /** Forget the licence on this device; the activation file has to be uploaded again. */
  logout: async () => {
    const r = await fetch("/setup/logout", { method: "POST" });
    if (!r.ok) throw new ApiError((await r.json().catch(() => ({}))).message ?? `HTTP ${r.status}`, r.status);
  },
  logs: (level: string, limit = 120) => request<LogEntry[]>(`/logs?level=${level}&limit=${limit}`),
  logoUrl: "/setup/logo",
  setupUrl: "/setup",
  previewUrl: (jobId: string) => `/ui/api/jobs/${encodeURIComponent(jobId)}/preview.mjpg`,
};
