import { CalendarClock, Camera, KeyRound, LogOut, RefreshCw, ShieldAlert, ShieldCheck } from "lucide-react";
import { api } from "../api";
import type { Ctx } from "../components/Dashboard";
import { Card, PageHead, Tile } from "../components/ui";
import { fmtAgo, fmtTime } from "../format";

export default function Licence({ data, checkLicence, askLogout }: Ctx) {
  const { connection: c, licence: l } = data;
  const daysLeft = c.expiresAt ? Math.max(0, Math.round((Date.parse(c.expiresAt) - Date.now()) / 86400_000)) : null;
  const slotPct = l.maxCameras ? Math.min(100, (l.camerasInUse / l.maxCameras) * 100) : 0;
  const org = l.organization ?? {};
  return (
    <>
      <PageHead title="Licence" sub="This device's licence, as signed by the Parogates cloud"
        right={<div className="filters">
          <button className="btn" onClick={checkLicence}><RefreshCw size={14} />Check now</button>
          <a className="btn" href={api.setupUrl}><KeyRound size={14} />Replace licence</a>
          <button className="btn btn-danger" onClick={askLogout}><LogOut size={14} />Log out device</button>
        </div>} />

      <div className="kpis kpis-4">
        <Tile icon={c.licensed ? <ShieldCheck size={14} /> : <ShieldAlert size={14} />} label="State"
          value={<span style={{ textTransform: "capitalize" }}>{c.state}</span>}
          sub={c.licensed ? "jobs are allowed" : "jobs are blocked"} />
        <Tile icon={<CalendarClock size={14} />} label="Valid until" value={daysLeft != null ? `${daysLeft} days` : "—"} sub={fmtTime(c.expiresAt)} />
        <Tile icon={<Camera size={14} />} label="Cameras" value={`${l.camerasInUse}/${l.maxCameras || "—"}`}
          sub={<span className="meter" role="img" aria-label={`${slotPct.toFixed(0)}% of camera slots in use`}><i style={{ width: `${slotPct}%` }} /></span>} />
        <Tile icon={<RefreshCw size={14} />} label="Last cloud check" value={fmtAgo(c.lastSyncAt)} sub={`next ${fmtTime(l.nextCheckAt)}`} />
      </div>

      <div className="grid-2">
        <Card title="Organisation" sub="Licensed company">
          <dl className="kv">
            <dt>Name</dt><dd>{org.name ?? "—"}</dd>
            <dt>Organisation ID</dt><dd>{org.id ?? "—"}</dd>
            <dt>Email</dt><dd>{org.email ?? "—"}</dd>
            <dt>Phone</dt><dd>{org.phone ?? "—"}</dd>
            <dt>Owner</dt><dd>{org.ownerName ?? "—"}</dd>
            <dt>Cloud</dt><dd>{c.cloudUrl ?? "—"}</dd>
          </dl>
        </Card>
        <Card title="Licence details" sub="Enforced from the signed licence key">
          <dl className="kv">
            <dt>Device ID</dt><dd title={c.deviceId}>{c.deviceId}</dd>
            <dt>Issued</dt><dd>{fmtTime(l.issuedAt)}</dd>
            <dt>Expires</dt><dd>{fmtTime(c.expiresAt)}</dd>
            <dt>Camera limit</dt><dd>{l.maxCameras}</dd>
            <dt>Last attempt</dt><dd>{fmtAgo(l.lastAttemptAt)}</dd>
            {c.graceEndsAt && <><dt>Offline grace ends</dt><dd>{fmtTime(c.graceEndsAt)}</dd></>}
            {c.lastError && <><dt>Last error</dt><dd className="err-text" title={c.lastError}>{c.lastError}</dd></>}
          </dl>
          <div className="mini-head" style={{ marginTop: 16 }}>Licensed events</div>
          <div className="chips">
            {l.events.length ? l.events.map((e) => <span className="pill pill-info" key={e.code} title={e.description}>{e.name}</span>)
              : <span className="muted small">None</span>}
          </div>
        </Card>
      </div>

      <Card title="Log out this device" sub="Removes the licence, the pinned cloud key and the logo from this AI server">
        <div className="logout-row">
          <p className="grow">
            Running jobs stop, and the device returns to the setup page. To connect it again, upload an activation file
            (for this or another company). The cloud keeps the licence bound to this device until an admin resets it there.
          </p>
          <button className="btn btn-danger-solid" onClick={askLogout}><LogOut size={14} />Log out device</button>
        </div>
      </Card>
    </>
  );
}
