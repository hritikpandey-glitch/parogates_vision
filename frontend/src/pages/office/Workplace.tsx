import { AlarmClock, ArrowRight, Armchair, Bell, Camera, Check, Clock, Smartphone, Sparkles, Users, UsersRound, X } from "lucide-react";
import type { Dashboard } from "../../api";
import type { Ctx } from "../../components/Dashboard";
import { C, StackedBars } from "../../components/charts";
import { Card, Empty, PageHead, Tile } from "../../components/ui";
import { fmtAgo, fmtHMS, fmtInt, fmtSpan, fmtTime } from "../../format";
import { CameraLive, Snapshot, camName, hourLabel, hourly, ofCode, stateItems, today, useSinceData } from "./common";

export default function Workplace({ data, results, go, licensed }: Ctx) {
  const dt = useSinceData(data);
  const e = data.engine;
  const people = stateItems(data, "head_count").reduce((a, s) => a + (s.people ?? 0), 0);
  const seats = stateItems(data, "desk_working_time");
  const away = stateItems(data, "away_from_desk").filter((s) => !s.occupied);
  const phones = stateItems(data, "mobile_phone_usage").filter((s) => s.onPhone);
  const groups = stateItems(data, "office_grouping");
  const todays = today(results);
  const deskSec = ofCode(todays, "desk_working_time").reduce((a, r) => a + (r.value ?? 0), 0);
  const phoneUses = ofCode(todays, "mobile_phone_usage");
  const alerts = todays.filter((r) => r.kind === "alert");
  const online = e.cameras.filter((c) => c.status === "online");
  const perHour = hourly(todays.filter((r) => r.kind === "alert"), () => 1).map((r) => ({ t: r.t, alerts: r.value }));
  const recent = [...results].reverse().filter((r) => r.eventCode !== "head_count").slice(0, 8);

  return (
    <>
      <PageHead title="Workplace overview"
        sub={`${data.connection.companyName ?? ""} · ${online.length}/${e.cameras.length} cameras online · AI ${e.detector.inferenceMs.toFixed(0)} ms per frame`} />

      {!e.running && e.suspendedReason && <div className="banner banner-error"><Bell size={16} /><span className="grow">AI stopped: {e.suspendedReason}</span></div>}

      <div className="kpis">
        {licensed("head_count") && <Tile icon={<Users size={14} />} label="People in now" value={fmtInt(people)} sub="head count" />}
        {licensed("desk_working_time") && <Tile icon={<Armchair size={14} />} label="Seated at desks" value={fmtInt(seats.filter((s) => s.occupied).length)}
          sub={`desk time today ${fmtSpan(deskSec)}`} />}
        {licensed("away_from_desk") && <Tile icon={<AlarmClock size={14} />} label="Away from desk"
          value={<span className={away.length ? "text-bad" : ""}>{fmtInt(away.length)}</span>}
          sub={away.length ? `longest ${fmtHMS(Math.max(...away.map((a) => a.awaySec)) + dt)}` : "nobody"} />}
        {licensed("mobile_phone_usage") && <Tile icon={<Smartphone size={14} />} label="On the phone now"
          value={<span className={phones.length ? "text-bad" : ""}>{fmtInt(phones.length)}</span>} sub={`${phoneUses.length} uses today`} />}
        {licensed("office_grouping") && <Tile icon={<UsersRound size={14} />} label="Groups now" value={fmtInt(groups.length)}
          sub={`${ofCode(todays, "office_grouping").length} alerts today`} />}
        <Tile icon={<Bell size={14} />} label="Alerts today" value={fmtInt(alerts.length)} sub={`${todays.length} results sent`} />
      </div>

      {(away.length > 0 || phones.length > 0) && (
        <Card title="Needs attention now" sub="Red countdown: time left before the away alert"
          right={<button className="btn btn-sm" onClick={() => go("desks")}>Desks<ArrowRight size={14} /></button>}>
          <div className="desk-grid">
            {away.map((a) => {
              const awaySec = a.awaySec + dt, remaining = Math.max(0, a.thresholdSec - awaySec);
              const over = a.alerted || remaining <= 0;
              return (
                <div key={`${a.cameraId}/${a.seat}`} className={`desk desk-away ${over ? "over" : ""}`}>
                  <div className="desk-head"><AlarmClock size={15} /><b>{a.seat}</b><span className="small">{a.cameraName}</span></div>
                  <div className="desk-big">{fmtHMS(over ? awaySec : remaining)}</div>
                  <div className="desk-sub">{over ? `away ${fmtSpan(awaySec)} · alert sent` : `away ${fmtHMS(awaySec)} · until alert`}</div>
                  <div className="desk-bar"><i style={{ width: `${Math.min(100, (awaySec / a.thresholdSec) * 100)}%` }} /></div>
                </div>
              );
            })}
            {phones.map((p) => (
              <div key={`${p.cameraId}/${p.trackId}`} className="desk desk-away over">
                <div className="desk-head"><Smartphone size={15} /><b>Person #{p.trackId}</b><span className="small">{p.cameraName}</span></div>
                <div className="desk-big">{fmtHMS(p.sec + dt)}</div>
                <div className="desk-sub">on the phone</div>
              </div>
            ))}
          </div>
        </Card>
      )}

      <div className="grid-main">
        <Card title="Live" sub="What the AI sees, with timers and countdowns drawn on the video"
          right={<button className="btn btn-sm" onClick={() => go("live")}>All cameras<ArrowRight size={14} /></button>}>
          {e.cameras.length === 0 ? <Empty icon={<Camera size={22} />} title="No cameras assigned in the portal yet" />
            : <CameraLive cam={online[0] ?? e.cameras[0]} />}
        </Card>
        <Card title="Latest events" right={<button className="btn btn-sm" onClick={() => go("events")}>All<ArrowRight size={14} /></button>}>
          {recent.length === 0 ? <Empty icon={<Bell size={22} />} title="No events yet" /> : (
            <div className="event-list">
              {recent.map((r) => (
                <div className="event-row" key={r.seq}>
                  <Snapshot r={r} />
                  <span className="grow ev-text"><b>{r.eventName}</b>
                    <span className="muted"> · {camName(data, r.cameraId)}{r.value != null ? ` · ${r.eventCode === "head_count" ? r.value : fmtSpan(r.value)}` : ""}</span></span>
                  <span className="muted small tabular">{fmtTime(r.occurredAt)}</span>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>

      {e.claude && <ClaudeCard data={data} />}

      <div className="grid-2">
        <Card title="Alerts per hour" sub="Today, all office events">
          <StackedBars data={perHour} xKey="t" xFmt={hourLabel} labelFmt={(v) => `Hour from ${hourLabel(v)}`}
            series={[{ key: "alerts", name: "Alerts", color: C.s1 }]} />
        </Card>
        <Card title="Cameras" right={<button className="btn btn-sm" onClick={() => go("cameras")}>Details<ArrowRight size={14} /></button>}>
          {e.cameras.map((c) => (
            <div className="mini-row" key={c.id}>
              <span><span className={`dot-status ${c.status}`} />{c.name ?? c.id}</span>
              <b>{c.status === "online" ? `${c.fps.toFixed(0)} fps analysed` : c.message ?? c.status}</b>
            </div>
          ))}
          {e.unsupported.length > 0 && (
            <p className="muted small" style={{ marginTop: 10 }}>
              <Clock size={12} style={{ verticalAlign: -2 }} /> Not running yet: {[...new Set(e.unsupported.map((u) => u.event))].join(", ")}
            </p>
          )}
        </Card>
      </div>
    </>
  );
}

const EVENT_NAMES: Record<string, string> = {
  mobile_phone_usage: "Phone use", away_from_desk: "Away from desk", office_grouping: "Grouping",
};

/** Claude's second opinion: the latest scene check per camera and its verdicts on alerts. */
function ClaudeCard({ data }: { data: Dashboard }) {
  const c = data.engine.claude!;
  const audits = Object.entries(c.audits);
  return (
    <Card title="Claude check" sub={`${c.model} · scene check every ${c.auditSeconds} s${c.verify ? " · alerts are confirmed by Claude before they are sent" : ""}`}
      right={<span className="pill"><Sparkles size={12} />${(c.stats.costUsd ?? 0).toFixed(2)} so far</span>}>
      {c.stats.lastError && <div className="banner banner-warn" style={{ marginBottom: 12 }}><Bell size={16} />
        <span className="grow">Claude is not reachable right now; local decisions are used. {c.stats.lastError}</span></div>}
      <div className="grid-2 inner">
        <div>
          <div className="mini-head">Latest scene check</div>
          {audits.length === 0 && <span className="muted small">No check yet</span>}
          {audits.map(([cid, a]) => (
            <div key={cid} style={{ marginBottom: 10 }}>
              <div className="mini-row"><span><b>{data.engine.cameras.find((x) => x.id === cid)?.name ?? cid}</b></span>
                <span className="muted small">{fmtAgo(a.at)} · {(a.latencyMs / 1000).toFixed(1)} s</span></div>
              <div className="chips" style={{ margin: "6px 0" }}>
                <span className="pill">{a.people_in_frame} people</span>
                <span className="pill">{a.seated} seated</span>
                <span className="pill">{a.standing_or_walking} standing</span>
                <span className="pill">{a.empty_chairs} empty chairs</span>
                <span className={`pill ${a.phoneUsers ? "pill-bad" : ""}`}>{a.phoneUsers} on phone</span>
                {a.groups > 0 && <span className="pill pill-warn">{a.groups} group{a.groups > 1 ? "s" : ""}</span>}
              </div>
              {a.notes && <div className="muted small">{a.notes}</div>}
            </div>
          ))}
        </div>
        <div>
          <div className="mini-head">Alerts checked: {fmtInt(c.confirmed)} confirmed · {fmtInt(c.rejected)} rejected</div>
          {c.verdicts.length === 0 && <span className="muted small">No alert checked yet</span>}
          <div className="event-list">
            {c.verdicts.slice(0, 6).map((v, i) => (
              <div className="event-row" key={i}>
                <span className={`ev-icon ${v.confirmed ? "bad" : "good"}`}>{v.confirmed ? <Check size={14} /> : <X size={14} />}</span>
                <span className="grow ev-text"><b>{EVENT_NAMES[v.eventCode] ?? v.eventCode}</b> {v.confirmed ? "confirmed" : "rejected"}
                  <span className="muted"> · {v.reason}</span></span>
                <span className="muted small tabular">{fmtTime(v.at)}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </Card>
  );
}
