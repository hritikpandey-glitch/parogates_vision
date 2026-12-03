import { AlarmClock, Armchair, BellRing, Clock, Timer, UserCheck } from "lucide-react";
import type { Ctx } from "../../components/Dashboard";
import { C, StackedBars } from "../../components/charts";
import { Card, Empty, PageHead, Tile } from "../../components/ui";
import { fmtHMS, fmtInt, fmtSpan, fmtTime } from "../../format";
import { CameraLive, Snapshot, camName, hourLabel, hourly, ofCode, stateItems, today, useSinceData, type Item } from "./common";

interface Desk { key: string; cameraId: string; cameraName: string | null; seat: string; seated?: Item; away?: Item }

/** Desk time and away state come from two handlers; a desk is matched across them by position. */
function desks(seated: Item[], away: Item[]): Desk[] {
  const out: Desk[] = seated.map((s) => ({ key: `${s.cameraId}/${s.seat}`, cameraId: s.cameraId, cameraName: s.cameraName, seat: s.seat, seated: s }));
  for (const a of away) {
    const d = out.find((x) => x.cameraId === a.cameraId && !x.away && x.seated
      && Math.hypot(x.seated.x - a.x, x.seated.y - a.y) < 0.12);
    if (d) d.away = a;
    else out.push({ key: `${a.cameraId}/${a.seat}/a`, cameraId: a.cameraId, cameraName: a.cameraName, seat: a.seat, away: a });
  }
  return out.filter((d) => d.seated?.occupied || d.away);   // empty seats nobody really sat at are not desks
}

function DeskTile({ d, dt }: { d: Desk; dt: number }) {
  const s = d.seated, a = d.away;
  const occupied = s?.occupied ?? a?.occupied ?? false;
  if (occupied) {
    const sec = (s?.seatedSec ?? 0) + dt;
    return (
      <div className="desk desk-seated">
        <div className="desk-head"><Armchair size={15} /><b>{d.seat}</b><span className="muted small">{d.cameraName}</span></div>
        <div className="desk-big">{fmtHMS(sec)}</div>
        <div className="desk-sub">{s?.confirmed ? "seated" : "sitting down…"} · person #{s?.trackId ?? "—"}</div>
      </div>
    );
  }
  const awaySec = (a?.awaySec ?? 0) + dt;
  const limit = a?.thresholdSec ?? 1800;
  const remaining = Math.max(0, limit - awaySec);
  const over = a?.alerted || remaining <= 0;
  return (
    <div className={`desk desk-away ${over ? "over" : ""}`} role="status" aria-live="polite">
      <div className="desk-head"><AlarmClock size={15} /><b>{d.seat}</b><span className="small">{d.cameraName}</span></div>
      <div className="desk-big">{over ? fmtHMS(awaySec) : fmtHMS(remaining)}</div>
      <div className="desk-sub">{over ? `away ${fmtSpan(awaySec)} · alert sent` : `left their chair ${fmtHMS(awaySec)} ago · alert at ${fmtSpan(limit)}`}</div>
      <div className="desk-bar" aria-hidden="true"><i style={{ width: `${Math.min(100, (awaySec / limit) * 100)}%` }} /></div>
    </div>
  );
}

export default function Desks({ data, results, licensed }: Ctx) {
  const dt = useSinceData(data);
  const list = desks(stateItems(data, "desk_working_time"), stateItems(data, "away_from_desk"));
  const seatedNow = list.filter((d) => d.seated?.occupied || d.away?.occupied);
  const awayNow = list.filter((d) => !(d.seated?.occupied || d.away?.occupied));
  const overLimit = awayNow.filter((d) => d.away?.alerted || (d.away && (d.away.awaySec + dt) >= d.away.thresholdSec));
  const sessions = ofCode(results, "desk_working_time");
  const todaySessions = today(sessions);
  const deskSec = todaySessions.reduce((a, r) => a + (r.value ?? 0), 0);
  const awayAlerts = ofCode(results, "away_from_desk");
  const perHour = hourly(todaySessions, (r) => (r.value ?? 0) / 60).map((r) => ({ t: r.t, minutes: Math.round(r.value) }));
  const cams = data.engine.cameras.filter((c) => c.events.some((e) => e === "desk_working_time" || e === "away_from_desk"));
  const chairItems = stateItems(data, "desk_working_time").filter((s) => "emptyChairs" in s);
  const chairs = { empty: chairItems.reduce((a, s) => a + (s.emptyChairs ?? 0), 0), total: chairItems.reduce((a, s) => a + (s.chairs ?? 0), 0) };

  return (
    <>
      <PageHead title="Desks & working time"
        sub={`A desk timer runs only while someone sits at it; when they leave the chair a red countdown runs until the away alert${licensed("away_from_desk") ? "" : " (away alerts are not in this licence)"}.`} />

      <div className="kpis">
        <Tile icon={<UserCheck size={14} />} label="Seated now" value={fmtInt(seatedNow.length)} sub={`${list.length} desks in use today`} />
        <Tile icon={<AlarmClock size={14} />} label="Away from desk" value={<span className={awayNow.length ? "text-bad" : ""}>{fmtInt(awayNow.length)}</span>}
          sub={awayNow.length ? "countdown running" : "everyone is at their desk"} />
        <Tile icon={<BellRing size={14} />} label="Over the limit" value={<span className={overLimit.length ? "text-bad" : ""}>{fmtInt(overLimit.length)}</span>}
          sub={`${awayAlerts.length} away alerts sent`} />
        <Tile icon={<Clock size={14} />} label="Desk time today" value={fmtSpan(deskSec)} sub={`${todaySessions.length} recorded sessions`} />
        <Tile icon={<Timer size={14} />} label="Average session" value={todaySessions.length ? fmtSpan(deskSec / todaySessions.length) : "—"} sub="sessions split every 15 min" />
        <Tile icon={<Armchair size={14} />} label="Empty chairs" value={fmtInt(chairs.empty)}
          sub={chairs.total ? `of ${chairs.total} chairs · checked by Claude` : "chairs nobody sits on"} />
      </div>

      <Card title="Desks right now" sub="Green = seated (time at the desk) · Red = away (countdown to the away alert)">
        {list.length === 0 ? (
          <Empty icon={<Armchair size={24} />} title="No desks seen yet">
            A desk appears once someone has sat in a desk zone for a minute.
          </Empty>
        ) : (
          <div className="desk-grid">
            {[...awayNow, ...seatedNow].map((d) => <DeskTile key={d.key} d={d} dt={dt} />)}
          </div>
        )}
      </Card>

      <div className="grid-main">
        <Card title="Live desk view" sub="The AI's view: seated timers in green, the away countdown in red at the empty chair">
          {cams.length === 0 ? <Empty title="No camera has desk events" /> : (
            <div className="cam-grid">{cams.map((c) => (
              <div key={c.id}><div className="mini-head">{c.name ?? c.id}</div><CameraLive cam={c} /></div>
            ))}</div>
          )}
        </Card>
        <Card title="Desk time per hour" sub="Minutes of recorded desk sessions, today">
          <StackedBars data={perHour} xKey="t" xFmt={hourLabel} labelFmt={(v) => `Hour from ${hourLabel(v)}`}
            series={[{ key: "minutes", name: "Desk minutes", color: C.s1 }]} />
        </Card>
      </div>

      <div className="grid-2">
        <Card title="Desk sessions" sub="Each record = one sitting (or a 15 min part of a long one), as sent to the portal">
          <div className="table-wrap">
            <table>
              <thead><tr><th>Desk</th><th>Camera</th><th>From</th><th>To</th><th className="num">Seated</th><th className="num">Confidence</th></tr></thead>
              <tbody>
                {sessions.length === 0 && <tr><td colSpan={6}><span className="muted">No sessions yet</span></td></tr>}
                {[...sessions].reverse().slice(0, 100).map((r) => (
                  <tr key={r.seq}>
                    <td><b>{String(r.details.desk ?? "—")}</b> <span className="muted">#{String(r.details.trackId ?? "")}</span></td>
                    <td>{camName(data, r.cameraId)}</td>
                    <td>{fmtTime(String(r.details.start ?? ""))}</td>
                    <td>{fmtTime(String(r.details.end ?? r.occurredAt))}</td>
                    <td className="num">{fmtHMS(r.value ?? 0)}</td>
                    <td className="num">{(r.confidence * 100).toFixed(0)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <Card title="Away alerts" sub="Sent when a desk stayed empty longer than the limit set in the portal">
          <div className="table-wrap">
            <table>
              <thead><tr><th></th><th>Desk</th><th>Camera</th><th>When</th><th className="num">Away</th></tr></thead>
              <tbody>
                {awayAlerts.length === 0 && <tr><td colSpan={5}><span className="muted">No away alerts</span></td></tr>}
                {[...awayAlerts].reverse().slice(0, 100).map((r) => (
                  <tr key={r.seq}>
                    <td><Snapshot r={r} /></td>
                    <td><b>{String(r.details.desk ?? "—")}</b></td>
                    <td>{camName(data, r.cameraId)}</td>
                    <td>{fmtTime(r.occurredAt)}</td>
                    <td className="num text-bad">{fmtSpan(r.value ?? 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </>
  );
}
