import { Clock, Hourglass, Smartphone, Timer } from "lucide-react";
import type { Ctx } from "../../components/Dashboard";
import { C, StackedBars } from "../../components/charts";
import { Card, Empty, PageHead, Tile } from "../../components/ui";
import { fmtHMS, fmtInt, fmtSpan, fmtTime } from "../../format";
import { CameraLive, Snapshot, camName, hourLabel, hourly, ofCode, stateItems, today, useSinceData } from "./common";

export default function Phone({ data, results }: Ctx) {
  const dt = useSinceData(data);
  const live = stateItems(data, "mobile_phone_usage");
  const using = live.filter((s) => s.onPhone);
  const suspected = live.filter((s) => !s.onPhone);
  const uses = ofCode(results, "mobile_phone_usage");
  const todays = today(uses);
  const totalSec = todays.reduce((a, r) => a + (r.value ?? 0), 0);
  const longest = todays.reduce((a, r) => Math.max(a, r.value ?? 0), 0);
  const perHour = hourly(todays, () => 1).map((r) => ({ t: r.t, uses: r.value }));
  const cams = data.engine.cameras.filter((c) => c.events.includes("mobile_phone_usage"));

  return (
    <>
      <PageHead title="Phone usage"
        sub="A phone counts only when it is detected in a person's hands or at their face on at least 10 of the last 12 seconds; glances are ignored." />

      <div className="kpis">
        <Tile icon={<Smartphone size={14} />} label="On the phone now"
          value={<span className={using.length ? "text-bad" : ""}>{fmtInt(using.length)}</span>}
          sub={suspected.length ? `${suspected.length} more being checked` : "nobody right now"} />
        <Tile icon={<Hourglass size={14} />} label="Uses today" value={fmtInt(todays.length)} sub={`${uses.length} in the last records`} />
        <Tile icon={<Clock size={14} />} label="Time on phones" value={fmtSpan(totalSec)} sub="today, all cameras" />
        <Tile icon={<Timer size={14} />} label="Longest use" value={longest ? fmtHMS(longest) : "—"} sub="today" />
      </div>

      <div className="grid-main">
        <Card title="Right now" sub="Red = phone use confirmed (timer) · amber = phone seen, still confirming">
          {live.length === 0 ? (
            <Empty icon={<Smartphone size={24} />} title="No phone in use" />
          ) : (
            <div className="desk-grid">
              {[...using, ...suspected].map((s) => (
                <div key={`${s.cameraId}/${s.trackId}`} className={`desk ${s.onPhone ? "desk-away over" : "desk-pending"}`}>
                  <div className="desk-head"><Smartphone size={15} /><b>Person #{s.trackId}</b><span className="small">{s.cameraName}</span></div>
                  <div className="desk-big">{s.onPhone ? fmtHMS(s.sec + dt) : s.evidence}</div>
                  <div className="desk-sub">{s.onPhone ? "on the phone" : "seconds with a phone in the last 12 s (10 needed)"}</div>
                </div>
              ))}
            </div>
          )}
          {cams.length > 0 && (
            <div className="cam-grid" style={{ marginTop: 14 }}>
              {cams.map((c) => <div key={c.id}><div className="mini-head">{c.name ?? c.id}</div><CameraLive cam={c} /></div>)}
            </div>
          )}
        </Card>
        <Card title="Phone uses per hour" sub="Confirmed uses, today">
          <StackedBars data={perHour} xKey="t" xFmt={hourLabel} labelFmt={(v) => `Hour from ${hourLabel(v)}`}
            series={[{ key: "uses", name: "Phone uses", color: C.s1 }]} />
        </Card>
      </div>

      <Card title="Phone use records" sub="Each record = one use, sent to the portal when it ended (or every cooldown while it goes on)">
        <div className="table-wrap">
          <table>
            <thead><tr><th></th><th>Person</th><th>Camera</th><th>From</th><th>To</th><th className="num">Duration</th><th className="num">Confidence</th></tr></thead>
            <tbody>
              {uses.length === 0 && <tr><td colSpan={7}><span className="muted">No phone use recorded</span></td></tr>}
              {[...uses].reverse().slice(0, 150).map((r) => (
                <tr key={r.seq}>
                  <td><Snapshot r={r} /></td>
                  <td><b>#{String(r.details.trackId ?? "—")}</b></td>
                  <td>{camName(data, r.cameraId)}</td>
                  <td>{fmtTime(String(r.details.start ?? ""))}</td>
                  <td>{fmtTime(String(r.details.end ?? r.occurredAt))}</td>
                  <td className="num text-bad">{fmtHMS(r.value ?? 0)}</td>
                  <td className="num">{(r.confidence * 100).toFixed(0)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
