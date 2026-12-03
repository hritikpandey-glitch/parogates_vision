import { TrendingUp, Users } from "lucide-react";
import type { Ctx } from "../../components/Dashboard";
import { C, TimeChart } from "../../components/charts";
import { Card, Empty, PageHead, Tile } from "../../components/ui";
import { fmtInt, fmtTime } from "../../format";
import { camName, ofCode, stateItems, today } from "./common";

export default function HeadCount({ data, results }: Ctx) {
  const now = stateItems(data, "head_count");
  const total = now.reduce((a, s) => a + (s.people ?? 0), 0);
  const readings = ofCode(results, "head_count");
  const todays = today(readings);
  const peak = todays.reduce((a, r) => Math.max(a, r.value ?? 0), 0);
  const series = readings.map((r) => ({ t: Date.parse(r.occurredAt), people: r.value ?? 0 }));
  return (
    <>
      <PageHead title="Head count" sub="Distinct people in each camera's zone (median of the last 10 s). Sent every 5 min and whenever it changes by 3 or more." />
      <div className="kpis kpis-4">
        <Tile icon={<Users size={14} />} label="People in now" value={fmtInt(total)} sub={`${now.length} camera${now.length === 1 ? "" : "s"}`} />
        <Tile icon={<TrendingUp size={14} />} label="Peak today" value={fmtInt(peak)} sub="highest reading" />
        <Tile icon={<Users size={14} />} label="Readings today" value={fmtInt(todays.length)} sub="sent to the portal" />
        <Tile icon={<Users size={14} />} label="Latest reading" value={readings.length ? fmtInt(readings[readings.length - 1].value ?? 0) : "—"}
          sub={readings.length ? fmtTime(readings[readings.length - 1].occurredAt) : "none yet"} />
      </div>
      <div className="grid-main">
        <Card title="People over time" sub="Readings sent to the portal">
          {series.length ? <TimeChart data={series} series={[{ key: "people", name: "People", color: C.s1 }]} />
            : <Empty icon={<Users size={22} />} title="No readings yet" />}
        </Card>
        <Card title="By camera, now">
          {now.length === 0 ? <Empty title="No camera counts heads" /> : now.map((s) => (
            <div className="mini-row" key={s.cameraId}><span>{s.cameraName ?? s.cameraId}</span><b>{fmtInt(s.people ?? 0)}</b></div>
          ))}
        </Card>
      </div>
      <Card title="Readings">
        <div className="table-wrap">
          <table>
            <thead><tr><th>Time</th><th>Camera</th><th className="num">People</th><th className="num">Confidence</th></tr></thead>
            <tbody>
              {readings.length === 0 && <tr><td colSpan={4}><span className="muted">No readings yet</span></td></tr>}
              {[...readings].reverse().slice(0, 150).map((r) => (
                <tr key={r.seq}><td>{fmtTime(r.occurredAt)}</td><td>{camName(data, r.cameraId)}</td>
                  <td className="num">{fmtInt(r.value ?? 0)}</td><td className="num">{(r.confidence * 100).toFixed(0)}%</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
