import { UsersRound } from "lucide-react";
import type { Ctx } from "../../components/Dashboard";
import { Card, Empty, PageHead, Tile } from "../../components/ui";
import { fmtHMS, fmtInt, fmtTime } from "../../format";
import { Snapshot, camName, ofCode, stateItems, today, useSinceData } from "./common";

export default function Grouping({ data, results }: Ctx) {
  const dt = useSinceData(data);
  const groups = stateItems(data, "office_grouping");
  const alerts = ofCode(results, "office_grouping");
  return (
    <>
      <PageHead title="Office grouping" sub="People standing together (within about 2 m) for a minute or more. One alert per group." />
      <div className="kpis kpis-4">
        <Tile icon={<UsersRound size={14} />} label="Groups now" value={fmtInt(groups.length)} sub={groups.length ? `largest ${Math.max(...groups.map((g) => g.size))} people` : "none"} />
        <Tile icon={<UsersRound size={14} />} label="Alerts today" value={fmtInt(today(alerts).length)} sub={`${alerts.length} in the last records`} />
      </div>
      <Card title="Groups right now">
        {groups.length === 0 ? <Empty icon={<UsersRound size={22} />} title="No group right now" /> : (
          <div className="desk-grid">
            {groups.map((g, i) => (
              <div key={i} className={`desk ${g.alerted ? "desk-away over" : "desk-pending"}`}>
                <div className="desk-head"><UsersRound size={15} /><b>{g.size} people</b><span className="small">{g.cameraName}</span></div>
                <div className="desk-big">{fmtHMS(g.sec + dt)}</div>
                <div className="desk-sub">{g.alerted ? "alert sent" : "together, alert after 1 min"}</div>
              </div>
            ))}
          </div>
        )}
      </Card>
      <Card title="Grouping alerts">
        <div className="table-wrap">
          <table>
            <thead><tr><th></th><th>When</th><th>Camera</th><th className="num">People</th><th className="num">Together</th><th className="num">Confidence</th></tr></thead>
            <tbody>
              {alerts.length === 0 && <tr><td colSpan={6}><span className="muted">No grouping alerts</span></td></tr>}
              {[...alerts].reverse().slice(0, 100).map((r) => (
                <tr key={r.seq}><td><Snapshot r={r} /></td><td>{fmtTime(r.occurredAt)}</td><td>{camName(data, r.cameraId)}</td>
                  <td className="num">{fmtInt(r.value ?? 0)}</td><td className="num">{fmtHMS(Number(r.details.durationSec ?? 0))}</td>
                  <td className="num">{(r.confidence * 100).toFixed(0)}%</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
