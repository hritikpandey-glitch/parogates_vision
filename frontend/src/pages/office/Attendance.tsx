import { Fingerprint, ScanFace } from "lucide-react";
import type { Ctx } from "../../components/Dashboard";
import { Card, PageHead } from "../../components/ui";

export default function Attendance({ data, licensed }: Ctx) {
  const codes = ["employee_attendance", "unknown_person_detected"].filter(licensed);
  const names = new Map(data.licence.events.map((e) => [e.code, e.name]));
  return (
    <>
      <PageHead title="Attendance" sub="Who came in, when, and who is unknown, from the entrance camera." />
      <div className="banner banner-warn"><ScanFace size={16} />
        <span className="grow">These events need face recognition and the employee face gallery (<b>/enrol</b>), which are not installed on
          this AI server yet. Until then they stay off and the portal shows them as not running.</span>
      </div>
      <Card title="Licensed identity events">
        {codes.map((c) => (
          <div className="mini-row" key={c}><span><Fingerprint size={13} style={{ verticalAlign: -2 }} /> {names.get(c) ?? c}</span>
            <b className="muted">needs face recognition</b></div>
        ))}
        <p className="muted small" style={{ marginTop: 12 }}>
          Desk time, away from desk and phone use already run, per person on camera (shown as person #id). Once faces are
          enrolled, the same records will carry the employee's code and name.
        </p>
      </Card>
    </>
  );
}
