import { X } from "lucide-react";
import { useEffect } from "react";

export function Tile({ icon, label, value, sub }: { icon: React.ReactNode; label: string; value: React.ReactNode; sub?: React.ReactNode }) {
  return (
    <div className="tile">
      <div className="tile-label">{icon}{label}</div>
      <div className="tile-value">{value}</div>
      {sub && <div className="tile-sub">{sub}</div>}
    </div>
  );
}

export function Card({ title, sub, now, right, children, className }: {
  title: string; sub?: string; now?: { v: string; l: string }; right?: React.ReactNode; children: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={`card ${className ?? ""}`}>
      <div className="card-head">
        <div>
          <h2 className="card-title">{title}</h2>
          {sub && <p className="card-sub">{sub}</p>}
        </div>
        {now && <div className="card-now"><div className="v">{now.v}</div><div className="l">{now.l}</div></div>}
        {right}
      </div>
      {children}
    </section>
  );
}

export function StatusPill({ status }: { status: string }) {
  const cls = status === "running" ? "pill-good" : status === "failed" ? "pill-bad"
    : status === "queued" ? "pill-info" : "";
  return <span className={`pill ${cls}`}>{status === "running" && <span className="dot" />}{status}</span>;
}

export function PageHead({ title, sub, right }: { title: string; sub?: React.ReactNode; right?: React.ReactNode }) {
  return (
    <div className="page-head">
      <div>
        <h1>{title}</h1>
        {sub && <p>{sub}</p>}
      </div>
      {right}
    </div>
  );
}

export function Empty({ icon, title, children }: { icon?: React.ReactNode; title: string; children?: React.ReactNode }) {
  return (
    <div className="activity-empty">
      {icon}
      <b>{title}</b>
      {children && <span>{children}</span>}
    </div>
  );
}

/** Segmented control (one choice of a few). */
export function Segmented<T extends string>({ value, options, onChange, label }: {
  value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; label: string;
}) {
  return (
    <div className="log-tools" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} aria-pressed={value === o.value} onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  );
}

export function Modal({ title, children, onClose, actions }: {
  title: string; children: React.ReactNode; onClose: () => void; actions: React.ReactNode;
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="modal-back" onClick={onClose}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={title} onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h2>{title}</h2>
          <button className="btn btn-icon" aria-label="Close" onClick={onClose}><X size={16} /></button>
        </div>
        <div className="modal-body">{children}</div>
        <div className="modal-actions">{actions}</div>
      </div>
    </div>
  );
}
