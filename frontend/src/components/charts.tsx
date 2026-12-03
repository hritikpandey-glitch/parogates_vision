import { useMemo } from "react";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, LabelList, Line, LineChart, ReferenceLine, ResponsiveContainer,
  Tooltip, XAxis, YAxis, type TooltipProps,
} from "recharts";
import type { HistoryPoint, ProductView } from "../api";
import { fmtClock, fmtClockSec, fmtInt } from "../format";

export const C = {
  s1: "var(--series-1)",
  s2: "var(--series-2)",
  s3: "var(--series-3)",
  grid: "var(--grid)",
  axis: "var(--axis)",
  muted: "var(--text-muted)",
  surface: "var(--surface)",
  critical: "var(--critical)",
};

const tick = { fill: C.muted, fontSize: 11 };
const axisProps = { tick, tickLine: false, axisLine: { stroke: C.axis }, tickMargin: 6 } as const;
const yAxisProps = { tick, tickLine: false, axisLine: false, width: 40 } as const;

export interface SeriesDef {
  key: string;
  name: string;
  color: string;
  unit?: string;
  digits?: number;
}

function ChartTooltip({ active, payload, label, series, labelFmt }:
  TooltipProps<number, string> & { series: SeriesDef[]; labelFmt: (v: number) => string }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tooltip">
      <div className="tooltip-title">{labelFmt(label as number)}</div>
      {series.map((s) => {
        const p = payload.find((x) => x.dataKey === s.key);
        const v = p?.value;
        return (
          <div className="tooltip-row" key={s.key}>
            <i style={{ background: s.color }} />
            <span className="name">{s.name}</span>
            <b>{v == null ? "—" : `${Number(v).toFixed(s.digits ?? 0)}${s.unit ?? ""}`}</b>
          </div>
        );
      })}
    </div>
  );
}

export function Legend({ series, line }: { series: SeriesDef[]; line?: boolean }) {
  if (series.length < 2) return null; // a single series is named by the card title
  return (
    <div className="legend">
      {series.map((s) => (
        <span key={s.key}><i className={line ? "line" : ""} style={{ background: s.color }} />{s.name}</span>
      ))}
    </div>
  );
}

/** Line chart over the rolling history (one shared y-scale for all series). */
export function TimeChart({ data, series, domain, unit, threshold, area }: {
  data: HistoryPoint[] | Record<string, number | null>[];
  series: SeriesDef[];
  domain?: [number | "auto" | "dataMin" | "dataMax", number | "auto" | "dataMin" | "dataMax"];
  unit?: string;
  threshold?: { value: number; label: string };
  area?: boolean;
}) {
  const xAxis = (
    <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]} tickFormatter={fmtClock}
      minTickGap={48} {...axisProps} />
  );
  const yAxis = <YAxis domain={domain ?? [0, "auto"]} tickFormatter={(v) => `${v}${unit ?? ""}`} {...yAxisProps} />;
  const grid = <CartesianGrid stroke={C.grid} vertical={false} />;
  const tip = (
    <Tooltip cursor={{ stroke: C.axis, strokeWidth: 1 }} isAnimationActive={false}
      content={<ChartTooltip series={series} labelFmt={fmtClockSec} />} />
  );
  const ref = threshold && (
    <ReferenceLine y={threshold.value} stroke={C.critical} strokeWidth={1}
      label={{ value: threshold.label, position: "insideTopRight", fill: C.muted, fontSize: 11 }} />
  );
  return (
    <div className="chart-box">
      <ResponsiveContainer>
        {area ? (
          <AreaChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
            {grid}{xAxis}{yAxis}{tip}{ref}
            {series.map((s) => (
              <Area key={s.key} dataKey={s.key} name={s.name} type="monotone" stroke={s.color} strokeWidth={2}
                fill={s.color} fillOpacity={0.12} isAnimationActive={false} connectNulls
                activeDot={{ r: 4, stroke: C.surface, strokeWidth: 2 }} />
            ))}
          </AreaChart>
        ) : (
          <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
            {grid}{xAxis}{yAxis}{tip}{ref}
            {series.map((s) => (
              <Line key={s.key} dataKey={s.key} name={s.name} type="monotone" stroke={s.color} strokeWidth={2}
                dot={false} isAnimationActive={false} connectNulls
                activeDot={{ r: 4, stroke: C.surface, strokeWidth: 2 }} />
            ))}
          </LineChart>
        )}
      </ResponsiveContainer>
    </div>
  );
}

/** Items counted per minute, derived from the cumulative counters in the history. */
export function useThroughput(history: HistoryPoint[]) {
  return useMemo(() => {
    const buckets = new Map<number, { first: HistoryPoint; last: HistoryPoint }>();
    for (const p of history) {
      const m = Math.floor(p.t / 60000) * 60000;
      const b = buckets.get(m);
      if (!b) buckets.set(m, { first: p, last: p });
      else b.last = p;
    }
    const keys = [...buckets.keys()].sort((a, b) => a - b);
    let prev: HistoryPoint | null = null;
    return keys.map((m) => {
      const { first, last } = buckets.get(m)!;
      const base = prev ?? first; // the previous bucket's last sample, so no count falls between buckets
      prev = last;
      return {
        t: m,
        accepted: Math.max(0, last.accepted - base.accepted),
        rejected: Math.max(0, last.rejected - base.rejected),
      };
    });
  }, [history]);
}

export function ThroughputChart({ data }: { data: { t: number; accepted: number; rejected: number }[] }) {
  const series: SeriesDef[] = [
    { key: "accepted", name: "Accepted", color: C.s1 },
    { key: "rejected", name: "Rejected", color: C.s2 },
  ];
  return (
    <>
      <Legend series={series} />
      <div className="chart-box">
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barCategoryGap="20%">
            <CartesianGrid stroke={C.grid} vertical={false} />
            <XAxis dataKey="t" tickFormatter={fmtClock} minTickGap={32} {...axisProps} />
            <YAxis allowDecimals={false} {...yAxisProps} />
            <Tooltip cursor={{ fill: "var(--surface-hover)" }} isAnimationActive={false}
              content={<ChartTooltip series={series} labelFmt={(v) => `Minute from ${fmtClock(v)}`} />} />
            {/* 2px surface stroke = the gap between stacked segments; radius only on the outer end */}
            <Bar dataKey="accepted" stackId="a" fill={C.s1} stroke={C.surface} strokeWidth={2}
              isAnimationActive={false} maxBarSize={28} />
            <Bar dataKey="rejected" stackId="a" fill={C.s2} stroke={C.surface} strokeWidth={2}
              radius={[4, 4, 0, 0]} isAnimationActive={false} maxBarSize={28} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

/** Ranked horizontal bars, one series = one color. */
export function ProductBars({ products }: { products: ProductView[] }) {
  const data = [...products].filter((p) => p.count > 0).sort((a, b) => b.count - a.count).slice(0, 10);
  if (!data.length) {
    return <div className="activity-empty"><span>No recognised items counted yet</span></div>;
  }
  return (
    <div style={{ height: Math.max(120, data.length * 32 + 16) }}>
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 40, bottom: 0, left: 0 }} barCategoryGap={6}>
          <XAxis type="number" hide allowDecimals={false} />
          <YAxis type="category" dataKey="name" width={130} tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
            tickLine={false} axisLine={false} />
          <Tooltip cursor={{ fill: "var(--surface-hover)" }} isAnimationActive={false}
            content={({ active, payload }) => active && payload?.length ? (
              <div className="tooltip">
                <div className="tooltip-title">{(payload[0].payload as ProductView).code}</div>
                <div className="tooltip-row"><i style={{ background: C.s1 }} />
                  <span className="name">{(payload[0].payload as ProductView).name}</span>
                  <b>{fmtInt(payload[0].value as number)}</b></div>
              </div>) : null} />
          <Bar dataKey="count" fill={C.s1} radius={[0, 4, 4, 0]} isAnimationActive={false} maxBarSize={20}
            label={{ position: "right", fill: "var(--text-secondary)", fontSize: 12 }} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Tall segmented bar for the accepted / rejected split (part-to-whole, 2 segments). */
export function SplitBar({ accepted, rejected }: { accepted: number; rejected: number }) {
  const total = accepted + rejected;
  const pa = total ? (accepted / total) * 100 : 0;
  const rows = [
    { name: "Accepted (matched a registered product)", v: accepted, p: pa, color: C.s1 },
    { name: "Rejected (unregistered item)", v: rejected, p: total ? 100 - pa : 0, color: C.s2 },
  ];
  return (
    <div>
      <div className="split-head">
        <span className="big">{total ? `${pa.toFixed(1)}%` : "—"}</span>
        <span className="lbl">acceptance rate</span>
      </div>
      <div className="split-bar" role="img" aria-label={`${fmtInt(accepted)} accepted, ${fmtInt(rejected)} rejected`}>
        {total > 0 && rows.map((r) => r.v > 0 && (
          <div key={r.name} style={{ width: `${r.p}%`, background: r.color }} title={`${r.name}: ${fmtInt(r.v)}`} />
        ))}
      </div>
      <div className="split-rows">
        {rows.map((r) => (
          <div className="split-row" key={r.name}>
            <i style={{ background: r.color }} />
            <span className="name">{r.name}</span>
            <b>{fmtInt(r.v)}</b>
            <span className="pct">{total ? `${r.p.toFixed(1)}%` : "—"}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

/** Stacked vertical bars over a category / minute axis; the last series carries the rounded end. */
export function StackedBars({ data, xKey, series, xFmt, labelFmt, refX, height = 200 }: {
  data: Record<string, number | string>[];
  xKey: string;
  series: SeriesDef[];
  xFmt?: (v: number | string) => string;
  labelFmt?: (v: number) => string;
  refX?: { value: number | string; label: string };
  height?: number;
}) {
  return (
    <>
      <Legend series={series} />
      <div style={{ height }}>
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barCategoryGap="18%">
            <CartesianGrid stroke={C.grid} vertical={false} />
            <XAxis dataKey={xKey} tickFormatter={xFmt as never} minTickGap={24} {...axisProps} />
            <YAxis allowDecimals={false} {...yAxisProps} />
            <Tooltip cursor={{ fill: "var(--surface-hover)" }} isAnimationActive={false}
              content={<ChartTooltip series={series} labelFmt={labelFmt ?? ((v) => String(v))} />} />
            {refX && (
              <ReferenceLine x={refX.value} stroke={C.critical} strokeWidth={1} strokeDasharray="4 3"
                label={{ value: refX.label, position: "insideTopLeft", fill: C.muted, fontSize: 11 }} />
            )}
            {series.map((s, i) => (
              <Bar key={s.key} dataKey={s.key} name={s.name} stackId="a" fill={s.color} stroke={C.surface} strokeWidth={2}
                radius={i === series.length - 1 ? [4, 4, 0, 0] : undefined} isAnimationActive={false} maxBarSize={28} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

/** Ranked horizontal stacked bars (e.g. accepted / rejected per camera). */
export function HStackedBars({ data, series, nameKey = "name", width = 130, totalKey }: {
  data: Record<string, number | string>[];
  series: SeriesDef[];
  nameKey?: string;
  totalKey?: string;  // direct label at the end of each bar
  width?: number;
}) {
  if (!data.length) return <div className="activity-empty"><span>Nothing counted yet</span></div>;
  return (
    <>
      <Legend series={series} />
      <div style={{ height: Math.max(120, data.length * 34 + 16) }}>
        <ResponsiveContainer>
          <BarChart data={data} layout="vertical" margin={{ top: 0, right: 48, bottom: 0, left: 0 }} barCategoryGap={6}>
            <XAxis type="number" hide allowDecimals={false} />
            <YAxis type="category" dataKey={nameKey} width={width} tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
              tickLine={false} axisLine={false} />
            <Tooltip cursor={{ fill: "var(--surface-hover)" }} isAnimationActive={false}
              content={<ChartTooltip series={series} labelFmt={() => ""} />} />
            {series.map((s, i) => (
              <Bar key={s.key} dataKey={s.key} name={s.name} stackId="a" fill={s.color} stroke={C.surface} strokeWidth={2}
                radius={i === series.length - 1 ? [0, 4, 4, 0] : undefined} isAnimationActive={false} maxBarSize={20}>
                {i === series.length - 1 && totalKey && (
                  <LabelList dataKey={totalKey} position="right" fill="var(--text-secondary)" fontSize={12}
                    formatter={(v: number) => fmtInt(v)} />
                )}
              </Bar>
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}
