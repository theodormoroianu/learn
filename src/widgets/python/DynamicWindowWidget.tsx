import { useMemo, useState } from 'react';
import { motion } from 'motion/react';
import { CalendarClock } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider } from '../../components/ui/Controls';
import { Tokens } from '../../components/ui/Code';

// tick times in minutes after 09:30
const TICKS = [0.4, 1.2, 2.0, 2.9, 3.1, 4.6, 5.0, 6.3, 7.7, 8.2, 9.5, 10.0, 11.4];

/** Visualises group_by_dynamic windows: every, period, closed and label. */
export function DynamicWindowWidget() {
  const [every, setEvery] = useState(3);
  const [period, setPeriod] = useState(3);
  const [closed, setClosed] = useState<'left' | 'right'>('left');
  const [hover, setHover] = useState<number | null>(null);
  const W = 12;

  const windows = useMemo(() => {
    const out: { start: number; end: number; members: number[] }[] = [];
    for (let s = 0; s < W; s += every) {
      const e = s + period;
      const members = TICKS.map((t, i) => [t, i] as const)
        .filter(([t]) => (closed === 'left' ? t >= s && t < e : t > s && t <= e))
        .map(([, i]) => i);
      out.push({ start: s, end: e, members });
    }
    return out;
  }, [every, period, closed]);

  const x = (t: number) => 30 + (t / (W + 3)) * 600;
  const fmt = (m: number) => `09:${String(30 + Math.floor(m)).padStart(2, '0')}`;
  const code = `ticks.group_by_dynamic(\n    "ts", every="${every}m", period="${period}m", closed="${closed}", label="left"\n).agg(pl.col("px").first().alias("open"), pl.col("px").last().alias("close"), pl.len())`;

  return (
    <Widget
      title="group_by_dynamic: how time windows are formed"
      icon={<CalendarClock />}
      help={
        <>
          <p>
            <code>group_by_dynamic</code> groups rows into time windows. Its key parameters:
          </p>
          <ul>
            <li>
              <code>every</code> — how often a new window starts (the step).
            </li>
            <li>
              <code>period</code> — how long each window is (defaults to <code>every</code>). If{' '}
              <code>period &gt; every</code>, windows overlap and a row can belong to several groups (rolling-style
              bars); if <code>period &lt; every</code>, there are gaps.
            </li>
            <li>
              <code>closed</code> — which boundary is inclusive. <code>"left"</code> means [start, end): a tick exactly
              at 09:33 belongs to the 09:33 window.
            </li>
            <li>
              <code>label</code> — whether the output timestamp is the window’s left edge, right edge, or data point.
            </li>
            <li>
              <code>offset</code>, <code>start_by</code> — shift where windows begin (e.g. align to market open).
            </li>
          </ul>
          <p>Hover a window to highlight its ticks. Empty windows produce no row (use upsampling if you need them).</p>
        </>
      }
    >
      <div className="widget-controls" style={{ marginTop: 0 }}>
        <Slider label="every (minutes)" value={every} min={1} max={6} onChange={setEvery} />
        <Slider label="period (minutes)" value={period} min={1} max={6} onChange={setPeriod} />
        <div className="slider">
          <span className="slider-head">closed</span>
          <Segmented
            value={closed}
            onChange={setClosed}
            options={[
              { value: 'left', label: '[left, right)' },
              { value: 'right', label: '(left, right]' },
            ]}
          />
        </div>
      </div>
      <svg viewBox="0 0 660 60" style={{ width: '100%', height: 'auto', marginTop: 12, overflow: 'visible' }}>
        <line x1={30} x2={630} y1={30} y2={30} stroke="var(--border-strong)" />
        {Array.from({ length: W + 1 }, (_, m) => (
          <g key={m}>
            <line x1={x(m)} x2={x(m)} y1={26} y2={34} stroke="var(--border-strong)" />
            {m % 2 === 0 && (
              <text x={x(m)} y={52} textAnchor="middle" fontSize={10} fill="var(--muted)">
                {fmt(m)}
              </text>
            )}
          </g>
        ))}
        {TICKS.map((t, i) => {
          const inHover = hover !== null && windows[hover]?.members.includes(i);
          return (
            <motion.circle
              key={i}
              cx={x(t)}
              cy={30}
              r={inHover ? 7 : 5}
              fill={inHover ? 'var(--c3)' : 'var(--c1)'}
              animate={{ r: inHover ? 7 : 5 }}
            />
          );
        })}
      </svg>
      <div style={{ display: 'grid', gap: 4, marginTop: 4 }}>
        {windows.map((w, i) => (
          <div key={`${every}-${period}-${i}`} style={{ position: 'relative', height: 22 }} onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(null)}>
            <motion.div
              initial={{ opacity: 0, scaleX: 0.6 }}
              animate={{ opacity: 1, scaleX: 1 }}
              transition={{ delay: i * 0.04 }}
              style={{
                position: 'absolute',
                left: `${(x(w.start) / 660) * 100}%`,
                width: `${((x(w.end) - x(w.start)) / 660) * 100}%`,
                top: 0,
                bottom: 0,
                borderRadius: 7,
                background: hover === i ? 'var(--accent)' : 'var(--accent-soft)',
                border: '1px solid color-mix(in srgb, var(--accent) 40%, transparent)',
                color: hover === i ? '#fff' : 'var(--accent-text)',
                fontSize: 11,
                fontWeight: 700,
                display: 'flex',
                alignItems: 'center',
                padding: '0 6px',
                whiteSpace: 'nowrap',
                transformOrigin: 'left',
                cursor: 'default',
              }}
            >
              {fmt(w.start)} · {w.members.length} ticks
            </motion.div>
          </div>
        ))}
      </div>
      <div className="code-block">
        <pre>
          <Tokens code={code} lang="python" />
        </pre>
      </div>
    </Widget>
  );
}
