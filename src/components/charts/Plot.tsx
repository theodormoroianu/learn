import { useLayoutEffect, useRef, useState, type ReactNode, type PointerEvent as RPointerEvent } from 'react';
import { ticks as niceTicks } from '../../lib/stats';

export interface Scales {
  sx: (x: number) => number;
  sy: (y: number) => number;
  /** pixel → data */
  ix: (px: number) => number;
  iy: (py: number) => number;
  w: number;
  h: number;
  line: (pts: [number, number][]) => string;
  area: (pts: [number, number][], base?: number) => string;
}

interface PlotProps {
  x: [number, number];
  y: [number, number];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  xTicks?: number[];
  yTicks?: number[];
  xFormat?: (v: number) => string;
  yFormat?: (v: number) => string;
  grid?: boolean;
  children: (s: Scales) => ReactNode;
  onPointerDown?: (e: RPointerEvent<SVGSVGElement>, s: Scales) => void;
  onPointerMove?: (e: RPointerEvent<SVGSVGElement>, s: Scales) => void;
  onPointerUp?: (e: RPointerEvent<SVGSVGElement>, s: Scales) => void;
  logY?: boolean;
  style?: React.CSSProperties;
  /** Hover crosshair: return tooltip content for the data-x under the pointer (or null). */
  tip?: (x: number) => ReactNode | null;
}

const defaultFmt = (v: number) => {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 0 });
  if (a >= 10) return v.toFixed(0);
  if (a >= 1) return v.toFixed(a % 1 === 0 ? 0 : 1);
  return Number(v.toPrecision(2)).toString();
};

/** Responsive SVG plot with axes; children draw marks using the provided scales. */
export function Plot({
  x,
  y,
  height = 260,
  xLabel,
  yLabel,
  xTicks,
  yTicks,
  xFormat = defaultFmt,
  yFormat = defaultFmt,
  grid = true,
  children,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  logY = false,
  style,
  tip,
}: PlotProps) {
  const [hoverPx, setHoverPx] = useState<number | null>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(600);
  useLayoutEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(200, e.contentRect.width)));
    ro.observe(el);
    setWidth(Math.max(200, el.getBoundingClientRect().width));
    return () => ro.disconnect();
  }, []);

  const m = { top: 12, right: 14, bottom: xLabel ? 42 : 28, left: yLabel ? 52 : 40 };
  const w = width - m.left - m.right;
  const h = height - m.top - m.bottom;
  const tY = (v: number) => (logY ? Math.log10(Math.max(v, 1e-300)) : v);
  const y0 = tY(y[0]);
  const y1 = tY(y[1]);
  const sx = (v: number) => ((v - x[0]) / (x[1] - x[0])) * w;
  const sy = (v: number) => h - ((tY(v) - y0) / (y1 - y0)) * h;
  const ix = (px: number) => x[0] + (px / w) * (x[1] - x[0]);
  const iy = (py: number) => {
    const t = y0 + ((h - py) / h) * (y1 - y0);
    return logY ? 10 ** t : t;
  };
  const line = (pts: [number, number][]) =>
    pts.reduce((d, [a, b], i) => d + `${i ? 'L' : 'M'}${sx(a).toFixed(2)},${sy(Math.max(Math.min(b, 1e300), -1e300)).toFixed(2)}`, '');
  const area = (pts: [number, number][], base = logY ? y[0] : 0) =>
    pts.length ? `${line(pts)}L${sx(pts[pts.length - 1][0])},${sy(base)}L${sx(pts[0][0])},${sy(base)}Z` : '';
  const s: Scales = { sx, sy, ix, iy, w, h, line, area };

  const xt = xTicks ?? niceTicks(x[0], x[1], Math.max(2, Math.floor(w / 80)));
  const yt = yTicks ?? (logY ? logTicks(y[0], y[1]) : niceTicks(y[0], y[1], Math.max(2, Math.floor(h / 50))));

  const wrapEvent =
    (f?: (e: RPointerEvent<SVGSVGElement>, s: Scales) => void) =>
    (e: RPointerEvent<SVGSVGElement>) =>
      f?.(e, s);

  const tipContent = tip && hoverPx !== null ? tip(ix(hoverPx)) : null;
  return (
    <div ref={wrap} style={{ width: '100%', position: 'relative', ...style }}>
      <svg
        className="plot"
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        onPointerDown={onPointerDown && wrapEvent(onPointerDown)}
        onPointerMove={(e) => {
          if (tip) {
            const r = e.currentTarget.getBoundingClientRect();
            const px = e.clientX - r.left - m.left;
            setHoverPx(px >= 0 && px <= w ? px : null);
          }
          onPointerMove?.(e, s);
        }}
        onPointerLeave={() => setHoverPx(null)}
        onPointerUp={onPointerUp && wrapEvent(onPointerUp)}
      >
        <g transform={`translate(${m.left},${m.top})`}>
          {grid && (
            <g className="grid">
              {yt.map((v) => (
                <line key={v} x1={0} x2={w} y1={sy(v)} y2={sy(v)} />
              ))}
            </g>
          )}
          <g className="axis">
            <line x1={0} x2={w} y1={h} y2={h} />
            {xt.map((v) => (
              <g key={v} transform={`translate(${sx(v)},${h})`}>
                <line y2={4} />
                <text y={17} textAnchor="middle">
                  {xFormat(v)}
                </text>
              </g>
            ))}
            {yt.map((v) => (
              <text key={v} x={-8} y={sy(v)} dy="0.32em" textAnchor="end">
                {logY ? fmtPow(v) : yFormat(v)}
              </text>
            ))}
          </g>
          {xLabel && (
            <text x={w / 2} y={h + 36} textAnchor="middle" style={{ fontWeight: 600 }}>
              {xLabel}
            </text>
          )}
          {yLabel && (
            <text transform={`translate(${-m.left + 12},${h / 2}) rotate(-90)`} textAnchor="middle" style={{ fontWeight: 600 }}>
              {yLabel}
            </text>
          )}
          <defs>
            <clipPath id={`clip-${width}-${height}`}>
              <rect x={0} y={-2} width={w} height={h + 2} />
            </clipPath>
          </defs>
          <g clipPath={`url(#clip-${width}-${height})`}>{children(s)}</g>
          {tipContent !== null && tipContent !== undefined && hoverPx !== null && (
            <line x1={hoverPx} x2={hoverPx} y1={0} y2={h} stroke="var(--muted)" strokeDasharray="3 3" />
          )}
        </g>
      </svg>
      {tipContent !== null && tipContent !== undefined && hoverPx !== null && (
        <div
          className="plot-tip"
          style={{ top: m.top + 4, ...(hoverPx + m.left > width / 2 ? { right: width - (hoverPx + m.left) + 10 } : { left: hoverPx + m.left + 10 }) }}
        >
          {tipContent}
        </div>
      )}
    </div>
  );
}

function logTicks(lo: number, hi: number) {
  const out: number[] = [];
  for (let e = Math.ceil(Math.log10(lo)); e <= Math.floor(Math.log10(hi)); e++) out.push(10 ** e);
  return out;
}
function fmtPow(v: number) {
  const e = Math.round(Math.log10(v));
  if (e >= -2 && e <= 3) return String(v);
  return `1e${e}`;
}

/** Vertical bars for a histogram / pmf. */
export function Bars({
  s,
  data,
  width,
  color = 'var(--c1)',
  opacity = 0.85,
  gap = 1,
}: {
  s: Scales;
  /** [left edge (or centre if centred), height] */
  data: [number, number][];
  width: number;
  color?: string;
  opacity?: number;
  gap?: number;
}) {
  return (
    <g>
      {data.map(([x0, v], i) => {
        const px = s.sx(x0);
        const pw = Math.max(0.5, s.sx(x0 + width) - px - gap);
        const py = s.sy(Math.max(0, v));
        return (
          <rect
            key={i}
            x={px + gap / 2}
            y={py}
            width={pw}
            height={Math.max(0, s.h - py)}
            rx={Math.min(3, pw / 3)}
            fill={color}
            opacity={opacity}
            style={{ transition: 'y 0.35s cubic-bezier(.22,1,.36,1), height 0.35s cubic-bezier(.22,1,.36,1)' }}
          />
        );
      })}
    </g>
  );
}

export function VLine({
  s,
  x,
  color = 'var(--c3)',
  label,
  dash,
  labelY = 12,
}: {
  s: Scales;
  x: number;
  color?: string;
  label?: string;
  dash?: boolean;
  labelY?: number;
}) {
  return (
    <g style={{ transition: 'transform .35s' }}>
      <line x1={s.sx(x)} x2={s.sx(x)} y1={0} y2={s.h} stroke={color} strokeWidth={2} strokeDasharray={dash ? '5 4' : undefined} />
      {label && (
        <text x={s.sx(x) + 5} y={labelY} style={{ fill: color, fontWeight: 700 }}>
          {label}
        </text>
      )}
    </g>
  );
}
