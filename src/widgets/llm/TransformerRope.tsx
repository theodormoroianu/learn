import { useMemo, useState } from 'react';
import { RotateCw } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';

/** Head size used by the widget: 32 dimensions = 16 rotation pairs. */
const DH = 32;
const PAIRS = DH / 2;
const Q2 = [1, 0.35];
const K2 = [0.75, 0.75];

const theta = (base: number, i: number) => Math.pow(base, (-2 * i) / DH);
const rot = (v: number[], a: number) => [v[0] * Math.cos(a) - v[1] * Math.sin(a), v[0] * Math.sin(a) + v[1] * Math.cos(a)];
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1];

function Dial({ q, k, qa, ka }: { q: number[]; k: number[]; qa: number; ka: number }) {
  const S = 150;
  const c = S / 2;
  const R = 58;
  const p = (v: number[]) => [c + v[0] * R, c - v[1] * R];
  const arrow = (v: number[], color: string, dash?: boolean, label?: string) => {
    const [x, y] = p(v);
    return (
      <g>
        <line x1={c} y1={c} x2={x} y2={y} stroke={color} strokeWidth={dash ? 1.5 : 3} strokeDasharray={dash ? '3 3' : undefined} strokeLinecap="round" opacity={dash ? 0.55 : 1} />
        {!dash && <circle cx={x} cy={y} r={4} fill={color} />}
        {label && (
          <text x={c + (x - c) * 1.22} y={c + (y - c) * 1.22} dy="0.35em" textAnchor="middle" style={{ fontSize: 11, fontWeight: 700, fill: color, fontFamily: 'var(--font-mono)' }}>
            {label}
          </text>
        )}
      </g>
    );
  };
  const qr = rot(q, qa);
  const kr = rot(k, ka);
  return (
    <svg viewBox={`0 0 ${S} ${S}`} style={{ width: '100%', maxWidth: 230, height: 'auto', display: 'block', margin: '0 auto' }} role="img" aria-label="Query and key rotated by their positions">
      <circle cx={c} cy={c} r={R} fill="none" stroke="var(--grid)" />
      <line x1={c - R - 6} y1={c} x2={c + R + 6} y2={c} stroke="var(--grid)" />
      <line x1={c} y1={c - R - 6} x2={c} y2={c + R + 6} stroke="var(--grid)" />
      {arrow(q, 'var(--accent)', true)}
      {arrow(k, 'var(--accent-2)', true)}
      {arrow(qr, 'var(--accent)', false, 'q')}
      {arrow(kr, 'var(--accent-2)', false, 'k')}
    </svg>
  );
}

function DecayPlot({ base, maxR }: { base: number; maxR: number }) {
  const W = 340;
  const H = 150;
  const L = 30;
  const B = 22;
  const pts = useMemo(() => {
    const out: [number, number][] = [];
    for (let r = 0; r <= maxR; r += maxR / 300) {
      let s = 0;
      for (let i = 0; i < PAIRS; i++) s += Math.cos(r * theta(base, i));
      out.push([r, s / PAIRS]);
    }
    return out;
  }, [base, maxR]);
  const x = (r: number) => L + (r / maxR) * (W - L - 8);
  const y = (v: number) => 8 + ((1 - v) / 1.5) * (H - B - 8);
  const d = pts.map(([r, v], i) => `${i ? 'L' : 'M'}${x(r).toFixed(1)},${y(v).toFixed(1)}`).join('');
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="plot" role="img" aria-label="Average RoPE score versus relative distance">
      {[1, 0.5, 0, -0.5].map((v) => (
        <g key={v}>
          <line x1={L} x2={W - 8} y1={y(v)} y2={y(v)} stroke="var(--grid)" />
          <text x={L - 4} y={y(v)} dy="0.32em" textAnchor="end">
            {v}
          </text>
        </g>
      ))}
      {[0, 0.25, 0.5, 0.75, 1].map((f) => (
        <text key={f} x={x(f * maxR)} y={H - 6} textAnchor="middle">
          {Math.round(f * maxR)}
        </text>
      ))}
      <path d={d} fill="none" stroke="var(--accent)" strokeWidth={2} />
    </svg>
  );
}

/** RoPE: rotate q and k by position; the score depends only on the offset m − n. */
export function TransformerRopeWidget() {
  const [m, setM] = useState(7);
  const [n, setN] = useState(3);
  const [pair, setPair] = useState(0);
  const [base, setBase] = useState<'10000' | '500000'>('10000');
  const [maxR, setMaxR] = useState(200);
  const b = Number(base);
  const th = theta(b, pair);
  const qa = m * th;
  const ka = n * th;
  const score = dot(rot(Q2, qa), rot(K2, ka));
  const unrot = dot(Q2, K2);
  const wavelength = (2 * Math.PI) / th;
  const shift = (s: number) => {
    setM((v) => Math.min(60, Math.max(0, v + s)));
    setN((v) => Math.min(60, Math.max(0, v + s)));
  };
  const canShift = (s: number) => m + s >= 0 && m + s <= 60 && n + s >= 0 && n + s <= 60;

  return (
    <Widget
      title="RoPE: rotate by position, compare by offset"
      icon={<RotateCw />}
      help={
        <>
          <p>
            A head of size {DH} is split into {PAIRS} pairs of dimensions. Pair <i>i</i> of the query at position{' '}
            <M>m</M> is rotated by angle <M>{'m\\theta_i'}</M>, the same pair of the key at position <M>n</M> by{' '}
            <M>{'n\\theta_i'}</M>, with <M>{'\\theta_i = \\text{base}^{-2i/d_{\\text{head}}}'}</M>.
          </p>
          <p>
            Dashed arrows are the vectors before rotation, solid ones after. Their dot product only depends on the angle{' '}
            <em>between</em> them, which is <M>{'(m-n)\\theta_i'}</M> plus their original angle — so “shift both” leaves
            the score unchanged.
          </p>
          <p>
            The plot shows the average of <M>{'\\cos(r\\theta_i)'}</M> over all pairs — the score a query gets from an
            identical key <M>r</M> tokens away. Fast pairs oscillate quickly, slow pairs barely move, and the average
            tends to fall with distance. A larger base slows every pair down.
          </p>
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12, alignItems: 'center' }}>
        <Dial q={Q2} k={K2} qa={qa} ka={ka} />
        <div>
          <Slider label="query position m" value={m} min={0} max={60} onChange={setM} />
          <Slider label="key position n" value={n} min={0} max={60} onChange={setN} />
          <Slider label="pair i" value={pair} min={0} max={PAIRS - 1} onChange={setPair} format={(v) => `${v} (θ = ${theta(b, v).toPrecision(2)})`} />
          <div className="widget-row">
            <button type="button" className="btn btn-sm btn-outline" disabled={!canShift(-5)} onClick={() => shift(-5)}>
              shift both −5
            </button>
            <button type="button" className="btn btn-sm btn-outline" disabled={!canShift(5)} onClick={() => shift(5)}>
              shift both +5
            </button>
          </div>
        </div>
      </div>
      <div className="stats-row">
        <Stat k="offset m − n" v={m - n} />
        <Stat k="score q·k" v={score.toFixed(3)} color="var(--accent)" />
        <Stat k="unrotated" v={unrot.toFixed(3)} />
        <Stat k="wavelength" v={wavelength < 1e4 ? `${wavelength.toFixed(1)} tok` : `${(wavelength / 1000).toFixed(0)}k tok`} />
      </div>
      <h4 style={{ margin: '18px 0 4px', fontSize: 14 }}>Average score vs. distance (all {PAIRS} pairs)</h4>
      <div className="widget-row" style={{ marginTop: 4 }}>
        <Segmented
          value={base}
          onChange={setBase}
          options={[
            { value: '10000', label: 'base 10k' },
            { value: '500000', label: 'base 500k' },
          ]}
        />
      </div>
      <Slider label="max distance r" value={maxR} min={50} max={5000} step={50} onChange={setMaxR} />
      <DecayPlot base={b} maxR={maxR} />
      <p className="widget-caption">
        Toy head with d_head = {DH}; real heads have 64 pairs (d_head = 128), so the slowest wavelengths are much longer.
      </p>
    </Widget>
  );
}
