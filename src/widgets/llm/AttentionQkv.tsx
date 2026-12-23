import { useState } from 'react';
import { KeyRound } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Slider, Stat } from '../../components/ui/Controls';
import { Plot } from '../../components/charts/Plot';

/** A four-entry "dictionary": 2-D keys, scalar values (number of legs). */
const ENTRIES: { name: string; k: [number, number]; v: number; color: string }[] = [
  { name: 'cat', k: [1.8, 0.9], v: 4, color: 'var(--c1)' },
  { name: 'bird', k: [0.4, 2.0], v: 2, color: 'var(--c2)' },
  { name: 'snake', k: [-1.9, 0.6], v: 0, color: 'var(--c3)' },
  { name: 'spider', k: [-0.6, -1.9], v: 8, color: 'var(--accent)' },
];

const fmt = (x: number) => x.toFixed(2).replace('-', '−');

/** Soft dictionary lookup: a query vector is compared with every key, softmax turns scores into weights. */
export function AttentionQkvLookupWidget() {
  const [angle, setAngle] = useState(30);
  const [len, setLen] = useState(1);
  const q: [number, number] = [len * Math.cos((angle * Math.PI) / 180), len * Math.sin((angle * Math.PI) / 180)];
  const scores = ENTRIES.map(({ k }) => (q[0] * k[0] + q[1] * k[1]) / Math.SQRT2);
  const mx = Math.max(...scores);
  const ex = scores.map((x) => Math.exp(x - mx));
  const tot = ex.reduce((a, b) => a + b, 0);
  const weights = ex.map((x) => x / tot);
  const out = weights.reduce((a, wi, i) => a + wi * ENTRIES[i].v, 0);
  const top = weights.indexOf(Math.max(...weights));
  const ent = -weights.reduce((a, w) => (w > 0 ? a + w * Math.log2(w) : a), 0);

  return (
    <Widget
      title="Attention as a soft dictionary lookup"
      icon={<KeyRound />}
      help={
        <>
          <p>
            Four entries, each with a 2-D <strong>key</strong> (the dots) and a scalar <strong>value</strong> (number of
            legs). The arrow is the <strong>query</strong> <M>q</M>. Each entry gets the score{' '}
            <M>{'s_j = q \\cdot k_j / \\sqrt{d_k}'}</M> with <M>{'d_k = 2'}</M>; softmax turns the scores into weights;
            the output is <M>{'\\sum_j a_j v_j'}</M>.
          </p>
          <p>
            The <strong>direction</strong> of the query decides <em>which</em> key matches best. The{' '}
            <strong>length</strong> of the query scales every score, which acts like an inverse temperature: a short
            query gives a blurry average of all values, a long one gives (almost) a hard lookup of a single entry.
          </p>
          <p>A Python dict is the limit of infinite query length: exactly one key matches and you get exactly its value.</p>
        </>
      }
    >
      <Plot x={[-3, 3]} y={[-3, 3]} height={260} xTicks={[-2, 0, 2]} yTicks={[-2, 0, 2]}>
        {(s) => (
          <>
            {ENTRIES.map((e, i) => (
              <g key={e.name}>
                <circle
                  cx={s.sx(e.k[0])}
                  cy={s.sy(e.k[1])}
                  r={5 + 14 * weights[i]}
                  fill={e.color}
                  fillOpacity={0.25 + 0.6 * weights[i]}
                  stroke={e.color}
                  strokeWidth={1.5}
                  style={{ transition: 'r .2s, fill-opacity .2s' }}
                />
                <text
                  x={s.sx(e.k[0]) + (e.k[0] > 0 ? 10 : -10)}
                  y={s.sy(e.k[1]) - 12}
                  textAnchor={e.k[0] > 0 ? 'start' : 'end'}
                  style={{ fontSize: 12, fontWeight: 600, fill: 'var(--text-2)' }}
                >
                  {e.name} (v={e.v})
                </text>
              </g>
            ))}
            <defs>
              <marker id="attn-qkv-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M0,0 L10,5 L0,10 z" fill="var(--text)" />
              </marker>
            </defs>
            <line
              x1={s.sx(0)}
              y1={s.sy(0)}
              x2={s.sx(q[0])}
              y2={s.sy(q[1])}
              stroke="var(--text)"
              strokeWidth={2.5}
              markerEnd="url(#attn-qkv-arrow)"
            />
            <text x={s.sx(q[0]) + 6} y={s.sy(q[1]) + 14} style={{ fontSize: 12, fontWeight: 700, fill: 'var(--text)' }}>
              q
            </text>
          </>
        )}
      </Plot>
      <div className="widget-controls">
        <Slider label="query direction" value={angle} min={-180} max={180} step={1} onChange={setAngle} format={(v) => `${v}°`} />
        <Slider label="query length ‖q‖" value={len} min={0} max={4} step={0.05} onChange={setLen} format={(v) => v.toFixed(2)} />
      </div>
      <div style={{ overflowX: 'auto' }}>
        <table style={{ fontSize: 13, margin: '8px 0 0' }}>
          <thead>
            <tr>
              <th>key</th>
              <th>q·k/√2</th>
              <th>weight</th>
              <th>value</th>
              <th>a·v</th>
            </tr>
          </thead>
          <tbody>
            {ENTRIES.map((e, i) => (
              <tr key={e.name}>
                <td style={{ color: e.color, fontWeight: 600 }}>{e.name}</td>
                <td style={{ fontFamily: 'var(--font-mono)' }}>{fmt(scores[i])}</td>
                <td style={{ fontFamily: 'var(--font-mono)' }}>{weights[i].toFixed(3)}</td>
                <td style={{ fontFamily: 'var(--font-mono)' }}>{e.v}</td>
                <td style={{ fontFamily: 'var(--font-mono)' }}>{(weights[i] * e.v).toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="stats-row">
        <Stat k="output Σ a·v" v={out.toFixed(2)} color="var(--accent)" />
        <Stat k="best match" v={ENTRIES[top].name} />
        <Stat k="effective # entries (2^H)" v={(2 ** ent).toFixed(2)} />
      </div>
      <p className="widget-caption">
        Set the length to 0: every score is 0, every weight is ¼ and the output is the plain mean, 3.5 legs. Point the
        query at “spider” and lengthen it: the output approaches 8.
      </p>
    </Widget>
  );
}
