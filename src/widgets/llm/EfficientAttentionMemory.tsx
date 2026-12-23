import { useMemo, useState } from 'react';
import { BrainCircuit } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';

type Rule = 'add' | 'decay' | 'delta';

/** Small deterministic PRNG (mulberry32). */
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(r: () => number) {
  const u = Math.max(r(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}

const D = 16; // key and value dimension

/**
 * Write `n` key/value pairs (unit-norm random keys) into a D×D state with the chosen rule, then read every
 * key back. Returns the relative recall error per pair (index 0 = oldest).
 */
export function simulateMemory(rule: Rule, n: number, beta: number, alpha: number, seed = 7) {
  const r = rng(seed);
  const keys: number[][] = [];
  const vals: number[][] = [];
  for (let i = 0; i < n; i++) {
    const k = Array.from({ length: D }, () => gauss(r));
    const norm = Math.hypot(...k);
    keys.push(k.map((x) => x / norm));
    vals.push(Array.from({ length: D }, () => gauss(r)));
  }
  const S = Array.from({ length: D }, () => new Array<number>(D).fill(0)); // S[v][k]
  const read = (k: number[]) => S.map((row) => row.reduce((a, x, j) => a + x * k[j], 0));
  for (let i = 0; i < n; i++) {
    const k = keys[i];
    const v = vals[i];
    if (rule !== 'add') for (const row of S) for (let j = 0; j < D; j++) row[j] *= alpha;
    let target = v;
    let b = 1;
    if (rule === 'delta') {
      const cur = read(k);
      target = v.map((x, a) => x - cur[a]);
      b = beta;
    }
    for (let a = 0; a < D; a++) for (let j = 0; j < D; j++) S[a][j] += b * target[a] * k[j];
  }
  return keys.map((k, i) => {
    const out = read(k);
    const err = Math.hypot(...out.map((x, a) => x - vals[i][a]));
    return err / Math.hypot(...vals[i]);
  });
}

export function EfficientAttentionMemoryWidget() {
  const [rule, setRule] = useState<Rule>('delta');
  const [n, setN] = useState(24);
  const [beta, setBeta] = useState(1);
  const [alpha, setAlpha] = useState(0.95);
  const errs = useMemo(() => simulateMemory(rule, n, beta, alpha), [rule, n, beta, alpha]);
  const last8 = errs.slice(-8);
  const mean = (xs: number[]) => xs.reduce((a, x) => a + x, 0) / Math.max(1, xs.length);
  const W = 320;
  const Hh = 120;
  const maxE = 2;
  const bw = W / n;

  return (
    <Widget
      title="A 16×16 memory: how well can it recall?"
      icon={<BrainCircuit />}
      help={
        <>
          <p>
            A state matrix <i>S</i> (16 × 16, the size of a tiny linear-attention head) is fed <i>n</i> random
            key→value pairs, one per “token”. Afterwards every key is used as a query and we measure how far{' '}
            <i>S k</i> is from the value that was stored with it (relative error: 0 = perfect, ≈1 = nothing recalled).
          </p>
          <p>
            <b>Additive</b>: <i>S += v kᵀ</i> (plain linear attention). <b>Decay</b>: <i>S = αS + v kᵀ</i> (gated
            linear attention, Mamba-2 style). <b>Delta</b>: <i>S = αS + β (v − αS k) kᵀ</i> (Gated DeltaNet).
          </p>
          <p>
            The bars show the error per pair, oldest on the left. With 16 dimensions, at most 16 pairs can be stored
            exactly; watch what each rule does beyond that.
          </p>
        </>
      }
    >
      <Segmented
        value={rule}
        onChange={setRule}
        options={[
          { value: 'add', label: 'Additive' },
          { value: 'decay', label: 'Decay' },
          { value: 'delta', label: 'Delta rule' },
        ]}
      />
      <svg viewBox={`0 0 ${W} ${Hh + 16}`} style={{ width: '100%', height: 'auto', margin: '12px 0' }} role="img" aria-label="Recall error per stored pair">
        <line x1={0} x2={W} y1={Hh - Hh / maxE} y2={Hh - Hh / maxE} stroke="var(--border-strong)" strokeDasharray="3 3" />
        <text x={W - 2} y={Hh - Hh / maxE - 3} fontSize={9} textAnchor="end" fill="var(--muted)">
          error 1 = nothing recalled
        </text>
        {errs.map((e, i) => {
          const h = (Math.min(e, maxE) / maxE) * Hh;
          return <rect key={i} x={i * bw + 0.5} y={Hh - h} width={Math.max(1, bw - 1)} height={h} rx={1} fill={e < 0.3 ? 'var(--c2)' : 'var(--c1)'} />;
        })}
        <text x={0} y={Hh + 12} fontSize={9} fill="var(--muted)">
          oldest pair
        </text>
        <text x={W} y={Hh + 12} fontSize={9} textAnchor="end" fill="var(--muted)">
          newest pair
        </text>
      </svg>
      <div className="widget-controls">
        <Slider label="pairs written n" value={n} min={2} max={64} onChange={setN} />
        {rule !== 'add' && <Slider label="decay α" value={alpha} min={0.5} max={1} step={0.01} onChange={setAlpha} format={(v) => v.toFixed(2)} />}
        {rule === 'delta' && <Slider label="write strength β" value={beta} min={0.1} max={1} step={0.05} onChange={setBeta} format={(v) => v.toFixed(2)} />}
      </div>
      <div className="stats-row">
        <Stat k="mean error, all pairs" v={mean(errs).toFixed(2)} color="var(--c1)" />
        <Stat k="mean error, newest 8" v={mean(last8).toFixed(2)} color="var(--c2)" />
        <Stat k="state size" v={`${D * D} numbers`} />
      </div>
      <p className="widget-caption">
        Additive memory blurs everything once n passes 16. Decay sacrifices old pairs to keep new ones readable. The
        delta rule with β = 1 stores the newest pair exactly every time and overwrites old content selectively.
      </p>
    </Widget>
  );
}
