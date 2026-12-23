import { useMemo, useState } from 'react';
import { Route, Scale } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';

/** Small deterministic PRNG so every visit shows the same numbers. */
function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(r: () => number) {
  const u = Math.max(r(), 1e-12);
  const v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Indices of the k largest entries of `s` (ties broken by index). */
export function topK(s: number[], k: number) {
  return s
    .map((_, i) => i)
    .sort((a, b) => s[b] - s[a] || a - b)
    .slice(0, k);
}

export type GateMode = 'softmax-topk' | 'topk-softmax' | 'sigmoid';

/** Gate weights for one token: returns a weight per expert (0 for experts not selected). */
export function gateWeights(logits: number[], k: number, mode: GateMode) {
  const sel = topK(logits, k);
  const w = new Array(logits.length).fill(0) as number[];
  if (mode === 'softmax-topk') {
    const m = Math.max(...logits);
    const e = logits.map((v) => Math.exp(v - m));
    const tot = e.reduce((a, b) => a + b, 0);
    sel.forEach((i) => (w[i] = e[i] / tot));
  } else if (mode === 'topk-softmax') {
    const m = Math.max(...sel.map((i) => logits[i]));
    const tot = sel.reduce((a, i) => a + Math.exp(logits[i] - m), 0);
    sel.forEach((i) => (w[i] = Math.exp(logits[i] - m) / tot));
  } else {
    const sg = (x: number) => 1 / (1 + Math.exp(-x));
    const tot = sel.reduce((a, i) => a + sg(logits[i]), 0);
    sel.forEach((i) => (w[i] = sg(logits[i]) / tot));
  }
  return { sel, w };
}

/** Illustrative router logits of four tokens over 8 experts (made up, but shaped like real routers). */
const EXAMPLES: { tok: string; ctx: string; logits: number[] }[] = [
  { tok: ' def', ctx: 'Python code', logits: [2.9, -0.4, 0.3, 2.1, -1.2, 0.1, -0.8, 0.6] },
  { tok: ' Paris', ctx: 'a travel blog', logits: [-0.6, 1.7, 0.2, -1.0, 2.4, 1.9, -0.3, 0.0] },
  { tok: ' the', ctx: 'anywhere', logits: [0.4, 0.6, 0.5, 0.3, 0.7, 0.2, 0.5, 0.4] },
  { tok: ' 7', ctx: 'an arithmetic problem', logits: [0.2, -0.9, 3.4, 0.4, -0.5, -1.1, 1.1, 0.3] },
];

const COLORS = ['var(--c1)', 'var(--c2)', 'var(--c3)', 'var(--c4)', 'var(--c5)', 'var(--accent)', 'var(--c1)', 'var(--c2)'];

/** One token, eight experts: the router's scores, the top-k pick and the resulting gate weights. */
export function MoeTopKWidget() {
  const [ex, setEx] = useState('0');
  const [k, setK] = useState(2);
  const [mode, setMode] = useState<GateMode>('topk-softmax');
  const { tok, ctx, logits } = EXAMPLES[Number(ex)];
  const { sel, w } = useMemo(() => gateWeights(logits, k, mode), [logits, k, mode]);
  const sum = w.reduce((a, b) => a + b, 0);
  const lo = -1.5;
  const hi = 3.5;
  const pos = (v: number) => `${(((v - lo) / (hi - lo)) * 100).toFixed(1)}%`;

  return (
    <Widget
      title="Router for one token: scores → top-k → gate weights"
      icon={<Route />}
      help={
        <>
          <p>
            The router is one linear layer: it turns the token’s hidden vector into one score (logit) per expert. The
            numbers here are illustrative, for a toy layer with 8 experts.
          </p>
          <p>
            The <b>top-k</b> experts with the highest scores are selected and run; all others are skipped entirely. Their
            outputs are mixed with the <b>gate weights</b> shown on the right. Three popular ways to compute those
            weights:
          </p>
          <ul>
            <li>
              <b>top-k → softmax</b> (Mixtral): softmax over only the selected scores, so the weights sum to 1.
            </li>
            <li>
              <b>softmax → top-k</b> (Switch Transformer, GShard, DeepSeek-V2): softmax over all experts, then keep the
              selected probabilities as they are; they sum to less than 1.
            </li>
            <li>
              <b>sigmoid, normalised</b> (DeepSeek-V3, Mistral 5’s <code>NORMALIZED_SIGMOID</code>): an independent
              sigmoid per expert, then divide by the sum over the selected ones.
            </li>
          </ul>
          <p>Notice how a function word like “the” gets an almost flat score profile: the router is unsure, and the weights are spread out.</p>
        </>
      }
    >
      <Segmented
        value={ex}
        onChange={setEx}
        options={EXAMPLES.map((e, i) => ({ value: String(i), label: <span style={{ whiteSpace: 'pre' }}>{e.tok.replace(' ', '·')}</span> }))}
      />
      <div style={{ fontSize: 13, color: 'var(--muted)', margin: '8px 0' }}>
        token <code>{tok.trim()}</code> in {ctx}
      </div>
      <div style={{ display: 'grid', gap: 5 }}>
        {logits.map((v, i) => {
          const on = sel.includes(i);
          return (
            <div key={i} style={{ display: 'grid', gridTemplateColumns: '30px 1fr 52px', alignItems: 'center', gap: 6 }}>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, opacity: on ? 1 : 0.5 }}>E{i}</span>
              <div
                style={{
                  position: 'relative',
                  height: 18,
                  background: 'var(--surface-2)',
                  border: '1px solid var(--border)',
                  borderRadius: 5,
                  overflow: 'hidden',
                }}
              >
                <div style={{ position: 'absolute', top: 0, bottom: 0, left: pos(0), borderLeft: '1px dashed var(--muted)' }} />
                <div
                  style={{
                    position: 'absolute',
                    top: 3,
                    bottom: 3,
                    left: pos(Math.min(0, v)),
                    width: `${((Math.abs(v) / (hi - lo)) * 100).toFixed(1)}%`,
                    background: on ? COLORS[i] : 'var(--muted)',
                    opacity: on ? 1 : 0.35,
                    borderRadius: 3,
                    transition: 'all .3s',
                  }}
                />
              </div>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, textAlign: 'right', fontWeight: on ? 700 : 400, opacity: on ? 1 : 0.45 }}>
                {on ? w[i].toFixed(3) : v.toFixed(1)}
              </span>
            </div>
          );
        })}
      </div>
      <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 6 }}>
        bars = router scores (logits); right column = gate weight if selected, else the raw score (greyed out)
      </div>
      <div className="widget-controls">
        <Slider label="experts per token (top-k)" value={k} min={1} max={8} onChange={setK} />
      </div>
      <Segmented
        value={mode}
        onChange={setMode}
        options={[
          { value: 'topk-softmax', label: 'top-k → softmax' },
          { value: 'softmax-topk', label: 'softmax → top-k' },
          { value: 'sigmoid', label: 'sigmoid, norm.' },
        ]}
      />
      <div className="stats-row">
        <Stat k="experts run" v={`${k} of 8`} />
        <Stat k="FFN compute vs dense-8" v={`${((k / 8) * 100).toFixed(0)}%`} />
        <Stat k="sum of gate weights" v={sum.toFixed(3)} />
      </div>
    </Widget>
  );
}

const N_TOK = 256;
const TOPIC_P = [0.4, 0.3, 0.2, 0.1];

/** A batch of router logits (N_TOK × E): noise + a per-expert popularity skew + a topic preference. */
function makeBatch(E: number, seed: number) {
  const r = mulberry32(seed);
  const out: number[][] = [];
  for (let t = 0; t < N_TOK; t++) {
    const u = r();
    let topic = 0;
    for (let c = 0, acc = 0; c < TOPIC_P.length; c++) {
      acc += TOPIC_P[c];
      if (u < acc) {
        topic = c;
        break;
      }
    }
    out.push(Array.from({ length: E }, (_, i) => 0.8 * gaussian(r) + 1.0 * (1 - (2 * i) / (E - 1)) + (i % 4 === topic ? 1.0 : 0)));
  }
  return out;
}

function loads(batch: number[][], bias: number[], k: number) {
  const L = new Array(bias.length).fill(0) as number[];
  for (const s of batch) for (const i of topK(s.map((v, j) => v + bias[j]), k)) L[i]++;
  return L;
}

const GAMMA = 0.02;

/** Simulate aux-loss-free balancing: after each batch, nudge each expert's selection bias toward the mean load. */
export function simulateBias(E: number, k: number, steps: number) {
  const train = Array.from({ length: 6 }, (_, b) => makeBatch(E, 1000 + 17 * b + E));
  const bias = new Array(E).fill(0) as number[];
  for (let s = 0; s < steps; s++) {
    const L = loads(train[s % train.length], bias, k);
    const mean = (N_TOK * k) / E;
    for (let i = 0; i < E; i++) bias[i] += GAMMA * Math.sign(mean - L[i]);
  }
  const evalLoads = loads(makeBatch(E, 4242 + E), bias, k);
  return { bias, evalLoads };
}

/** Expert load on a held-out batch, with and without the learned selection biases. */
export function MoeBalanceWidget() {
  const [E, setE] = useState('16');
  const [k, setK] = useState(2);
  const [steps, setSteps] = useState(0);
  const [cf, setCf] = useState(1.25);
  const nE = Number(E);
  const { bias, evalLoads } = useMemo(() => simulateBias(nE, k, steps), [nE, k, steps]);
  const ideal = (N_TOK * k) / nE;
  const cap = Math.ceil(cf * ideal);
  const maxL = Math.max(...evalLoads);
  const dropped = evalLoads.reduce((a, l) => a + Math.max(0, l - cap), 0);
  const idle = evalLoads.filter((l) => l === 0).length;
  const top = Math.max(maxL, cap, ideal * 2.2);
  const H = 150;

  return (
    <Widget
      title="Load balancing: one router, many experts"
      icon={<Scale />}
      help={
        <>
          <p>
            A batch of 256 tokens is routed to {nE} experts, each token to its top-{k}. The bars count how many token
            slots each expert receives. The router logits are synthetic: random noise, a built-in preference for
            low-numbered experts (the kind of drift that happens early in training) and four “topics” of different
            frequency, each liking a quarter of the experts.
          </p>
          <p>
            The dashed line is the perfectly balanced load <i>N·k/E</i>; the red line is the <b>capacity</b> per expert,
            capacity factor × balanced load. Slots above capacity would be <b>dropped</b> in a capacity-limited
            implementation (the token skips that expert and rides the residual connection).
          </p>
          <p>
            The <b>bias-update steps</b> slider runs DeepSeek-V3-style auxiliary-loss-free balancing on 6 training
            batches: after each batch, every overloaded expert’s selection bias goes down by γ = {GAMMA} and every
            underloaded expert’s goes up. The bias only affects <i>which</i> experts are chosen, never the gate weights.
            The bars are measured on a separate held-out batch.
          </p>
        </>
      }
    >
      <svg viewBox={`0 0 320 ${H + 18}`} width="100%" role="img" aria-label="expert loads">
        {evalLoads.map((l, i) => {
          const bw = 320 / nE;
          const h = (l / top) * H;
          const over = l > cap;
          return (
            <g key={i}>
              <rect
                x={i * bw + bw * 0.12}
                y={H - h}
                width={bw * 0.76}
                height={h}
                rx={2}
                fill={over ? 'var(--c3)' : 'var(--c2)'}
                style={{ transition: 'all .3s' }}
              />
              {nE <= 16 && (
                <text x={i * bw + bw / 2} y={H + 13} fontSize={9} textAnchor="middle" fill="var(--muted)">
                  {i}
                </text>
              )}
            </g>
          );
        })}
        <line x1={0} x2={320} y1={H - (ideal / top) * H} y2={H - (ideal / top) * H} stroke="var(--text)" strokeDasharray="4 3" strokeWidth={1} />
        <line x1={0} x2={320} y1={H - (cap / top) * H} y2={H - (cap / top) * H} stroke="var(--c3)" strokeWidth={1.2} />
        <line x1={0} x2={320} y1={H} y2={H} stroke="var(--border)" />
      </svg>
      <div style={{ fontSize: 12, color: 'var(--muted)' }}>
        dashed = balanced load ({ideal.toFixed(0)} slots) · red = capacity ({cap}) · pink bars overflow
      </div>
      <Segmented
        value={E}
        onChange={setE}
        options={[
          { value: '8', label: '8 experts' },
          { value: '16', label: '16 experts' },
          { value: '32', label: '32 experts' },
        ]}
      />
      <div className="widget-controls">
        <Slider label="experts per token (top-k)" value={k} min={1} max={4} onChange={setK} />
        <Slider label="bias-update steps" value={steps} min={0} max={200} step={5} onChange={setSteps} format={(v) => (v === 0 ? 'off' : String(v))} />
        <Slider label="capacity factor" value={cf} min={1} max={2} step={0.05} onChange={setCf} format={(v) => v.toFixed(2)} />
      </div>
      <div className="stats-row">
        <Stat k="busiest / balanced" v={`${(maxL / ideal).toFixed(2)}×`} />
        <Stat k="dropped slots" v={`${dropped} (${((dropped / (N_TOK * k)) * 100).toFixed(1)}%)`} />
        <Stat k="idle experts" v={idle} />
        <Stat k="bias range" v={`${Math.min(...bias).toFixed(2)} … ${Math.max(...bias).toFixed(2)}`} />
      </div>
    </Widget>
  );
}
