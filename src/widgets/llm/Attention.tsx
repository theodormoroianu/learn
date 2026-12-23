import { useMemo, useState } from 'react';
import { Grid3x3, Route } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Slider, Stat, Switch } from '../../components/ui/Controls';
import { Plot } from '../../components/charts/Plot';
import { mulberry32, normal } from '../../lib/stats';

/* ------------------------------------------------------------------ helpers */

const NEG_INF = -Infinity;

function softmaxRow(xs: number[]): number[] {
  const m = Math.max(...xs);
  if (m === NEG_INF) return xs.map(() => 0);
  const e = xs.map((x) => (x === NEG_INF ? 0 : Math.exp(x - m)));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

function entropyBits(p: number[]) {
  return -p.reduce((a, v) => (v > 0 ? a + v * Math.log2(v) : a), 0);
}

const f2 = (x: number) => (x === NEG_INF ? '−∞' : x.toFixed(2).replace('-', '−'));
const fw = (w: number) => (w >= 0.995 ? '1' : w < 0.005 ? '0' : w.toFixed(2).slice(1));

/* --------------------------------------------------- widget 1: RNN vs attention */

/** How much of token t's signal survives d recurrent steps, versus one attention hop. */
export function AttentionRnnWidget() {
  const [rho, setRho] = useState(0.9);
  const [n, setN] = useState(100);
  const curve = useMemo(() => {
    const pts: [number, number][] = [];
    for (let d = 0; d <= n; d++) pts.push([d, Math.min(1e4, Math.max(1e-8, rho ** d))]);
    return pts;
  }, [rho, n]);
  const end = rho ** n;
  const fmtSci = (x: number) => (x >= 1e4 ? '> 10⁴' : x < 1e-6 ? x.toExponential(0) : x < 0.01 ? x.toExponential(1) : x.toFixed(3));
  return (
    <Widget
      title="Signal through a recurrent chain vs one attention hop"
      icon={<Route />}
      help={
        <>
          <p>
            Take the simplest recurrent network, <M>{'h_t = \\rho\\, h_{t-1} + x_t'}</M>. The influence of an input{' '}
            <M>{'x_{T-d}'}</M> on the final state <M>{'h_T'}</M> is <M>{'\\partial h_T / \\partial x_{T-d} = \\rho^{d}'}</M>
            : it is multiplied by the same factor at every step. The purple curve plots that factor against the distance{' '}
            <i>d</i> (log scale).
          </p>
          <p>
            In a real RNN, <M>{'\\rho'}</M> becomes a Jacobian matrix (weights times the derivative of tanh), and what
            matters is its typical size: below 1 the signal and its gradient <strong>vanish</strong>, above 1 they{' '}
            <strong>explode</strong>. LSTMs and gated units add an additive “highway” that keeps the factor near 1 for
            longer, but the information still has to fit through one fixed-size state.
          </p>
          <p>
            The green line is attention: every position can read every earlier position directly, so the path length is
            1 regardless of distance. How much it reads is decided by content (the attention weight), not by how far away
            the token is.
          </p>
        </>
      }
    >
      <Plot
        x={[0, n]}
        y={[1e-6, 1e3]}
        logY
        height={250}
        xLabel="distance d (tokens back)"
        yLabel="surviving signal"
      >
        {(s) => (
          <>
            <path d={s.line(curve)} fill="none" stroke="var(--accent)" strokeWidth={2.5} />
            <path
              d={s.line([
                [0, 1],
                [n, 1],
              ])}
              fill="none"
              stroke="var(--good)"
              strokeWidth={2.5}
              strokeDasharray="6 4"
            />
            <text x={s.sx(n) - 6} y={s.sy(1) - 7} textAnchor="end" style={{ fill: 'var(--good)', fontWeight: 600 }}>
              attention: 1 hop
            </text>
          </>
        )}
      </Plot>
      <div className="widget-controls">
        <Slider label={<>per-step factor ρ</>} value={rho} min={0.5} max={1.1} step={0.01} onChange={setRho} format={(v) => v.toFixed(2)} />
        <Slider label="sequence length n" value={n} min={10} max={500} step={10} onChange={setN} />
      </div>
      <div className="stats-row">
        <Stat k="RNN: signal from token 1" v={fmtSci(end)} color="var(--accent)" />
        <Stat k="RNN sequential steps" v={n} />
        <Stat k="attention sequential steps" v={1} color="var(--good)" />
        <Stat k="attention scores (n²)" v={(n * n).toLocaleString()} />
      </div>
      <p className="widget-caption">
        Even a factor of 0.95 per step leaves {f2(100 * 0.95 ** 100)}% of the signal after 100 tokens. Attention trades
        the chain for a quadratic number of direct comparisons, all computable in parallel.
      </p>
    </Widget>
  );
}

/* ------------------------------------------------------- shared heatmap pieces */

function QueryPicker({ tokens, sel, onSel, disabled }: { tokens: string[]; sel: number; onSel: (i: number) => void; disabled?: (i: number) => boolean }) {
  return (
    <div className="widget-row" role="group" aria-label="Choose the query token" style={{ marginTop: 0, gap: 6 }}>
      <span style={{ fontSize: 13, color: 'var(--muted)', fontWeight: 600 }}>query:</span>
      {tokens.map((t, i) => (
        <button
          key={i}
          type="button"
          className="btn btn-sm btn-outline"
          aria-pressed={i === sel}
          aria-label={`query token ${i + 1}: ${t}`}
          disabled={disabled?.(i)}
          onClick={() => onSel(i)}
          style={{
            padding: '2px 8px',
            minHeight: 0,
            height: 'auto',
            fontFamily: 'var(--font-mono)',
            fontSize: 12.5,
            ...(i === sel ? { background: 'var(--accent)', color: '#fff', borderColor: 'var(--accent)' } : {}),
          }}
        >
          {t}
        </button>
      ))}
    </div>
  );
}

function Heatmap({
  tokens,
  weights,
  masked,
  sel,
  onSel,
  label,
}: {
  tokens: string[];
  weights: number[][];
  masked: (i: number, j: number) => boolean;
  sel: number;
  onSel: (i: number) => void;
  label: string;
}) {
  const n = tokens.length;
  const W = 340;
  const L = 60;
  const T = 52;
  const c = (W - L - 22) / n;
  const H = T + n * c + 4;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', maxWidth: 520, height: 'auto', display: 'block', margin: '10px auto 0' }} role="img" aria-label={label}>
      <text x={2} y={12} style={{ fontSize: 9.5, fill: 'var(--muted)' }}>
        rows: queries
      </text>
      <text x={2} y={24} style={{ fontSize: 9.5, fill: 'var(--muted)' }}>
        cols: keys
      </text>
      {tokens.map((t, j) => {
        const x = L + j * c + c / 2;
        return (
          <text key={`c${j}`} x={x} y={T - 6} transform={`rotate(-45 ${x} ${T - 6})`} style={{ fontSize: 10, fill: 'var(--text-2)', fontFamily: 'var(--font-mono)' }}>
            {t}
          </text>
        );
      })}
      {tokens.map((t, i) => (
        <g key={`r${i}`} onClick={() => onSel(i)} style={{ cursor: 'pointer' }}>
          <rect x={0} y={T + i * c} width={L + n * c} height={c} fill="transparent" />
          <text
            x={L - 6}
            y={T + i * c + c / 2}
            dy="0.32em"
            textAnchor="end"
            style={{ fontSize: 10, fontFamily: 'var(--font-mono)', fill: i === sel ? 'var(--accent)' : 'var(--text-2)', fontWeight: i === sel ? 700 : 400 }}
          >
            {t}
          </text>
          {tokens.map((_, j) => {
            const m = masked(i, j);
            const w = weights[i][j];
            return (
              <g key={j}>
                <rect
                  x={L + j * c + 0.5}
                  y={T + i * c + 0.5}
                  width={c - 1}
                  height={c - 1}
                  rx={2}
                  fill={m ? 'var(--surface-3)' : 'var(--accent)'}
                  fillOpacity={m ? 0.7 : 0.05 + 0.95 * w}
                  style={{ transition: 'fill-opacity .25s' }}
                />
                {!m && c >= 22 && (
                  <text
                    x={L + j * c + c / 2}
                    y={T + i * c + c / 2}
                    dy="0.32em"
                    textAnchor="middle"
                    style={{ fontSize: 8.5, fontFamily: 'var(--font-mono)', fill: w > 0.5 ? '#fff' : 'var(--text-2)', pointerEvents: 'none' }}
                  >
                    {fw(w)}
                  </text>
                )}
              </g>
            );
          })}
        </g>
      ))}
      <rect x={L} y={T + sel * c} width={n * c} height={c} fill="none" stroke="var(--text)" strokeWidth={1.5} rx={3} pointerEvents="none" />
    </svg>
  );
}

function RowStats({ tokens, row }: { tokens: string[]; row: number[] }) {
  const top = row.indexOf(Math.max(...row));
  const h = entropyBits(row);
  return (
    <div className="stats-row">
      <Stat k="most attended key" v={`${tokens[top]} (${row[top].toFixed(2)})`} color="var(--accent)" />
      <Stat k="entropy" v={`${h.toFixed(2)} bits`} />
      <Stat k="effective # keys (2^H)" v={(2 ** h).toFixed(1)} />
    </div>
  );
}

/* ------------------------------------------- widget 2: interactive heatmap (l2) */

const SENT = ['the', 'cat', 'sat', 'on', 'the', 'mat', 'because', 'it', 'was', 'tired'];

/** Hand-made "already scaled" logits for SENT: what q_i·k_j/√d_k might look like in a trained head. */
const SENT_LOGITS: number[][] = (() => {
  const rel: Record<string, number> = {
    '1,0': 2,
    '2,1': 3,
    '3,2': 2,
    '4,3': 1.5,
    '5,3': 2.5,
    '5,4': 1.5,
    '6,2': 2,
    '6,5': 1,
    '7,1': 3.5,
    '7,5': 1.5,
    '8,7': 2.5,
    '8,1': 1.5,
    '9,1': 3,
    '9,7': 2,
    '9,8': 1,
  };
  const r = mulberry32(11);
  const n = SENT.length;
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (rel[`${i},${j}`] ?? 0) + (i === j ? 0.8 : 0) + normal(r, 0, 0.35))
  );
})();

const DK = 16;

export function AttentionHeatmapWidget() {
  const [sel, setSel] = useState(7);
  const [scaled, setScaled] = useState(true);
  const [temp, setTemp] = useState(1);
  const [causal, setCausal] = useState(false);
  const masked = (i: number, j: number) => causal && j > i;
  const weights = useMemo(
    () =>
      SENT_LOGITS.map((row, i) =>
        softmaxRow(row.map((l, j) => (causal && j > i ? NEG_INF : (scaled ? l : l * Math.sqrt(DK)) / temp)))
      ),
    [scaled, temp, causal]
  );
  return (
    <Widget
      title="Attention weights: pick a query, see where it looks"
      icon={<Grid3x3 />}
      help={
        <>
          <p>
            Each row is one <strong>query</strong> token; each column is a <strong>key</strong> token. Cell (i, j) is the
            weight <M>{'a_{ij}'}</M> that token i puts on token j. Every row is a softmax, so it sums to 1.
          </p>
          <p>
            The raw scores <M>{'q_i\\cdot k_j'}</M> are hand-made for illustration, as if from a head with{' '}
            <M>{'d_k = 16'}</M>: “it” matches “cat”, “sat” matches “cat”, “mat” matches “on”. Turn{' '}
            <b>÷√d_k</b> off and the scores are 4× larger: the softmax saturates and almost every row becomes one-hot.
            Temperature divides the scores further: high T flattens rows, low T sharpens them.
          </p>
          <p>
            <b>Causal mask</b> sets scores for future keys (j &gt; i) to −∞ before the softmax, which is what a
            language model must do (lesson 3).
          </p>
        </>
      }
    >
      <QueryPicker tokens={SENT} sel={sel} onSel={setSel} />
      <Heatmap tokens={SENT} weights={weights} masked={masked} sel={sel} onSel={setSel} label="Attention weight heatmap for the sentence" />
      <RowStats tokens={SENT} row={weights[sel]} />
      <div className="widget-controls">
        <Switch checked={scaled} onChange={setScaled} label={<>divide scores by √d_k = 4</>} />
        <Switch checked={causal} onChange={setCausal} label="causal mask" />
        <Slider label="temperature T" value={temp} min={0.25} max={4} step={0.05} onChange={setTemp} format={(v) => v.toFixed(2)} />
      </div>
      <p className="widget-caption">
        Illustrative scores, not from a real model. Watch the entropy: without the √d_k scaling the query “it” puts
        nearly all its weight on one key and the gradient to every other key all but disappears.
      </p>
    </Widget>
  );
}
