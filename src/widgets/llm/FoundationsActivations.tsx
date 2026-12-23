import { useMemo, useState } from 'react';
import { Activity, Spline } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';
import { Plot } from '../../components/charts/Plot';

/* ------------------------------------------------------------ activations */

type Act = 'relu' | 'gelu' | 'silu' | 'tanh' | 'sigmoid';

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const ACTS: Record<Act, { f: (x: number) => number; tex: string; note: string }> = {
  relu: {
    f: (x) => Math.max(0, x),
    tex: '\\max(0, x)',
    note: 'Gradient is exactly 1 for x > 0 and exactly 0 for x < 0: cheap, no saturation on the positive side, but a unit stuck in the negative region gets no gradient ("dead ReLU").',
  },
  gelu: {
    f: (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3))),
    tex: 'x\\,\\Phi(x)',
    note: 'A smooth ReLU: x scaled by the probability Φ(x) that a standard normal is below x. Used in GPT-2, BERT and many encoders. Note the small negative dip around x ≈ −0.75.',
  },
  silu: {
    f: (x) => x * sigmoid(x),
    tex: 'x\\,\\sigma(x)',
    note: 'SiLU / Swish: x gated by its own sigmoid. It is the non-linearity inside SwiGLU, the feed-forward layer of Llama, Qwen, Mistral and almost every 2024–2026 LLM.',
  },
  tanh: {
    f: (x) => Math.tanh(x),
    tex: '\\tanh(x)',
    note: 'Squashes to (−1, 1). Saturates on both sides: for |x| > 3 the gradient is below 0.01, which is why deep tanh networks and RNNs suffered from vanishing gradients.',
  },
  sigmoid: {
    f: sigmoid,
    tex: '\\sigma(x) = 1/(1+e^{-x})',
    note: 'Squashes to (0, 1) — great as a gate or a probability, poor as a hidden activation: its gradient is at most 0.25 and vanishes on both sides.',
  },
};

export function FoundationsActivationsWidget() {
  const [act, setAct] = useState<Act>('relu');
  const { f, tex, note } = ACTS[act];
  const pts = useMemo(() => {
    const a: [number, number][] = [];
    const d: [number, number][] = [];
    for (let i = 0; i <= 320; i++) {
      const x = -4 + (8 * i) / 320;
      a.push([x, f(x)]);
      const h = 1e-4;
      d.push([x, (f(x + h) - f(x - h)) / (2 * h)]);
    }
    return { a, d };
  }, [f]);
  return (
    <Widget
      title="Activation functions and their gradients"
      icon={<Activity />}
      help={
        <>
          <p>
            The solid curve is the activation <M>{'\\phi(x)'}</M>; the dashed curve is its derivative{' '}
            <M>{"\\phi'(x)"}</M>. During backpropagation every gradient flowing through a unit is multiplied by{' '}
            <M>{"\\phi'(x)"}</M>, so where the dashed curve is near zero, learning stalls.
          </p>
          <p>
            Modern LLMs use smooth, ReLU-like functions (GELU, SiLU) because they keep a gradient near 1 for positive
            inputs while being differentiable everywhere.
          </p>
        </>
      }
    >
      <Segmented
        value={act}
        onChange={setAct}
        options={[
          { value: 'relu', label: 'ReLU' },
          { value: 'gelu', label: 'GELU' },
          { value: 'silu', label: 'SiLU' },
          { value: 'tanh', label: 'tanh' },
          { value: 'sigmoid', label: 'sigmoid' },
        ]}
      />
      <Plot x={[-4, 4]} y={[-1.5, 4]} height={240} xLabel="input x">
        {(s) => (
          <>
            <line x1={s.sx(-4)} x2={s.sx(4)} y1={s.sy(0)} y2={s.sy(0)} stroke="var(--border-strong)" />
            <line x1={s.sx(0)} x2={s.sx(0)} y1={s.sy(-1.5)} y2={s.sy(4)} stroke="var(--border-strong)" />
            <path d={s.line(pts.a)} fill="none" stroke="var(--accent)" strokeWidth={2.5} />
            <path d={s.line(pts.d)} fill="none" stroke="var(--good)" strokeWidth={2} strokeDasharray="6 4" />
          </>
        )}
      </Plot>
      <div className="legend">
        <span>
          <i style={{ background: 'var(--accent)' }} /> <M>{`\\phi(x) = ${tex}`}</M>
        </span>
        <span>
          <i style={{ background: 'var(--good)' }} /> derivative
        </span>
      </div>
      <div className="stats-row">
        <Stat k="φ(−3)" v={f(-3).toFixed(3)} />
        <Stat k="φ(3)" v={f(3).toFixed(3)} />
        <Stat k="φ′(3)" v={((f(3 + 1e-4) - f(3 - 1e-4)) / 2e-4).toFixed(3)} color="var(--good)" />
      </div>
      <p className="widget-caption">{note}</p>
    </Widget>
  );
}

/* ------------------------------------------------- universal approximation */

const target = (x: number) => Math.sin(2 * x) + 0.3 * x;

/** Approximate a curve with a sum of n ReLUs: g(x) = b + Σ w_k ReLU(x − t_k). */
export function FoundationsReluFitWidget() {
  const [n, setN] = useState(4);
  const { knots, approx, truth, maxErr, terms } = useMemo(() => {
    const lo = -3;
    const hi = 3;
    const t = Array.from({ length: n + 1 }, (_, k) => lo + ((hi - lo) * k) / n);
    const slopes = t.slice(0, -1).map((a, k) => (target(t[k + 1]) - target(a)) / (t[k + 1] - a));
    const w = slopes.map((s, k) => (k === 0 ? s : s - slopes[k - 1]));
    const b = target(lo);
    const g = (x: number) => b + w.reduce((acc, wk, k) => acc + wk * Math.max(0, x - t[k]), 0);
    const ap: [number, number][] = [];
    const tr: [number, number][] = [];
    let me = 0;
    for (let i = 0; i <= 400; i++) {
      const x = lo + ((hi - lo) * i) / 400;
      const y = g(x);
      ap.push([x, y]);
      tr.push([x, target(x)]);
      me = Math.max(me, Math.abs(y - target(x)));
    }
    return { knots: t.map((x) => [x, target(x)] as [number, number]), approx: ap, truth: tr, maxErr: me, terms: w.length };
  }, [n]);
  return (
    <Widget
      title="A sum of ReLUs can draw any curve"
      icon={<Spline />}
      help={
        <>
          <p>
            One hidden layer of <M>n</M> ReLU units computes <M>{'g(x) = b + \\sum_{k=1}^{n} w_k\\,\\mathrm{ReLU}(x - t_k)'}</M>
            . Each unit is a “hinge” that switches on at <M>{'x = t_k'}</M> and adds slope <M>{'w_k'}</M> from there on.
          </p>
          <p>
            Here the hinges are placed evenly and the weights are chosen so the slope of each segment matches the
            target curve between two knots — a piecewise-linear interpolation. Training by gradient descent finds hinge
            positions and weights automatically (and usually better ones).
          </p>
          <p>
            The maximum error shrinks roughly like <M>{'1/n^2'}</M> for a smooth target: more units, finer pieces. This
            is the intuition behind the universal approximation theorem.
          </p>
        </>
      }
    >
      <Plot x={[-3, 3]} y={[-2.2, 2.2]} height={240} xLabel="x">
        {(s) => (
          <>
            <path d={s.line(truth)} fill="none" stroke="var(--muted)" strokeWidth={2} strokeDasharray="5 4" />
            <path d={s.line(approx)} fill="none" stroke="var(--accent)" strokeWidth={2.5} />
            {knots.map(([x, y], i) => (
              <circle key={i} cx={s.sx(x)} cy={s.sy(y)} r={3.5} fill="var(--accent)" />
            ))}
          </>
        )}
      </Plot>
      <div className="legend">
        <span>
          <i style={{ background: 'var(--muted)' }} /> target sin(2x) + 0.3x
        </span>
        <span>
          <i style={{ background: 'var(--accent)' }} /> network output
        </span>
      </div>
      <div className="widget-controls">
        <Slider label="hidden ReLU units n" value={n} min={1} max={40} onChange={setN} />
      </div>
      <div className="stats-row">
        <Stat k="ReLU units" v={terms} color="var(--accent)" />
        <Stat k="parameters (w, t, b)" v={2 * terms + 1} />
        <Stat k="max |error|" v={maxErr.toFixed(3)} />
      </div>
      <p className="widget-caption">
        Without the ReLU the sum would collapse to a single straight line, no matter how many units you add. The
        non-linearity is what lets width buy accuracy.
      </p>
    </Widget>
  );
}
