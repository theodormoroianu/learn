import { useMemo, useState, type PointerEvent as RPointerEvent } from 'react';
import { Crosshair } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Slider, Stat } from '../../components/ui/Controls';
import { Plot, type Scales } from '../../components/charts/Plot';

/** A tiny tied vocabulary: each word's 2-D vector is both its input embedding and its output (unembedding) column. */
const VOCAB: { w: string; v: [number, number]; group: number }[] = [
  { w: 'cat', v: [2.0, 1.3], group: 0 },
  { w: 'dog', v: [1.6, 1.8], group: 0 },
  { w: 'kitten', v: [2.3, 0.8], group: 0 },
  { w: 'puppy', v: [1.3, 2.1], group: 0 },
  { w: 'car', v: [-2.0, 0.7], group: 1 },
  { w: 'bus', v: [-1.7, 1.3], group: 1 },
  { w: 'truck', v: [-2.2, 0.1], group: 1 },
  { w: 'red', v: [0.6, -2.0], group: 2 },
  { w: 'blue', v: [-0.4, -2.1], group: 2 },
  { w: 'green', v: [0.1, -1.7], group: 2 },
  { w: 'the', v: [0.3, 0.2], group: 3 },
];
const COLORS = ['var(--c1)', 'var(--c2)', 'var(--c3)', 'var(--muted)'];

const fmt = (x: number) => x.toFixed(2).replace('-', '−');

/** Plot margins used by <Plot> when no axis labels are given. */
const ML = 40;
const MT = 12;

export function LanguageModelingUnembedWidget() {
  const [h, setH] = useState<[number, number]>([1.1, 0.7]);
  const [scale, setScale] = useState(1);
  const [drag, setDrag] = useState(false);

  const hs: [number, number] = [h[0] * scale, h[1] * scale];
  const { logits, probs } = useMemo(() => {
    const z = VOCAB.map(({ v }) => hs[0] * v[0] + hs[1] * v[1]);
    const m = Math.max(...z);
    const e = z.map((x) => Math.exp(x - m));
    const s = e.reduce((a, b) => a + b, 0);
    return { logits: z, probs: e.map((x) => x / s) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hs[0], hs[1]]);
  const order = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a]);
  const top = order.slice(0, 5);
  const entropy = -probs.reduce((a, p) => (p > 0 ? a + p * Math.log2(p) : a), 0);

  const place = (e: RPointerEvent<SVGSVGElement>, s: Scales) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.max(-3, Math.min(3, s.ix(e.clientX - r.left - ML)));
    const y = Math.max(-3, Math.min(3, s.iy(e.clientY - r.top - MT)));
    setH([Math.round(x * 100) / 100, Math.round(y * 100) / 100]);
  };

  return (
    <Widget
      title="Unembedding: a hidden state scores every token"
      icon={<Crosshair />}
      help={
        <>
          <p>
            Each dot is a token’s 2-D embedding vector. The arrow is the final hidden state <M>h</M> that the
            transformer produced at some position. Tap or drag on the plot to move it.
          </p>
          <p>
            The logit of token <M>i</M> is the dot product <M>{'z_i = h \\cdot u_i'}</M> with that token’s output
            vector <M>{'u_i'}</M>. Here the embeddings are <strong>tied</strong>: the same vectors are used for input and
            output, as in GPT-2 or Gemma. Softmax turns the logits into next-token probabilities.
          </p>
          <ul>
            <li>Point the arrow at a cluster and that cluster’s words share the probability.</li>
            <li>
              The <em>length</em> of <M>h</M> acts like an inverse temperature: a longer arrow multiplies every logit, so
              the distribution gets sharper without changing the ranking.
            </li>
            <li>
              A word with a longer vector (e.g. <i>kitten</i> vs <i>cat</i>) can win along its direction even if it is
              not exactly aligned — dot products reward both angle and length.
            </li>
          </ul>
          <p>Real models do the same thing in 2,000–16,000 dimensions with 32k–260k tokens.</p>
        </>
      }
    >
      <div style={{ touchAction: 'none' }}>
        <Plot
          x={[-3, 3]}
          y={[-3, 3]}
          height={280}
          xTicks={[-3, -2, -1, 0, 1, 2, 3]}
          yTicks={[-3, -2, -1, 0, 1, 2, 3]}
          onPointerDown={(e, s) => {
            setDrag(true);
            place(e, s);
          }}
          onPointerMove={(e, s) => drag && e.buttons > 0 && place(e, s)}
          onPointerUp={() => setDrag(false)}
        >
          {(s) => (
            <g>
              <line x1={s.sx(-3)} x2={s.sx(3)} y1={s.sy(0)} y2={s.sy(0)} stroke="var(--border-strong)" />
              <line x1={s.sx(0)} x2={s.sx(0)} y1={s.sy(-3)} y2={s.sy(3)} stroke="var(--border-strong)" />
              {VOCAB.map(({ w, v, group }, i) => {
                const strong = top[0] === i;
                return (
                  <g key={w}>
                    <circle
                      cx={s.sx(v[0])}
                      cy={s.sy(v[1])}
                      r={3 + 9 * Math.sqrt(probs[i])}
                      fill={COLORS[group]}
                      fillOpacity={0.35 + 0.6 * probs[i]}
                      stroke={strong ? 'var(--text)' : 'none'}
                    />
                    <text
                      x={s.sx(v[0]) + 9}
                      y={s.sy(v[1]) + 4}
                      style={{ fontSize: 11.5, fontFamily: 'var(--font-mono)', fontWeight: strong ? 700 : 400 }}
                      fill="var(--text)"
                    >
                      {w}
                    </text>
                  </g>
                );
              })}
              <line
                x1={s.sx(0)}
                y1={s.sy(0)}
                x2={s.sx(h[0])}
                y2={s.sy(h[1])}
                stroke="var(--accent)"
                strokeWidth={2.5}
              />
              <circle cx={s.sx(h[0])} cy={s.sy(h[1])} r={6} fill="var(--accent)" />
              <text x={s.sx(h[0]) + 8} y={s.sy(h[1]) - 8} fill="var(--accent)" style={{ fontSize: 12, fontWeight: 700 }}>
                h
              </text>
            </g>
          )}
        </Plot>
      </div>
      <div style={{ display: 'grid', gap: 6, marginTop: 10 }}>
        {top.map((i) => (
          <div key={VOCAB[i].w} style={{ display: 'grid', gridTemplateColumns: '58px 1fr 92px', alignItems: 'center', gap: 8 }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13 }}>{VOCAB[i].w}</span>
            <div style={{ height: 14, background: 'var(--surface-2)', borderRadius: 5, overflow: 'hidden', border: '1px solid var(--border)' }}>
              <div style={{ width: `${(probs[i] * 100).toFixed(2)}%`, height: '100%', background: COLORS[VOCAB[i].group] }} />
            </div>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, textAlign: 'right' }}>
              {(probs[i] * 100).toFixed(1)}% <span style={{ color: 'var(--muted)' }}>z={fmt(logits[i])}</span>
            </span>
          </div>
        ))}
      </div>
      <div className="widget-controls">
        <Slider label="scale the length of h" value={scale} min={0.2} max={3} step={0.05} onChange={setScale} format={(v) => `×${v.toFixed(2)}`} />
      </div>
      <div className="stats-row">
        <Stat k="h" v={`(${fmt(hs[0])}, ${fmt(hs[1])})`} color="var(--accent)" />
        <Stat k="‖h‖" v={Math.hypot(hs[0], hs[1]).toFixed(2)} />
        <Stat k="entropy" v={`${entropy.toFixed(2)} bits`} />
      </div>
      <p className="widget-caption">
        Point <M>h</M> between <i>cat</i> and <i>dog</i>, then stretch it with the slider: the animals take nearly all the
        probability while the ranking stays the same. Shrink it towards zero and all {VOCAB.length} words approach{' '}
        {(100 / VOCAB.length).toFixed(1)}% — maximum uncertainty.
      </p>
    </Widget>
  );
}
