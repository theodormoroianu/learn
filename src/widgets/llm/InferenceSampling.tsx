import { useMemo, useState } from 'react';
import { Dices } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Slider, Stat } from '../../components/ui/Controls';

/** Illustrative next-token logits after the prompt "For breakfast I usually have". */
const TOKENS = [' toast', ' eggs', ' cereal', ' coffee', ' porridge', ' a', ' pancakes', ' fruit', ' nothing', ' yogurt', ' leftovers', ' cake'];
const LOGITS = [4.1, 3.8, 3.5, 3.1, 2.6, 2.4, 2.2, 1.9, 1.2, 1.1, 0.2, -0.6];

export interface SamplerSettings {
  T: number;
  topK: number;
  topP: number;
  minP: number;
}

/** Temperature → top-k → top-p → min-p, then renormalise. Returns final probabilities (0 = filtered out). */
export function samplerProbs(logits: number[], { T, topK, topP, minP }: SamplerSettings) {
  const z = logits.map((v) => v / T);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const tot = e.reduce((a, b) => a + b, 0);
  const p = e.map((v) => v / tot);
  const order = p.map((_, i) => i).sort((a, b) => p[b] - p[a]);
  const keep = new Array(p.length).fill(false) as boolean[];
  let cum = 0;
  order.forEach((i, rank) => {
    if (rank >= topK) return;
    if (rank > 0 && cum >= topP) return; // smallest prefix whose mass reaches top-p
    if (p[i] < minP * p[order[0]]) return;
    keep[i] = true;
    cum += p[i];
  });
  const kept = p.reduce((a, v, i) => a + (keep[i] ? v : 0), 0);
  return { before: p, after: p.map((v, i) => (keep[i] ? v / kept : 0)) };
}

/** Small deterministic PRNG so every visit shows the same samples. */
function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function draw(p: number[], u: number) {
  let c = 0;
  for (let i = 0; i < p.length; i++) {
    c += p[i];
    if (u < c) return i;
  }
  for (let i = p.length - 1; i >= 0; i--) if (p[i] > 0) return i; // floating-point round-off
  return 0;
}

export function InferenceSamplingWidget() {
  const [T, setT] = useState(1);
  const [topK, setTopK] = useState(12);
  const [topP, setTopP] = useState(1);
  const [minP, setMinP] = useState(0);
  const [seed, setSeed] = useState(1);

  const { before, after } = useMemo(() => samplerProbs(LOGITS, { T, topK, topP, minP }), [T, topK, topP, minP]);
  const samples = useMemo(() => {
    const r = mulberry32(seed * 7919);
    return Array.from({ length: 16 }, () => draw(after, r()));
  }, [after, seed]);
  const kept = after.filter((v) => v > 0).length;
  const entropy = -after.reduce((a, v) => (v > 0 ? a + v * Math.log2(v) : a), 0);
  const maxP = Math.max(...after);
  const pct = (x: number) => `${(x * 100).toFixed(x < 0.1 ? 1 : 0)}%`;

  return (
    <Widget
      title="Sampler playground: temperature, top-k, top-p, min-p"
      icon={<Dices />}
      help={
        <>
          <p>
            The bars are a made-up but realistic next-token distribution after <i>“For breakfast I usually have”</i>. A
            real model has ~100k–260k tokens in its vocabulary; the long tail is cut off here for readability.
          </p>
          <p>The filters are applied in the order most inference engines use:</p>
          <ol>
            <li>
              <b>temperature</b>: divide every logit by <M>T</M> and softmax;
            </li>
            <li>
              <b>top-k</b>: keep the <M>k</M> most likely tokens (12 = off);
            </li>
            <li>
              <b>top-p</b> (nucleus): keep the smallest set of top tokens whose probability adds up to at least <M>p</M>{' '}
              (1 = off);
            </li>
            <li>
              <b>min-p</b>: drop tokens less likely than min-p × the top token’s probability (0 = off);
            </li>
            <li>renormalise the survivors so they sum to 1, then draw one at random.</li>
          </ol>
          <p>
            The faint outline shows the probability before filtering (after temperature); the filled bar is the final
            sampling probability. The sample row is deterministic: press “new samples” for the next seed.
          </p>
        </>
      }
    >
      <div style={{ fontSize: 13, color: 'var(--muted)', marginBottom: 8 }}>
        Prompt: <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text)' }}>For breakfast I usually have</span>
      </div>
      <div style={{ display: 'grid', gap: 5 }}>
        {TOKENS.map((t, i) => {
          const off = after[i] === 0;
          return (
            <div key={t} style={{ display: 'grid', gridTemplateColumns: '78px 1fr 46px', alignItems: 'center', gap: 6 }}>
              <span
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: 12.5,
                  whiteSpace: 'pre',
                  opacity: off ? 0.45 : 1,
                  textDecoration: off ? 'line-through' : 'none',
                }}
              >
                {t.replace(' ', '·')}
              </span>
              <div
                style={{
                  position: 'relative',
                  height: 16,
                  background: 'var(--surface-2)',
                  borderRadius: 5,
                  overflow: 'hidden',
                  border: '1px solid var(--border)',
                }}
              >
                <div
                  style={{
                    position: 'absolute',
                    inset: 0,
                    width: `${(before[i] * 100).toFixed(2)}%`,
                    borderRight: '2px dashed var(--muted)',
                    opacity: 0.5,
                  }}
                />
                <div
                  style={{
                    width: `${(after[i] * 100).toFixed(2)}%`,
                    height: '100%',
                    background: after[i] === maxP ? 'var(--accent)' : 'var(--c2)',
                    transition: 'width .3s cubic-bezier(.22,1,.36,1)',
                  }}
                />
              </div>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, textAlign: 'right', opacity: off ? 0.45 : 1 }}>
                {off ? '—' : pct(after[i])}
              </span>
            </div>
          );
        })}
      </div>
      <div className="widget-controls">
        <Slider label="temperature T" value={T} min={0.05} max={2} step={0.05} onChange={setT} format={(v) => v.toFixed(2)} />
        <Slider label="top-k" value={topK} min={1} max={12} onChange={setTopK} format={(v) => (v === 12 ? 'off' : String(v))} />
        <Slider label="top-p" value={topP} min={0.05} max={1} step={0.05} onChange={setTopP} format={(v) => (v >= 1 ? 'off' : v.toFixed(2))} />
        <Slider label="min-p" value={minP} min={0} max={0.5} step={0.01} onChange={setMinP} format={(v) => (v === 0 ? 'off' : v.toFixed(2))} />
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, margin: '10px 0' }} aria-label="16 sampled tokens">
        {samples.map((s, i) => (
          <span key={i} className="chip" style={{ fontFamily: 'var(--font-mono)', fontSize: 12, whiteSpace: 'pre' }}>
            {TOKENS[s].trim()}
          </span>
        ))}
      </div>
      <div className="widget-row">
        <button type="button" className="btn btn-sm btn-outline" onClick={() => setSeed((s) => s + 1)}>
          new samples
        </button>
        <button
          type="button"
          className="btn btn-sm btn-outline"
          onClick={() => {
            setT(0.6);
            setTopK(12);
            setTopP(0.95);
            setMinP(0);
          }}
        >
          “reasoning” preset (T 0.6, p 0.95)
        </button>
        <button
          type="button"
          className="btn btn-sm btn-outline"
          onClick={() => {
            setT(1);
            setTopK(12);
            setTopP(1);
            setMinP(0);
          }}
        >
          reset
        </button>
      </div>
      <div className="stats-row">
        <Stat k="tokens kept" v={`${kept} / ${TOKENS.length}`} />
        <Stat k="top token" v={pct(maxP)} color="var(--accent)" />
        <Stat k="entropy" v={`${entropy.toFixed(2)} bits`} />
      </div>
      <p className="widget-caption">
        Set top-k to 1 and every sample is “toast”: that is greedy decoding (T = 0.05 gets almost there). Raise T to 2
        with no filters and the tail (“leftovers”, “cake”) gains real probability; then add min-p 0.2 and watch the tail
        vanish while the head stays diverse.
      </p>
    </Widget>
  );
}
