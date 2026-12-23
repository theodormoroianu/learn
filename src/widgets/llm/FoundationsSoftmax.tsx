import { useMemo, useState } from 'react';
import { BarChart3 } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Slider, Stat } from '../../components/ui/Controls';

const WORDS = ['mat', 'sofa', 'roof', 'moon'];
const START = [3.2, 2.1, 1.0, -0.5];

function softmax(z: number[], T: number) {
  const s = z.map((v) => v / T);
  const m = Math.max(...s);
  const e = s.map((v) => Math.exp(v - m));
  const tot = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / tot);
}

const fmt = (x: number) => x.toFixed(2).replace('-', '−');

/** Four logits → probabilities, with a temperature knob. */
export function FoundationsSoftmaxWidget() {
  const [z, setZ] = useState(START);
  const [T, setT] = useState(1);
  const p = useMemo(() => softmax(z, T), [z, T]);
  const entropy = -p.reduce((a, v) => (v > 0 ? a + v * Math.log2(v) : a), 0);
  const best = p.indexOf(Math.max(...p));
  const set = (i: number) => (v: number) => setZ((old) => old.map((x, k) => (k === i ? v : x)));
  return (
    <Widget
      title="Softmax: from scores to probabilities"
      icon={<BarChart3 />}
      help={
        <>
          <p>
            A model scoring the next word after <i>“The cat sat on the …”</i> produces one raw score (a{' '}
            <strong>logit</strong>) per candidate. Softmax turns them into probabilities:{' '}
            <M>{'p_i = e^{z_i/T} / \\sum_j e^{z_j/T}'}</M>.
          </p>
          <p>
            Try adding the same amount to every logit: nothing changes, because softmax only cares about{' '}
            <em>differences</em>. A difference of 1 in logits means a factor <M>{'e \\approx 2.72'}</M> in probability
            (at <M>T=1</M>).
          </p>
          <p>
            Temperature divides every logit before the exponential. Low <M>T</M> exaggerates differences (towards
            argmax, a one-hot vector); high <M>T</M> flattens them (towards uniform). Entropy, in bits, measures how
            spread out the distribution is: 0 bits = certain, 2 bits = uniform over 4 options.
          </p>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 8 }}>
        {WORDS.map((w, i) => (
          <div key={w} style={{ display: 'grid', gridTemplateColumns: '48px 1fr 52px', alignItems: 'center', gap: 8 }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13, fontWeight: i === best ? 700 : 500 }}>{w}</span>
            <div style={{ height: 18, background: 'var(--surface-2)', borderRadius: 6, overflow: 'hidden', border: '1px solid var(--border)' }}>
              <div
                style={{
                  width: `${(p[i] * 100).toFixed(2)}%`,
                  height: '100%',
                  background: i === best ? 'var(--accent)' : 'var(--c2)',
                  transition: 'width .3s cubic-bezier(.22,1,.36,1)',
                }}
              />
            </div>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13, textAlign: 'right' }}>{(p[i] * 100).toFixed(1)}%</span>
          </div>
        ))}
      </div>
      <div className="widget-controls">
        {WORDS.map((w, i) => (
          <Slider key={w} label={<>logit “{w}”</>} value={z[i]} min={-4} max={6} step={0.1} onChange={set(i)} format={fmt} />
        ))}
        <Slider label="temperature T" value={T} min={0.1} max={5} step={0.05} onChange={setT} format={(v) => v.toFixed(2)} />
      </div>
      <div className="widget-row">
        <button
          type="button"
          className="btn btn-sm btn-outline"
          disabled={Math.max(...z) > 5}
          onClick={() => setZ((o) => o.map((x) => Math.round((x + 1) * 10) / 10))}
        >
          add +1 to all logits
        </button>
        <button
          type="button"
          className="btn btn-sm btn-outline"
          disabled={Math.min(...z) < -3}
          onClick={() => setZ((o) => o.map((x) => Math.round((x - 1) * 10) / 10))}
        >
          subtract 1 from all
        </button>
        <button
          type="button"
          className="btn btn-sm btn-outline"
          onClick={() => {
            setZ(START);
            setT(1);
          }}
        >
          reset
        </button>
      </div>
      <div className="stats-row">
        <Stat k="sum of probabilities" v={p.reduce((a, b) => a + b, 0).toFixed(3)} />
        <Stat k="top probability" v={`${(p[best] * 100).toFixed(1)}%`} color="var(--accent)" />
        <Stat k="entropy" v={`${entropy.toFixed(2)} bits`} />
      </div>
      <p className="widget-caption">
        Push the temperature towards 0.1 and the top word takes almost all the mass; push it to 5 and the four words
        approach 25% each. This is exactly the temperature knob of an LLM sampler.
      </p>
    </Widget>
  );
}
