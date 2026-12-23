import { useState } from 'react';
import { TrendingDown } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';
import { Plot } from '../../components/charts/Plot';

/** Context → target pairs for the sentence "The cat sat on the mat." */
const STEPS = [
  { ctx: 'The', y: ' cat' },
  { ctx: 'The cat', y: ' sat' },
  { ctx: '… sat', y: ' on' },
  { ctx: '… on', y: ' the' },
  { ctx: '… the', y: ' mat' },
  { ctx: '… mat', y: '.' },
];

const MODELS: Record<string, number[]> = {
  uniform: [1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5],
  bigram: [0.004, 0.01, 0.12, 0.3, 0.01, 0.2],
  small: [0.02, 0.15, 0.55, 0.7, 0.25, 0.6],
  large: [0.03, 0.3, 0.85, 0.9, 0.6, 0.8],
};

/** log10 slider positions so tiny probabilities are reachable. */
const toLog = (p: number) => Math.log10(p);
const fromLog = (l: number) => Math.min(1, 10 ** l);
const pct = (p: number) => (p >= 0.01 ? `${(p * 100).toFixed(p >= 0.1 ? 0 : 1)}%` : p.toExponential(0));

export function LanguageModelingLossWidget() {
  const [model, setModel] = useState('small');
  const [p, setP] = useState(MODELS.small);
  const losses = p.map((x) => -Math.log(x));
  const mean = losses.reduce((a, b) => a + b, 0) / losses.length;
  const ppl = Math.exp(mean);
  const pick = (m: string) => {
    setModel(m);
    setP(MODELS[m]);
  };
  const set = (i: number) => (l: number) => {
    setModel('custom');
    setP((o) => o.map((x, k) => (k === i ? fromLog(l) : x)));
  };
  const curve: [number, number][] = [];
  for (let l = -5; l <= 0.0001; l += 0.05) curve.push([l, -Math.log(10 ** l)]);
  return (
    <Widget
      title="Cross-entropy and perplexity of one sentence"
      icon={<TrendingDown />}
      help={
        <>
          <p>
            A language model reading <i>“The cat sat on the mat.”</i> makes six predictions. At each position the loss is{' '}
            <M>{'-\\ln p(\\text{correct token})'}</M>: 0 if the model was certain and right, large if it gave the right
            token little probability.
          </p>
          <p>
            The sentence loss is the <strong>average</strong> over positions; <strong>perplexity</strong> is{' '}
            <M>{'e^{\\text{loss}}'}</M>, the “effective number of equally likely choices” the model was torn between.
          </p>
          <ul>
            <li><em>uniform</em>: a freshly initialised model with a 100k vocabulary, <M>{'p = 10^{-5}'}</M> everywhere.</li>
            <li><em>bigram</em>, <em>small</em>, <em>large</em>: illustrative probabilities for increasingly good models.</li>
          </ul>
          <p>The first word is always hard: with no context, “cat” is one of thousands of plausible continuations of “The”.</p>
        </>
      }
    >
      <Segmented
        value={model}
        onChange={pick}
        options={[
          { value: 'uniform', label: 'uniform' },
          { value: 'bigram', label: 'bigram' },
          { value: 'small', label: 'small LM' },
          { value: 'large', label: 'large LM' },
        ]}
      />
      <Plot
        x={[-5, 0]}
        y={[0, 12]}
        height={200}
        xLabel="p(correct token), log scale"
        yLabel="loss −ln p"
        xTicks={[-5, -4, -3, -2, -1, 0]}
        xFormat={(v) => (v === 0 ? '1' : `1e${v}`)}
        yTicks={[0, 2, 4, 6, 8, 10, 12]}
      >
        {(s) => (
          <g>
            <path d={s.line(curve)} fill="none" stroke="var(--border-strong)" strokeWidth={2} />
            <line x1={s.sx(-5)} x2={s.sx(0)} y1={s.sy(mean)} y2={s.sy(mean)} stroke="var(--accent)" strokeDasharray="5 4" />
            {p.map((x, i) => (
              <g key={i}>
                <circle cx={s.sx(toLog(x))} cy={s.sy(losses[i])} r={5} fill="var(--c1)" />
                <text x={s.sx(toLog(x)) + 7} y={s.sy(losses[i]) - 6} style={{ fontSize: 11, fontFamily: 'var(--font-mono)' }} fill="var(--text)">
                  {STEPS[i].y.trim()}
                </text>
              </g>
            ))}
          </g>
        )}
      </Plot>
      <div className="widget-controls">
        {STEPS.map((st, i) => (
          <Slider
            key={i}
            label={
              <>
                p(“{st.y.trim()}” | {st.ctx})
              </>
            }
            value={toLog(p[i])}
            min={-5}
            max={0}
            step={0.05}
            onChange={set(i)}
            format={(l) => `${pct(fromLog(l))} → ${(-Math.log(fromLog(l))).toFixed(2)}`}
          />
        ))}
      </div>
      <div className="stats-row">
        <Stat k="mean loss" v={`${mean.toFixed(2)} nats`} color="var(--accent)" />
        <Stat k="in bits" v={(mean / Math.LN2).toFixed(2)} />
        <Stat k="perplexity" v={ppl < 1000 ? ppl.toFixed(1) : Math.round(ppl).toLocaleString()} />
      </div>
      <p className="widget-caption">
        Drag one slider down to 1e-5 while the others stay high: a single confident miss adds 11.5/6 ≈ 1.9 nats to the
        average. Cross-entropy punishes being confidently wrong far more than it rewards being confidently right.
      </p>
    </Widget>
  );
}
