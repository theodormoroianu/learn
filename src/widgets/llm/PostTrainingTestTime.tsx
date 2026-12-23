import { useMemo, useState } from 'react';
import { BrainCircuit } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Slider, Stat } from '../../components/ui/Controls';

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

export const NS = [1, 2, 4, 8, 16, 32, 64];

/** pass@N with a perfect verifier: at least one of N independent samples is correct. */
export const passAtN = (p: number, n: number) => 1 - Math.pow(1 - p, n);

/**
 * Majority-vote accuracy (self-consistency) estimated by a seeded simulation.
 * Each sample is correct with probability p; otherwise it is one of `wrong` distinct wrong answers, uniformly.
 * Ties for the top vote count are broken uniformly at random (fractional credit).
 */
export function majorityAtN(p: number, wrong: number, n: number, trials = 2000, seed = 42) {
  const r = mulberry32(seed + n * 1009 + wrong * 17);
  const counts = new Array(wrong + 1).fill(0) as number[];
  let acc = 0;
  for (let t = 0; t < trials; t++) {
    counts.fill(0);
    for (let i = 0; i < n; i++) {
      if (r() < p) counts[0]++;
      else counts[1 + Math.min(wrong - 1, Math.floor(r() * wrong))]++;
    }
    const best = Math.max(...counts);
    if (counts[0] === best) acc += 1 / counts.filter((c) => c === best).length;
  }
  return acc / trials;
}

const W = 300;
const H = 140;

export function PostTrainingTestTimeWidget() {
  const [p, setP] = useState(0.3);
  const [wrong, setWrong] = useState(6);
  const [len, setLen] = useState(4000);
  const [n, setN] = useState(16);

  const maj = useMemo(() => NS.map((k) => majorityAtN(p, wrong, k)), [p, wrong]);
  const pass = NS.map((k) => passAtN(p, k));
  const sx = (i: number) => 14 + (i / (NS.length - 1)) * (W - 28);
  const sy = (v: number) => H - 6 - v * (H - 16);
  const line = (vals: number[]) => vals.map((v, i) => `${i ? 'L' : 'M'}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
  const ni = NS.indexOf(n);
  const tokens = n * len;
  const minutes = tokens / 22 / 60;
  const pct = (x: number) => `${(x * 100).toFixed(1)}%`;

  return (
    <Widget
      title="Test-time compute: sample N times, then pick"
      icon={<BrainCircuit />}
      help={
        <>
          <p>
            A model answers a question correctly with probability <M>p</M> per independent sample. Wrong samples land on
            one of several distinct wrong final answers (uniformly, to keep it simple).
          </p>
          <ul>
            <li>
              <b>pass@N</b> (solid) — at least one of the <M>N</M> samples is right: <M>{'1-(1-p)^N'}</M>. This is what a{' '}
              <i>perfect verifier</i> (unit tests, a proof checker) could achieve with best-of-N.
            </li>
            <li>
              <b>majority@N</b> (dashed) — self-consistency: output the most common final answer, no verifier needed.
              Estimated with a fixed-seed simulation of 2,000 questions per point.
            </li>
          </ul>
          <p>
            The cost line assumes every sample is generated one after another at 22 tokens/s, the decode speed quoted for
            a large MoE on a DGX Spark. Batching samples in parallel helps throughput, but not much at batch size 1 on a
            bandwidth-bound box.
          </p>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H + 16}`} style={{ width: '100%', maxWidth: 520, display: 'block', margin: '0 auto' }}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line x1={14} x2={W - 14} y1={sy(v)} y2={sy(v)} stroke="var(--grid)" />
            <text x={0} y={sy(v) + 3} fontSize={9} fill="var(--muted)">
              {v * 100}
            </text>
          </g>
        ))}
        <line x1={14} x2={W - 14} y1={sy(p)} y2={sy(p)} stroke="var(--muted)" strokeDasharray="2 3" />
        <path d={line(pass)} fill="none" stroke="var(--good)" strokeWidth={2} />
        <path d={line(maj)} fill="none" stroke="var(--accent)" strokeWidth={2} strokeDasharray="5 3" />
        <line x1={sx(ni)} x2={sx(ni)} y1={6} y2={H - 6} stroke="var(--border-strong)" />
        <circle cx={sx(ni)} cy={sy(pass[ni])} r={4} fill="var(--good)" />
        <circle cx={sx(ni)} cy={sy(maj[ni])} r={4} fill="var(--accent)" />
        {NS.map((k, i) => (
          <text key={k} x={sx(i)} y={H + 12} fontSize={10} textAnchor="middle" fill="var(--muted)">
            {k}
          </text>
        ))}
      </svg>
      <div className="widget-controls">
        <Slider label="p: single-sample accuracy" value={p} min={0.02} max={0.9} step={0.02} onChange={setP} format={pct} />
        <Slider label="distinct wrong answers" value={wrong} min={1} max={20} onChange={setWrong} />
        <Slider label="N samples" value={ni} min={0} max={NS.length - 1} onChange={(i) => setN(NS[i])} format={(i) => String(NS[i])} />
        <Slider label="tokens per sample" value={len} min={500} max={16000} step={500} onChange={setLen} format={(v) => v.toLocaleString('en-US')} />
      </div>
      <div className="stats-row">
        <Stat k="single sample" v={pct(p)} />
        <Stat k={`pass@${n}`} v={pct(pass[ni])} color="var(--good)" />
        <Stat k={`majority@${n}`} v={pct(maj[ni])} color="var(--accent)" />
        <Stat k="tokens generated" v={tokens.toLocaleString('en-US')} />
        <Stat k="time at 22 tok/s" v={minutes < 60 ? `${minutes.toFixed(1)} min` : `${(minutes / 60).toFixed(1)} h`} />
      </div>
      <p className="widget-caption">
        Set the wrong answers to 1 with p below 50%: majority voting gets <i>worse</i> as N grows, because the one
        popular wrong answer wins every vote. With many scattered wrong answers, even p = 20% climbs steeply — errors
        disagree with each other, correct answers agree. pass@N always rises, but only a verifier can cash it in.
      </p>
    </Widget>
  );
}
