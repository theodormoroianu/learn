import { useMemo, useState } from 'react';
import { motion } from 'motion/react';
import { Dice5, Users, Play, RotateCcw } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Slider, Stat } from '../../components/ui/Controls';
import { Bars, Plot } from '../../components/charts/Plot';
import { fmt, mulberry32, randomSeed } from '../../lib/stats';

/** Bayes' theorem with a population of 1000 dots. */
export function BayesWidget() {
  const [prior, setPrior] = useState(0.02);
  const [sens, setSens] = useState(0.9);
  const [spec, setSpec] = useState(0.95);
  const N = 1000;
  const nPos = Math.round(N * prior);
  const tp = Math.round(nPos * sens);
  const fn = nPos - tp;
  const fp = Math.round((N - nPos) * (1 - spec));
  const tn = N - nPos - fp;
  const posterior = tp / Math.max(1, tp + fp);
  const exact = (prior * sens) / (prior * sens + (1 - prior) * (1 - spec));

  // order dots: TP, FN, FP, TN
  type Cat = 'tp' | 'fn' | 'fp' | 'tn';
  const fill = (n: number, c: Cat): Cat[] => Array<Cat>(n).fill(c);
  const cats: Cat[] = [...fill(tp, 'tp'), ...fill(fn, 'fn'), ...fill(fp, 'fp'), ...fill(tn, 'tn')];
  const color: Record<Cat, string> = { tp: 'var(--c1)', fn: 'var(--c4)', fp: 'var(--c3)', tn: 'var(--surface-3)' };
  const cols = 40;
  return (
    <Widget
      title="Bayes’ theorem: why most “signals” are false alarms"
      icon={<Users />}
      help={
        <>
          <p>
            Imagine 1,000 trading days (or stocks, or patients). A fraction — the <strong>base rate</strong> or prior — are
            “real” events (say, days where a regime change actually happens). A detector fires on a real event with
            probability <em>sensitivity</em> and stays quiet on a non-event with probability <em>specificity</em>.
          </p>
          <ul>
            <li>
              <b style={{ color: 'var(--c1)' }}>True positives</b>: real event, detector fired.
            </li>
            <li>
              <b style={{ color: 'var(--c3)' }}>False positives</b>: no event, detector fired anyway.
            </li>
            <li>
              <b style={{ color: 'var(--c4)' }}>False negatives</b>: real event, detector missed it.
            </li>
            <li>Grey: true negatives.</li>
          </ul>
          <p>
            Given that the detector fired, the probability that the event is real is TP / (TP + FP). When the base rate
            is low, even a very accurate detector produces mostly false positives, because the many non-events generate
            more false alarms than the few real events generate true ones.
          </p>
        </>
      }
    >
      <svg viewBox={`0 0 ${cols * 10} ${(N / cols) * 10}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label="1000 dots coloured by outcome">
        {cats.map((c, i) => (
          <motion.circle
            key={i}
            cx={(i % cols) * 10 + 5}
            cy={Math.floor(i / cols) * 10 + 5}
            r={3.6}
            initial={false}
            animate={{ fill: color[c] }}
            transition={{ duration: 0.3 }}
          />
        ))}
      </svg>
      <div className="legend">
        <span><i style={{ background: 'var(--c1)', height: 8, width: 8, borderRadius: 4 }} /> true positive {tp}</span>
        <span><i style={{ background: 'var(--c3)', height: 8, width: 8, borderRadius: 4 }} /> false positive {fp}</span>
        <span><i style={{ background: 'var(--c4)', height: 8, width: 8, borderRadius: 4 }} /> false negative {fn}</span>
        <span><i style={{ background: 'var(--surface-3)', height: 8, width: 8, borderRadius: 4 }} /> true negative {tn}</span>
      </div>
      <div className="widget-controls">
        <Slider label="base rate P(event)" value={prior} min={0.005} max={0.5} step={0.005} onChange={setPrior} format={(v) => `${(v * 100).toFixed(1)}%`} />
        <Slider label="sensitivity P(fire | event)" value={sens} min={0.5} max={1} step={0.01} onChange={setSens} format={(v) => `${(v * 100).toFixed(0)}%`} />
        <Slider label="specificity P(quiet | no event)" value={spec} min={0.5} max={0.999} step={0.001} onChange={setSpec} format={(v) => `${(v * 100).toFixed(1)}%`} />
      </div>
      <div className="stats-row">
        <Stat k="fired" v={tp + fp} />
        <Stat k="P(event | fired)" v={`${(exact * 100).toFixed(1)}%`} color="var(--c1)" />
        <Stat k="dots estimate" v={`${(posterior * 100).toFixed(1)}%`} />
      </div>
    </Widget>
  );
}

/** Sum of two dice: simulation converging to the exact distribution. */
export function DiceWidget() {
  const [seed, setSeed] = useState(randomSeed);
  const [rolls, setRolls] = useState<number[]>([]);
  const rng = useMemo(() => mulberry32(seed), [seed]);
  const roll = (k: number) => {
    const out: number[] = [];
    for (let i = 0; i < k; i++) out.push(1 + Math.floor(rng() * 6) + 1 + Math.floor(rng() * 6));
    setRolls((r) => [...r, ...out]);
  };
  const counts = Array.from({ length: 11 }, (_, i) => rolls.filter((s) => s === i + 2).length);
  const freq = counts.map((c) => (rolls.length ? c / rolls.length : 0));
  const exact = Array.from({ length: 11 }, (_, i) => (6 - Math.abs(i + 2 - 7)) / 36);
  const m = rolls.length ? rolls.reduce((a, b) => a + b, 0) / rolls.length : NaN;
  const v = rolls.length > 1 ? rolls.reduce((a, b) => a + (b - m) ** 2, 0) / (rolls.length - 1) : NaN;
  return (
    <Widget
      title="Two dice: from frequencies to probabilities"
      icon={<Dice5 />}
      help={
        <>
          <p>
            Each roll of two fair dice gives a sum between 2 and 12. The bars show the observed relative frequency of each
            sum; the dots show the exact probabilities (out of the 36 equally likely outcomes, 6 give a sum of 7, 1 gives
            a sum of 2, …).
          </p>
          <p>
            As you roll more, the frequencies converge to the probabilities and the sample mean and variance converge to
            the expected value <b>E[S] = 7</b> and variance <b>Var[S] = 35/6 ≈ 5.83</b> — the law of large numbers in
            action.
          </p>
        </>
      }
    >
      <Plot
        x={[1.5, 12.5]}
        y={[0, 0.25]}
        height={220}
        xTicks={[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]}
        yLabel="probability"
        tip={(x) => {
          const k = Math.round(x);
          if (k < 2 || k > 12) return null;
          return (
            <>
              sum {k}: observed {fmt(freq[k - 2], 3)} ({counts[k - 2]})
              <br />
              exact {6 - Math.abs(k - 7)}/36 = {fmt(exact[k - 2], 3)}
            </>
          );
        }}
      >
        {(s) => (
          <>
            <Bars s={s} data={freq.map((f, i) => [i + 1.6, f])} width={0.8} color="var(--c1)" opacity={0.8} gap={0} />
            {exact.map((p, i) => (
              <circle key={i} cx={s.sx(i + 2)} cy={s.sy(p)} r={5} fill="var(--c3)" stroke="var(--surface)" strokeWidth={2} />
            ))}
          </>
        )}
      </Plot>
      <div className="legend">
        <span><i style={{ background: 'var(--c1)', height: 10 }} /> observed frequency</span>
        <span><i style={{ background: 'var(--c3)', height: 8, width: 8, borderRadius: 4 }} /> exact probability</span>
      </div>
      <div className="widget-row">
        <button className="btn btn-sm btn-outline" onClick={() => roll(1)}>
          <Play /> roll once
        </button>
        <button className="btn btn-sm btn-outline" onClick={() => roll(100)}>
          roll ×100
        </button>
        <button className="btn btn-sm btn-primary" onClick={() => roll(5000)}>
          roll ×5000
        </button>
        <button className="btn btn-sm btn-ghost" onClick={() => (setRolls([]), setSeed(randomSeed()))}>
          <RotateCcw /> reset
        </button>
      </div>
      <div className="stats-row">
        <Stat k="rolls" v={rolls.length.toLocaleString()} />
        <Stat k="mean (→ 7)" v={fmt(m)} />
        <Stat k="variance (→ 5.83)" v={fmt(v)} />
        <Stat k="last roll" v={rolls.length ? rolls[rolls.length - 1] : '—'} />
      </div>
    </Widget>
  );
}
