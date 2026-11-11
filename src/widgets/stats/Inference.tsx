import { useEffect, useMemo, useState } from 'react';
import { motion } from 'motion/react';
import { ChartColumn, Crosshair, Gauge, Play, RotateCcw, Shuffle, Sigma } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat, Switch } from '../../components/ui/Controls';
import { Bars, Plot, VLine } from '../../components/charts/Plot';
import { exponential, fmt, histogram, mean, mulberry32, normal, normalCdf, normalInv, normalPdf, randomSeed, range, std, type Rng } from '../../lib/stats';

type Src = 'uniform' | 'exponential' | 'bimodal' | 'coin';
const SRC: Record<Src, { label: string; draw: (r: Rng) => number; mu: number; sd: number; pdf: (x: number) => number; range: [number, number] }> = {
  uniform: { label: 'uniform', draw: (r) => r(), mu: 0.5, sd: Math.sqrt(1 / 12), pdf: (x) => (x >= 0 && x <= 1 ? 1 : 0), range: [-0.2, 1.2] },
  exponential: { label: 'exponential (skewed)', draw: (r) => exponential(r, 1), mu: 1, sd: 1, pdf: (x) => (x >= 0 ? Math.exp(-x) : 0), range: [-0.2, 5] },
  bimodal: {
    label: 'bimodal',
    draw: (r) => (r() < 0.5 ? normal(r, -2, 0.5) : normal(r, 2, 0.5)),
    mu: 0,
    sd: Math.sqrt(4 + 0.25),
    pdf: (x) => 0.5 * normalPdf(x, -2, 0.5) + 0.5 * normalPdf(x, 2, 0.5),
    range: [-4, 4],
  },
  coin: { label: 'coin (p = 0.2)', draw: (r) => (r() < 0.2 ? 1 : 0), mu: 0.2, sd: 0.4, pdf: () => 0, range: [-0.2, 1.2] },
};

/** Central limit theorem: distribution of sample means. */
export function CLTWidget() {
  const [src, setSrc] = useState<Src>('exponential');
  const [n, setN] = useState(5);
  const [means, setMeans] = useState<number[]>([]);
  const [seed] = useState(randomSeed);
  const rng = useMemo(() => mulberry32(seed), [seed]);
  const S = SRC[src];
  const draw = (k: number) => {
    const out: number[] = [];
    for (let j = 0; j < k; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += S.draw(rng);
      out.push(s / n);
    }
    setMeans((m) => [...m, ...out]);
  };
  // start with a populated histogram whenever the source or n changes
  useEffect(() => {
    let s = 0;
    const out: number[] = [];
    for (let j = 0; j < 1000; j++) {
      s = 0;
      for (let i = 0; i < n; i++) s += S.draw(rng);
      out.push(s / n);
    }
    setMeans(out);
  }, [src, n]); // eslint-disable-line react-hooks/exhaustive-deps
  const se = S.sd / Math.sqrt(n);
  const lo = S.mu - 4.5 * se;
  const hi = S.mu + 4.5 * se;
  const bins = 40;
  const h = histogram(means, lo, hi, bins);
  const dens = h.counts.map((c) => (means.length ? c / (means.length * h.width) : 0));
  const peak = normalPdf(S.mu, S.mu, se);
  return (
    <Widget
      title="The central limit theorem in action"
      icon={<Sigma />}
      help={
        <>
          <p>
            Pick a source distribution — deliberately non-normal — and a sample size <em>n</em>. Each draw takes <em>n</em>{' '}
            observations from the source and records their <strong>average</strong>. The histogram shows the distribution
            of those averages; the curve is the normal distribution predicted by the CLT:
          </p>
          <p style={{ textAlign: 'center' }}>
            mean of averages = μ, &nbsp; standard deviation of averages = σ/√n
          </p>
          <p>
            Even for a skewed exponential or a coin flip, the averages look normal once <em>n</em> is moderately large.
            With <em>n</em> = 1 you just see the source distribution. Note how the spread shrinks like 1/√n: to halve the
            uncertainty of an average you need four times as much data.
          </p>
        </>
      }
    >
      <Segmented value={src} onChange={setSrc} options={(Object.keys(SRC) as Src[]).map((k) => ({ value: k, label: SRC[k].label }))} />
      <div style={{ marginTop: 10 }}>
        <Plot
          x={[lo, hi]}
          y={[0, Math.max(peak, ...dens) * 1.15]}
          height={230}
          xLabel={`average of n = ${n} draws`}
          tip={(x) => (
            <>
              x̄ ≈ {fmt(x, 3)}
              <br />
              normal density {fmt(normalPdf(x, S.mu, se), 3)}
            </>
          )}
        >
          {(s) => (
            <>
              <Bars s={s} data={h.edges.map((e, i) => [e, dens[i]])} width={h.width} color="var(--c1)" opacity={0.75} gap={1.5} />
              <path d={s.line(range(200).map((i) => { const x = lo + ((hi - lo) * i) / 199; return [x, normalPdf(x, S.mu, se)]; }))} fill="none" stroke="var(--c3)" strokeWidth={2} />
              <VLine s={s} x={S.mu} color="var(--muted)" dash label="μ" />
            </>
          )}
        </Plot>
      </div>
      <div className="legend">
        <span><i style={{ background: 'var(--c1)', height: 10 }} /> sample averages</span>
        <span><i style={{ background: 'var(--c3)' }} /> CLT normal approximation</span>
      </div>
      <div className="widget-controls">
        <Slider label="sample size n" value={n} min={1} max={100} onChange={setN} />
      </div>
      <div className="widget-row">
        <button className="btn btn-sm btn-outline" onClick={() => draw(1)}>
          <Play /> draw 1 sample
        </button>
        <button className="btn btn-sm btn-outline" onClick={() => draw(100)}>
          ×100
        </button>
        <button className="btn btn-sm btn-primary" onClick={() => draw(2000)}>
          ×2000
        </button>
        <button className="btn btn-sm btn-ghost" onClick={() => setMeans([])}>
          <RotateCcw /> clear
        </button>
      </div>
      <div className="stats-row">
        <Stat k="averages" v={means.length.toLocaleString()} />
        <Stat k="mean of x̄" v={fmt(mean(means), 3)} />
        <Stat k="sd of x̄" v={means.length > 1 ? fmt(std(means), 3) : '—'} />
        <Stat k="theory σ/√n" v={fmt(se, 3)} />
      </div>
    </Widget>
  );
}

interface CI {
  lo: number;
  hi: number;
  m: number;
}

/** Confidence interval coverage simulator. */
export function CIWidget() {
  const [n, setN] = useState(20);
  const [conf, setConf] = useState(0.95);
  const [useT, setUseT] = useState(true);
  const [cis, setCis] = useState<CI[]>([]);
  const [total, setTotal] = useState({ n: 0, hit: 0 });
  const [seed] = useState(randomSeed);
  const rng = useMemo(() => mulberry32(seed), [seed]);
  const MU = 0.05; // true mean daily return in %, sd 1%
  // t critical values (two-sided) approximated via Cornish-Fisher expansion
  const zq = normalInv(1 - (1 - conf) / 2);
  const df = n - 1;
  const tq = zq + (zq ** 3 + zq) / (4 * df) + (5 * zq ** 5 + 16 * zq ** 3 + 3 * zq) / (96 * df * df);
  const crit = useT ? tq : zq;
  const draw = (k: number) => {
    const out: CI[] = [];
    let hits = 0;
    for (let j = 0; j < k; j++) {
      const xs = range(n).map(() => normal(rng, MU, 1));
      const m = mean(xs);
      const se = std(xs) / Math.sqrt(n);
      const ci = { lo: m - crit * se, hi: m + crit * se, m };
      if (ci.lo <= MU && MU <= ci.hi) hits++;
      out.push(ci);
    }
    setCis((c) => [...c, ...out].slice(-40));
    setTotal((t) => ({ n: t.n + k, hit: t.hit + hits }));
  };
  const reset = () => (setCis([]), setTotal({ n: 0, hit: 0 }));
  return (
    <Widget
      title="What does “95% confidence” mean? Coverage simulator"
      icon={<Crosshair />}
      help={
        <>
          <p>
            The true mean daily return is fixed (vertical line, 0.05%). Each horizontal bar is the confidence interval
            computed from one independent sample of <em>n</em> days: x̄ ± critical value × s/√n.
          </p>
          <p>
            A 95% confidence <em>procedure</em> produces intervals that contain the true value 95% of the time. Any single
            interval either contains it or doesn’t — red bars are the misses. Run many draws and watch the coverage
            converge to the nominal level.
          </p>
          <p>
            Switch off the <strong>t critical value</strong> to use 1.96 (the normal value) with small <em>n</em>: the
            intervals are too narrow and coverage falls below 95%, because the estimated standard deviation adds extra
            uncertainty that the Student-t accounts for.
          </p>
        </>
      }
    >
      <Plot x={[-1.2, 1.2]} y={[0, 40]} height={300} yTicks={[]} grid={false} xLabel="daily return (%)">
        {(s) => (
          <>
            {cis.map((c, i) => {
              const miss = !(c.lo <= MU && MU <= c.hi);
              const y = s.sy(39.5 - i);
              return (
                <motion.g key={`${total.n}-${i}`} initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
                  <line x1={s.sx(c.lo)} x2={s.sx(c.hi)} y1={y} y2={y} stroke={miss ? 'var(--bad)' : 'var(--c1)'} strokeWidth={miss ? 2.5 : 2} strokeLinecap="round" />
                  <circle cx={s.sx(c.m)} cy={y} r={2.5} fill={miss ? 'var(--bad)' : 'var(--c1)'} />
                </motion.g>
              );
            })}
            <VLine s={s} x={MU} color="var(--c5)" label="true mean" />
          </>
        )}
      </Plot>
      <div className="widget-controls">
        <Slider label="days per sample n" value={n} min={3} max={250} onChange={(v) => (setN(v), reset())} />
        <Slider label="confidence level" value={conf} min={0.5} max={0.99} step={0.01} onChange={(v) => (setConf(v), reset())} format={(v) => `${Math.round(v * 100)}%`} />
        <Switch checked={useT} onChange={(v) => (setUseT(v), reset())} label="use t critical value" />
      </div>
      <div className="widget-row">
        <button className="btn btn-sm btn-outline" onClick={() => draw(1)}>
          <Play /> 1 interval
        </button>
        <button className="btn btn-sm btn-primary" onClick={() => draw(40)}>
          40 intervals
        </button>
        <button className="btn btn-sm btn-outline" onClick={() => draw(2000)}>
          2000 (fast)
        </button>
        <button className="btn btn-sm btn-ghost" onClick={reset}>
          <RotateCcw /> reset
        </button>
      </div>
      <div className="stats-row">
        <Stat k="intervals" v={total.n.toLocaleString()} />
        <Stat k="coverage" v={total.n ? `${((100 * total.hit) / total.n).toFixed(1)}%` : '—'} />
        <Stat k="target" v={`${Math.round(conf * 100)}%`} />
        <Stat k="critical value" v={fmt(crit, 3)} />
      </div>
    </Widget>
  );
}

/** Power of a test for a strategy's Sharpe ratio. */
export function PowerWidget() {
  const [sharpe, setSharpe] = useState(1);
  const [years, setYears] = useState(3);
  const [alpha, setAlpha] = useState(0.05);
  const shift = sharpe * Math.sqrt(years); // mean of the t-stat under H1 (approx.)
  const zc = normalInv(1 - alpha);
  const power = 1 - normalCdf(zc - shift);
  const yearsFor80 = ((zc + normalInv(0.8)) / Math.max(sharpe, 1e-6)) ** 2;
  const xs = range(301).map((i) => -4 + (12 * i) / 300);
  return (
    <Widget
      title="Power: how much data to detect an edge?"
      icon={<Gauge />}
      help={
        <>
          <p>
            We test H₀: “true Sharpe ratio = 0” against H₁: “true Sharpe = S”. With <em>T</em> years of daily data the
            t-statistic of the mean return is approximately normal with mean 0 under H₀ and mean S·√T under H₁ (Sharpe in
            annual units).
          </p>
          <ul>
            <li>
              The <b>grey</b> curve is the distribution of the test statistic if there is no edge; we reject H₀ when the
              statistic exceeds the critical value (dashed line). The area to its right under H₀ is α — the false
              positive rate.
            </li>
            <li>
              The <b>purple</b> curve is the distribution if the edge is real. The shaded area to the right of the
              critical value is the <strong>power</strong>: the probability that the test detects the edge.
            </li>
          </ul>
          <p>
            A Sharpe-1 strategy (excellent!) needs about 6 years of daily data to be detected with 80% power at 5%
            one-sided significance. Short track records simply can’t distinguish skill from luck.
          </p>
        </>
      }
    >
      <Plot
        x={[-4, 8]}
        y={[0, 0.45]}
        height={230}
        xLabel="t-statistic"
        tip={(x) => (
          <>
            t = {fmt(x)}
            <br />
            P(T &gt; t | H₀) = {fmt(1 - normalCdf(x), 4)}
            <br />
            P(T &gt; t | H₁) = {fmt(1 - normalCdf(x - shift), 4)}
          </>
        )}
      >
        {(s) => (
          <>
            <path d={s.area(xs.filter((x) => x >= zc).map((x) => [x, normalPdf(x, shift)]))} fill="var(--c1)" opacity={0.25} />
            <path d={s.area(xs.filter((x) => x >= zc).map((x) => [x, normalPdf(x)]))} fill="var(--bad)" opacity={0.35} />
            <path d={s.line(xs.map((x) => [x, normalPdf(x)]))} fill="none" stroke="var(--muted)" strokeWidth={2} />
            <path d={s.line(xs.map((x) => [x, normalPdf(x, shift)]))} fill="none" stroke="var(--c1)" strokeWidth={2} />
            <VLine s={s} x={zc} color="var(--text-2)" dash label="reject H₀ →" />
          </>
        )}
      </Plot>
      <div className="legend">
        <span><i style={{ background: 'var(--muted)' }} /> no edge (H₀)</span>
        <span><i style={{ background: 'var(--c1)' }} /> true Sharpe {sharpe} (H₁)</span>
        <span><i style={{ background: 'var(--bad)', opacity: 0.5, height: 10 }} /> α (false positives)</span>
        <span><i style={{ background: 'var(--c1)', opacity: 0.35, height: 10 }} /> power</span>
      </div>
      <div className="widget-controls">
        <Slider label="true annual Sharpe S" value={sharpe} min={0} max={3} step={0.1} onChange={setSharpe} />
        <Slider label="years of data T" value={years} min={0.25} max={20} step={0.25} onChange={setYears} />
        <Slider label="significance α (one-sided)" value={alpha} min={0.001} max={0.2} step={0.001} onChange={setAlpha} format={(v) => v.toFixed(3)} />
      </div>
      <div className="stats-row">
        <Stat k="power" v={`${(power * 100).toFixed(1)}%`} color="var(--c1)" />
        <Stat k="critical t" v={fmt(zc)} />
        <Stat k="years for 80% power" v={sharpe > 0.01 ? fmt(yearsFor80, 1) : '∞'} />
      </div>
    </Widget>
  );
}

/** Multiple testing: many zero-edge strategies, best one looks great. */
export function MultipleTestingWidget() {
  const [k, setK] = useState(200);
  const [years, setYears] = useState(2);
  const [seed, setSeed] = useState(11);
  const [bonf, setBonf] = useState(false);
  const sharpes = useMemo(() => {
    const r = mulberry32(seed);
    // sample Sharpe of a zero-edge strategy ≈ N(0, 1/T) in annual units
    return range(k).map(() => normal(r) / Math.sqrt(years));
  }, [k, years, seed]);
  const alpha = 0.05;
  const zc = normalInv(1 - (bonf ? alpha / k : alpha));
  const thresh = zc / Math.sqrt(years);
  const sig = sharpes.filter((s) => s > thresh).length;
  const best = Math.max(...sharpes);
  const lo = -4.5 / Math.sqrt(years);
  const hi = -lo;
  const h = histogram(sharpes, lo, hi, 40);
  return (
    <Widget
      title="Multiple testing: backtest 200 useless strategies"
      icon={<ChartColumn />}
      help={
        <>
          <p>
            Every strategy here has a <strong>true Sharpe ratio of exactly zero</strong>. We “backtest” each one on{' '}
            <em>T</em> years of data and compute its sample Sharpe ratio. Bars to the right of the dashed threshold are
            “statistically significant at 5%” (one-sided).
          </p>
          <p>
            With 200 tests you expect about 10 false discoveries — and the <em>best</em> backtest looks impressive. If you
            only report the winner, you are selling noise. That is <strong>data snooping</strong> / p-hacking.
          </p>
          <p>
            The <strong>Bonferroni</strong> correction tests each strategy at α/K, which controls the probability of even
            one false discovery. It’s conservative; alternatives like the Benjamini–Hochberg procedure control the false
            discovery <em>rate</em> instead. In finance, Harvey, Liu &amp; Zhu argued a new factor should clear a t-stat
            of about 3, not 2.
          </p>
        </>
      }
    >
      <Plot
        x={[lo, hi]}
        y={[0, Math.max(...h.counts, 1) * 1.15]}
        height={220}
        xLabel="backtested annual Sharpe ratio (true Sharpe = 0)"
        yLabel="# strategies"
        tip={(x) => {
          const i = Math.floor((x - lo) / h.width);
          if (i < 0 || i >= h.counts.length) return null;
          return (
            <>
              Sharpe {fmt(h.edges[i])} … {fmt(h.edges[i] + h.width)}
              <br />
              {h.counts[i]} strategies
            </>
          );
        }}
      >
        {(s) => (
          <>
            {h.edges.map((e, i) => (
              <Bars key={i} s={s} data={[[e, h.counts[i]]]} width={h.width} color={e + h.width / 2 > thresh ? 'var(--bad)' : 'var(--c1)'} opacity={0.8} gap={1.5} />
            ))}
            <VLine s={s} x={thresh} color="var(--text-2)" dash label={bonf ? 'Bonferroni' : 'p < 5%'} />
          </>
        )}
      </Plot>
      <div className="widget-controls">
        <Slider label="strategies tested K" value={k} min={1} max={2000} onChange={setK} />
        <Slider label="years per backtest" value={years} min={0.5} max={10} step={0.5} onChange={setYears} />
        <div className="row">
          <Switch checked={bonf} onChange={setBonf} label="Bonferroni" />
          <button className="btn btn-sm btn-outline" onClick={() => setSeed(randomSeed())}>
            <Shuffle /> rerun
          </button>
        </div>
      </div>
      <div className="stats-row">
        <Stat k="“significant”" v={`${sig} / ${k}`} color="var(--bad)" />
        <Stat k="expected by luck" v={fmt(k * (bonf ? alpha / k : alpha), 1)} />
        <Stat k="best Sharpe" v={fmt(best)} />
        <Stat k="threshold Sharpe" v={fmt(thresh)} />
      </div>
    </Widget>
  );
}
