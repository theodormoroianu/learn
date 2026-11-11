import { useMemo, useState } from 'react';
import { Activity, Coins, Shuffle, TrendingUp, Waves } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Slider, Stat } from '../../components/ui/Controls';
import { Plot } from '../../components/charts/Plot';
import { acf, fmt, median, mean, mulberry32, normal, randomSeed, range, std } from '../../lib/stats';

const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`;

/** Volatility drag: mean vs median wealth of leveraged lognormal paths. */
export function VolDragWidget() {
  const [mu, setMu] = useState(0.08);
  const [sigma, setSigma] = useState(0.2);
  const [lev, setLev] = useState(1);
  const [years, setYears] = useState(10);
  const [seed, setSeed] = useState(1);
  const M = 400;
  const steps = 52 * years; // weekly steps keep it fast
  const m = (mu * lev) / 52;
  const s = (sigma * lev) / Math.sqrt(52);
  const { paths, finals } = useMemo(() => {
    const r = mulberry32(seed);
    const paths: [number, number][][] = [];
    const finals: number[] = [];
    for (let p = 0; p < M; p++) {
      let w = 1;
      const path: [number, number][] = p < 40 ? [[0, 1]] : [];
      for (let t = 1; t <= steps; t++) {
        w *= Math.max(1e-6, 1 + normal(r, m, s));
        if (p < 40 && t % 4 === 0) path.push([t / 52, w]);
      }
      finals.push(w);
      if (p < 40) paths.push(path);
    }
    return { paths, finals };
  }, [seed, steps, m, s]);
  const theoMean = Math.exp(mu * lev * years);
  const theoMedian = Math.exp((mu * lev - (sigma * lev) ** 2 / 2) * years);
  const g = mu * lev - (sigma * lev) ** 2 / 2;
  const yMax = Math.max(theoMean * 2, 4);
  return (
    <Widget
      title="Volatility drag: why the average investor isn’t the typical one"
      icon={<TrendingUp />}
      help={
        <>
          <p>
            Each faint line is one simulated wealth path (log scale) for a strategy with expected arithmetic return μ and
            volatility σ, levered by L. The <b>dashed</b> curve is the <em>mean</em> wealth e^(μLt); the <b>solid</b> curve
            is the <em>median</em> wealth e^((μL − σ²L²/2)t).
          </p>
          <p>
            Compounding turns volatility into a drag: a +10% then −10% sequence leaves you at 0.99, not 1. The typical
            (median) path grows at the <strong>geometric</strong> rate g = μ − σ²/2, not at μ. The mean is propped up by a
            few lucky paths.
          </p>
          <p>
            Push the leverage up: the mean keeps rising, but the median growth rate g(L) = μL − σ²L²/2 peaks at L* = μ/σ²
            and then falls — past 2L* it is negative. That optimum is the Kelly leverage (see the Kelly widget below).
          </p>
        </>
      }
    >
      <Plot x={[0, years]} y={[0.1, yMax]} logY height={260} xLabel="years" yLabel="wealth (log)">
        {(sc) => (
          <>
            {paths.map((p, i) => (
              <path key={i} d={sc.line(p)} fill="none" stroke="var(--c1)" strokeWidth={1} opacity={0.18} />
            ))}
            <path d={sc.line(range(50).map((i) => { const t = (years * i) / 49; return [t, Math.exp(mu * lev * t)]; }))} fill="none" stroke="var(--c3)" strokeWidth={2.5} strokeDasharray="6 4" />
            <path d={sc.line(range(50).map((i) => { const t = (years * i) / 49; return [t, Math.exp(g * t)]; }))} fill="none" stroke="var(--c2)" strokeWidth={2.5} />
          </>
        )}
      </Plot>
      <div className="legend">
        <span><i style={{ background: 'var(--c1)', opacity: 0.5 }} /> simulated paths</span>
        <span><i style={{ background: 'var(--c3)' }} /> mean wealth</span>
        <span><i style={{ background: 'var(--c2)' }} /> median wealth</span>
      </div>
      <div className="widget-controls">
        <Slider label="expected return μ" value={mu} min={0} max={0.2} step={0.01} onChange={setMu} format={(v) => pct(v, 0)} />
        <Slider label="volatility σ" value={sigma} min={0.05} max={0.6} step={0.01} onChange={setSigma} format={(v) => pct(v, 0)} />
        <Slider label="leverage L" value={lev} min={0.25} max={6} step={0.25} onChange={setLev} format={(v) => `${v}×`} />
        <Slider label="years" value={years} min={1} max={30} onChange={setYears} />
      </div>
      <div className="widget-row">
        <button className="btn btn-sm btn-outline" onClick={() => setSeed(randomSeed())}>
          <Shuffle /> resimulate
        </button>
      </div>
      <div className="stats-row">
        <Stat k="mean final (sim)" v={`${fmt(mean(finals))}×`} color="var(--c3)" />
        <Stat k="median final (sim)" v={`${fmt(median(finals))}×`} color="var(--c2)" />
        <Stat k="theory median" v={`${fmt(theoMedian)}×`} />
        <Stat k="geometric growth" v={pct(g)} />
        <Stat k="paths losing money" v={pct(finals.filter((f) => f < 1).length / M, 0)} />
        <Stat k="Kelly leverage μ/σ²" v={`${fmt(mu / (sigma * sigma), 1)}×`} />
      </div>
    </Widget>
  );
}

/** AR(1): from mean reversion to random walk, with ACF. */
export function AR1Widget() {
  const [phi, setPhi] = useState(0.9);
  const [seed, setSeed] = useState(2);
  const n = 400;
  const xs = useMemo(() => {
    const r = mulberry32(seed);
    const out = [0];
    for (let t = 1; t < n; t++) out.push(phi * out[t - 1] + normal(r));
    return out;
  }, [phi, seed]);
  const rho = acf(xs, 20);
  const band = 2 / Math.sqrt(n);
  const hl = phi > 0 && phi < 1 ? -Math.log(2) / Math.log(phi) : NaN;
  const ext = Math.max(4, ...xs.map(Math.abs)) * 1.05;
  return (
    <Widget
      title="AR(1): mean reversion ↔ random walk"
      icon={<Waves />}
      help={
        <>
          <p>
            The AR(1) process x<sub>t</sub> = φ·x<sub>t−1</sub> + ε<sub>t</sub> is the simplest model of persistence:
          </p>
          <ul>
            <li>
              <b>φ = 0</b>: white noise — no memory.
            </li>
            <li>
              <b>0 &lt; φ &lt; 1</b>: mean-reverting. Shocks decay geometrically; the half-life is ln 2 / (−ln φ) steps.
              This is the discrete-time Ornstein–Uhlenbeck process used for spreads in pairs trading.
            </li>
            <li>
              <b>φ = 1</b>: a random walk — shocks are permanent and the variance grows without bound. Prices behave
              roughly like this.
            </li>
            <li>
              <b>φ &lt; 0</b>: oscillating (zig-zag), like bid–ask bounce in tick data.
            </li>
          </ul>
          <p>
            The bar chart is the sample <strong>autocorrelation function</strong> (ACF): the correlation of the series with
            itself k steps earlier. For AR(1) the theoretical ACF is φ<sup>k</sup>. Bars outside the dashed ±2/√n band are
            statistically significant.
          </p>
        </>
      }
    >
      <Plot x={[0, n]} y={[-ext, ext]} height={200} xLabel="time step" tip={(x) => { const t = Math.round(x); return t >= 0 && t < n ? <>t = {t}<br />x = {fmt(xs[t])}</> : null; }}>
        {(s) => (
          <>
            <line x1={0} x2={s.w} y1={s.sy(0)} y2={s.sy(0)} stroke="var(--border-strong)" />
            <path d={s.line(xs.map((v, i) => [i, v]))} fill="none" stroke="var(--c1)" strokeWidth={1.6} />
          </>
        )}
      </Plot>
      <div style={{ marginTop: 6 }}>
        <Plot x={[0.3, 20.7]} y={[-1, 1]} height={160} xLabel="lag k" yLabel="ACF" xTicks={[1, 5, 10, 15, 20]} tip={(x) => { const k = Math.round(x); return k >= 1 && k <= 20 ? <>lag {k}: sample {fmt(rho[k])}<br />theory φ^k = {fmt(phi ** k)}</> : null; }}>
          {(s) => (
            <>
              <rect x={0} y={s.sy(band)} width={s.w} height={s.sy(-band) - s.sy(band)} fill="var(--c2)" opacity={0.12} />
              <line x1={0} x2={s.w} y1={s.sy(0)} y2={s.sy(0)} stroke="var(--border-strong)" />
              {range(20).map((i) => {
                const k = i + 1;
                const y0 = s.sy(0);
                const y1 = s.sy(rho[k]);
                return <rect key={k} x={s.sx(k - 0.3)} width={s.sx(k + 0.3) - s.sx(k - 0.3)} y={Math.min(y0, y1)} height={Math.abs(y1 - y0)} rx={2} fill={Math.abs(rho[k]) > band ? 'var(--c1)' : 'var(--muted)'} style={{ transition: 'all .3s' }} />;
              })}
              <path d={s.line(range(200).map((i) => { const k = 1 + (19 * i) / 199; return [k, Math.sign(phi) ** Math.round(k) * Math.abs(phi) ** k]; }))} fill="none" stroke="var(--c3)" strokeWidth={2} strokeDasharray="4 3" />
            </>
          )}
        </Plot>
      </div>
      <div className="legend">
        <span><i style={{ background: 'var(--c1)', height: 10 }} /> sample ACF (significant)</span>
        <span><i style={{ background: 'var(--c3)' }} /> theoretical φ^k</span>
        <span><i style={{ background: 'var(--c2)', opacity: 0.3, height: 10 }} /> ±2/√n noise band</span>
      </div>
      <div className="widget-controls">
        <Slider label="persistence φ" value={phi} min={-0.9} max={1} step={0.01} onChange={setPhi} />
        <button className="btn btn-sm btn-outline" style={{ alignSelf: 'end' }} onClick={() => setSeed(randomSeed())}>
          <Shuffle /> new noise
        </button>
      </div>
      <div className="stats-row">
        <Stat k="lag-1 autocorr." v={fmt(rho[1])} />
        <Stat k="half-life" v={Number.isFinite(hl) ? `${fmt(hl, 1)} steps` : phi >= 1 ? '∞ (random walk)' : '—'} />
        <Stat k="sample std" v={fmt(std(xs))} />
        <Stat k="theory std" v={Math.abs(phi) < 1 ? fmt(1 / Math.sqrt(1 - phi * phi)) : '∞'} />
      </div>
    </Widget>
  );
}

/** Kelly criterion: growth rate vs bet fraction, with simulated paths. */
export function KellyWidget() {
  const [p, setP] = useState(0.55);
  const [b, setB] = useState(1);
  const [f, setF] = useState(0.1);
  const [seed, setSeed] = useState(9);
  const kelly = Math.max(0, p - (1 - p) / b);
  const g = (x: number) => (x >= 1 ? -Infinity : p * Math.log(1 + b * x) + (1 - p) * Math.log(1 - x));
  const fs = range(200).map((i) => (0.99 * i) / 199);
  const gmax = Math.max(g(kelly), 0.005);
  const N = 500;
  const paths = useMemo(() => {
    const r = mulberry32(seed);
    return range(12).map(() => {
      let w = 1;
      const out: [number, number][] = [[0, 1]];
      for (let t = 1; t <= N; t++) {
        w *= r() < p ? 1 + b * f : 1 - f;
        w = Math.max(w, 1e-9);
        if (t % 5 === 0) out.push([t, w]);
      }
      return out;
    });
  }, [p, b, f, seed]);
  const finals = paths.map((pp) => pp[pp.length - 1][1]);
  return (
    <Widget
      title="Kelly criterion: how much to bet?"
      icon={<Coins />}
      help={
        <>
          <p>
            A repeated bet wins with probability <em>p</em>, paying <em>b</em> per unit staked, and otherwise loses the
            stake. You bet a fixed fraction <em>f</em> of your current wealth each time.
          </p>
          <p>
            The top chart shows the expected <strong>log-growth per bet</strong> g(f) = p·ln(1 + bf) + (1−p)·ln(1 − f). It
            is maximised at the <strong>Kelly fraction</strong> f* = p − (1−p)/b. Betting more than f* <em>lowers</em>{' '}
            growth while adding risk; beyond about 2f* growth turns negative and you go broke with certainty in the long
            run, even though each bet has positive expected value.
          </p>
          <p>
            The bottom chart shows 12 simulated wealth paths over 500 bets at your chosen f (log scale). Full Kelly is
            extremely volatile — drawdowns of 50% are routine — which is why practitioners bet “half Kelly” or less,
            giving up 25% of the growth for half the volatility. Also, the true p is never known exactly; overestimating
            your edge pushes you past f*.
          </p>
        </>
      }
    >
      <Plot
        x={[0, 0.99]}
        y={[-gmax * 1.5, gmax * 1.3]}
        height={190}
        xLabel="fraction of wealth bet f"
        yLabel="growth / bet"
        tip={(x) => (
          <>
            f = {pct(x)}
            <br />
            g(f) = {fmt(g(x) * 100, 2)}% per bet
          </>
        )}
      >
        {(s) => (
          <>
            <line x1={0} x2={s.w} y1={s.sy(0)} y2={s.sy(0)} stroke="var(--border-strong)" />
            <path d={s.line(fs.map((x) => [x, Math.max(g(x), -gmax * 2)]))} fill="none" stroke="var(--c1)" strokeWidth={2.5} />
            <line x1={s.sx(kelly)} x2={s.sx(kelly)} y1={0} y2={s.h} stroke="var(--c5)" strokeDasharray="5 4" strokeWidth={2} />
            <text x={s.sx(kelly) + 5} y={12} style={{ fill: 'var(--c5)', fontWeight: 700 }}>
              Kelly f*
            </text>
            <circle cx={s.sx(f)} cy={s.sy(Math.max(g(f), -gmax * 1.5))} r={7} fill="var(--c3)" stroke="var(--surface)" strokeWidth={2} />
          </>
        )}
      </Plot>
      <div style={{ marginTop: 6 }}>
        <Plot x={[0, N]} y={[1e-3, 1e4]} logY height={190} xLabel="number of bets" yLabel="wealth (log)">
          {(s) => (
            <>
              <line x1={0} x2={s.w} y1={s.sy(1)} y2={s.sy(1)} stroke="var(--border-strong)" />
              {paths.map((pp, i) => (
                <path key={i} d={s.line(pp.map(([t, w]) => [t, Math.min(Math.max(w, 1e-3), 1e4)]))} fill="none" stroke="var(--c3)" strokeWidth={1.3} opacity={0.55} />
              ))}
            </>
          )}
        </Plot>
      </div>
      <div className="widget-controls">
        <Slider label="win probability p" value={p} min={0.3} max={0.8} step={0.01} onChange={setP} format={(v) => pct(v, 0)} />
        <Slider label="payoff b (win b per 1 risked)" value={b} min={0.2} max={4} step={0.1} onChange={setB} format={(v) => `${v.toFixed(1)}:1`} />
        <Slider label="bet fraction f" value={f} min={0} max={0.95} step={0.01} onChange={setF} format={(v) => pct(v, 0)} />
      </div>
      <div className="widget-row">
        <button className="btn btn-sm btn-outline" onClick={() => setF(kelly)}>
          set f = Kelly
        </button>
        <button className="btn btn-sm btn-outline" onClick={() => setF(kelly / 2)}>
          half Kelly
        </button>
        <button className="btn btn-sm btn-outline" onClick={() => setSeed(randomSeed())}>
          <Shuffle /> resimulate
        </button>
      </div>
      <div className="stats-row">
        <Stat k="edge per bet" v={pct(p * b - (1 - p), 1)} />
        <Stat k="Kelly f*" v={pct(kelly)} color="var(--c5)" />
        <Stat k="g(f) per bet" v={`${fmt(g(f) * 100, 2)}%`} color="var(--c3)" />
        <Stat k="median final wealth" v={`${fmt(median(finals))}×`} />
      </div>
    </Widget>
  );
}

/** A single strategy's equity curve and drawdowns: how noisy is a Sharpe ratio? */
export function SharpeDrawdownWidget() {
  const [sr, setSr] = useState(1);
  const [years, setYears] = useState(3);
  const [seed, setSeed] = useState(4);
  const vol = 0.1;
  const n = Math.round(252 * years);
  const { eq, dd, realised, maxDD, longest } = useMemo(() => {
    const r = mulberry32(seed);
    const mu = (sr * vol) / 252;
    const sd = vol / Math.sqrt(252);
    const rets = range(n).map(() => normal(r, mu, sd));
    let cum = 0;
    let peak = 0;
    let run = 0;
    let longest = 0;
    const eq: [number, number][] = [];
    const dd: [number, number][] = [];
    let maxDD = 0;
    rets.forEach((x, i) => {
      cum += x;
      peak = Math.max(peak, cum);
      const d = cum - peak;
      maxDD = Math.min(maxDD, d);
      run = d < 0 ? run + 1 : 0;
      longest = Math.max(longest, run);
      eq.push([i / 252, cum]);
      dd.push([i / 252, d]);
    });
    const realised = (mean(rets) / std(rets)) * Math.sqrt(252);
    return { eq, dd, realised, maxDD, longest };
  }, [sr, years, seed, n]);
  const lo = Math.min(...eq.map((p) => p[1]), -0.05);
  const hi = Math.max(...eq.map((p) => p[1]), 0.05);
  const se = Math.sqrt((1 + 0.5 * sr * sr) / years);
  return (
    <Widget
      title="One track record: Sharpe ratio & drawdowns"
      icon={<Activity />}
      help={
        <>
          <p>
            A strategy with a <strong>true</strong> annual Sharpe ratio S and 10% volatility, simulated for T years
            (cumulative return, not compounded). Press resimulate repeatedly: the realised Sharpe, the maximum drawdown
            and the longest time underwater vary enormously between runs of the <em>same</em> strategy.
          </p>
          <p>
            The lower panel is the <strong>underwater curve</strong>: the distance below the previous peak. Even a Sharpe-1
            strategy (very good) regularly spends months — sometimes over a year — below its high-water mark. Use this to
            calibrate expectations before shutting down a strategy “that stopped working”.
          </p>
        </>
      }
    >
      <Plot x={[0, years]} y={[lo * 1.1, hi * 1.1]} height={180} yLabel="cum. return" yFormat={(v) => `${Math.round(v * 100)}%`} tip={(x) => { const i = Math.min(eq.length - 1, Math.max(0, Math.round(x * 252))); return <>year {fmt(x, 2)}<br />cum {pct(eq[i][1])} · dd {pct(dd[i][1])}</>; }}>
        {(s) => (
          <>
            <line x1={0} x2={s.w} y1={s.sy(0)} y2={s.sy(0)} stroke="var(--border-strong)" />
            <path d={s.line(eq)} fill="none" stroke="var(--c1)" strokeWidth={2} />
          </>
        )}
      </Plot>
      <Plot x={[0, years]} y={[Math.min(maxDD * 1.15, -0.02), 0]} height={110} xLabel="years" yLabel="drawdown" yFormat={(v) => `${Math.round(v * 100)}%`}>
        {(s) => <path d={s.area(dd, 0)} fill="var(--bad)" opacity={0.35} stroke="var(--bad)" strokeWidth={1.2} />}
      </Plot>
      <div className="widget-controls">
        <Slider label="true Sharpe S" value={sr} min={0} max={3} step={0.1} onChange={setSr} />
        <Slider label="years T" value={years} min={0.5} max={20} step={0.5} onChange={setYears} />
        <button className="btn btn-sm btn-primary" style={{ alignSelf: 'end' }} onClick={() => setSeed(randomSeed())}>
          <Shuffle /> resimulate
        </button>
      </div>
      <div className="stats-row">
        <Stat k="realised Sharpe" v={fmt(realised)} />
        <Stat k="± 1 SE" v={`± ${fmt(se)}`} />
        <Stat k="max drawdown" v={pct(maxDD)} />
        <Stat k="longest underwater" v={`${Math.round(longest / 21)} months`} />
      </div>
    </Widget>
  );
}
