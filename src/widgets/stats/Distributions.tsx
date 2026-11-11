import { useState } from 'react';
import { ChartColumn, ChartSpline } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat, Switch } from '../../components/ui/Controls';
import { Bars, Plot, VLine } from '../../components/charts/Plot';
import { binomPmf, fmt, normalCdf, normalPdf, poissonPmf, range, studentTPdf, studentTTail2 } from '../../lib/stats';

/** Binomial pmf with optional Poisson and normal approximations. */
export function BinomialWidget() {
  const [n, setN] = useState(20);
  const [p, setP] = useState(0.3);
  const [showPois, setShowPois] = useState(false);
  const [showNorm, setShowNorm] = useState(false);
  const ks = range(n + 1);
  const pmf = ks.map((k) => binomPmf(k, n, p));
  const mu = n * p;
  const sd = Math.sqrt(n * p * (1 - p));
  const ymax = Math.max(...pmf) * 1.15;
  return (
    <Widget
      title="Binomial distribution (with Poisson & normal approximations)"
      icon={<ChartColumn />}
      help={
        <>
          <p>
            <b>Binomial(n, p)</b>: the number of successes in <em>n</em> independent trials that each succeed with
            probability <em>p</em> — e.g. how many of 20 orders get filled if each fills with probability 30%.
          </p>
          <ul>
            <li>Mean n·p, variance n·p·(1−p).</li>
            <li>
              <b>Poisson(λ = n·p)</b> approximates it well when n is large and p small (rare events): try n = 100, p =
              0.03.
            </li>
            <li>
              <b>Normal(np, np(1−p))</b> approximates it when n·p and n·(1−p) are both large (≳ 10): a consequence of the
              central limit theorem.
            </li>
          </ul>
          <p>Hover the chart to read exact probabilities.</p>
        </>
      }
    >
      <Plot
        x={[-0.7, n + 0.7]}
        y={[0, ymax]}
        height={230}
        yLabel="P(X = k)"
        xLabel="k (successes)"
        tip={(x) => {
          const k = Math.round(x);
          if (k < 0 || k > n) return null;
          return (
            <>
              k = {k}
              <br />
              binomial {fmt(pmf[k], 4)}
              {showPois && (
                <>
                  <br />
                  Poisson {fmt(poissonPmf(k, mu), 4)}
                </>
              )}
              <br />
              P(X ≤ {k}) = {fmt(pmf.slice(0, k + 1).reduce((a, b) => a + b, 0), 4)}
            </>
          );
        }}
      >
        {(s) => (
          <>
            <Bars s={s} data={ks.map((k) => [k - 0.4, pmf[k]])} width={0.8} color="var(--c1)" opacity={0.8} gap={n > 60 ? 0 : 1} />
            {showPois && ks.map((k) => <circle key={k} cx={s.sx(k)} cy={s.sy(poissonPmf(k, mu))} r={4} fill="var(--c3)" stroke="var(--surface)" strokeWidth={1.5} />)}
            {showNorm && (
              <path
                d={s.line(range(200).map((i) => {
                  const x = -0.5 + ((n + 1) * i) / 199;
                  return [x, normalPdf(x, mu, sd)];
                }))}
                fill="none"
                stroke="var(--c2)"
                strokeWidth={2}
              />
            )}
            <VLine s={s} x={mu} color="var(--muted)" dash label={`mean ${fmt(mu, 1)}`} />
          </>
        )}
      </Plot>
      <div className="legend">
        <span><i style={{ background: 'var(--c1)', height: 10 }} /> binomial</span>
        {showPois && <span><i style={{ background: 'var(--c3)', height: 8, width: 8, borderRadius: 4 }} /> Poisson(np)</span>}
        {showNorm && <span><i style={{ background: 'var(--c2)' }} /> normal approx.</span>}
      </div>
      <div className="widget-controls">
        <Slider label="n (trials)" value={n} min={1} max={150} onChange={setN} />
        <Slider label="p (success prob.)" value={p} min={0.01} max={0.99} step={0.01} onChange={setP} />
        <div style={{ display: 'grid', gap: 8 }}>
          <Switch checked={showPois} onChange={setShowPois} label="Poisson approximation" />
          <Switch checked={showNorm} onChange={setShowNorm} label="normal approximation" />
        </div>
      </div>
      <div className="stats-row">
        <Stat k="mean np" v={fmt(mu)} />
        <Stat k="std √(np(1−p))" v={fmt(sd)} />
        <Stat k="P(X = 0)" v={fmt(pmf[0], 4)} />
      </div>
    </Widget>
  );
}

type D = 'normal' | 't';

/** Normal vs Student-t tails, with log-scale view. */
export function TailsWidget() {
  const [df, setDf] = useState(3);
  const [logY, setLogY] = useState(false);
  const [k, setK] = useState(4);
  const [cmp, setCmp] = useState<D>('t');
  // scale t to unit variance (df > 2)
  const sc = Math.sqrt(df / (df - 2));
  const tPdf = (x: number) => studentTPdf(x * sc, df) * sc;
  const xs = range(401).map((i) => -8 + (16 * i) / 400);
  const pNorm = 2 * (1 - normalCdf(k));
  const pT = studentTTail2(k * sc, df);
  return (
    <Widget
      title="Normal vs. fat tails (Student-t, unit variance)"
      icon={<ChartSpline />}
      help={
        <>
          <p>
            Both curves have mean 0 and standard deviation 1 (the t is rescaled by √((ν−2)/ν)). Near the centre they look
            alike — the t is actually a bit more peaked — but the tails are completely different.
          </p>
          <p>
            Switch on the <b>log scale</b> to see the tails: the normal density falls like e^(−x²/2) (a parabola on a log
            scale), while the t density falls like a power law |x|^(−(ν+1)) (much slower). The shaded area beyond ±k
            standard deviations is the probability of a “k-sigma event”.
          </p>
          <p>
            Daily equity returns are often fitted well by t distributions with ν between 3 and 5. Smaller ν = fatter
            tails; as ν → ∞ the t becomes the normal.
          </p>
        </>
      }
    >
      <Segmented
        value={cmp}
        onChange={setCmp}
        options={[
          { value: 't', label: 'normal vs t' },
          { value: 'normal', label: 'normal only' },
        ]}
      />
      <div style={{ marginTop: 10 }}>
        <Plot
          x={[-8, 8]}
          y={logY ? [1e-9, 1] : [0, 0.72]}
          logY={logY}
          height={250}
          yLabel="density"
          tip={(x) => (
            <>
              x = {fmt(x)} σ
              <br />
              normal {normalPdf(x).toExponential(2)}
              {cmp === 't' && (
                <>
                  <br />t({df}) {tPdf(x).toExponential(2)}
                </>
              )}
            </>
          )}
        >
          {(s) => {
            const base = logY ? 1e-9 : 0;
            const tail = (f: (x: number) => number, side: 1 | -1): [number, number][] =>
              range(80).map((i) => {
                const x = side * (k + ((8 - k) * i) / 79);
                return [x, Math.max(f(x), base)];
              });
            return (
              <>
                {[1, -1].map((side) => (
                  <path key={side} d={s.area(tail(normalPdf, side as 1 | -1), base)} fill="var(--c1)" opacity={0.25} />
                ))}
                {cmp === 't' &&
                  [1, -1].map((side) => <path key={`t${side}`} d={s.area(tail(tPdf, side as 1 | -1), base)} fill="var(--c3)" opacity={0.25} />)}
                <path d={s.line(xs.map((x) => [x, Math.max(normalPdf(x), base)]))} fill="none" stroke="var(--c1)" strokeWidth={2} />
                {cmp === 't' && <path d={s.line(xs.map((x) => [x, Math.max(tPdf(x), base)]))} fill="none" stroke="var(--c3)" strokeWidth={2} />}
                <VLine s={s} x={k} color="var(--muted)" dash />
                <VLine s={s} x={-k} color="var(--muted)" dash />
              </>
            );
          }}
        </Plot>
      </div>
      <div className="legend">
        <span><i style={{ background: 'var(--c1)' }} /> normal</span>
        {cmp === 't' && <span><i style={{ background: 'var(--c3)' }} /> Student-t (ν = {df})</span>}
      </div>
      <div className="widget-controls">
        <Slider label="degrees of freedom ν" value={df} min={3} max={30} onChange={setDf} />
        <Slider label="threshold k (σ)" value={k} min={1} max={7} step={0.5} onChange={setK} />
        <Switch checked={logY} onChange={setLogY} label="log scale" />
      </div>
      <div className="stats-row">
        <Stat k={`normal P(|X|>${k}σ)`} v={pNorm.toExponential(2)} color="var(--c1)" />
        {cmp === 't' && <Stat k={`t P(|X|>${k}σ)`} v={pT.toExponential(2)} color="var(--c3)" />}
        {cmp === 't' && <Stat k="ratio t / normal" v={`×${fmt(pT / pNorm, pT / pNorm > 100 ? 0 : 1)}`} />}
        <Stat k="normal: once every" v={`${fmt(1 / pNorm / 252, 1)} yrs`} />
      </div>
    </Widget>
  );
}
