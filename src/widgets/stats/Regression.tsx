import { useMemo, useState } from 'react';
import { ChartScatter, Shuffle, TrendingUp, RotateCcw } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat, Switch } from '../../components/ui/Controls';
import { Plot } from '../../components/charts/Plot';
import { correlation, fmt, mulberry32, normal, ols, randomSeed, range } from '../../lib/stats';

type Shape = 'linear' | 'outlier' | 'quadratic' | 'clusters';

/** Correlation explorer. */
export function CorrelationWidget() {
  const [rho, setRho] = useState(0.6);
  const [n, setN] = useState(100);
  const [shape, setShape] = useState<Shape>('linear');
  const [seed, setSeed] = useState(5);
  const pts = useMemo(() => {
    const r = mulberry32(seed);
    if (shape === 'quadratic') {
      return range(n).map(() => {
        const x = normal(r);
        return [x, x * x - 1 + normal(r, 0, 0.25)] as [number, number];
      });
    }
    if (shape === 'clusters') {
      return range(n).map((i) => {
        const g = i % 2 ? 1.6 : -1.6;
        return [g + normal(r, 0, 0.4), g + normal(r, 0, 0.4)] as [number, number];
      });
    }
    const out = range(n).map(() => {
      const x = normal(r);
      return [x, rho * x + Math.sqrt(1 - rho * rho) * normal(r)] as [number, number];
    });
    if (shape === 'outlier') out[0] = [3.6, -3.6];
    return out;
  }, [rho, n, shape, seed]);
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const r = correlation(xs, ys);
  const rank = (a: number[]) => {
    const idx = a.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]);
    const out = new Array(a.length);
    idx.forEach(([, i], k) => (out[i] = k));
    return out as number[];
  };
  const rs = correlation(rank(xs), rank(ys));
  return (
    <Widget
      title="Correlation explorer"
      icon={<ChartScatter />}
      help={
        <>
          <p>
            Pearson correlation <i>r</i> measures the strength of a <strong>linear</strong> relationship, from −1 (perfect
            negative line) to +1 (perfect positive line). Spearman correlation is Pearson on the ranks: it captures any
            monotonic relationship and is robust to outliers.
          </p>
          <ul>
            <li>
              <b>linear</b>: choose the true ρ and watch how noisy the sample r is for small n.
            </li>
            <li>
              <b>outlier</b>: a single extreme point can drag r a long way (compare with Spearman).
            </li>
            <li>
              <b>quadratic</b>: y depends strongly on x, yet r ≈ 0 — correlation only sees linear association.
            </li>
            <li>
              <b>clusters</b>: two groups create a strong correlation even though there is none <em>within</em> each group
              (a regime or confounder effect).
            </li>
          </ul>
        </>
      }
    >
      <Segmented
        value={shape}
        onChange={setShape}
        options={[
          { value: 'linear', label: 'linear' },
          { value: 'outlier', label: 'one outlier' },
          { value: 'quadratic', label: 'quadratic' },
          { value: 'clusters', label: 'two clusters' },
        ]}
      />
      <div style={{ marginTop: 10, maxWidth: 460, marginInline: 'auto' }}>
        <Plot x={[-4, 4]} y={[-4, 4]} height={320} xLabel="x" yLabel="y">
          {(s) =>
            pts.map(([x, y], i) => (
              <circle
                key={i}
                cx={s.sx(x)}
                cy={s.sy(y)}
                r={shape === 'outlier' && i === 0 ? 7 : 4.5}
                fill={shape === 'outlier' && i === 0 ? 'var(--c3)' : shape === 'clusters' ? (i % 2 ? 'var(--c2)' : 'var(--c1)') : 'var(--c1)'}
                opacity={0.8}
                stroke="var(--surface)"
                strokeWidth={1.5}
                style={{ transition: 'cx .35s, cy .35s' }}
              />
            ))
          }
        </Plot>
      </div>
      <div className="widget-controls">
        <Slider label="true correlation ρ" value={rho} min={-0.99} max={0.99} step={0.01} onChange={setRho} />
        <Slider label="sample size n" value={n} min={5} max={500} onChange={setN} />
        <button className="btn btn-sm btn-outline" style={{ alignSelf: 'end' }} onClick={() => setSeed(randomSeed())}>
          <Shuffle /> new sample
        </button>
      </div>
      <div className="stats-row">
        <Stat k="Pearson r" v={fmt(r)} />
        <Stat k="Spearman ρₛ" v={fmt(rs)} />
        <Stat k="r²" v={fmt(r * r)} />
        <Stat k="SE ≈ (1−r²)/√n" v={fmt((1 - r * r) / Math.sqrt(n))} />
      </div>
    </Widget>
  );
}

/** Solve a small linear system with Gaussian elimination (partial pivoting). */
function solve(A: number[][], b: number[]) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    if (Math.abs(M[c][c]) < 1e-12) return null;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}

function polyfit(pts: [number, number][], deg: number) {
  // scale x to [-1, 1] for conditioning: x in [0, 10]
  const t = (x: number) => (x - 5) / 5;
  const k = deg + 1;
  const A = range(k).map(() => new Array(k).fill(0));
  const b = new Array(k).fill(0);
  for (const [x, y] of pts) {
    const pw = range(k).map((j) => t(x) ** j);
    for (let i = 0; i < k; i++) {
      b[i] += pw[i] * y;
      for (let j = 0; j < k; j++) A[i][j] += pw[i] * pw[j];
    }
  }
  for (let i = 0; i < k; i++) A[i][i] += 1e-9; // tiny ridge for stability
  const c = solve(A, b);
  return (x: number) => (c ? c.reduce((s, cj, j) => s + cj * t(x) ** j, 0) : NaN);
}

/** OLS line, residuals, click-to-add points, and polynomial overfitting with a test set. */
export function RegressionWidget() {
  const [seed, setSeed] = useState(4);
  const [n, setN] = useState(15);
  const [noise, setNoise] = useState(1.2);
  const [deg, setDeg] = useState(1);
  const [extra, setExtra] = useState<[number, number][]>([]);
  const [showRes, setShowRes] = useState(true);
  const { train, test } = useMemo(() => {
    const r = mulberry32(seed);
    const gen = (k: number) =>
      range(k).map(() => {
        const x = r() * 10;
        return [x, 1 + 0.5 * x + normal(r, 0, noise)] as [number, number];
      });
    return { train: gen(n), test: gen(60) };
  }, [seed, n, noise]);
  const pts = [...train, ...extra];
  const f = useMemo(() => polyfit(pts, Math.min(deg, pts.length - 1)), [pts, deg]); // eslint-disable-line react-hooks/exhaustive-deps
  const lin = ols(
    pts.map((p) => p[0]),
    pts.map((p) => p[1])
  );
  const r2 = (data: [number, number][]) => {
    const my = data.reduce((a, p) => a + p[1], 0) / data.length;
    const ssr = data.reduce((a, [x, y]) => a + (y - f(x)) ** 2, 0);
    const sst = data.reduce((a, [, y]) => a + (y - my) ** 2, 0);
    return 1 - ssr / sst;
  };
  const curve = range(300).map((i) => {
    const x = (10 * i) / 299;
    return [x, f(x)] as [number, number];
  });

  return (
    <Widget
      title="Least squares, residuals & overfitting"
      icon={<TrendingUp />}
      help={
        <>
          <p>
            Filled dots are the <strong>training</strong> data, generated from y = 1 + 0.5x + noise. The curve is the
            least-squares fit: it minimises the sum of squared vertical distances (the residuals, drawn as thin lines).
          </p>
          <p>
            <strong>Click/tap on the chart</strong> to add your own points — put one far to the right and far from the line
            to see how a single high-leverage point can tilt the fit.
          </p>
          <p>
            Raise the <strong>polynomial degree</strong>. The training R² always goes up (more flexibility can only fit
            the training data better), but the R² on the hollow <strong>test</strong> points — fresh data from the same
            process — eventually collapses. The model has started fitting the noise: that is overfitting, and it is
            exactly what happens when a backtest is tuned too hard.
          </p>
        </>
      }
    >
      <Plot
        x={[0, 10]}
        y={[-3, 11]}
        height={300}
        xLabel="x (e.g. market return)"
        yLabel="y"
        onPointerDown={(e, s) => {
          const rc = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const px = e.clientX - rc.left - 52;
          const py = e.clientY - rc.top - 12;
          if (px < 0 || px > s.w || py < 0 || py > s.h) return;
          setExtra((x) => [...x, [s.ix(px), s.iy(py)]]);
        }}
      >
        {(s) => (
          <>
            {test.map(([x, y], i) => (
              <circle key={`t${i}`} cx={s.sx(x)} cy={s.sy(y)} r={3.5} fill="none" stroke="var(--muted)" strokeWidth={1.2} opacity={0.6} />
            ))}
            {showRes &&
              pts.map(([x, y], i) => <line key={`r${i}`} x1={s.sx(x)} x2={s.sx(x)} y1={s.sy(y)} y2={s.sy(f(x))} stroke="var(--c3)" strokeWidth={1.2} opacity={0.7} />)}
            <path d={s.line(curve)} fill="none" stroke="var(--c1)" strokeWidth={2.5} />
            {train.map(([x, y], i) => (
              <circle key={i} cx={s.sx(x)} cy={s.sy(y)} r={5} fill="var(--c1)" stroke="var(--surface)" strokeWidth={2} />
            ))}
            {extra.map(([x, y], i) => (
              <circle key={`e${i}`} cx={s.sx(x)} cy={s.sy(y)} r={6} fill="var(--c4)" stroke="var(--surface)" strokeWidth={2} />
            ))}
          </>
        )}
      </Plot>
      <div className="legend">
        <span><i style={{ background: 'var(--c1)', height: 8, width: 8, borderRadius: 4 }} /> training points</span>
        <span><i style={{ border: '1.5px solid var(--muted)', height: 8, width: 8, borderRadius: 4, background: 'transparent' }} /> test points</span>
        <span><i style={{ background: 'var(--c4)', height: 8, width: 8, borderRadius: 4 }} /> your points</span>
        <span><i style={{ background: 'var(--c1)' }} /> fit</span>
        {showRes && <span><i style={{ background: 'var(--c3)' }} /> residuals</span>}
      </div>
      <div className="widget-controls">
        <Slider label="polynomial degree" value={deg} min={1} max={12} onChange={setDeg} />
        <Slider label="training points" value={n} min={5} max={100} onChange={setN} />
        <Slider label="noise σ" value={noise} min={0.1} max={3} step={0.1} onChange={setNoise} />
      </div>
      <div className="widget-row">
        <Switch checked={showRes} onChange={setShowRes} label="residuals" />
        <button className="btn btn-sm btn-outline" onClick={() => setSeed(randomSeed())}>
          <Shuffle /> new data
        </button>
        <button className="btn btn-sm btn-ghost" onClick={() => setExtra([])} disabled={!extra.length}>
          <RotateCcw /> remove my points
        </button>
      </div>
      <div className="stats-row">
        <Stat k="train R²" v={fmt(r2(pts), 3)} />
        <Stat k="test R²" v={fmt(r2(test), 3)} color={r2(test) < r2(pts) - 0.15 ? 'var(--bad)' : undefined} />
        <Stat k="OLS slope β" v={`${fmt(lin.slope)} ± ${fmt(lin.seSlope)}`} />
        <Stat k="intercept α" v={fmt(lin.intercept)} />
      </div>
    </Widget>
  );
}
