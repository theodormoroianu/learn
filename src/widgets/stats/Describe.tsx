import { useMemo, useState } from 'react';
import { ChartColumn, Shuffle, Ruler } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat, Switch } from '../../components/ui/Controls';
import { Bars, Plot, VLine } from '../../components/charts/Plot';
import {
  fmt,
  histogram,
  kurtosis,
  lognormalPdf,
  mean,
  median,
  mulberry32,
  normal,
  normalPdf,
  quantile,
  randomSeed,
  skewness,
  std,
  studentT,
  studentTPdf,
} from '../../lib/stats';

/** Mean vs median vs spread with a draggable outlier. */
export function MeanMedianWidget() {
  const [seed, setSeed] = useState(7);
  const [outlier, setOutlier] = useState(40);
  const [useOutlier, setUseOutlier] = useState(true);
  const base = useMemo(() => {
    const rng = mulberry32(seed);
    return Array.from({ length: 14 }, () => +normal(rng, 10, 3).toFixed(1));
  }, [seed]);
  const data = useOutlier ? [...base, outlier] : base;
  const m = mean(data);
  const md = median(data);
  const sd = std(data);
  const q1 = quantile(data, 0.25);
  const q3 = quantile(data, 0.75);
  const mad = median(data.map((x) => Math.abs(x - md)));

  return (
    <Widget
      title="Mean vs. median: drag the outlier"
      icon={<Ruler />}
      help={
        <>
          <p>
            Each dot is one observation (think: daily P&amp;L in $k). The <b>pink</b> line is the mean, the <b>teal</b> line
            the median. The shaded band is mean ± one standard deviation and the box is the interquartile range (IQR, from
            the 25th to the 75th percentile).
          </p>
          <p>
            Move the outlier slider. The mean and standard deviation chase the outlier, because every observation pulls on
            them in proportion to its distance. The median and IQR barely move: they only depend on the <em>order</em> of
            the data, so one extreme value can’t drag them. Statistics with this property are called <strong>robust</strong>
            .
          </p>
          <p>
            MAD (median absolute deviation) is a robust alternative to the standard deviation: the median distance from the
            median. For normal data, σ ≈ 1.4826 × MAD.
          </p>
        </>
      }
    >
      <Plot x={[-5, 65]} y={[0, 1]} height={150} yTicks={[]} grid={false} xLabel="value">
        {(s) => (
          <>
            <rect x={s.sx(m - sd)} y={s.sy(0.95)} width={Math.max(0, s.sx(m + sd) - s.sx(m - sd))} height={s.sy(0.05) - s.sy(0.95)} fill="var(--c3)" opacity={0.08} />
            <rect x={s.sx(q1)} y={s.sy(0.75)} width={s.sx(q3) - s.sx(q1)} height={s.sy(0.25) - s.sy(0.75)} fill="none" stroke="var(--c2)" strokeWidth={2} rx={6} style={{ transition: 'all .3s' }} />
            {data.map((x, i) => (
              <circle
                key={i}
                cx={s.sx(x)}
                cy={s.sy(0.5 + ((i * 37) % 11 - 5) * 0.035)}
                r={i === data.length - 1 && useOutlier ? 7 : 5}
                fill={i === data.length - 1 && useOutlier ? 'var(--c4)' : 'var(--c1)'}
                stroke="var(--surface)"
                strokeWidth={2}
                style={{ transition: 'cx .25s' }}
              />
            ))}
            <VLine s={s} x={m} color="var(--c3)" label="mean" />
            <VLine s={s} x={md} color="var(--c2)" label="median" dash labelY={s.h - 6} />
          </>
        )}
      </Plot>
      <div className="widget-controls">
        <Slider label="outlier value" value={outlier} min={-5} max={65} step={0.5} onChange={setOutlier} />
        <div className="row">
          <Switch checked={useOutlier} onChange={setUseOutlier} label="include outlier" />
          <button className="btn btn-sm btn-outline" onClick={() => setSeed(randomSeed())}>
            <Shuffle /> new sample
          </button>
        </div>
      </div>
      <div className="stats-row">
        <Stat k="mean" v={fmt(m)} color="var(--c3)" />
        <Stat k="median" v={fmt(md)} color="var(--c2)" />
        <Stat k="std dev" v={fmt(sd)} />
        <Stat k="IQR" v={fmt(q3 - q1)} />
        <Stat k="MAD" v={fmt(mad)} />
      </div>
    </Widget>
  );
}

type Dist = 'normal' | 'skewed' | 'fat' | 'bimodal';
const DISTS: Record<Dist, { label: string; draw: (r: () => number) => number; pdf: (x: number) => number; range: [number, number] }> = {
  normal: { label: 'normal', draw: (r) => normal(r), pdf: (x) => normalPdf(x), range: [-5, 5] },
  skewed: { label: 'right-skewed', draw: (r) => Math.exp(normal(r, 0, 0.6)) - 1, pdf: (x) => lognormalPdf(x + 1, 0, 0.6), range: [-1.5, 6] },
  fat: { label: 'fat-tailed (t₃)', draw: (r) => studentT(r, 3) / Math.sqrt(3), pdf: (x) => studentTPdf(x * Math.sqrt(3), 3) * Math.sqrt(3), range: [-5, 5] },
  bimodal: {
    label: 'bimodal',
    draw: (r) => (r() < 0.5 ? normal(r, -1.6, 0.6) : normal(r, 1.6, 0.6)),
    pdf: (x) => 0.5 * normalPdf(x, -1.6, 0.6) + 0.5 * normalPdf(x, 1.6, 0.6),
    range: [-4, 4],
  },
};

/** Histogram explorer: shape, bin width, skewness and kurtosis. */
export function HistogramWidget() {
  const [dist, setDist] = useState<Dist>('fat');
  const [n, setN] = useState(1000);
  const [bins, setBins] = useState(30);
  const [seed, setSeed] = useState(3);
  const [showPdf, setShowPdf] = useState(true);
  const D = DISTS[dist];
  const xs = useMemo(() => {
    const r = mulberry32(seed);
    return Array.from({ length: n }, () => D.draw(r));
  }, [dist, n, seed, D]);
  const [lo, hi] = D.range;
  const h = histogram(xs, lo, hi, bins);
  const dens = h.counts.map((c) => c / (n * h.width));
  const ymax = Math.max(...dens, ...Array.from({ length: 50 }, (_, i) => D.pdf(lo + ((hi - lo) * i) / 49))) * 1.1;
  const curve: [number, number][] = Array.from({ length: 200 }, (_, i) => {
    const x = lo + ((hi - lo) * i) / 199;
    return [x, D.pdf(x)];
  });
  const outside = xs.filter((x) => x < lo || x > hi).length;

  return (
    <Widget
      title="Histogram explorer: shape, skew & tails"
      icon={<ChartColumn />}
      help={
        <>
          <p>
            A histogram splits the range into bins and draws a bar whose <em>area</em> is the fraction of observations in
            that bin (we plot density, so the bars integrate to 1 and can be compared with the true curve).
          </p>
          <ul>
            <li>
              <strong>Bins</strong>: too few hide the shape; too many make it noisy. A common rule of thumb is about √n
              bins, or the Freedman–Diaconis width 2·IQR·n^(−1/3).
            </li>
            <li>
              <strong>Skewness</strong> measures asymmetry (third standardised moment). Positive = long right tail.
            </li>
            <li>
              <strong>Excess kurtosis</strong> measures tail heaviness (fourth standardised moment − 3). Normal = 0.
              Fat-tailed data — like daily returns — has positive excess kurtosis: extreme values are far more common than a
              normal distribution predicts. Note how noisy the sample kurtosis is for the t₃ distribution: its true
              kurtosis is infinite!
            </li>
          </ul>
        </>
      }
    >
      <Segmented value={dist} onChange={setDist} options={(Object.keys(DISTS) as Dist[]).map((k) => ({ value: k, label: DISTS[k].label }))} />
      <div style={{ marginTop: 10 }}>
        <Plot
          x={[lo, hi]}
          y={[0, ymax]}
          height={240}
          yLabel="density"
          tip={(x) => {
            const i = Math.floor((x - lo) / h.width);
            if (i < 0 || i >= bins) return null;
            return (
              <>
                bin [{fmt(lo + i * h.width)}, {fmt(lo + (i + 1) * h.width)})
                <br />
                count {h.counts[i]} · density {fmt(dens[i], 3)}
                <br />
                true pdf {fmt(D.pdf(lo + (i + 0.5) * h.width), 3)}
              </>
            );
          }}
        >
          {(s) => (
            <>
              <Bars s={s} data={h.edges.map((e, i) => [e, dens[i]])} width={h.width} color="var(--c1)" opacity={0.75} gap={bins > 60 ? 0.5 : 2} />
              {showPdf && <path d={s.line(curve)} fill="none" stroke="var(--c3)" strokeWidth={2} />}
            </>
          )}
        </Plot>
      </div>
      <div className="legend">
        <span>
          <i style={{ background: 'var(--c1)', height: 10 }} /> sample histogram
        </span>
        {showPdf && (
          <span>
            <i style={{ background: 'var(--c3)' }} /> true density
          </span>
        )}
      </div>
      <div className="widget-controls">
        <Slider label="sample size n" value={n} min={20} max={5000} step={10} onChange={setN} />
        <Slider label="bins" value={bins} min={4} max={100} onChange={setBins} />
        <div className="row">
          <Switch checked={showPdf} onChange={setShowPdf} label="true density" />
          <button className="btn btn-sm btn-outline" onClick={() => setSeed(randomSeed())}>
            <Shuffle /> resample
          </button>
        </div>
      </div>
      <div className="stats-row">
        <Stat k="mean" v={fmt(mean(xs))} />
        <Stat k="std dev" v={fmt(std(xs))} />
        <Stat k="skewness" v={fmt(skewness(xs))} />
        <Stat k="excess kurt." v={fmt(kurtosis(xs))} />
        <Stat k="off-chart" v={outside} />
      </div>
    </Widget>
  );
}
