import { useMemo, useState } from 'react';
import { CalendarClock, Mountain } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Segmented, Slider, Stat, Switch } from '../../components/ui/Controls';
import { Plot } from '../../components/charts/Plot';
import { mulberry32, normal } from '../../lib/stats';

/* ---------------------------------------------------- optimizer race on a valley */

// Loss: f(x, y) = 0.5 * (x^2 + K * y^2) — a long, narrow valley (condition number K).
const K = 20;
const loss = (x: number, y: number) => 0.5 * (x * x + K * y * y);
const START: [number, number] = [-3.6, 1.2];

type Pt = [number, number];

function run(kind: 'sgd' | 'mom' | 'adam', lr: number, steps: number, noise: boolean): Pt[] {
  const rng = mulberry32(7);
  let [x, y] = START;
  let vx = 0;
  let vy = 0;
  let mx = 0;
  let my = 0;
  let sx = 0;
  let sy = 0;
  const pts: Pt[] = [[x, y]];
  for (let t = 1; t <= steps; t++) {
    let gx = x;
    let gy = K * y;
    if (noise) {
      gx += normal(rng, 0, 1.5);
      gy += normal(rng, 0, 1.5);
    }
    if (kind === 'sgd') {
      x -= lr * gx;
      y -= lr * gy;
    } else if (kind === 'mom') {
      vx = 0.9 * vx + gx;
      vy = 0.9 * vy + gy;
      x -= lr * vx;
      y -= lr * vy;
    } else {
      mx = 0.9 * mx + 0.1 * gx;
      my = 0.9 * my + 0.1 * gy;
      sx = 0.999 * sx + 0.001 * gx * gx;
      sy = 0.999 * sy + 0.001 * gy * gy;
      const c1 = 1 - 0.9 ** t;
      const c2 = 1 - 0.999 ** t;
      x -= (lr * (mx / c1)) / (Math.sqrt(sx / c2) + 1e-8);
      y -= (lr * (my / c1)) / (Math.sqrt(sy / c2) + 1e-8);
    }
    if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > 1e6 || Math.abs(y) > 1e6) {
      pts.push([Math.sign(x || 1) * 1e6, Math.sign(y || 1) * 1e6]);
      break;
    }
    pts.push([x, y]);
  }
  return pts;
}

const fmtLoss = (pts: Pt[]) => {
  const [x, y] = pts[pts.length - 1];
  const l = loss(x, y);
  if (!Number.isFinite(l) || l > 1e4) return 'diverged';
  return l < 1e-3 ? l.toExponential(1) : l.toFixed(3);
};

const COLORS = { sgd: 'var(--bad)', mom: 'var(--c2)', adam: 'var(--good)' } as const;

export function FoundationsOptimizerWidget() {
  const [lr, setLr] = useState(0.04);
  const [alr, setAlr] = useState(0.15);
  const [steps, setSteps] = useState(60);
  const [noise, setNoise] = useState(false);
  const paths = useMemo(
    () => ({ sgd: run('sgd', lr, steps, noise), mom: run('mom', lr * 0.25, steps, noise), adam: run('adam', alr, steps, noise) }),
    [lr, alr, steps, noise]
  );
  const contours = useMemo(
    () =>
      [0.1, 0.5, 1.5, 3, 6, 10, 16].map((c) => {
        const rx = Math.sqrt(2 * c);
        const ry = Math.sqrt((2 * c) / K);
        return Array.from({ length: 97 }, (_, i) => {
          const a = (2 * Math.PI * i) / 96;
          return [rx * Math.cos(a), ry * Math.sin(a)] as Pt;
        });
      }),
    []
  );
  return (
    <Widget
      title="SGD vs momentum vs Adam in a narrow valley"
      icon={<Mountain />}
      help={
        <>
          <p>
            The ellipses are contour lines of <M>{'L(x,y) = \\tfrac12 (x^2 + 20\\,y^2)'}</M>: the loss is 20× more curved
            in <M>y</M> than in <M>x</M>. The minimum is at the centre. All three optimizers start at the same point.
          </p>
          <p>
            <strong>SGD</strong> (red) takes steps of size <M>{'\\eta \\nabla L'}</M>. The steep <M>y</M> direction limits
            how large <M>\eta</M> can be (above <M>{'2/20 = 0.1'}</M> it diverges), and with that small <M>\eta</M> the
            shallow <M>x</M> direction crawls.
          </p>
          <p>
            <strong>Momentum</strong> (blue, β = 0.9, using a quarter of the SGD learning rate since momentum amplifies
            steps up to 10×) accumulates velocity along the consistent <M>x</M> direction while the zig-zag in{' '}
            <M>y</M> partly cancels. <strong>Adam</strong> (green) divides each coordinate by its own running gradient
            size, so both directions move at a similar pace regardless of curvature.
          </p>
          <p>
            Switch on noise to mimic mini-batch gradients: the iterates no longer settle exactly at the minimum but
            jitter around it, with a jitter that scales with the learning rate. That is why training ends with a
            learning-rate decay.
          </p>
        </>
      }
    >
      <Plot x={[-4, 4]} y={[-1.6, 1.6]} height={250} grid={false}>
        {(s) => (
          <>
            {contours.map((c, i) => (
              <path key={i} d={s.line(c)} fill="none" stroke="var(--border-strong)" strokeWidth={1} />
            ))}
            <circle cx={s.sx(0)} cy={s.sy(0)} r={4} fill="var(--text)" />
            {(['sgd', 'mom', 'adam'] as const).map((k) => (
              <g key={k}>
                <path d={s.line(paths[k])} fill="none" stroke={COLORS[k]} strokeWidth={1.8} />
                {paths[k].map(([x, y], i) =>
                  Math.abs(x) < 10 && Math.abs(y) < 10 ? <circle key={i} cx={s.sx(x)} cy={s.sy(y)} r={1.8} fill={COLORS[k]} /> : null
                )}
              </g>
            ))}
          </>
        )}
      </Plot>
      <div className="legend">
        <span>
          <i style={{ background: COLORS.sgd }} /> SGD
        </span>
        <span>
          <i style={{ background: COLORS.mom }} /> momentum
        </span>
        <span>
          <i style={{ background: COLORS.adam }} /> Adam
        </span>
      </div>
      <div className="widget-controls">
        <Slider label="SGD learning rate η" value={lr} min={0.005} max={0.11} step={0.005} onChange={setLr} format={(v) => v.toFixed(3)} />
        <Slider label="Adam learning rate" value={alr} min={0.01} max={0.5} step={0.01} onChange={setAlr} format={(v) => v.toFixed(2)} />
        <Slider label="steps" value={steps} min={5} max={200} step={5} onChange={setSteps} />
      </div>
      <div className="widget-row">
        <Switch checked={noise} onChange={setNoise} label="noisy (mini-batch) gradients" />
      </div>
      <div className="stats-row">
        <Stat k="SGD final loss" v={fmtLoss(paths.sgd)} color={COLORS.sgd} />
        <Stat k="momentum final loss" v={fmtLoss(paths.mom)} color={COLORS.mom} />
        <Stat k="Adam final loss" v={fmtLoss(paths.adam)} color={COLORS.adam} />
      </div>
      <p className="widget-caption">
        Start loss is {loss(...START).toFixed(2)}. Push the SGD rate past 0.1 and watch it explode along the steep
        axis — the classic “loss went to NaN” failure.
      </p>
    </Widget>
  );
}

/* ----------------------------------------------------- learning-rate schedules */

type Sched = 'cosine' | 'wsd' | 'constant';

function lrAt(sched: Sched, t: number, warm: number, peak: number, minFrac: number, decayFrac: number) {
  if (t < warm) return (peak * t) / Math.max(warm, 1e-9);
  const lo = peak * minFrac;
  if (sched === 'constant') return peak;
  if (sched === 'cosine') {
    const p = (t - warm) / Math.max(1 - warm, 1e-9);
    return lo + 0.5 * (peak - lo) * (1 + Math.cos(Math.PI * p));
  }
  const start = 1 - decayFrac;
  if (t < start) return peak;
  return peak - ((peak - lo) * (t - start)) / decayFrac;
}

export function FoundationsScheduleWidget() {
  const [sched, setSched] = useState<Sched>('cosine');
  const [warmPct, setWarmPct] = useState(2);
  const [decayPct, setDecayPct] = useState(20);
  const total = 100_000;
  const peak = 3e-4;
  const minFrac = 0.1;
  const pts = useMemo(() => {
    const a: Pt[] = [];
    for (let i = 0; i <= 400; i++) {
      const t = i / 400;
      a.push([t * total, lrAt(sched, t, warmPct / 100, peak, minFrac, decayPct / 100) * 1e4]);
    }
    return a;
  }, [sched, warmPct, decayPct]);
  const auc = pts.reduce((acc, [, v]) => acc + v, 0) / pts.length / (peak * 1e4);
  return (
    <Widget
      title="Learning-rate schedules"
      icon={<CalendarClock />}
      helpTitle="Reading the schedule"
      help={
        <>
          <p>
            The learning rate starts at 0 and <strong>warms up</strong> linearly to the peak (here <M>{'3\\times10^{-4}'}</M>
            ) over the first few percent of a 100k-step run. Early on Adam’s second-moment estimates are poor and the
            network is far from any sensible region, so big steps can blow up the loss.
          </p>
          <p>
            <strong>Cosine</strong> then decays smoothly to 10% of the peak by the end. <strong>WSD</strong>{' '}
            (warmup–stable–decay) holds the peak flat and only decays in the final stretch — handy because you can branch
            off a decay from any checkpoint of the stable phase, or keep training longer without knowing the total step
            count in advance. <strong>Constant</strong> is shown for comparison.
          </p>
          <p>
            “Mean LR” is the average learning rate as a fraction of the peak — a rough measure of how much total movement
            the schedule allows.
          </p>
        </>
      }
    >
      <Segmented
        value={sched}
        onChange={setSched}
        options={[
          { value: 'cosine', label: 'cosine' },
          { value: 'wsd', label: 'WSD' },
          { value: 'constant', label: 'constant' },
        ]}
      />
      <Plot x={[0, total]} y={[0, 3.3]} height={220} xLabel="training step" yLabel="LR × 10⁻⁴" xFormat={(v) => (v === 0 ? '0' : `${v / 1000}k`)}>
        {(s) => <path d={s.area(pts)} fill="var(--accent)" fillOpacity={0.15} stroke="var(--accent)" strokeWidth={2.5} />}
      </Plot>
      <div className="widget-controls">
        <Slider label="warmup (% of steps)" value={warmPct} min={0} max={20} step={0.5} onChange={setWarmPct} format={(v) => `${v}%`} />
        {sched === 'wsd' && (
          <Slider label="decay phase (% of steps)" value={decayPct} min={5} max={50} step={1} onChange={setDecayPct} format={(v) => `${v}%`} />
        )}
      </div>
      <div className="stats-row">
        <Stat k="warmup steps" v={Math.round((total * warmPct) / 100).toLocaleString()} />
        <Stat k="final LR" v={lrAt(sched, 1, warmPct / 100, peak, minFrac, decayPct / 100).toExponential(1)} />
        <Stat k="mean LR / peak" v={auc.toFixed(2)} color="var(--accent)" />
      </div>
    </Widget>
  );
}
