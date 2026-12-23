import { useMemo, useState } from 'react';
import { Scale } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Slider, Stat } from '../../components/ui/Controls';
import { Plot } from '../../components/charts/Plot';

/**
 * Chinchilla-style parametric loss L(N, D) = E + A/N^α + B/D^β with the constants re-estimated by
 * Besiroglu et al. (2024, Epoch AI) from the Chinchilla paper's data. Illustrative only.
 */
const E = 1.82;
const A = 482.01;
const B = 2085.43;
const AL = 0.3478;
const BE = 0.3658;

export const chinchillaLoss = (N: number, D: number) => E + A / N ** AL + B / D ** BE;

/** Compute-optimal N for budget C under C = 6ND (closed form from setting dL/dN = 0 along the iso-FLOP curve). */
export function optimalN(C: number) {
  const G = ((AL * A) / (BE * B)) ** (1 / (AL + BE));
  return G * (C / 6) ** (BE / (AL + BE));
}

export function fmtCount(x: number) {
  const units: [number, string][] = [
    [1e12, 'T'],
    [1e9, 'B'],
    [1e6, 'M'],
    [1e3, 'k'],
  ];
  for (const [v, u] of units) if (x >= v) return `${Number((x / v).toPrecision(x / v >= 100 ? 3 : 2))}${u}`;
  return String(Number(x.toPrecision(2)));
}

const BUDGETS = [19, 21, 23, 25];

/** Pick a compute budget, see the iso-FLOP loss curve and the compute-optimal model size. */
export function ComputeAllocatorWidget() {
  const [logC, setLogC] = useState(23);
  const [shift, setShift] = useState(0); // log2(N / N_opt)
  const C = 10 ** logC;
  const nOpt = optimalN(C);
  const dOpt = C / (6 * nOpt);
  const lOpt = chinchillaLoss(nOpt, dOpt);
  const N = nOpt * 2 ** shift;
  const D = C / (6 * N);
  const L = chinchillaLoss(N, D);

  const curves = useMemo(() => {
    const mk = (c: number) => {
      const pts: [number, number][] = [];
      for (let x = 6; x <= 13.001; x += 0.05) pts.push([x, chinchillaLoss(10 ** x, c / (6 * 10 ** x))]);
      return pts;
    };
    return { faint: BUDGETS.map((b) => ({ b, pts: mk(10 ** b) })), cur: mk(C) };
  }, [C]);

  const optLine = useMemo(() => {
    const pts: [number, number][] = [];
    for (let c = 17; c <= 27; c += 0.25) {
      const n = optimalN(10 ** c);
      pts.push([Math.log10(n), chinchillaLoss(n, 10 ** c / (6 * n))]);
    }
    return pts;
  }, []);

  return (
    <Widget
      title="Chinchilla compute allocator"
      icon={<Scale />}
      help={
        <>
          <p>
            Each curve is an <b>iso-FLOP curve</b>: all (N, D) pairs with the same training compute C ≈ 6·N·D. Moving
            right means a bigger model trained on fewer tokens. Loss comes from a Chinchilla-style fit{' '}
            <i>L = E + A/N^α + B/D^β</i> (constants re-estimated by Besiroglu et al., 2024, from the Chinchilla paper’s
            data). The numbers are <b>illustrative</b>: real values depend on data, tokenizer and architecture.
          </p>
          <p>
            The dashed line connects the minima of all iso-FLOP curves: the compute-optimal frontier. Along it, N and D
            both grow roughly like √C, keeping about 20 tokens per parameter.
          </p>
          <p>
            Slide the model size left of the optimum to “overtrain” a small model: you pay a little loss for a model
            that is much cheaper to run (inference costs ≈ 2N FLOPs per token).
          </p>
        </>
      }
    >
      <Plot
        x={[6, 13]}
        y={[1.8, 4.2]}
        height={280}
        xLabel="parameters N (log scale)"
        yLabel="loss"
        xTicks={[6, 7, 8, 9, 10, 11, 12, 13]}
        xFormat={(v) => fmtCount(10 ** v)}
      >
        {(s) => (
          <>
            {curves.faint.map(({ b, pts }) => (
              <g key={b}>
                <path d={s.line(pts)} fill="none" stroke="var(--muted)" strokeWidth={1} opacity={0.45} />
              </g>
            ))}
            <path d={s.line(optLine)} fill="none" stroke="var(--c2)" strokeWidth={1.5} strokeDasharray="5 4" />
            <path d={s.line(curves.cur)} fill="none" stroke="var(--c1)" strokeWidth={2.5} />
            <circle cx={s.sx(Math.log10(nOpt))} cy={s.sy(lOpt)} r={6} fill="var(--c2)" stroke="var(--surface)" strokeWidth={2} />
            <circle cx={s.sx(Math.log10(N))} cy={s.sy(L)} r={6} fill="var(--c3)" stroke="var(--surface)" strokeWidth={2} />
          </>
        )}
      </Plot>
      <div className="widget-controls">
        <Slider
          label="training compute C (FLOPs)"
          value={logC}
          min={18}
          max={26}
          step={0.1}
          onChange={setLogC}
          format={(v) => `1e${v.toFixed(1)}`}
        />
        <Slider
          label="model size vs optimum"
          value={shift}
          min={-5}
          max={3}
          step={0.5}
          onChange={setShift}
          format={(v) => (v === 0 ? 'optimal' : v < 0 ? `÷${(2 ** -v).toFixed(v % 1 ? 1 : 0)}` : `×${(2 ** v).toFixed(v % 1 ? 1 : 0)}`)}
        />
      </div>
      <div className="stats-row">
        <Stat k="optimal N" v={fmtCount(nOpt)} color="var(--c2)" />
        <Stat k="optimal D (tokens)" v={fmtCount(dOpt)} />
        <Stat k="tokens / param" v={(dOpt / nOpt).toFixed(1)} />
        <Stat k="loss at optimum" v={lOpt.toFixed(3)} />
      </div>
      <div className="stats-row">
        <Stat k="your N" v={fmtCount(N)} color="var(--c3)" />
        <Stat k="your D" v={fmtCount(D)} />
        <Stat k="tokens / param" v={(D / N).toFixed(D / N >= 100 ? 0 : 1)} />
        <Stat k="loss penalty" v={`+${(L - lOpt).toFixed(3)}`} />
        <Stat k="inference cost / token" v={`${(N / nOpt).toFixed(N / nOpt < 1 ? 2 : 1)}×`} />
      </div>
    </Widget>
  );
}
