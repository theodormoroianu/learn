import { useState } from 'react';
import { Scale } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Slider, Stat } from '../../components/ui/Controls';

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
/** Numerically stable −log σ(x). */
export const dpoLossFromMargin = (x: number) => (x > 0 ? Math.log1p(Math.exp(-x)) : -x + Math.log1p(Math.exp(x)));

/** DPO quantities for one preference pair, given the log-ratios log π/π_ref of the chosen and rejected answers. */
export function dpoPair(rhoW: number, rhoL: number, beta: number) {
  const margin = beta * (rhoW - rhoL);
  return {
    margin,
    loss: dpoLossFromMargin(margin),
    /** σ(−margin): how strongly this pair still pushes the model. */
    weight: sigmoid(-margin),
    prob: sigmoid(margin),
    rewardW: beta * rhoW,
    rewardL: beta * rhoL,
  };
}

const W = 300;
const H = 130;
const XMIN = -4;
const XMAX = 4;
const YMAX = 4.5;

export function PostTrainingDpoWidget() {
  const [beta, setBeta] = useState(0.1);
  const [rhoW, setRhoW] = useState(0);
  const [rhoL, setRhoL] = useState(0);
  const [steps, setSteps] = useState(0);
  const d = dpoPair(rhoW, rhoL, beta);

  const sx = (x: number) => ((x - XMIN) / (XMAX - XMIN)) * W;
  const sy = (y: number) => H - (Math.min(y, YMAX) / YMAX) * (H - 8);
  const curve = Array.from({ length: 81 }, (_, i) => {
    const x = XMIN + ((XMAX - XMIN) * i) / 80;
    return `${i ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(dpoLossFromMargin(x)).toFixed(1)}`;
  }).join(' ');
  const wcurve = Array.from({ length: 81 }, (_, i) => {
    const x = XMIN + ((XMAX - XMIN) * i) / 80;
    return `${i ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(sigmoid(-x) * YMAX * 0.5).toFixed(1)}`;
  }).join(' ');
  const mx = Math.max(XMIN, Math.min(XMAX, d.margin));

  const step = () => {
    // Illustrative: move the two log-ratios along the negative gradient of the loss (learning rate 2).
    const g = 2 * beta * d.weight;
    setRhoW((v) => Math.min(10, v + g));
    setRhoL((v) => Math.max(-10, v - g));
    setSteps((s) => s + 1);
  };

  return (
    <Widget
      title="DPO on a single preference pair"
      icon={<Scale />}
      help={
        <>
          <p>
            <M>{'\\rho_w = \\log \\pi_\\theta(y_w|x) - \\log \\pi_{\\text{ref}}(y_w|x)'}</M> is how much more (or less) likely
            the policy makes the <b>chosen</b> answer than the frozen reference model does; <M>{'\\rho_l'}</M> is the same
            for the <b>rejected</b> answer. Both start at 0 because the policy starts as a copy of the reference.
          </p>
          <p>
            DPO’s loss is <M>{'-\\log \\sigma(\\beta(\\rho_w - \\rho_l))'}</M>. The solid curve is that loss as a function
            of the margin; the dashed curve is the gradient weight <M>{'\\sigma(-\\text{margin})'}</M> (scaled to fit).
          </p>
          <p>
            “Gradient step” nudges <M>{'\\rho_w'}</M> up and <M>{'\\rho_l'}</M> down along the negative gradient. In a real
            model the gradient flows into the weights, and the two log-ratios move together with those of every other
            pair in the batch — here we pretend they are free parameters to show the shape of the update.
          </p>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H + 18}`} style={{ width: '100%', maxWidth: 520, display: 'block', margin: '0 auto' }}>
        <line x1={0} x2={W} y1={H} y2={H} stroke="var(--border-strong)" />
        <line x1={sx(0)} x2={sx(0)} y1={0} y2={H} stroke="var(--grid)" />
        <path d={wcurve} fill="none" stroke="var(--c2)" strokeWidth={1.5} strokeDasharray="4 3" />
        <path d={curve} fill="none" stroke="var(--accent)" strokeWidth={2} />
        <circle cx={sx(mx)} cy={sy(d.loss)} r={5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={1.5} />
        {[-4, -2, 0, 2, 4].map((t) => (
          <text key={t} x={sx(t)} y={H + 13} fontSize={10} textAnchor="middle" fill="var(--muted)">
            {t}
          </text>
        ))}
        <text x={W - 2} y={12} fontSize={10} textAnchor="end" fill="var(--accent)">
          loss −log σ(margin)
        </text>
        <text x={W - 2} y={26} fontSize={10} textAnchor="end" fill="var(--c2)">
          gradient weight σ(−margin)
        </text>
      </svg>
      <div className="widget-controls">
        <Slider label="β (strength of the KL leash)" value={beta} min={0.02} max={1} step={0.02} onChange={setBeta} format={(v) => v.toFixed(2)} />
        <Slider label="ρ_w: chosen log-ratio" value={rhoW} min={-10} max={10} step={0.1} onChange={setRhoW} format={(v) => v.toFixed(1)} />
        <Slider label="ρ_l: rejected log-ratio" value={rhoL} min={-10} max={10} step={0.1} onChange={setRhoL} format={(v) => v.toFixed(1)} />
      </div>
      <div className="widget-row">
        <button type="button" className="btn btn-sm btn-outline" onClick={step}>
          gradient step
        </button>
        <button
          type="button"
          className="btn btn-sm btn-outline"
          onClick={() => {
            setRhoW(-2);
            setRhoL(-8);
            setSteps(0);
          }}
        >
          both drop (likelihood displacement)
        </button>
        <button
          type="button"
          className="btn btn-sm btn-outline"
          onClick={() => {
            setRhoW(0);
            setRhoL(0);
            setSteps(0);
          }}
        >
          reset
        </button>
      </div>
      <div className="stats-row">
        <Stat k="margin β(ρ_w − ρ_l)" v={d.margin.toFixed(2)} color="var(--accent)" />
        <Stat k="loss" v={d.loss.toFixed(3)} />
        <Stat k="gradient weight" v={d.weight.toFixed(3)} color="var(--c2)" />
        <Stat k="P(chosen ≻ rejected)" v={`${(d.prob * 100).toFixed(1)}%`} />
        <Stat k="implied rewards" v={`${d.rewardW.toFixed(2)} / ${d.rewardL.toFixed(2)}`} />
        <Stat k="steps" v={steps} />
      </div>
      <p className="widget-caption">
        At the start the loss is log 2 ≈ 0.693 and the weight is 0.5. Press “gradient step” repeatedly: each step is
        smaller than the last, because a pair the model already ranks correctly stops contributing. With a small β the
        log-ratios must move much further to reach the same margin — β is the leash. The “both drop” preset shows a
        state with a lower loss than at the start even though the chosen answer became <i>less</i> likely than under the reference.
      </p>
    </Widget>
  );
}
