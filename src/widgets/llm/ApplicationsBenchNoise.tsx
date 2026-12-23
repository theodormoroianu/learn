import { useState } from 'react';
import { Scale } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Slider, Stat } from '../../components/ui/Controls';

/** Standard error of an accuracy p measured on n independent questions. */
export function accuracySE(p: number, n: number) {
  return Math.sqrt((p * (1 - p)) / n);
}

/**
 * How noisy is a benchmark score? Two models, one benchmark of n questions:
 * 95% intervals for each score and for their difference (unpaired normal approximation).
 */
export function ApplicationsBenchNoiseWidget() {
  const [n, setN] = useState(200);
  const [a, setA] = useState(42);
  const [b, setB] = useState(38);
  const pa = a / 100;
  const pb = b / 100;
  const seA = accuracySE(pa, n);
  const seB = accuracySE(pb, n);
  const seDiff = Math.sqrt(seA * seA + seB * seB);
  const diff = pa - pb;
  const lo = diff - 1.96 * seDiff;
  const hi = diff + 1.96 * seDiff;
  const significant = lo > 0 || hi < 0;
  // questions needed so that the observed gap equals 1.96 standard errors of the difference
  const gap = Math.abs(diff);
  const needed = gap > 0 ? Math.ceil((1.96 * 1.96 * (pa * (1 - pa) + pb * (1 - pb))) / (gap * gap)) : Infinity;
  const pts = (x: number) => (x * 100).toFixed(1);

  const W = 320;
  const x = (v: number) => 20 + (v / 100) * (W - 40);
  const bar = (p: number, se: number, y: number, color: string, label: string) => {
    const l = Math.max(0, p - 1.96 * se) * 100;
    const r = Math.min(1, p + 1.96 * se) * 100;
    return (
      <g>
        <text x={20} y={y - 10} fontSize={11} fill="var(--muted)">
          {label}: {pts(p)} ± {pts(1.96 * se)}
        </text>
        <line x1={x(l)} x2={x(r)} y1={y} y2={y} stroke={color} strokeWidth={6} strokeLinecap="round" opacity={0.35} />
        <circle cx={x(p * 100)} cy={y} r={5} fill={color} />
      </g>
    );
  };

  return (
    <Widget
      title="Is that benchmark gap real?"
      icon={<Scale />}
      help={
        <>
          <p>
            A benchmark score is an average of <i>n</i> right/wrong outcomes, so it has a standard error of{' '}
            <i>√(p(1−p)/n)</i>. The bars show 95% intervals (±1.96 standard errors) for two models.
          </p>
          <p>
            The interval for the <b>difference</b> uses the unpaired approximation <i>√(SE_A² + SE_B²)</i>. When both
            models answer the same questions, a paired test (counting only the questions where they disagree) is
            usually tighter, so treat this as a conservative first check. It also ignores sampling noise between runs,
            which adds more uncertainty for models sampled at temperature &gt; 0.
          </p>
        </>
      }
    >
      <div className="widget-controls">
        <Slider label="questions in the benchmark" value={n} min={20} max={3000} step={10} onChange={setN} />
        <Slider label="model A accuracy" value={a} min={1} max={99} onChange={setA} format={(v) => `${v}%`} />
        <Slider label="model B accuracy" value={b} min={1} max={99} onChange={setB} format={(v) => `${v}%`} />
      </div>
      <svg viewBox={`0 0 ${W} 120`} width="100%" style={{ maxWidth: 520, display: 'block', margin: '6px auto' }}>
        {[0, 25, 50, 75, 100].map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={18} y2={100} stroke="var(--border)" strokeDasharray="2 3" />
            <text x={x(t)} y={114} fontSize={10} textAnchor="middle" fill="var(--muted)">
              {t}%
            </text>
          </g>
        ))}
        {bar(pa, seA, 40, 'var(--c1)', 'A')}
        {bar(pb, seB, 84, 'var(--c2)', 'B')}
      </svg>
      <div className="stats-row">
        <Stat k="gap A − B" v={`${pts(diff)} pts`} />
        <Stat k="95% interval of gap" v={`${pts(lo)} … ${pts(hi)}`} />
        <Stat k="verdict" v={significant ? 'likely real' : 'could be noise'} color={significant ? 'var(--good)' : 'var(--bad)'} />
        <Stat k="questions for this gap" v={Number.isFinite(needed) ? `≈ ${needed.toLocaleString('en-US')}` : '—'} />
      </div>
      <p className="widget-caption">
        Try n = 200 with 42% vs 38%: a 4-point gap whose interval easily includes zero. You need roughly 1,150
        questions before a 4-point gap at these accuracies clears the bar.
      </p>
    </Widget>
  );
}
