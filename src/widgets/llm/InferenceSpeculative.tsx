import { useMemo, useState } from 'react';
import { FastForward } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Slider, Stat } from '../../components/ui/Controls';

/** Expected tokens produced per target-model pass when drafting gamma tokens with i.i.d. acceptance rate alpha. */
export function expectedTokens(alpha: number, gamma: number) {
  return alpha >= 1 ? gamma + 1 : (1 - alpha ** (gamma + 1)) / (1 - alpha);
}

/** Wall-clock speedup over plain decoding when one draft token costs c target passes. */
export function speedup(alpha: number, gamma: number, c: number) {
  return expectedTokens(alpha, gamma) / (gamma * c + 1);
}

function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type Chip = 'ok' | 'bad' | 'fix' | 'bonus';

export function InferenceSpeculativeWidget() {
  const [alpha, setAlpha] = useState(0.8);
  const [gamma, setGamma] = useState(4);
  const [c, setC] = useState(0.05);
  const [seed, setSeed] = useState(3);

  const rounds = useMemo(() => {
    const r = mulberry32(seed * 104729);
    return Array.from({ length: 8 }, () => {
      const chips: Chip[] = [];
      for (let i = 0; i < gamma; i++) {
        if (r() < alpha) chips.push('ok');
        else {
          chips.push('bad', 'fix');
          return chips;
        }
      }
      chips.push('bonus');
      return chips;
    });
  }, [alpha, gamma, seed]);

  const produced = rounds.reduce((a, ch) => a + ch.filter((x) => x !== 'bad').length, 0);
  const E = expectedTokens(alpha, gamma);
  const S = speedup(alpha, gamma, c);
  const bars = Array.from({ length: 10 }, (_, i) => speedup(alpha, i + 1, c));
  const best = bars.indexOf(Math.max(...bars));
  const maxBar = Math.max(4, ...bars);
  const W = 320;
  const H = 92;
  const bw = W / bars.length;

  const color: Record<Chip, string> = { ok: 'var(--good)', bad: 'var(--bad)', fix: 'var(--c1)', bonus: 'var(--c2)' };

  return (
    <Widget
      title="Speculative decoding: draft, verify, accept"
      icon={<FastForward />}
      help={
        <>
          <p>
            Each round, a cheap drafter proposes <M>{'\\gamma'}</M> tokens; the big model scores all of them in{' '}
            <b>one</b> forward pass. Drafts are accepted left to right; at the first rejection the target model’s own
            (corrected) token is used and the rest is thrown away. If all drafts pass, the same pass yields one{' '}
            <b>bonus</b> token for free.
          </p>
          <p>
            With an acceptance rate <M>{'\\alpha'}</M> per token (assumed independent), a round produces on average{' '}
            <M>{'(1-\\alpha^{\\gamma+1})/(1-\\alpha)'}</M> tokens. If one draft step costs <M>c</M> of a target pass,
            the speedup is that number divided by <M>{'\\gamma c + 1'}</M>.
          </p>
          <p>
            Green = accepted draft, red = rejected draft, purple = corrected token from the target, blue = bonus token.
          </p>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 5 }}>
        {rounds.map((ch, i) => (
          <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 4, flexWrap: 'wrap' }}>
            <span style={{ fontSize: 11.5, color: 'var(--muted)', width: 52 }}>pass {i + 1}</span>
            {ch.map((x, k) => (
              <span
                key={k}
                title={x}
                style={{
                  width: 20,
                  height: 16,
                  borderRadius: 4,
                  background: color[x],
                  opacity: x === 'bad' ? 0.55 : 0.9,
                  display: 'inline-block',
                  textAlign: 'center',
                  fontSize: 10,
                  color: '#fff',
                  lineHeight: '16px',
                }}
              >
                {x === 'bad' ? '✕' : x === 'bonus' ? '+' : ''}
              </span>
            ))}
          </div>
        ))}
      </div>
      <div style={{ fontSize: 12.5, color: 'var(--muted)', marginTop: 6 }}>
        8 target passes produced <b>{produced}</b> tokens (plain decoding: 8).
      </div>
      <svg viewBox={`0 0 ${W} ${H + 18}`} width="100%" role="img" aria-label="Speedup versus number of draft tokens" style={{ display: 'block', marginTop: 10 }}>
        <line x1={0} x2={W} y1={H - H / maxBar} y2={H - H / maxBar} stroke="var(--muted)" strokeDasharray="3 3" />
        <text x={W - 2} y={H - H / maxBar - 3} textAnchor="end" style={{ fontSize: 10, fill: 'var(--muted)' }}>
          1× (no gain)
        </text>
        {bars.map((s, i) => {
          const h = (s / maxBar) * H;
          return (
            <g key={i}>
              <rect
                x={i * bw + 4}
                y={H - h}
                width={bw - 8}
                height={h}
                rx={3}
                fill={i + 1 === gamma ? 'var(--accent)' : i === best ? 'var(--c5)' : 'var(--c2)'}
                opacity={i + 1 === gamma ? 0.95 : 0.55}
              />
              <text x={i * bw + bw / 2} y={H + 13} textAnchor="middle" style={{ fontSize: 10.5, fill: 'var(--muted)' }}>
                {i + 1}
              </text>
            </g>
          );
        })}
      </svg>
      <div style={{ fontSize: 11.5, color: 'var(--muted)', textAlign: 'center' }}>speedup for γ = 1 … 10 draft tokens (green = best)</div>
      <div className="widget-controls">
        <Slider label="acceptance rate α" value={alpha} min={0.3} max={0.95} step={0.05} onChange={setAlpha} format={(v) => v.toFixed(2)} />
        <Slider label="draft tokens per round γ" value={gamma} min={1} max={10} onChange={setGamma} />
        <Slider label="draft cost c (fraction of a target pass)" value={c} min={0} max={0.5} step={0.01} onChange={setC} format={(v) => v.toFixed(2)} />
      </div>
      <div className="widget-row">
        <button type="button" className="btn btn-sm btn-outline" onClick={() => setSeed((s) => s + 1)}>
          re-run 8 passes
        </button>
      </div>
      <div className="stats-row">
        <Stat k="expected tokens / pass" v={E.toFixed(2)} />
        <Stat k="speedup" v={`${S.toFixed(2)}×`} color="var(--accent)" />
        <Stat k="best γ here" v={String(best + 1)} />
      </div>
      <p className="widget-caption">
        A built-in MTP head is nearly free (c ≈ 0.02–0.05) but usually drafts only 1–3 tokens; a separate small draft
        model costs more per token. Lower α and the best γ shrinks fast: long drafts are wasted if the first token is
        often wrong.
      </p>
    </Widget>
  );
}
