import { useState, type ReactNode } from 'react';
import { ChevronLeft, ChevronRight, RotateCcw, Workflow } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented } from '../../components/ui/Controls';
import { mulberry32, normal } from '../../lib/stats';

/* ------------------------------------------------------------------ */
/* A tiny, deterministic 2-layer decoder-only model (d = 8, 1 head).   */
/* Real math, random weights; only the unembedding is "rigged" so the  */
/* predictions look like a trained model's.                            */
/* ------------------------------------------------------------------ */

type Mat = number[][];
const D = 8;
const FF = 16;
const NL = 2;
export const VOCAB = ['The', ' cat', ' sat', ' on', ' the', ' mat', ' dog', '.'];
/** "The cat sat on" → " the" → " mat". */
const SEQ = [0, 1, 2, 3, 4];
const TARGET = [1, 2, 3, 4, 5];

const matmul = (a: Mat, b: Mat): Mat => a.map((r) => b[0].map((_, j) => r.reduce((s, x, k) => s + x * b[k][j], 0)));
const T = (a: Mat): Mat => a[0].map((_, j) => a.map((r) => r[j]));
const add = (a: Mat, b: Mat): Mat => a.map((r, i) => r.map((x, j) => x + b[i][j]));
const rms = (a: Mat): Mat =>
  a.map((r) => {
    const s = Math.sqrt(r.reduce((t, x) => t + x * x, 0) / r.length + 1e-6);
    return r.map((x) => x / s);
  });
const softmax = (r: number[]) => {
  const m = Math.max(...r.filter((x) => Number.isFinite(x)));
  const e = r.map((x) => (Number.isFinite(x) ? Math.exp(x - m) : 0));
  const z = e.reduce((s, x) => s + x, 0);
  return e.map((x) => x / z);
};
const silu = (x: number) => x / (1 + Math.exp(-x));
/** RoPE on pairs (0,1), (2,3), …; row i sits at absolute position i. */
const rope = (a: Mat): Mat =>
  a.map((r, pos) => {
    const o = r.slice();
    for (let p = 0; p < D / 2; p++) {
      const th = pos * Math.pow(100, (-2 * p) / D);
      const [x, y] = [r[2 * p], r[2 * p + 1]];
      o[2 * p] = x * Math.cos(th) - y * Math.sin(th);
      o[2 * p + 1] = x * Math.sin(th) + y * Math.cos(th);
    }
    return o;
  });

function randMat(rng: () => number, n: number, m: number, scale: number): Mat {
  return Array.from({ length: n }, () => Array.from({ length: m }, () => normal(rng) * scale));
}

const rng = mulberry32(2026);
const EMB = randMat(rng, VOCAB.length, D, 1);
const LAYERS = Array.from({ length: NL }, () => ({
  Wq: randMat(rng, D, D, 1 / Math.sqrt(D)),
  Wk: randMat(rng, D, D, 1 / Math.sqrt(D)),
  Wv: randMat(rng, D, D, 1 / Math.sqrt(D)),
  Wo: randMat(rng, D, D, 0.5 / Math.sqrt(D)),
  Wg: randMat(rng, D, FF, 1 / Math.sqrt(D)),
  Wu: randMat(rng, D, FF, 1 / Math.sqrt(D)),
  Wd: randMat(rng, FF, D, 0.5 / Math.sqrt(FF)),
}));

export interface LayerTrace {
  xin: Mat; h: Mat; q: Mat; k: Mat; v: Mat; scores: Mat; attn: Mat; mix: Mat; xmid: Mat; xout: Mat;
}

/** Full causal forward pass over all tokens at once (training / prefill). */
function forward(ids: number[], wu?: Mat) {
  const x0 = ids.map((i) => EMB[i].slice());
  let x = x0;
  const layers: LayerTrace[] = [];
  for (const W of LAYERS) {
    const h = rms(x);
    const q = rope(matmul(h, W.Wq));
    const k = rope(matmul(h, W.Wk));
    const v = matmul(h, W.Wv);
    const raw = matmul(q, T(k));
    const scores = raw.map((r, i) => r.map((s, j) => (j > i ? -Infinity : s / Math.sqrt(D))));
    const attn = scores.map(softmax);
    const mix = matmul(attn, v);
    const xmid = add(x, matmul(mix, W.Wo));
    const h2 = rms(xmid);
    const g = matmul(h2, W.Wg);
    const u = matmul(h2, W.Wu);
    const xout = add(xmid, matmul(g.map((r, i) => r.map((y, j) => silu(y) * u[i][j])), W.Wd));
    layers.push({ xin: x, h, q, k, v, scores, attn, mix, xmid, xout });
    x = xout;
  }
  const hf = rms(x);
  const logits = wu ? matmul(hf, wu) : [];
  return { x0, layers, hf, logits, probs: logits.map(softmax) };
}

/** "Trained" unembedding: each word's column points at the final states that should predict it. */
const WU: Mat = (() => {
  const { hf } = forward(SEQ);
  const r2 = mulberry32(7);
  const w = randMat(r2, D, VOCAB.length, 0.25);
  hf.forEach((row, p) => {
    const n = Math.sqrt(row.reduce((s, x) => s + x * x, 0));
    row.forEach((x, j) => (w[j][TARGET[p]] += (1.6 * x) / n));
  });
  return w;
})();

export const PREFILL = forward(SEQ.slice(0, 4), WU);
/** Same model over 5 tokens: its last row is exactly what one decode step computes. */
export const FULL = forward(SEQ, WU);

/** Largest difference between the 4 cached K/V rows and the same rows recomputed in the 5-token pass. */
export const CACHE_DRIFT = Math.max(
  ...PREFILL.layers.flatMap((L, l) =>
    L.k.flatMap((r, i) => r.map((x, j) => Math.max(Math.abs(x - FULL.layers[l].k[i][j]), Math.abs(L.v[i][j] - FULL.layers[l].v[i][j])))),
  ),
);

/* ------------------------------------------------------------------ */
/* Small view components                                               */
/* ------------------------------------------------------------------ */

const word = (i: number) => VOCAB[i].trim();
const LABELS = SEQ.map(word);
const mono = 'var(--font-mono)';

function cellBg(v: number) {
  const a = Math.min(1, Math.abs(v) / 2.2);
  return `color-mix(in srgb, ${v >= 0 ? 'var(--c1)' : 'var(--c4)'} ${Math.round(a * 85)}%, transparent)`;
}

function Block({ title, shape, children }: { title: ReactNode; shape?: string; children: ReactNode }) {
  return (
    <div style={{ display: 'inline-flex', flexDirection: 'column', gap: 4, minWidth: 0 }}>
      <div style={{ fontSize: 12.5, fontWeight: 600 }}>
        {title} {shape && <span style={{ fontFamily: mono, fontWeight: 400, color: 'var(--muted)', fontSize: 11.5 }}>{shape}</span>}
      </div>
      {children}
    </div>
  );
}

/** A matrix as rows of coloured cells; `hl` rows get an accent outline, `dim` rows are faded. */
function MatView({ m, rows, hl = [], dim = [], cell = 13 }: { m: Mat; rows: string[]; hl?: number[]; dim?: number[]; cell?: number }) {
  return (
    <div style={{ display: 'grid', gap: 2 }}>
      {m.map((r, i) => (
        <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 4, opacity: dim.includes(i) ? 0.45 : 1 }}>
          <span style={{ width: 30, fontSize: 11, fontFamily: mono, color: 'var(--muted)', textAlign: 'right', flex: 'none' }}>{rows[i]}</span>
          <span
            style={{
              display: 'flex',
              gap: 1,
              borderRadius: 4,
              outline: hl.includes(i) ? '2px solid var(--accent)' : 'none',
              outlineOffset: 1,
            }}
          >
            {r.map((v, j) => (
              <span key={j} title={v.toFixed(2)} style={{ width: cell, height: cell, borderRadius: 2, background: cellBg(v), border: '1px solid var(--border)' }} />
            ))}
          </span>
        </div>
      ))}
    </div>
  );
}

/** Scores or attention weights: rows = queries, columns = keys. Masked cells are hatched. */
function AttnGrid({ m, rows, cols, weights }: { m: Mat; rows: string[]; cols: string[]; weights: boolean }) {
  const c = 38;
  return (
    <div style={{ display: 'grid', gridTemplateColumns: `30px repeat(${cols.length}, ${c}px)`, gap: 2, fontFamily: mono, fontSize: 10.5 }}>
      <span />
      {cols.map((t, j) => (
        <span key={j} style={{ textAlign: 'center', color: 'var(--muted)' }}>{t}</span>
      ))}
      {m.map((r, i) => [
        <span key={`l${i}`} style={{ textAlign: 'right', color: 'var(--muted)', alignSelf: 'center', paddingRight: 4 }}>{rows[i]}</span>,
        ...r.map((v, j) => {
          const masked = !Number.isFinite(v) || (weights && v === 0 && j > i + (cols.length - rows.length));
          return (
            <span
              key={`${i}-${j}`}
              style={{
                height: 24,
                display: 'grid',
                placeItems: 'center',
                borderRadius: 4,
                border: '1px solid var(--border)',
                color: masked ? 'var(--muted)' : 'var(--text)',
                background: masked
                  ? 'repeating-linear-gradient(45deg, var(--surface-2) 0 4px, transparent 4px 8px)'
                  : weights
                    ? `color-mix(in srgb, var(--c2) ${Math.round(v * 80)}%, transparent)`
                    : cellBg(v),
              }}
            >
              {masked ? (weights ? '0' : '−∞') : v.toFixed(2)}
            </span>
          );
        }),
      ])}
    </div>
  );
}

function Bars({ p }: { p: number[] }) {
  const top = p.map((x, i) => [x, i]).sort((a, b) => b[0] - a[0]).slice(0, 4);
  return (
    <div style={{ display: 'grid', gap: 4, minWidth: 180 }}>
      {top.map(([x, i], r) => (
        <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, fontFamily: mono }}>
          <span style={{ width: 34, textAlign: 'right' }}>{word(i)}</span>
          <span style={{ flex: 1, height: 12, background: 'var(--surface-2)', borderRadius: 4, overflow: 'hidden' }}>
            <span style={{ display: 'block', height: '100%', width: `${x * 100}%`, background: r === 0 ? 'var(--accent)' : 'var(--c2)' }} />
          </span>
          <span style={{ width: 34 }}>{(x * 100).toFixed(0)}%</span>
        </div>
      ))}
    </div>
  );
}

const Tok = ({ t, on, dim }: { t: string; on?: boolean; dim?: boolean }) => (
  <span
    style={{
      fontFamily: mono,
      fontSize: 12.5,
      padding: '3px 8px',
      borderRadius: 6,
      border: `1px solid ${on ? 'var(--accent)' : 'var(--border)'}`,
      background: on ? 'var(--accent-soft)' : 'var(--surface-2)',
      opacity: dim ? 0.5 : 1,
    }}
  >
    {t}
  </span>
);

/* ------------------------------------------------------------------ */
/* The steps                                                           */
/* ------------------------------------------------------------------ */

type Mode = 'prefill' | 'decode';
interface Step {
  stage: number;
  title: string;
  body: ReactNode;
  cap: ReactNode;
  /** This step writes K/V for that layer (index) into the cache. */
  writes?: number;
}
const STAGES = ['tokens', 'embed', 'layer 1', 'layer 2', 'output'];
const Row = ({ children }: { children: ReactNode }) => (
  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '12px 18px', alignItems: 'flex-start' }}>{children}</div>
);
const S = ({ children }: { children: ReactNode }) => <code style={{ fontSize: '0.92em' }}>{children}</code>;

function buildSteps(mode: Mode): Step[] {
  const dec = mode === 'decode';
  const src = dec ? FULL : PREFILL;
  const idx = dec ? [4] : [0, 1, 2, 3];
  const sl = (m: Mat) => idx.map((i) => m[i]);
  const rl = idx.map((i) => LABELS[i]);
  const n = idx.length;
  const ctx = dec ? 5 : 4;
  const cols = LABELS.slice(0, ctx);
  const nx = `[${n}×8]`;

  /** K and V of a layer: in decode mode the full cache with the new row highlighted. */
  const kv = (l: number) => {
    const L = src.layers[l];
    return dec ? (
      <>
        <Block title={`K cache, layer ${l + 1}`} shape="[5×8]">
          <MatView m={L.k} rows={LABELS} hl={[4]} dim={[0, 1, 2, 3]} />
        </Block>
        <Block title={`V cache, layer ${l + 1}`} shape="[5×8]">
          <MatView m={L.v} rows={LABELS} hl={[4]} dim={[0, 1, 2, 3]} />
        </Block>
      </>
    ) : (
      <>
        <Block title="K" shape="[4×8]">
          <MatView m={L.k} rows={LABELS.slice(0, 4)} />
        </Block>
        <Block title="V" shape="[4×8]">
          <MatView m={L.v} rows={LABELS.slice(0, 4)} />
        </Block>
      </>
    );
  };
  const qkvCap = (l: number) =>
    dec ? (
      <>
        Only the new token’s vector goes in: <S>[1×8]·[8×8]</S> gives one <b>q</b>, one <b>k</b> and one <b>v</b> row for layer {l + 1}. The k and v
        rows are <b>appended</b> to this layer’s cache (highlighted); the 4 dimmed rows were computed during prefill and are reused untouched.
      </>
    ) : (
      <>
        <b>One</b> matrix multiply per projection, <S>[4×8]·[8×8] → [4×8]</S>, produces Q, K and V for every token of layer {l + 1}{' '}
        <b>simultaneously</b>: row <i>i</i> of K is token <i>i</i>’s key, computed from token <i>i</i>’s own row of the layer input
        {l === 1 ? ' — which is layer 1’s output, so this had to wait for layer 1 to finish' : ''}. RoPE then rotates q and k by position.
      </>
    );

  const steps: Step[] = [
    {
      stage: 0,
      title: 'Tokenize',
      body: (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {SEQ.slice(0, ctx).map((t, i) => (
            <Tok key={i} t={`${word(t)} #${t}`} on={!dec || i === 4} dim={dec && i < 4} />
          ))}
        </div>
      ),
      cap: dec ? (
        <>
          Prefill already handled “The cat sat on” and sampled <b>the</b>. Decoding feeds <b>only that one new token</b> (id 4, position 4) back
          in; the prompt is not re-run.
        </>
      ) : (
        <>
          The text becomes 4 token ids, positions 0–3. In training and prefill the whole sequence enters the model together as a{' '}
          <S>[4]</S> vector of ids (a batch adds a leading B dimension).
        </>
      ),
    },
    {
      stage: 1,
      title: 'Embedding lookup',
      body: (
        <Block title="X₀ = E[ids]" shape={nx}>
          <MatView m={sl(src.x0)} rows={rl} />
        </Block>
      ),
      cap: (
        <>
          Each id selects one row of the <S>[8×8]</S> embedding table (vocabulary 8 × d_model 8): <S>{nx}</S>. This is the start of the
          residual stream. With RoPE there is no position vector added here — position is applied to q and k inside every attention layer.
        </>
      ),
    },
  ];
  return steps.concat(layerSteps(), outSteps());

  function layerSteps(): Step[] {
    const L0 = src.layers[0];
    const L1 = src.layers[1];
    const scoreShape = `[${n}×8]·[8×${ctx}] → [${n}×${ctx}]`;
    return [
      {
        stage: 2,
        title: 'Layer 1 · RMSNorm',
        body: (
          <Block title="H = RMSNorm(X₀)" shape={nx}>
            <MatView m={sl(L0.h)} rows={rl} />
          </Block>
        ),
        cap: (
          <>
            Each row is rescaled to unit RMS (times a learned gain), independently per token: <S>{nx} → {nx}</S>. The residual stream X₀ itself
            is kept aside for the skip connection.
          </>
        ),
      },
      {
        stage: 2,
        title: 'Layer 1 · Q, K, V projections',
        writes: 0,
        body: (
          <Row>
            <Block title={dec ? 'q' : 'Q'} shape={nx}>
              <MatView m={sl(L0.q)} rows={rl} />
            </Block>
            {kv(0)}
          </Row>
        ),
        cap: qkvCap(0),
      },
      {
        stage: 2,
        title: 'Layer 1 · scores QKᵀ/√d with causal mask',
        body: <AttnGrid m={sl(L0.scores)} rows={rl} cols={cols} weights={false} />,
        cap: dec ? (
          <>
            <S>{scoreShape}</S>: the new q is dotted with all 5 cached keys, including its own. No mask is needed — every key in the cache
            is from the past or the present.
          </>
        ) : (
          <>
            <S>{scoreShape}</S>: every query against every key. Entries above the diagonal (a token looking at a <i>later</i> token) are set
            to −∞ — the causal mask. That is what lets all positions be computed at once without cheating.
          </>
        ),
      },
      {
        stage: 2,
        title: 'Layer 1 · softmax',
        body: <AttnGrid m={sl(L0.attn)} rows={rl} cols={cols} weights />,
        cap: (
          <>
            Softmax along each row turns scores into weights that sum to 1 ({n === 1 ? 'one row' : `${n} rows`} of {ctx}). Masked entries
            become exactly 0. {dec ? 'This row is the 5th row of the full causal pattern.' : 'Row “The” can only look at itself.'}
          </>
        ),
      },
      {
        stage: 2,
        title: 'Layer 1 · weighted sum of values',
        body: (
          <Block title="A·V" shape={nx}>
            <MatView m={sl(L0.mix)} rows={rl} />
          </Block>
        ),
        cap: (
          <>
            <S>[{n}×{ctx}]·[{ctx}×8] → {nx}</S>: each token’s output is a mix of the value rows it attends to. This is the only place where
            information moves <i>between</i> positions.
          </>
        ),
      },
      {
        stage: 2,
        title: 'Layer 1 · output projection + residual',
        body: (
          <Block title="X′ = X₀ + (A·V)·W_O" shape={nx}>
            <MatView m={sl(L0.xmid)} rows={rl} />
          </Block>
        ),
        cap: (
          <>
            <S>{nx}·[8×8]</S> mixes the heads’ outputs back to d_model, and the result is <b>added</b> to the residual stream (the skip
            connection).
          </>
        ),
      },
      {
        stage: 2,
        title: 'Layer 1 · FFN + residual',
        body: (
          <Block title="X₁ = X′ + FFN(RMSNorm(X′))" shape={nx}>
            <MatView m={sl(L0.xout)} rows={rl} />
          </Block>
        ),
        cap: (
          <>
            SwiGLU: <S>{nx}·[8×16]</S> twice (gate, up), elementwise SiLU(gate)·up, then <S>[{n}×16]·[16×8]</S>, added to the stream. Per
            token, no mixing across positions. <S>X₁</S> is layer 1’s output and layer 2’s input.
          </>
        ),
      },
      {
        stage: 3,
        title: 'Layer 2 · RMSNorm + Q, K, V',
        writes: 1,
        body: (
          <Row>
            <Block title={dec ? 'q' : 'Q'} shape={nx}>
              <MatView m={sl(L1.q)} rows={rl} />
            </Block>
            {kv(1)}
          </Row>
        ),
        cap: qkvCap(1),
      },
      {
        stage: 3,
        title: 'Layer 2 · masked attention',
        body: <AttnGrid m={sl(L1.attn)} rows={rl} cols={cols} weights />,
        cap: (
          <>
            Same recipe with layer 2’s own weights: scores <S>{scoreShape}</S>, {dec ? 'no mask needed' : 'causal mask'}, softmax. The
            pattern differs from layer 1 because the keys now encode context gathered by layer 1.
          </>
        ),
      },
      {
        stage: 3,
        title: 'Layer 2 · W_O, FFN, residuals',
        body: (
          <Block title="X₂ (layer 2 output)" shape={nx}>
            <MatView m={sl(L1.xout)} rows={rl} />
          </Block>
        ),
        cap: (
          <>
            Weighted sum of V, output projection, residual add, FFN, residual add — exactly as in layer 1. A real model repeats this block
            32–128 times.
          </>
        ),
      },
    ];
  }

  function outSteps(): Step[] {
    const vocabCols = VOCAB.map((_, i) => word(i));
    const preds = idx.map((i) => src.probs[i].indexOf(Math.max(...src.probs[i])));
    return [
      {
        stage: 4,
        title: 'Final RMSNorm',
        body: (
          <Block title="RMSNorm(X₂)" shape={nx}>
            <MatView m={sl(src.hf)} rows={rl} />
          </Block>
        ),
        cap: <>One last normalisation of the residual stream: <S>{nx} → {nx}</S>.</>,
      },
      {
        stage: 4,
        title: 'Unembedding → logits',
        body: (
          <Block title="logits = h·W_U" shape={`[${n}×8]`}>
            <div style={{ display: 'flex', gap: 1, marginLeft: 34, fontSize: 9.5, fontFamily: mono, color: 'var(--muted)' }}>
              {vocabCols.map((w) => (
                <span key={w} style={{ width: 16, textAlign: 'center', overflow: 'hidden' }}>{w.slice(0, 2)}</span>
              ))}
            </div>
            <MatView m={sl(src.logits)} rows={rl} cell={15} />
          </Block>
        ),
        cap: (
          <>
            <S>{nx}·[8×V]</S> with V = 8 words gives one score per vocabulary word <b>per position</b>: <S>[{n}×8]</S>. In a real model V ≈
            128k–256k.
          </>
        ),
      },
      {
        stage: 4,
        title: dec ? 'Softmax → sample “mat”' : 'Softmax → next token “the”',
        body: (
          <Row>
            <Block title={`p(next | …${rl[n - 1]})`}>
              <Bars p={src.probs[idx[n - 1]]} />
            </Block>
            {!dec && (
              <Block title="every position predicts its successor">
                <div style={{ display: 'grid', gap: 3, fontFamily: mono, fontSize: 12 }}>
                  {idx.map((i, r) => (
                    <span key={i}>
                      {LABELS[i]} → <b>{word(preds[r])}</b>
                    </span>
                  ))}
                </div>
              </Block>
            )}
          </Row>
        ),
        cap: dec ? (
          <>
            One row of probabilities, one sampled token: <b>mat</b>. Next step it goes through the stack alone, appending a 6th row to each
            layer’s K and V cache.
          </>
        ) : (
          <>
            In <b>training</b> all 4 rows are used: each position is scored against the true next token, so one pass gives 4 predictions. In{' '}
            <b>prefill</b> only the last row matters: sample <b>the</b>, and keep every layer’s K/V as the cache for decoding.
          </>
        ),
      },
    ];
  }
}

/* ------------------------------------------------------------------ */
/* Widget                                                              */
/* ------------------------------------------------------------------ */

const STEPS: Record<Mode, Step[]> = { prefill: buildSteps('prefill'), decode: buildSteps('decode') };

/** Per-layer KV cache: one slot per token, filled as the walk-through writes K/V rows. */
function CacheStrip({ mode, step, steps }: { mode: Mode; step: number; steps: Step[] }) {
  const dec = mode === 'decode';
  const n = dec ? 5 : 4;
  return (
    <div style={{ display: 'grid', gap: 6, marginTop: 14, padding: '10px 12px', borderRadius: 12, background: 'var(--surface-2)', border: '1px solid var(--border)' }}>
      <div style={{ fontSize: 12.5, fontWeight: 600 }}>KV cache (one K row + one V row per token, per layer)</div>
      {Array.from({ length: NL }, (_, l) => {
        const at = steps.findIndex((s) => s.writes === l);
        return (
          <div key={l} style={{ display: 'flex', alignItems: 'center', gap: 4, flexWrap: 'wrap' }}>
            <span style={{ width: 54, fontSize: 12, color: 'var(--muted)' }}>layer {l + 1}</span>
            {LABELS.slice(0, n).map((t, i) => {
              const filled = (dec && i < 4) || step >= at;
              const fresh = step === at && (!dec || i === 4);
              return (
                <span
                  key={i}
                  style={{
                    fontFamily: mono,
                    fontSize: 11,
                    minWidth: 38,
                    textAlign: 'center',
                    padding: '2px 4px',
                    borderRadius: 6,
                    border: `1px ${filled ? 'solid' : 'dashed'} ${fresh ? 'var(--accent)' : 'var(--border)'}`,
                    background: fresh ? 'var(--accent-soft)' : filled ? 'var(--surface)' : 'transparent',
                    color: filled ? 'var(--text)' : 'var(--muted)',
                    fontWeight: fresh ? 700 : 400,
                    transition: 'all .25s',
                  }}
                >
                  {filled ? t : '·'}
                </span>
              );
            })}
          </div>
        );
      })}
    </div>
  );
}

/** Step through one forward pass of a tiny 2-layer transformer, in prefill or decode mode. */
export function TransformerInActionWidget() {
  const [mode, setMode] = useState<Mode>('prefill');
  const [step, setStep] = useState(0);
  const steps = STEPS[mode];
  const s = steps[step];
  const choose = (m: Mode) => {
    setMode(m);
    setStep(0);
  };

  return (
    <Widget
      title="Model in action: following the tensors"
      icon={<Workflow />}
      help={
        <>
          <p>
            A real (tiny) decoder-only transformer: vocabulary of 8 words, d_model = 8, one attention head, 2 layers, SwiGLU FFN of width
            16, RoPE. Weights are random but fixed (seeded), so every number is deterministic; only the unembedding is set by hand so the
            predictions look like a trained model’s. Cells are coloured purple for positive and orange for negative values — hover for the
            number.
          </p>
          <p>
            Decode mode really runs the 5-token pass, and the cached rows from prefill match the recomputed ones exactly (largest difference: {CACHE_DRIFT}) —
            causality guarantees old keys and values never change.
          </p>
        </>
      }
    >
      <Segmented
        value={mode}
        onChange={choose}
        options={[
          { value: 'prefill', label: 'Prefill / training (all tokens at once)' },
          { value: 'decode', label: 'Decoding (one new token)' },
        ]}
      />
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginTop: 12 }} aria-label="Stage">
        {STAGES.map((t, i) => (
          <span
            key={t}
            style={{
              fontSize: 11.5,
              padding: '2px 8px',
              borderRadius: 999,
              border: '1px solid var(--border)',
              background: i === s.stage ? 'var(--accent)' : 'transparent',
              color: i === s.stage ? '#fff' : i < s.stage ? 'var(--text)' : 'var(--muted)',
            }}
          >
            {t}
          </span>
        ))}
      </div>
      <div style={{ fontWeight: 700, margin: '12px 0 8px', fontSize: 14.5 }}>
        <span style={{ color: 'var(--muted)', fontWeight: 500, fontSize: 12.5 }}>
          {step + 1}/{steps.length} ·{' '}
        </span>
        {s.title}
      </div>
      <div style={{ overflowX: 'auto', paddingBottom: 4, minHeight: 120 }}>{s.body}</div>
      <p className="widget-caption" style={{ minHeight: '4.6em' }} aria-live="polite">
        {s.cap}
      </p>
      <CacheStrip mode={mode} step={step} steps={steps} />
      <div className="widget-row">
        <button className="btn btn-sm" aria-label="Previous step" disabled={step === 0} onClick={() => setStep(step - 1)}>
          <ChevronLeft /> prev
        </button>
        <button className="btn btn-sm btn-primary" aria-label="Next step" disabled={step === steps.length - 1} onClick={() => setStep(step + 1)}>
          next <ChevronRight />
        </button>
        <button className="btn btn-sm btn-ghost" aria-label="Back to the first step" onClick={() => setStep(0)}>
          <RotateCcw />
        </button>
      </div>
    </Widget>
  );
}
