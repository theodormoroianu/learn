import { useMemo, useState } from 'react';
import { Grid3x3 } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';

type Mode = 'full' | 'window' | 'sink' | 'topk';

const N = 32;

/** Deterministic "indexer score" of key j for query i: a few content-relevant tokens, mild recency, hash noise. */
function indexScore(i: number, j: number) {
  const important = [2, 9, 17, 23];
  let s = important.includes(j) ? 2.2 : 0;
  s += 1.2 * Math.exp(-(i - j) / 3); // recent tokens tend to matter
  const h = Math.sin((i + 1) * 12.9898 + (j + 1) * 78.233) * 43758.5453;
  s += (h - Math.floor(h)) * 1.4; // reproducible pseudo-noise in [0, 1.4)
  return s;
}

export function attendedMask(mode: Mode, w: number, sinks: number, k: number): boolean[][] {
  const m: boolean[][] = [];
  for (let i = 0; i < N; i++) {
    const row = new Array<boolean>(N).fill(false);
    if (mode === 'topk') {
      const cand = Array.from({ length: i + 1 }, (_, j) => j);
      cand.sort((a, b) => indexScore(i, b) - indexScore(i, a));
      for (const j of cand.slice(0, k)) row[j] = true;
    } else {
      for (let j = 0; j <= i; j++) {
        if (mode === 'full') row[j] = true;
        else if (i - j < w) row[j] = true;
        else if (mode === 'sink' && j < sinks) row[j] = true;
      }
    }
    m.push(row);
  }
  return m;
}

export function EfficientAttentionMasksWidget() {
  const [mode, setMode] = useState<Mode>('window');
  const [w, setW] = useState(8);
  const [sinks, setSinks] = useState(2);
  const [k, setK] = useState(6);
  const [sel, setSel] = useState(N - 1);
  const mask = useMemo(() => attendedMask(mode, w, sinks, k), [mode, w, sinks, k]);

  const fullPairs = (N * (N + 1)) / 2;
  const pairs = mask.reduce((a, r) => a + r.filter(Boolean).length, 0);
  // KV rows that must still be kept after the last token, for the NEXT token
  const kept = mode === 'window' ? Math.min(w - 1, N) : mode === 'sink' ? Math.min(N, sinks + w - 1) : N;
  const cell = 10;
  const size = N * cell;
  const selRow = mask[sel].map((on, j) => (on ? j + 1 : 0)).filter(Boolean);

  return (
    <Widget
      title="Which keys does each query see?"
      icon={<Grid3x3 />}
      help={
        <>
          <p>
            Rows are queries (token positions 1–32), columns are keys. A filled cell means the query computes a score
            with that key. The empty upper triangle is the causal mask: no token sees the future.
          </p>
          <p>
            <b>Sliding window</b>: each query sees only the last <i>w</i> tokens (itself included). <b>Sinks + window</b>{' '}
            additionally always keeps the first few tokens, which models use as a place to “park” unneeded attention.{' '}
            <b>Top-k</b> imitates a DSA-style indexer: a cheap score is computed for every earlier key and only the
            <i> k</i> best are kept. The scores here are made up but deterministic: tokens 3, 10, 18 and 24 are
            “important”, recent tokens get a bonus, plus some fixed noise.
          </p>
          <p>
            “KV rows kept” is what must remain in memory after token 32 so that token 33 can be computed: a window can
            evict old tokens, top-k cannot, because the next query may pick any of them.
          </p>
        </>
      }
    >
      <Segmented
        value={mode}
        onChange={setMode}
        options={[
          { value: 'full', label: 'Full' },
          { value: 'window', label: 'Window' },
          { value: 'sink', label: 'Sinks+win' },
          { value: 'topk', label: 'Top-k' },
        ]}
      />
      <div style={{ display: 'flex', justifyContent: 'center', margin: '12px 0' }}>
        <svg
          viewBox={`-2 -2 ${size + 4} ${size + 4}`}
          style={{ width: '100%', maxWidth: 340, height: 'auto', touchAction: 'manipulation' }}
          role="img"
          aria-label="Attention pattern: rows are queries, columns are keys"
        >
          {mask.map((row, i) =>
            row.map((on, j) => (
              <rect
                key={`${i}-${j}`}
                x={j * cell + 0.5}
                y={i * cell + 0.5}
                width={cell - 1}
                height={cell - 1}
                rx={1.5}
                fill={on ? (i === sel ? 'var(--c2)' : 'var(--c1)') : j <= i ? 'var(--surface-3)' : 'transparent'}
                opacity={on ? (i === sel ? 1 : 0.75) : 1}
                onClick={() => setSel(i)}
                style={{ cursor: 'pointer' }}
              />
            ))
          )}
          <rect x={0} y={sel * cell} width={size} height={cell} fill="none" stroke="var(--c2)" strokeWidth={1} />
        </svg>
      </div>
      <div className="widget-controls">
        {(mode === 'window' || mode === 'sink') && (
          <Slider label="window w" value={w} min={1} max={N} onChange={setW} />
        )}
        {mode === 'sink' && <Slider label="sink tokens" value={sinks} min={1} max={4} onChange={setSinks} />}
        {mode === 'topk' && <Slider label="top-k positions" value={k} min={1} max={N} onChange={setK} />}
        <Slider label="selected query (tap a row)" value={sel + 1} min={1} max={N} onChange={(v) => setSel(v - 1)} />
      </div>
      <div className="stats-row">
        <Stat k="score pairs computed" v={`${pairs} / ${fullPairs}`} color="var(--c1)" />
        <Stat k="fraction of full" v={`${((pairs / fullPairs) * 100).toFixed(0)}%`} />
        <Stat k="KV rows kept for token 33" v={`${kept} / ${N}`} />
      </div>
      <p className="widget-caption">
        Query {sel + 1} attends to: {selRow.join(', ')}.
        {mode === 'topk' && ' (A real indexer still had to score all earlier keys to choose these.)'}
      </p>
    </Widget>
  );
}
