import { useMemo, useState } from 'react';
import { Layers } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Segmented, Stat } from '../../components/ui/Controls';
import { mulberry32, normal } from '../../lib/stats';

const TOKS = ['<bos>', 'Anna', 'gave', 'Tom', 'the', 'key', '.', 'Then', 'Anna', 'lost', 'it'];
const N = TOKS.length;

type HeadId = 'prev' | 'sink' | 'induction' | 'content';

const HEADS: { id: HeadId; label: string; name: string; desc: string }[] = [
  { id: 'prev', label: 'H1', name: 'previous-token head', desc: 'Every token looks one step back. Cheap, local, and the building block of the induction head.' },
  { id: 'sink', label: 'H2', name: 'sink head', desc: 'Mostly parks its weight on <bos>: a learned “nothing to do here” setting (an attention sink).' },
  {
    id: 'induction',
    label: 'H3',
    name: 'induction head',
    desc: 'Finds an earlier copy of the current token and attends to the token that came after it: at the 2nd “Anna” it looks at “gave”, predicting a repeat.',
  },
  { id: 'content', label: 'H4', name: 'content head', desc: 'Links words by meaning: “it” → “key”, “lost” → “Anna”, “gave” → “Anna”.' },
];

/** Hand-made pre-softmax scores (already divided by √d_head) for each illustrative head. */
function headLogits(id: HeadId, seed: number): number[][] {
  const r = mulberry32(seed);
  const content: Record<string, number> = { '2,1': 3, '3,2': 2, '5,2': 2.5, '5,4': 1, '7,6': 1.5, '9,8': 3, '9,5': 1.5, '10,5': 4, '10,9': 1 };
  return Array.from({ length: N }, (_, i) =>
    Array.from({ length: N }, (_, j) => {
      let l = 0;
      if (id === 'prev') l = j === i - 1 || (i === 0 && j === 0) ? 4.5 : 0;
      else if (id === 'sink') l = j === 0 ? 3 : j === i ? 0.8 : 0;
      else if (id === 'induction') {
        const hit = j >= 1 && j <= i && TOKS[j - 1] === TOKS[i] && j - 1 < i;
        l = hit ? 5 : j === 0 ? 2.5 : 0;
      } else l = (content[`${i},${j}`] ?? 0) + (j === 0 ? 1.5 : 0) + (j === i ? 1 : 0);
      return l + normal(r, 0, 0.25);
    })
  );
}

function causalSoftmax(logits: number[][]): number[][] {
  return logits.map((row, i) => {
    const vis = row.slice(0, i + 1);
    const m = Math.max(...vis);
    const e = vis.map((x) => Math.exp(x - m));
    const s = e.reduce((a, b) => a + b, 0);
    return row.map((_, j) => (j <= i ? e[j] / s : 0));
  });
}

const fw = (w: number) => (w >= 0.995 ? '1' : w < 0.005 ? '0' : w.toFixed(2).slice(1));

function CausalHeatmap({ weights, sel, onSel }: { weights: number[][]; sel: number; onSel: (i: number) => void }) {
  const W = 340;
  const L = 50;
  const T = 46;
  const c = (W - L - 20) / N;
  const H = T + N * c + 4;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', maxWidth: 520, height: 'auto', display: 'block', margin: '10px auto 0' }} role="img" aria-label="Causal attention weights of the selected head">
      {TOKS.map((t, j) => {
        const x = L + j * c + c / 2;
        return (
          <text key={`c${j}`} x={x} y={T - 5} transform={`rotate(-45 ${x} ${T - 5})`} style={{ fontSize: 9.5, fill: 'var(--text-2)', fontFamily: 'var(--font-mono)' }}>
            {t}
          </text>
        );
      })}
      {TOKS.map((t, i) => (
        <g key={`r${i}`} onClick={() => onSel(i)} style={{ cursor: 'pointer' }}>
          <rect x={0} y={T + i * c} width={L + N * c} height={c} fill="transparent" />
          <text
            x={L - 5}
            y={T + i * c + c / 2}
            dy="0.32em"
            textAnchor="end"
            style={{ fontSize: 9.5, fontFamily: 'var(--font-mono)', fill: i === sel ? 'var(--accent)' : 'var(--text-2)', fontWeight: i === sel ? 700 : 400 }}
          >
            {t}
          </text>
          {TOKS.map((_, j) => {
            const masked = j > i;
            const w = weights[i][j];
            return (
              <g key={j}>
                <rect
                  x={L + j * c + 0.5}
                  y={T + i * c + 0.5}
                  width={c - 1}
                  height={c - 1}
                  rx={2}
                  fill={masked ? 'var(--surface-3)' : 'var(--accent)'}
                  fillOpacity={masked ? 0.6 : 0.05 + 0.95 * w}
                  style={{ transition: 'fill-opacity .25s' }}
                />
                {!masked && c >= 22 && (
                  <text
                    x={L + j * c + c / 2}
                    y={T + i * c + c / 2}
                    dy="0.32em"
                    textAnchor="middle"
                    style={{ fontSize: 8, fontFamily: 'var(--font-mono)', fill: w > 0.5 ? '#fff' : 'var(--text-2)', pointerEvents: 'none' }}
                  >
                    {fw(w)}
                  </text>
                )}
              </g>
            );
          })}
        </g>
      ))}
      <rect x={L} y={T + sel * c} width={N * c} height={c} fill="none" stroke="var(--text)" strokeWidth={1.5} rx={3} pointerEvents="none" />
    </svg>
  );
}

/** Four illustrative heads over the same causal sentence, plus a per-query summary of what each head reads. */
export function AttentionHeadsWidget() {
  const [head, setHead] = useState<HeadId>('induction');
  const [sel, setSel] = useState(8);
  const all = useMemo(() => {
    const out = {} as Record<HeadId, number[][]>;
    HEADS.forEach((h, k) => (out[h.id] = causalSoftmax(headLogits(h.id, 101 + k))));
    return out;
  }, []);
  const weights = all[head];
  const info = HEADS.find((h) => h.id === head)!;
  const argmax = (row: number[]) => row.indexOf(Math.max(...row));

  return (
    <Widget
      title="Four heads, one sentence, causal mask"
      icon={<Layers />}
      help={
        <>
          <p>
            Each head has its own <M>{'W_Q, W_K, W_V'}</M>, so it computes its own attention pattern over the same tokens.
            The four patterns here are hand-made to mimic heads that interpretability research has actually found in
            trained models; real heads are messier and many are hard to name.
          </p>
          <p>
            Grey cells are <strong>masked</strong>: query <i>i</i> may not look at key <i>j &gt; i</i>, so the scores
            there are set to −∞ before the softmax. Each row still sums to 1 over the visible keys. Click a row (or a
            query button) to see what every head reads at that position.
          </p>
          <p>
            The layer’s output at a position is the concatenation of all heads’ outputs, mixed by <M>{'W_O'}</M>: the
            next layer receives “the previous word, plus the word after the last ‘Anna’, plus the referent of ‘it’ …” in
            one vector.
          </p>
        </>
      }
    >
      <Segmented
        value={head}
        onChange={setHead}
        options={HEADS.map((h) => ({ value: h.id, label: h.label }))}
      />
      <p style={{ margin: '8px 0 0', fontSize: 14 }}>
        <strong>{info.name}</strong> — {info.desc}
      </p>
      <CausalHeatmap weights={weights} sel={sel} onSel={setSel} />
      <div className="widget-row" role="group" aria-label="Choose the query token" style={{ gap: 6, flexWrap: 'wrap' }}>
        <span style={{ fontSize: 13, color: 'var(--muted)', fontWeight: 600 }}>query:</span>
        {TOKS.map((t, i) => (
          <button
            key={i}
            type="button"
            className="btn btn-sm btn-outline"
            aria-pressed={i === sel}
            onClick={() => setSel(i)}
            style={{
              padding: '2px 7px',
              minHeight: 0,
              height: 'auto',
              fontFamily: 'var(--font-mono)',
              fontSize: 12,
              ...(i === sel ? { background: 'var(--accent)', color: '#fff', borderColor: 'var(--accent)' } : {}),
            }}
          >
            {t}
          </button>
        ))}
      </div>
      <div className="stats-row">
        {HEADS.map((h) => {
          const row = all[h.id][sel];
          const j = argmax(row);
          return <Stat key={h.id} k={`${h.label} reads`} v={`${TOKS[j]} (${row[j].toFixed(2)})`} color={h.id === head ? 'var(--accent)' : undefined} />;
        })}
      </div>
      <p className="widget-caption">
        Visible scores: {(N * (N + 1)) / 2} of {N * N} cells per head. Illustrative patterns, not from a real model.
      </p>
    </Widget>
  );
}
