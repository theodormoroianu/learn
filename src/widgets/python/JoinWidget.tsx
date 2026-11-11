import { useState } from 'react';
import { motion } from 'motion/react';
import { Merge } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented } from '../../components/ui/Controls';
import { Tokens } from '../../components/ui/Code';

type How = 'inner' | 'left' | 'full' | 'semi' | 'anti' | 'asof';

const LEFT = [
  { sym: 'AAPL', qty: 100 },
  { sym: 'MSFT', qty: 50 },
  { sym: 'TSLA', qty: 20 },
  { sym: 'AAPL', qty: 30 },
];
const RIGHT = [
  { sym: 'AAPL', sector: 'Tech' },
  { sym: 'MSFT', sector: 'Tech' },
  { sym: 'XOM', sector: 'Energy' },
];
const TRADES = [
  { t: 3, px: 100.2 },
  { t: 7, px: 100.6 },
  { t: 12, px: 100.1 },
];
const QUOTES = [
  { t: 1, mid: 100.0 },
  { t: 5, mid: 100.5 },
  { t: 6, mid: 100.7 },
  { t: 11, mid: 100.2 },
];

const SYMCOL: Record<string, string> = { AAPL: 'var(--c1)', MSFT: 'var(--c2)', TSLA: 'var(--c3)', XOM: 'var(--c4)' };

function result(how: How) {
  const rows: { cells: (string | number | null)[]; leftIdx: number | null; rightIdx: number | null }[] = [];
  if (how === 'semi' || how === 'anti') {
    LEFT.forEach((l, i) => {
      const m = RIGHT.some((r) => r.sym === l.sym);
      if ((how === 'semi') === m) rows.push({ cells: [l.sym, l.qty], leftIdx: i, rightIdx: null });
    });
    return { cols: ['sym', 'qty'], rows };
  }
  const usedRight = new Set<number>();
  LEFT.forEach((l, i) => {
    const ms = RIGHT.map((r, j) => [r, j] as const).filter(([r]) => r.sym === l.sym);
    ms.forEach(([r, j]) => {
      usedRight.add(j);
      rows.push({ cells: how === 'full' ? [l.sym, l.qty, r.sym, r.sector] : [l.sym, l.qty, r.sector], leftIdx: i, rightIdx: j });
    });
    if (!ms.length && (how === 'left' || how === 'full')) rows.push({ cells: how === 'full' ? [l.sym, l.qty, null, null] : [l.sym, l.qty, null], leftIdx: i, rightIdx: null });
  });
  if (how === 'full') RIGHT.forEach((r, j) => !usedRight.has(j) && rows.push({ cells: [null, null, r.sym, r.sector], leftIdx: null, rightIdx: j }));
  return { cols: how === 'full' ? ['sym', 'qty', 'sym_right', 'sector'] : ['sym', 'qty', 'sector'], rows };
}

const CODE: Record<How, string> = {
  inner: 'trades.join(ref, on="sym", how="inner")',
  left: 'trades.join(ref, on="sym", how="left")',
  full: 'trades.join(ref, on="sym", how="full")',
  semi: 'trades.join(ref, on="sym", how="semi")   # filter: has a match',
  anti: 'trades.join(ref, on="sym", how="anti")   # filter: has NO match',
  asof: 'trades.join_asof(quotes, on="t", strategy="backward")',
};

const NOTES: Record<How, string> = {
  inner: 'Only keys present on both sides. AAPL appears twice on the left, so it matches twice. TSLA and XOM vanish.',
  left: 'Every left row is kept; unmatched rows get null for the right columns. The usual choice for “enrich my table”.',
  full: 'All rows from both sides; unmatched cells are null. Key columns are kept separately (sym, sym_right) unless coalesce=True.',
  semi: 'Keeps left rows that HAVE a match — but adds no columns and never duplicates rows. A fast “is in” filter.',
  anti: 'Keeps left rows that have NO match. Great for finding missing reference data.',
  asof: 'For each trade, take the last quote at or before the trade time. Both sides must be sorted by the key.',
};

function Cell({ v }: { v: string | number | null }) {
  if (v === null) return <td style={{ color: 'var(--muted)', fontStyle: 'italic', fontFamily: 'var(--font-mono)' }}>null</td>;
  return (
    <td style={{ fontFamily: 'var(--font-mono)', color: typeof v === 'string' && SYMCOL[v] ? SYMCOL[v] : undefined, fontWeight: typeof v === 'string' && SYMCOL[v] ? 700 : undefined }}>
      {v}
    </td>
  );
}

export function JoinWidget() {
  const [how, setHow] = useState<How>('left');
  const [hover, setHover] = useState<number | null>(null);
  const res = how === 'asof' ? null : result(how);
  const asof = TRADES.map((tr) => {
    let best: (typeof QUOTES)[number] | null = null;
    for (const q of QUOTES) if (q.t <= tr.t) best = q;
    return { ...tr, quote: best };
  });
  const hl = hover !== null && res ? res.rows[hover] : null;
  return (
    <Widget
      title="Join types, visualised"
      icon={<Merge />}
      help={
        <>
          <p>
            The left frame is <code>trades</code>, the right frame <code>ref</code> (reference data). Hover a result row to
            see which input rows produced it.
          </p>
          <p>
            Joins match rows by equal key values. If a key appears <em>n</em> times on the left and <em>m</em> times on
            the right, the inner join produces <em>n × m</em> rows for that key — the source of accidental row
            explosions. Use <code>validate="m:1"</code> to assert that the right side has unique keys.
          </p>
          <p>
            The <strong>asof</strong> join is different: it matches on the <em>nearest</em> key rather than an equal one
            — essential for aligning trades with the prevailing quote.
          </p>
        </>
      }
    >
      <Segmented
        value={how}
        onChange={(h) => (setHow(h), setHover(null))}
        options={(['inner', 'left', 'full', 'semi', 'anti', 'asof'] as How[]).map((h) => ({ value: h, label: h }))}
      />
      <div className="code-block">
        <pre>
          <Tokens code={CODE[how]} lang="python" />
        </pre>
      </div>
      {how !== 'asof' && res ? (
        <div className="row" style={{ alignItems: 'flex-start', gap: 18 }}>
          <div>
            <div className="mem-label">trades (left)</div>
            <table style={{ margin: 0, display: 'table', width: 'auto' }}>
              <thead>
                <tr>
                  <th>sym</th>
                  <th>qty</th>
                </tr>
              </thead>
              <tbody>
                {LEFT.map((l, i) => (
                  <tr key={i} style={{ background: hl?.leftIdx === i ? 'var(--accent-soft)' : undefined }}>
                    <Cell v={l.sym} />
                    <Cell v={l.qty} />
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div>
            <div className="mem-label">ref (right)</div>
            <table style={{ margin: 0, display: 'table', width: 'auto' }}>
              <thead>
                <tr>
                  <th>sym</th>
                  <th>sector</th>
                </tr>
              </thead>
              <tbody>
                {RIGHT.map((r, j) => (
                  <tr key={j} style={{ background: hl?.rightIdx === j ? 'var(--accent-soft)' : undefined }}>
                    <Cell v={r.sym} />
                    <Cell v={r.sector} />
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div style={{ overflowX: 'auto' }}>
            <div className="mem-label">result · {res.rows.length} rows</div>
            <table style={{ margin: 0, display: 'table', width: 'auto' }}>
              <thead>
                <tr>
                  {res.cols.map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {res.rows.map((r, i) => (
                  <motion.tr
                    key={`${how}-${i}`}
                    initial={{ opacity: 0, x: 12 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ delay: i * 0.05 }}
                    onPointerEnter={() => setHover(i)}
                    onPointerLeave={() => setHover(null)}
                    style={{ background: hover === i ? 'var(--accent-soft)' : undefined, cursor: 'default' }}
                  >
                    {r.cells.map((c, k) => (
                      <Cell key={k} v={c} />
                    ))}
                  </motion.tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div>
          <svg viewBox="0 0 640 120" style={{ width: '100%', height: 'auto' }}>
            <line x1={20} x2={620} y1={40} y2={40} stroke="var(--border-strong)" />
            <line x1={20} x2={620} y1={90} y2={90} stroke="var(--border-strong)" />
            <text x={20} y={28} fill="var(--muted)" fontSize={12}>
              quotes
            </text>
            <text x={20} y={112} fill="var(--muted)" fontSize={12}>
              trades
            </text>
            {QUOTES.map((q) => (
              <g key={q.t}>
                <circle cx={20 + q.t * 45} cy={40} r={7} fill="var(--c2)" />
                <text x={20 + q.t * 45} y={22} textAnchor="middle" fontSize={11} fill="var(--text-2)">
                  {q.mid}
                </text>
              </g>
            ))}
            {asof.map((a, i) => (
              <g key={a.t}>
                {a.quote && (
                  <motion.line
                    x1={20 + a.t * 45}
                    y1={84}
                    x2={20 + a.quote.t * 45}
                    y2={47}
                    stroke="var(--accent)"
                    strokeWidth={2}
                    initial={{ pathLength: 0 }}
                    animate={{ pathLength: 1 }}
                    transition={{ delay: 0.2 + i * 0.25, duration: 0.5 }}
                  />
                )}
                <rect x={20 + a.t * 45 - 7} y={83} width={14} height={14} rx={3} fill="var(--c1)" />
              </g>
            ))}
            {Array.from({ length: 14 }, (_, t) => (
              <text key={t} x={20 + t * 45} y={64} textAnchor="middle" fontSize={10} fill="var(--muted)">
                t={t}
              </text>
            ))}
          </svg>
          <table style={{ display: 'table', width: 'auto' }}>
            <thead>
              <tr>
                <th>t</th>
                <th>px</th>
                <th>mid (asof)</th>
                <th>quote age</th>
              </tr>
            </thead>
            <tbody>
              {asof.map((a) => (
                <tr key={a.t}>
                  <Cell v={a.t} />
                  <Cell v={a.px} />
                  <Cell v={a.quote?.mid ?? null} />
                  <Cell v={a.quote ? a.t - a.quote.t : null} />
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="widget-caption">{NOTES[how]}</p>
    </Widget>
  );
}
