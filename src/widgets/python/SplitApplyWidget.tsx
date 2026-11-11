import { useState } from 'react';
import { AnimatePresence, LayoutGroup, motion } from 'motion/react';
import { Rows3 } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented } from '../../components/ui/Controls';
import { Tokens } from '../../components/ui/Code';

const ROWS = [
  { id: 0, sym: 'AAPL', qty: 100 },
  { id: 1, sym: 'MSFT', qty: 50 },
  { id: 2, sym: 'AAPL', qty: 300 },
  { id: 3, sym: 'NVDA', qty: 200 },
  { id: 4, sym: 'MSFT', qty: 25 },
  { id: 5, sym: 'AAPL', qty: 40 },
];
const COLOR: Record<string, string> = { AAPL: 'var(--c1)', MSFT: 'var(--c2)', NVDA: 'var(--c3)' };
const AGGS = {
  sum: { label: 'sum', f: (xs: number[]) => xs.reduce((a, b) => a + b, 0) },
  mean: { label: 'mean', f: (xs: number[]) => +(xs.reduce((a, b) => a + b, 0) / xs.length).toFixed(1) },
  max: { label: 'max', f: (xs: number[]) => Math.max(...xs) },
  len: { label: 'len', f: (xs: number[]) => xs.length },
  cum_sum: { label: 'cum_sum', f: null },
  rank: { label: 'rank', f: null },
} as const;
type Agg = keyof typeof AGGS;

/** Visualises split → apply → combine for group_by().agg() vs. over(). */
export function SplitApplyWidget({ initial = 'group_by' }: { initial?: 'group_by' | 'over' }) {
  const [mode, setMode] = useState<'group_by' | 'over'>(initial);
  const [agg, setAgg] = useState<Agg>('sum');
  const [stage, setStage] = useState(2);
  const groups = ['AAPL', 'MSFT', 'NVDA'];
  const isWindowOnly = agg === 'cum_sum' || agg === 'rank';
  const effMode = isWindowOnly ? 'over' : mode;

  const perRow = (r: (typeof ROWS)[number]) => {
    const g = ROWS.filter((x) => x.sym === r.sym);
    if (agg === 'cum_sum') return g.filter((x) => x.id <= r.id).reduce((a, b) => a + b.qty, 0);
    if (agg === 'rank') return [...g].sort((a, b) => a.qty - b.qty).findIndex((x) => x.id === r.id) + 1;
    return AGGS[agg].f!(g.map((x) => x.qty));
  };

  const code =
    effMode === 'group_by'
      ? `df.group_by("sym").agg(pl.col("qty").${agg}())`
      : `df.with_columns(\n    pl.col("qty").${agg}().over("sym").alias("qty_${agg}")\n)`;

  return (
    <Widget
      title="Split → apply → combine"
      icon={<Rows3 />}
      help={
        <>
          <p>Both group-by aggregations and window functions follow the same three steps:</p>
          <ol>
            <li>
              <strong>Split</strong> the rows into groups by key (colour = group).
            </li>
            <li>
              <strong>Apply</strong> the expression to each group independently.
            </li>
            <li>
              <strong>Combine</strong> the results.
            </li>
          </ol>
          <p>The difference is only in the last step:</p>
          <ul>
            <li>
              <code>group_by().agg()</code> produces <strong>one row per group</strong>.
            </li>
            <li>
              <code>.over()</code> maps each group’s result <strong>back onto the original rows</strong>: an aggregate is
              broadcast to every row of its group, and a per-row expression (like <code>cum_sum</code> or{' '}
              <code>rank</code>) stays aligned with its rows. The frame keeps its shape and order.
            </li>
          </ul>
          <p>
            <code>cum_sum</code> and <code>rank</code> return one value per row, so they only make sense with{' '}
            <code>over</code>.
          </p>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 10 }}>
        <Segmented
          value={effMode}
          onChange={(m) => {
            setMode(m);
            if (m === 'group_by' && isWindowOnly) setAgg('sum');
          }}
          options={[
            { value: 'group_by', label: 'group_by().agg()' },
            { value: 'over', label: '.over() window' },
          ]}
        />
        <Segmented value={agg} onChange={setAgg} options={(Object.keys(AGGS) as Agg[]).map((k) => ({ value: k, label: AGGS[k].label }))} />
        <Segmented
          value={String(stage)}
          onChange={(v) => setStage(Number(v))}
          options={[
            { value: '0', label: '① input' },
            { value: '1', label: '② split' },
            { value: '2', label: '③ combine' },
          ]}
        />
      </div>
      <div className="code-block">
        <pre>
          <Tokens code={code} lang="python" />
        </pre>
      </div>
      <LayoutGroup>
        <div style={{ minHeight: 230 }}>
          {stage === 0 && (
            <div style={{ display: 'grid', gap: 4 }}>
              {ROWS.map((r) => (
                <RowChip key={r.id} r={r} />
              ))}
            </div>
          )}
          {stage === 1 && (
            <div className="row" style={{ alignItems: 'flex-start', gap: 14 }}>
              {groups.map((g) => (
                <div key={g} style={{ display: 'grid', gap: 4, padding: 6, borderRadius: 12, border: `1.5px dashed ${COLOR[g]}` }}>
                  {ROWS.filter((r) => r.sym === g).map((r) => (
                    <RowChip key={r.id} r={r} />
                  ))}
                </div>
              ))}
            </div>
          )}
          {stage === 2 &&
            (effMode === 'group_by' ? (
              <div style={{ display: 'grid', gap: 4 }}>
                {groups.map((g) => (
                  <motion.div
                    key={g}
                    layout
                    initial={{ opacity: 0, scale: 0.9 }}
                    animate={{ opacity: 1, scale: 1 }}
                    className="obj-box"
                    style={{ display: 'flex', gap: 16, borderColor: COLOR[g], padding: '6px 12px' }}
                  >
                    <b style={{ color: COLOR[g], width: 50 }}>{g}</b>
                    <span>
                      qty = <b>{AGGS[agg].f!(ROWS.filter((r) => r.sym === g).map((r) => r.qty))}</b>
                    </span>
                  </motion.div>
                ))}
                <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>
                  shape ({groups.length}, 2) — one row per group
                </div>
              </div>
            ) : (
              <div style={{ display: 'grid', gap: 4 }}>
                <AnimatePresence>
                  {ROWS.map((r) => (
                    <RowChip key={r.id} r={r} extra={`qty_${agg} = ${perRow(r)}`} />
                  ))}
                </AnimatePresence>
                <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>
                  shape ({ROWS.length}, 3) — original rows and order preserved
                </div>
              </div>
            ))}
        </div>
      </LayoutGroup>
    </Widget>
  );
}

function RowChip({ r, extra }: { r: (typeof ROWS)[number]; extra?: string }) {
  return (
    <motion.div
      layout
      layoutId={`row-${r.id}`}
      className="obj-box"
      style={{ display: 'flex', gap: 14, padding: '5px 12px', borderLeft: `4px solid ${COLOR[r.sym]}` }}
      transition={{ type: 'spring', stiffness: 380, damping: 32 }}
    >
      <span className="muted">#{r.id}</span>
      <b style={{ color: COLOR[r.sym] }}>{r.sym}</b>
      <span>qty {r.qty}</span>
      {extra && (
        <motion.b initial={{ opacity: 0 }} animate={{ opacity: 1 }} style={{ color: 'var(--accent-text)' }}>
          {extra}
        </motion.b>
      )}
    </motion.div>
  );
}
