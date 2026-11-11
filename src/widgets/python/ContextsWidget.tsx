import { useState, type ReactNode } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Table2 } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented } from '../../components/ui/Controls';
import { Tokens } from '../../components/ui/Code';

type Row = (string | number)[];
interface Frame {
  cols: string[];
  rows: Row[];
  newCols?: number[];
}

const BASE: Frame = {
  cols: ['sym', 'px', 'qty'],
  rows: [
    ['AAPL', 190, 100],
    ['MSFT', 410, 50],
    ['AAPL', 192, 300],
    ['NVDA', 120, 200],
    ['MSFT', 412, 25],
  ],
};

const CASES: Record<string, { code: string; out: Frame; note: ReactNode }> = {
  select: {
    code: `df.select(\n    pl.col("sym"),\n    (pl.col("px") * pl.col("qty")).alias("notional"),\n)`,
    out: { cols: ['sym', 'notional'], rows: BASE.rows.map((r) => [r[0], (r[1] as number) * (r[2] as number)]), newCols: [1] },
    note: (
      <>
        <b>select</b> returns <em>only</em> the expressions you list. Row count is preserved (unless every expression
        aggregates).
      </>
    ),
  },
  with_columns: {
    code: `df.with_columns(\n    (pl.col("px") * pl.col("qty")).alias("notional"),\n)`,
    out: { cols: ['sym', 'px', 'qty', 'notional'], rows: BASE.rows.map((r) => [...r, (r[1] as number) * (r[2] as number)]), newCols: [3] },
    note: (
      <>
        <b>with_columns</b> keeps every existing column and adds (or replaces, if the name exists) the new ones.
      </>
    ),
  },
  filter: {
    code: `df.filter(\n    pl.col("px") > 150,\n    pl.col("qty") >= 50,\n)`,
    out: { cols: BASE.cols, rows: BASE.rows.filter((r) => (r[1] as number) > 150 && (r[2] as number) >= 50) },
    note: (
      <>
        <b>filter</b> keeps rows where the boolean expression is true (several predicates are AND-ed). Columns are
        unchanged.
      </>
    ),
  },
  agg: {
    code: `df.group_by("sym").agg(\n    pl.col("qty").sum(),\n    pl.col("px").mean().alias("avg_px"),\n)`,
    out: {
      cols: ['sym', 'qty', 'avg_px'],
      rows: [
        ['AAPL', 400, 191],
        ['MSFT', 75, 411],
        ['NVDA', 200, 120],
      ],
      newCols: [1, 2],
    },
    note: (
      <>
        <b>group_by().agg</b> evaluates each expression <em>per group</em> and returns one row per group. (Group order
        is not guaranteed unless you pass <code>maintain_order=True</code>.)
      </>
    ),
  },
  aggsel: {
    code: `df.select(\n    pl.col("qty").sum(),\n    pl.col("px").max(),\n)`,
    out: { cols: ['qty', 'px'], rows: [[675, 412]], newCols: [0, 1] },
    note: (
      <>
        Aggregating expressions in <b>select</b> reduce the whole frame to a single row.
      </>
    ),
  },
};

function MiniTable({ f, highlight }: { f: Frame; highlight?: boolean }) {
  return (
    <table style={{ margin: 0, fontSize: 13, display: 'table', width: 'auto' }}>
      <thead>
        <tr>
          {f.cols.map((c, i) => (
            <th key={c} style={{ fontFamily: 'var(--font-mono)', color: highlight && f.newCols?.includes(i) ? 'var(--accent-text)' : undefined }}>
              {c}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        <AnimatePresence initial={false}>
          {f.rows.map((r, ri) => (
            <motion.tr key={r.join('|') + ri} initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: ri * 0.04 }}>
              {r.map((v, ci) => (
                <td
                  key={ci}
                  style={{
                    fontFamily: 'var(--font-mono)',
                    background: highlight && f.newCols?.includes(ci) ? 'var(--accent-soft)' : undefined,
                  }}
                >
                  {v}
                </td>
              ))}
            </motion.tr>
          ))}
        </AnimatePresence>
      </tbody>
    </table>
  );
}

export function ContextsWidget() {
  const [k, setK] = useState<keyof typeof CASES>('select');
  const c = CASES[k];
  return (
    <Widget
      title="The same expressions in different contexts"
      icon={<Table2 />}
      help={
        <>
          <p>
            An expression like <code>pl.col("px") * pl.col("qty")</code> is just a description of a computation. What
            happens to its result depends on the <strong>context</strong> it is evaluated in:
          </p>
          <ul>
            <li>
              <code>select</code> — the result columns <em>are</em> the new frame.
            </li>
            <li>
              <code>with_columns</code> — results are added to the existing frame.
            </li>
            <li>
              <code>filter</code> — results must be booleans; they decide which rows survive.
            </li>
            <li>
              <code>group_by(...).agg</code> — expressions are evaluated once per group.
            </li>
          </ul>
          <p>Pick a context to see the input frame transform into the output.</p>
        </>
      }
    >
      <Segmented
        value={k}
        onChange={setK}
        options={[
          { value: 'select', label: 'select' },
          { value: 'with_columns', label: 'with_columns' },
          { value: 'filter', label: 'filter' },
          { value: 'agg', label: 'group_by.agg' },
          { value: 'aggsel', label: 'select (agg)' },
        ]}
      />
      <div className="code-block">
        <pre>
          <Tokens code={c.code} lang="python" />
        </pre>
      </div>
      <div className="row" style={{ alignItems: 'flex-start', gap: 20 }}>
        <div style={{ overflowX: 'auto' }}>
          <div className="mem-label">df (input)</div>
          <MiniTable f={BASE} />
        </div>
        <div style={{ fontSize: 22, alignSelf: 'center', color: 'var(--muted)' }}>→</div>
        <div style={{ overflowX: 'auto' }} key={k}>
          <div className="mem-label">
            result · shape ({c.out.rows.length}, {c.out.cols.length})
          </div>
          <MiniTable f={c.out} highlight />
        </div>
      </div>
      <p className="widget-caption">{c.note}</p>
    </Widget>
  );
}
