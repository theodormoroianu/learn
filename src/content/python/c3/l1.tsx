import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { SplitApplyWidget } from '../../../widgets/python/SplitApplyWidget';

export default function Lesson() {
  return (
    <>
      <p>
        Aggregating by key — volume per symbol, P&amp;L per strategy per day, fill rate per venue — is the most common
        analytical operation. In Polars it is <code>group_by(keys).agg(expressions)</code>, and because{' '}
        <code>agg</code> is just another expression context, everything you learned about expressions works inside it.
      </p>
      <SplitApplyWidget initial="group_by" />

      <h2>The basics</h2>
      <PyRunner
        code={`
          import polars as pl
          import numpy as np

          rng = np.random.default_rng(1)
          n = 2_000
          fills = pl.DataFrame({
              "strategy": rng.choice(["momo", "meanrev", "arb"], n),
              "sym": rng.choice(["AAPL", "MSFT", "NVDA", "TSLA"], n),
              "qty": rng.integers(-500, 500, n),
              "px": rng.uniform(90, 110, n).round(2),
              "pnl": rng.normal(2, 40, n).round(2),
          })

          (fills.group_by("strategy")
                .agg(
                    pl.len().alias("n_fills"),
                    pl.col("pnl").sum().alias("total_pnl"),
                    pl.col("pnl").mean().alias("avg_pnl"),
                    pl.col("sym").n_unique().alias("n_syms"),
                    (pl.col("qty").abs() * pl.col("px")).sum().alias("gross_notional"),
                )
                .sort("total_pnl", descending=True))
        `}
      />
      <p>
        A few things to notice: <code>pl.len()</code> counts rows per group; aggregations can be applied to arbitrary
        expressions (gross notional is computed per row, then summed per group); and the output has one row per group.
        <Help title="How group_by executes">
          <p>
            Polars hashes the key columns to assign every row a group, building for each group a list of row indices
            (“groups”). Each aggregation expression is then evaluated over those index lists.
          </p>
          <p>
            Common aggregations like <code>sum</code>, <code>mean</code>, <code>min</code>, <code>len</code> on plain
            columns hit specialised fast paths that compute all groups in a single pass without materialising each
            group. More complex expressions are evaluated group by group (still in Rust, and in parallel across groups
            on multi-core machines).
          </p>
          <p>
            Group order in the output is <strong>not deterministic</strong> by default, because the work is spread
            across threads. Pass <code>maintain_order=True</code> (slower) or <code>sort</code> the result.
          </p>
        </Help>
      </p>

      <h2>Multiple keys and expressions as keys</h2>
      <PyRunner
        code={`
          import polars as pl
          from datetime import datetime, timedelta

          trades = pl.DataFrame({
              "ts": [datetime(2024, 3, 1, 9, 30) + timedelta(minutes=37 * i) for i in range(12)],
              "sym": ["AAPL", "MSFT", "AAPL"] * 4,
              "qty": [100, 50, 300, 200, 25, 40, 10, 75, 60, 90, 30, 20],
          })

          (trades.group_by("sym", pl.col("ts").dt.hour().alias("hour"))
                 .agg(pl.col("qty").sum())
                 .sort("sym", "hour"))
        `}
      />

      <h2>Conditional and ordered aggregations</h2>
      <p>
        Inside <code>agg</code> you can <code>filter</code> an expression to aggregate only some rows of each group, and
        use <code>sort_by</code>/<code>first</code>/<code>last</code> for order-dependent aggregates — no need for
        separate frames and joins.
      </p>
      <PyRunner
        code={`
          import polars as pl

          fills = pl.DataFrame({
              "strategy": ["A", "A", "A", "B", "B", "B", "B"],
              "seq":      [1, 2, 3, 1, 2, 3, 4],
              "pnl":      [10.0, -4.0, 6.0, -2.0, -3.0, 8.0, 1.0],
          })

          fills.group_by("strategy", maintain_order=True).agg(
              wins=(pl.col("pnl") > 0).sum(),
              hit_rate=(pl.col("pnl") > 0).mean(),
              avg_win=pl.col("pnl").filter(pl.col("pnl") > 0).mean(),
              avg_loss=pl.col("pnl").filter(pl.col("pnl") < 0).mean(),
              last_pnl=pl.col("pnl").sort_by("seq").last(),
              best_seq=pl.col("seq").sort_by("pnl").last(),      # seq of the best fill
          )
        `}
      />
      <Callout kind="tip" title="Booleans aggregate nicely">
        <code>(cond).sum()</code> counts rows where a condition holds and <code>(cond).mean()</code> gives the
        fraction — the fastest way to compute hit rates, fill ratios, error rates…
      </Callout>

      <h2>Keeping the whole group: list aggregation</h2>
      <p>
        An expression that is <em>not</em> aggregated inside <code>agg</code> collects the group’s values into a{' '}
        <strong>List</strong> column. The <code>.list</code> namespace then lets you work on those lists, and{' '}
        <code>explode</code> turns them back into rows.
      </p>
      <PyRunner
        code={`
          import polars as pl

          df = pl.DataFrame({"sym": ["A", "B", "A", "A", "B"], "px": [1.0, 5.0, 2.0, 3.0, 4.0]})
          g = df.group_by("sym", maintain_order=True).agg(pl.col("px"))   # no aggregation -> list
          print(g)
          print(g.with_columns(n=pl.col("px").list.len(), last=pl.col("px").list.last(), top2=pl.col("px").list.sort(descending=True).list.head(2)))
          g.explode("px")
        `}
      />

      <h2>Top-k per group</h2>
      <PyRunner
        code={`
          import polars as pl

          df = pl.DataFrame({
              "sector": ["tech", "tech", "tech", "energy", "energy", "energy"],
              "sym":    ["AAPL", "MSFT", "NVDA", "XOM", "CVX", "COP"],
              "ret":    [0.012, 0.004, 0.031, -0.006, 0.009, 0.002],
          })

          # two best performers per sector, as lists...
          print(df.group_by("sector", maintain_order=True).agg(pl.col("sym").top_k_by("ret", k=2)))

          # ...or as rows, using a filter with a window function (next lesson!)
          df.filter(pl.col("ret").rank(descending=True).over("sector") <= 2)
        `}
      />

      <h2>Other ways to aggregate</h2>
      <ul>
        <li>
          <code>df.select(...)</code> with aggregations: one row for the whole frame.
        </li>
        <li>
          <code>df.group_by(...).agg(...)</code>: one row per group.
        </li>
        <li>
          <code>expr.over(...)</code>: per-group results broadcast back to every row (next lesson).
        </li>
        <li>
          <code>group_by_dynamic</code> / <code>rolling</code>: groups defined by time windows (chapter 5).
        </li>
        <li>
          <code>df.pivot(...)</code>: aggregate into a wide table (chapter 4).
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What does `pl.col("px")` produce inside `.agg(...)` when no aggregation is applied?',
    options: ['The first value of each group', 'A List column holding each group’s values', 'An error', 'The mean'],
    answer: 1,
    explain: 'Unaggregated expressions in agg are collected into lists, one per group.',
  },
  {
    type: 'mcq',
    prompt: 'How do you compute the fraction of winning trades per strategy?',
    options: ['`pl.col("pnl").filter(pl.col("pnl") > 0).len()`', '`(pl.col("pnl") > 0).mean()`', '`pl.col("pnl").mean() > 0`', '`pl.col("pnl").count() / pl.len()`'],
    answer: 1,
    explain: 'Booleans are 1/0, so their mean is the proportion of true values.',
  },
  {
    type: 'mcq',
    prompt: 'Why might two runs of the same `group_by().agg()` return groups in a different order?',
    options: ['A bug', 'Groups are processed in parallel; order isn’t guaranteed unless `maintain_order=True` or you sort', 'Hash seeds are random per call', 'Only for string keys'],
    answer: 1,
    explain: 'Sort the result or pass maintain_order=True when order matters (e.g. in tests).',
  },
  {
    type: 'mcq',
    prompt: 'Inside `agg`, what does `pl.col("sym").sort_by("ret").last()` return per group?',
    options: ['The alphabetically last symbol', 'The symbol with the highest return', 'The last row’s symbol', 'The highest return'],
    answer: 1,
    explain: 'Sort the sym values by ret ascending within the group, then take the last one.',
  },
  {
    type: 'code',
    prompt: 'Per `(strategy, sym)`, compute total `pnl`, the number of fills, and the average loss (mean pnl over losing fills only). Sort by total pnl descending.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def summary(fills: pl.DataFrame) -> pl.DataFrame:',
      '    return (',
      {
        options: ['        fills.group_by("strategy", "sym")', '        fills.group_by(["strategy"]).group_by("sym")', '        fills.over("strategy", "sym")'],
        answer: 0,
        explain: 'Pass several keys to a single group_by.',
      },
      '        .agg(',
      '            total=pl.col("pnl").sum(),',
      {
        options: ['            n=pl.len(),', '            n=pl.col("pnl").sum() / pl.col("pnl").mean(),', '            n=len(pl.col("pnl")),'],
        answer: 0,
        explain: '`pl.len()` is the row count per group. Python’s built-in `len` doesn’t work on expressions.',
      },
      {
        options: [
          '            avg_loss=pl.col("pnl").filter(pl.col("pnl") < 0).mean(),',
          '            avg_loss=pl.when(pl.col("pnl") < 0).then(pl.col("pnl")).otherwise(0).mean(),',
          '            avg_loss=pl.col("pnl").min(),',
        ],
        answer: 0,
        explain: 'Filter inside the aggregation. Replacing gains by 0 would dilute the average with the winners’ zeros.',
      },
      '        )',
      '        .sort("total", descending=True)',
      '    )',
    ],
    harness: `f = pl.DataFrame({"strategy": ["a", "a", "a", "b"], "sym": ["X", "X", "Y", "X"], "pnl": [5.0, -3.0, 1.0, -1.0]})
out = summary(f)
print(out)
row = out.filter((pl.col("strategy") == "a") & (pl.col("sym") == "X"))
assert row["total"][0] == 2.0 and row["n"][0] == 2 and row["avg_loss"][0] == -3.0
assert out["total"].to_list() == sorted(out["total"].to_list(), reverse=True)
print("✓ all tests passed")`,
  },
];
