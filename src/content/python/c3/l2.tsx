import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { SplitApplyWidget } from '../../../widgets/python/SplitApplyWidget';

export default function Lesson() {
  return (
    <>
      <p>
        A <strong>window function</strong> computes something per group but keeps every row. In Polars, any expression
        becomes a window function by appending <code>.over(keys)</code>. This is how you compute per-symbol returns in a
        long table of many symbols, demean signals cross-sectionally by date, rank stocks within sectors, and much more
        — in one pass, without joins.
      </p>
      <SplitApplyWidget initial="over" />

      <h2>Aggregates broadcast back to rows</h2>
      <PyRunner
        code={`
          import polars as pl

          df = pl.DataFrame({
              "date": ["d1", "d1", "d1", "d2", "d2", "d2"],
              "sym":  ["A", "B", "C", "A", "B", "C"],
              "ret":  [0.010, -0.002, 0.004, -0.006, 0.003, 0.012],
          })

          df.with_columns(
              mkt=pl.col("ret").mean().over("date"),                          # cross-sectional mean
              excess=pl.col("ret") - pl.col("ret").mean().over("date"),       # demeaned return
              z=((pl.col("ret") - pl.col("ret").mean()) / pl.col("ret").std()).over("date"),
              rank=pl.col("ret").rank(descending=True).over("date"),
          )
        `}
      />
      <p>
        Notice <code>z</code>: the <em>whole</em> expression is wrapped in <code>.over("date")</code>, so the mean and
        std are computed within each date. Wrapping the full expression vs. only part of it matters — both forms are
        useful.
      </p>

      <h2>Per-group time series: shift, diff, pct_change, cum_sum</h2>
      <p>
        With a long (“tidy”) table — one row per <code>(date, symbol)</code> — per-symbol time-series operations must
        not leak across symbols. <code>.over("sym")</code> guarantees that.
      </p>
      <PyRunner
        code={`
          import polars as pl

          px = pl.DataFrame({
              "date": [1, 2, 3, 4] * 2,
              "sym":  ["A"] * 4 + ["B"] * 4,
              "close": [10.0, 10.5, 10.2, 10.8, 50.0, 49.0, 49.5, 51.0],
          })

          px.with_columns(
              ret=pl.col("close").pct_change().over("sym"),
              ret_wrong=pl.col("close").pct_change(),          # leaks B's first row into A's last!
              cum_ret=(pl.col("close") / pl.col("close").first() - 1).over("sym"),
              prev_close=pl.col("close").shift(1).over("sym"),
          )
        `}
      />
      <Callout kind="warn" title="Row order matters">
        <code>shift</code>, <code>pct_change</code>, <code>cum_sum</code> and friends operate in the current row order
        within each group. Sort by time first (<code>df.sort("sym", "date")</code>), or pass{' '}
        <code>order_by="date"</code> to <code>over</code>, which sorts within each group for that computation only.
        <Help title="over(order_by=...) and mapping strategies">
          <p>
            <code>expr.over("sym", order_by="date")</code> evaluates the expression on each group’s rows sorted by{' '}
            <code>date</code>, then maps the results back to the original row positions — the output frame keeps its
            order.
          </p>
          <p>
            <code>over</code> also takes <code>mapping_strategy</code>:
          </p>
          <ul>
            <li>
              <code>"group_to_rows"</code> (default): results are placed back on the rows they came from.
            </li>
            <li>
              <code>"join"</code>: each row receives the whole group’s result as a <em>list</em>.
            </li>
            <li>
              <code>"explode"</code>: like group_to_rows but rows are reordered so each group is contiguous — faster, but
              changes the frame’s order, so it’s only valid in <code>select</code> (where every column is reordered
              consistently).
            </li>
          </ul>
        </Help>
      </Callout>
      <PyRunner
        code={`
          import polars as pl

          df = pl.DataFrame({
              "date": [3, 1, 2, 2, 1, 3],
              "sym":  ["A", "A", "A", "B", "B", "B"],
              "close": [12.0, 10.0, 11.0, 21.0, 20.0, 19.0],
          })
          # unsorted input: order_by makes the time-series op correct while keeping row order
          df.with_columns(ret=pl.col("close").pct_change().over("sym", order_by="date"))
        `}
      />

      <h2>Rolling statistics per group</h2>
      <PyRunner
        code={`
          import polars as pl
          import numpy as np

          rng = np.random.default_rng(3)
          n = 30
          df = pl.DataFrame({
              "t":   list(range(n)) * 2,
              "sym": ["A"] * n + ["B"] * n,
              "ret": np.concatenate([rng.normal(0, 0.01, n), rng.normal(0, 0.03, n)]),
          })

          out = df.with_columns(
              vol_10=pl.col("ret").rolling_std(window_size=10).over("sym"),
              mom_5=pl.col("ret").rolling_sum(window_size=5).over("sym"),
              ewm_vol=pl.col("ret").ewm_std(span=10).over("sym"),
          )
          print(out.group_by("sym", maintain_order=True).agg(pl.col("vol_10", "ewm_vol").last()))
          out.tail(4)
        `}
      />

      <h2>Filtering with windows</h2>
      <p>
        Since windows return one value per row, they work in <code>filter</code> too. Classic uses: keep the top-N per
        group, the latest row per key, or rows above their group’s average.
      </p>
      <PyRunner
        code={`
          import polars as pl

          quotes = pl.DataFrame({
              "sym": ["A", "A", "B", "A", "B"],
              "ts":  [1, 2, 1, 3, 4],
              "bid": [9.9, 10.0, 19.8, 10.1, 19.9],
          })

          # latest quote per symbol
          print(quotes.filter(pl.col("ts") == pl.col("ts").max().over("sym")))

          # rows whose bid is above their symbol's average bid
          quotes.filter(pl.col("bid") > pl.col("bid").mean().over("sym"))
        `}
      />
      <Callout kind="tip" title="Window or group_by + join?">
        In pandas you’d often aggregate, then merge back. In Polars, <code>.over()</code> does that in one step and the
        engine caches the group computation when several expressions share the same <code>over</code> keys.
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A frame has 1000 rows and 10 symbols. What is the height of `df.with_columns(pl.col("x").mean().over("sym"))`?',
    options: ['10', '1000', '1', '100'],
    answer: 1,
    explain: 'Window functions preserve rows; each row gets its group’s mean.',
  },
  {
    type: 'mcq',
    prompt: 'Why is `pl.col("close").pct_change()` (without over) wrong on a long multi-symbol table sorted by symbol then date?',
    options: [
      'pct_change doesn’t exist',
      'The first return of each symbol is computed from the previous symbol’s last price',
      'It returns percentages × 100',
      'It is correct',
    ],
    answer: 1,
    explain: 'Use `.over("sym")` so each symbol’s series starts fresh (with a null).',
  },
  {
    type: 'mcq',
    prompt: 'What is the difference between `((x - x.mean()) / x.std()).over("d")` and `(x - x.mean().over("d")) / x.std()`?',
    options: [
      'None',
      'The first z-scores within each date; the second demeans per date but divides by the global std',
      'The second doesn’t compile',
      'The first is per row, the second per group',
    ],
    answer: 1,
    explain: '`over` applies to the expression it wraps — scope it deliberately.',
  },
  {
    type: 'mcq',
    prompt: 'Which keeps only the most recent row per `sym`?',
    options: [
      '`df.filter(pl.col("ts") == pl.col("ts").max().over("sym"))`',
      '`df.group_by("sym").agg(pl.all().sort_by("ts").last())`',
      '`df.filter(pl.col("ts") == pl.col("ts").max())`',
      '`df.unique("sym", keep="last")` on a frame sorted by ts',
    ],
    answer: [0, 1, 3],
    explain: 'Option 3 compares with the global max, keeping only rows at the very latest timestamp.',
  },
  {
    type: 'code',
    prompt: 'Add per-symbol log returns and a 3-period rolling volatility of those returns, correctly ordered by `date` even if the input is shuffled.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def add_vol(df: pl.DataFrame) -> pl.DataFrame:',
      '    return (',
      {
        options: ['        df.sort("sym", "date")', '        df.sort("date")', '        df.group_by("sym")'],
        answer: 0,
        explain: 'Sort by symbol, then time: each symbol’s rows become contiguous and chronological. (Sorting by date only also works with over, but sym, date is the canonical layout.)',
      },
      {
        options: [
          '        .with_columns(lr=pl.col("close").log().diff().over("sym"))',
          '        .with_columns(lr=pl.col("close").log().diff())',
          '        .with_columns(lr=pl.col("close").pct_change().log().over("sym"))',
        ],
        answer: 0,
        explain: 'Log return = difference of log prices, per symbol. Without `over`, the first return of each symbol leaks across symbols.',
      },
      {
        options: [
          '        .with_columns(vol=pl.col("lr").rolling_std(window_size=3).over("sym"))',
          '        .with_columns(vol=pl.col("lr").std().over("sym"))',
          '        .with_columns(vol=pl.col("lr").rolling_std(window_size=3))',
        ],
        answer: 0,
        explain: 'Rolling std within each symbol. `std().over` is a single number per symbol, not rolling.',
      },
      '    )',
    ],
    harness: `import math
df = pl.DataFrame({"date": [2, 1, 3, 4, 1, 2, 3, 4], "sym": ["A", "A", "A", "A", "B", "B", "B", "B"],
                   "close": [11.0, 10.0, 12.0, 11.0, 5.0, 5.5, 5.0, 6.0]})
out = add_vol(df)
print(out)
a = out.filter(pl.col("sym") == "A")
assert a["lr"][0] is None and abs(a["lr"][1] - math.log(1.1)) < 1e-12
assert out.filter(pl.col("sym") == "B")["lr"][0] is None
print("✓ all tests passed")`,
  },
];
