import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';

export default function Lesson() {
  return (
    <>
      <p>
        Data arrives in many shapes: one file per day, a wide matrix of prices, a JSON payload with nested order-book
        levels. This lesson covers the tools that change a frame’s <em>shape</em> rather than its values.
      </p>

      <h2>Long vs. wide</h2>
      <p>
        A <strong>long</strong> (tidy) table has one row per observation: <code>(date, sym, close)</code>. A{' '}
        <strong>wide</strong> table has one column per variable value: <code>date | AAPL | MSFT | …</code>. Long is
        best for storage, joins, group-bys and windows; wide is convenient for matrix maths (correlations, portfolio
        weights × returns) and for display.
        <Help title="Which format should my pipeline use?">
          <p>
            Prefer <strong>long</strong> as the canonical format inside pipelines. It handles a changing universe of
            symbols naturally (new listings, delistings), never needs schema changes, and all of Polars’ expression
            machinery (<code>over</code>, <code>group_by</code>, <code>join</code>) works on it directly.
          </p>
          <p>
            Pivot to <strong>wide</strong> at the edges — when you need a covariance matrix, a heatmap, or a NumPy
            matrix for an optimiser. Wide frames with thousands of columns are slow to manipulate, and missing
            observations turn into scattered nulls.
          </p>
        </Help>
      </p>
      <PyRunner
        code={`
          import polars as pl

          long = pl.DataFrame({
              "date":  ["d1", "d1", "d1", "d2", "d2", "d3", "d3", "d3"],
              "sym":   ["AAPL", "MSFT", "NVDA", "AAPL", "MSFT", "AAPL", "MSFT", "NVDA"],
              "close": [185.6, 370.9, 48.2, 184.3, 370.6, 181.9, 367.9, 47.6],
          })

          wide = long.pivot(on="sym", index="date", values="close")       # long -> wide
          print(wide)                                                      # NVDA d2 is missing -> null

          back = wide.unpivot(index="date", variable_name="sym", value_name="close")   # wide -> long
          back.drop_nulls().sort("date", "sym")
        `}
      />
      <p>
        <code>pivot</code> needs an aggregation when an <code>(index, on)</code> pair appears more than once —{' '}
        <code>aggregate_function="sum"</code>, <code>"mean"</code>, <code>"last"</code>, <code>"len"</code>… — and raises
        otherwise, which is a nice safety net.
      </p>
      <PyRunner
        code={`
          import polars as pl

          fills = pl.DataFrame({
              "strategy": ["momo", "momo", "arb", "arb", "momo"],
              "venue":    ["NASDAQ", "NYSE", "NASDAQ", "NASDAQ", "NASDAQ"],
              "qty":      [100, 50, 300, 200, 25],
          })
          fills.pivot(on="venue", index="strategy", values="qty", aggregate_function="sum").fill_null(0)
        `}
      />

      <h2>Concatenation</h2>
      <PyRunner
        code={`
          import polars as pl

          day1 = pl.DataFrame({"sym": ["A", "B"], "px": [1.0, 2.0]})
          day2 = pl.DataFrame({"sym": ["A"], "px": [1.1]})
          day3 = pl.DataFrame({"sym": ["C"], "px": [3.0], "venue": ["X"]})   # extra column

          print(pl.concat([day1, day2]))                          # vertical: schemas must match
          print(pl.concat([day1, day3], how="diagonal"))          # union of columns, missing -> null
          pl.concat([day1, pl.DataFrame({"qty": [10, 20]})], how="horizontal")
        `}
      />
      <Callout kind="tip" title="Many files">
        For hundreds of daily files, don’t loop and concat: <code>pl.scan_parquet("data/*.parquet")</code> scans them
        all as one lazy frame, reading in parallel and pushing filters into the scan (chapter 5).
      </Callout>

      <h2>Nested data: List and Struct</h2>
      <p>
        Polars has first-class nested types. A <strong>List</strong> column holds a variable-length list per row; a{' '}
        <strong>Struct</strong> column holds named fields per row (like a mini-row). Both are stored columnarly, so
        operations on them stay fast.
      </p>
      <PyRunner
        code={`
          import polars as pl

          # An order-book snapshot per row: bid prices and sizes as lists
          books = pl.DataFrame({
              "ts": [1, 2],
              "bid_px": [[100.0, 99.9, 99.8], [100.1, 100.0, 99.9]],
              "bid_sz": [[300, 500, 200], [100, 800, 400]],
          })

          books.with_columns(
              best_bid=pl.col("bid_px").list.first(),
              depth=pl.col("bid_sz").list.sum(),
              levels=pl.col("bid_px").list.len(),
              # list.eval runs an expression on every list's elements; pl.element() is the element
              px_rel_bp=pl.col("bid_px").list.eval((pl.element() / pl.element().first() - 1) * 1e4),
          )
        `}
      />
      <p>
        <code>explode</code> turns each list element into its own row (repeating the other columns) — the inverse of a
        list aggregation:
      </p>
      <PyRunner
        code={`
          import polars as pl

          books = pl.DataFrame({
              "ts": [1, 2],
              "bid_px": [[100.0, 99.9, 99.8], [100.1, 100.0, 99.9]],
              "bid_sz": [[300, 500, 200], [100, 800, 400]],
          })
          levels = books.explode("bid_px", "bid_sz").with_columns(level=pl.int_range(pl.len()).over("ts"))
          print(levels)

          # VWAP of the top-2 levels per snapshot, back in long form
          (levels.filter(pl.col("level") < 2)
                 .group_by("ts", maintain_order=True)
                 .agg(vwap=(pl.col("bid_px") * pl.col("bid_sz")).sum() / pl.col("bid_sz").sum()))
        `}
      />

      <h3>Structs</h3>
      <PyRunner
        code={`
          import polars as pl

          events = pl.DataFrame({
              "id": [1, 2, 3],
              "order": [
                  {"sym": "AAPL", "side": "B", "qty": 100},
                  {"sym": "MSFT", "side": "S", "qty": 50},
                  {"sym": "AAPL", "side": "S", "qty": 25},
              ],
          })
          print(events.schema)
          print(events.select("id", pl.col("order").struct.field("sym", "qty")))
          flat = events.unnest("order")
          print(flat)

          # build a struct to compute something per row on several fields, e.g. value_counts returns a struct
          flat.select(pl.col("sym").value_counts(sort=True)).unnest("sym")
        `}
      />
      <Callout kind="info" title="JSON">
        <code>pl.read_json</code> / <code>read_ndjson</code> map JSON objects to Structs and arrays to Lists, and{' '}
        <code>pl.col("payload").str.json_decode()</code> parses a JSON string column. Then <code>unnest</code> and{' '}
        <code>explode</code> flatten it.
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Which call turns a long `(date, sym, close)` table into one column per symbol?',
    options: ['`df.unpivot(index="date")`', '`df.pivot(on="sym", index="date", values="close")`', '`df.explode("sym")`', '`df.group_by("sym").agg("close")`'],
    answer: 1,
    explain: '`pivot` spreads the values of `on` into new columns.',
  },
  {
    type: 'mcq',
    prompt: 'How do you stack frames with partially different columns, filling missing ones with null?',
    options: ['`pl.concat(frames)`', '`pl.concat(frames, how="diagonal")`', '`pl.concat(frames, how="horizontal")`', '`frames[0].join(frames[1], how="cross")`'],
    answer: 1,
    explain: 'Diagonal concat takes the union of schemas.',
  },
  {
    type: 'mcq',
    prompt: 'A row has `bid_px = [100.0, 99.9]` and `ts = 1`. What does `explode("bid_px")` give for that row?',
    options: ['One row with a list', 'Two rows: (1, 100.0) and (1, 99.9)', 'Two columns bid_px_0 and bid_px_1', 'An error'],
    answer: 1,
    explain: 'Each list element becomes its own row; other columns are repeated.',
  },
  {
    type: 'mcq',
    prompt: 'Inside `pl.col("xs").list.eval(...)`, what does `pl.element()` refer to?',
    options: ['The whole column', 'Each element of the current row’s list', 'The first row', 'The list length'],
    answer: 1,
    explain: '`list.eval` runs the expression with each list treated as a mini-column of elements.',
  },
  {
    type: 'code',
    prompt: 'From a long `(date, sym, close)` table, compute the correlation matrix of daily returns across symbols (as a NumPy array).',
    lang: 'python',
    lines: [
      'import polars as pl',
      'import numpy as np',
      '',
      'def corr_matrix(long: pl.DataFrame) -> np.ndarray:',
      '    rets = long.sort("sym", "date").with_columns(ret=pl.col("close").pct_change().over("sym"))',
      {
        options: [
          '    wide = rets.pivot(on="sym", index="date", values="ret").sort("date").drop_nulls()',
          '    wide = rets.unpivot(index="date").drop_nulls()',
          '    wide = rets.group_by("date").agg(pl.col("ret"))',
        ],
        answer: 0,
        explain: 'Go wide — one column per symbol, one row per date — and drop the first date (null returns).',
      },
      {
        options: ['    return np.corrcoef(wide.drop("date").to_numpy(), rowvar=False)', '    return np.corrcoef(wide.to_numpy())', '    return wide.corr()'],
        answer: 0,
        explain: 'Drop the date column, convert to a (dates × symbols) matrix, and correlate columns (`rowvar=False`).',
      },
    ],
    harness: `rng = np.random.default_rng(1)
dates = list(range(50)); syms = ["A", "B", "C"]
base = rng.normal(0, 0.01, 50)
closes = {s: 100 * np.cumprod(1 + base + rng.normal(0, 0.005 * (i + 1), 50)) for i, s in enumerate(syms)}
long = pl.DataFrame({"date": [d for s in syms for d in dates], "sym": [s for s in syms for _ in dates],
                     "close": np.concatenate([closes[s] for s in syms])})
C = corr_matrix(long)
print(C.round(3))
assert C.shape == (3, 3) and np.allclose(np.diag(C), 1) and np.allclose(C, C.T)
assert C[0, 1] > 0.5
print("✓ all tests passed")`,
  },
];
