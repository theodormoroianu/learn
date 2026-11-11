import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';

export default function Lesson() {
  return (
    <>
      <p>
        <strong>Polars</strong> is a DataFrame library written in Rust, built on the Apache Arrow columnar memory format.
        It is typically several times faster than pandas, uses less memory, and — most importantly for you as a user —
        has a small, consistent <strong>expression</strong> API that composes beautifully. This chapter builds the
        foundations.
      </p>

      <h2>Creating a DataFrame</h2>
      <p>
        A <code>DataFrame</code> is an ordered collection of named, equally long <code>Series</code> (columns). Each
        Series has exactly one data type.
      </p>
      <PyRunner
        code={`
          import polars as pl
          from datetime import date

          df = pl.DataFrame({
              "date":   [date(2024, 1, 2), date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 3)],
              "symbol": ["AAPL", "MSFT", "AAPL", "MSFT"],
              "close":  [185.6, 370.9, 184.3, 370.6],
              "volume": [82_488_700, 25_258_600, 58_414_500, 23_134_000],
          })
          print(df.schema)
          df
        `}
      />
      <p>
        The printout shows the shape, the column names and their dtypes (<code>date</code>, <code>str</code>,{' '}
        <code>f64</code>, <code>i64</code>). Unlike pandas, there is <strong>no index</strong>: rows are identified by
        their values, not by labels.
        <Help title="Why Polars has no index">
          <p>
            pandas attaches a row index to every DataFrame. It’s powerful but a constant source of surprises: alignment
            on index during arithmetic, multi-indexes after group-bys, <code>reset_index()</code> everywhere,{' '}
            <code>SettingWithCopyWarning</code>…
          </p>
          <p>
            Polars treats a DataFrame like a SQL table: just columns. When you need to look rows up by key, you filter
            or join on a key column. Ordering is explicit (<code>sort</code>), and operations that depend on order (like{' '}
            <code>shift</code> or cumulative sums) do what they say on the current row order.
          </p>
          <p>
            Practical consequence: there is no <code>.loc</code>. Selection is done with expressions inside{' '}
            <code>select</code>/<code>filter</code>, which the query engine can optimise.
          </p>
        </Help>
      </p>

      <h2>The data types</h2>
      <p>Polars has a rich, strict type system. The ones you’ll use most:</p>
      <table>
        <thead>
          <tr>
            <th>Kind</th>
            <th>dtypes</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Integers</td>
            <td>
              <code>Int8…Int64</code>, <code>UInt8…UInt64</code>
            </td>
          </tr>
          <tr>
            <td>Floats</td>
            <td>
              <code>Float32</code>, <code>Float64</code>, <code>Decimal</code>
            </td>
          </tr>
          <tr>
            <td>Text</td>
            <td>
              <code>String</code>, <code>Categorical</code>, <code>Enum</code>
            </td>
          </tr>
          <tr>
            <td>Temporal</td>
            <td>
              <code>Date</code>, <code>Datetime(time_unit, time_zone)</code>, <code>Duration</code>, <code>Time</code>
            </td>
          </tr>
          <tr>
            <td>Nested</td>
            <td>
              <code>List(inner)</code>, <code>Array(inner, size)</code>, <code>Struct(fields)</code>
            </td>
          </tr>
          <tr>
            <td>Other</td>
            <td>
              <code>Boolean</code>, <code>Binary</code>, <code>Null</code>, <code>Object</code>
            </td>
          </tr>
        </tbody>
      </table>
      <PyRunner
        code={`
          import polars as pl

          df = pl.DataFrame(
              {"symbol": ["AAPL", "MSFT", "AAPL"], "qty": [100, -50, 25], "px": ["191.2", "410.5", "190.9"]},
              schema_overrides={"qty": pl.Int32},
          )
          df = df.with_columns(
              pl.col("px").cast(pl.Float64),                       # parse strings to floats
              pl.col("symbol").cast(pl.Categorical),               # dictionary-encoded strings
          )
          print(df.schema)
          print("estimated size (bytes):", df.estimated_size())
          df
        `}
      />
      <Callout kind="tip" title="Categorical and Enum">
        Repetitive strings like tickers or exchange codes compress well as <code>Categorical</code> (or{' '}
        <code>pl.Enum([...])</code> when the set of values is known up front): each value is stored once and rows hold
        small integer codes. Group-bys and joins on them get faster too.
      </Callout>

      <h2>Missing data: null</h2>
      <p>
        Every column has a <strong>validity bitmap</strong>: one bit per row saying whether the value is present.
        Missing values are <code>null</code> for every dtype. Floats can additionally hold <code>NaN</code>, which is a{' '}
        <em>value</em> (the result of 0/0), not a missing marker.
      </p>
      <PyRunner
        code={`
          import polars as pl

          s = pl.Series("px", [1.0, None, float("nan"), 4.0])
          print(s)
          print("null_count:", s.null_count(), " is_nan:", s.is_nan().to_list())
          print("mean ignores nulls but not NaN:", s.mean())
          print("fill_null:", s.fill_null(0.0).to_list())
          print("fill_nan -> null, then mean:", s.fill_nan(None).mean())
        `}
      />

      <h2>Reading data</h2>
      <p>
        Polars reads CSV, Parquet, JSON, IPC/Arrow, Excel, databases and cloud storage. <code>read_*</code> functions
        load eagerly; <code>scan_*</code> functions create lazy queries (chapter 5). Here we read a CSV from an
        in-memory string:
      </p>
      <PyRunner
        code={`
          import io
          import polars as pl

          csv = """ts,symbol,side,price,qty
          2024-03-01 09:30:00.125,AAPL,B,179.66,100
          2024-03-01 09:30:00.250,MSFT,S,415.10,50
          2024-03-01 09:30:01.002,AAPL,S,179.70,200
          2024-03-01 09:30:01.500,AAPL,B,,300
          """

          trades = pl.read_csv(io.StringIO(csv), try_parse_dates=True)
          print(trades.schema)
          print(trades.null_count())
          trades
        `}
      />
      <Callout kind="info" title="Parquet in practice">
        For real research data, store <strong>Parquet</strong>: columnar, compressed, typed, and it supports reading
        only the columns and row groups you need. <code>df.write_parquet("x.parquet")</code> and{' '}
        <code>pl.scan_parquet("x.parquet")</code>.
      </Callout>

      <h2>Inspecting a frame</h2>
      <PyRunner
        code={`
          import polars as pl
          import numpy as np

          rng = np.random.default_rng(7)
          df = pl.DataFrame({
              "symbol": rng.choice(["AAPL", "MSFT", "NVDA"], 1000),
              "ret": rng.normal(0, 0.01, 1000),
              "qty": rng.integers(1, 500, 1000),
          })
          print(df.shape, df.columns)
          print(df.head(3))
          df.describe()
        `}
      />

      <h2>Series: a single column</h2>
      <p>
        A <code>Series</code> supports vectorised arithmetic, comparisons and aggregations like a NumPy array, plus
        null handling and namespaces for strings (<code>.str</code>), dates (<code>.dt</code>), lists (
        <code>.list</code>) and more.
      </p>
      <PyRunner
        code={`
          import polars as pl

          px = pl.Series("px", [100.0, 101.5, 99.8, 102.2])
          print((px / px.shift(1) - 1).round(4).to_list())   # simple returns
          print(px.max(), px.arg_max(), px.cum_max().to_list())

          syms = pl.Series(["aapl.oq", "msft.oq", "brk.b.n"])
          print(syms.str.to_uppercase().str.split(".").list.first().to_list())
        `}
      />
      <p>
        You’ll rarely manipulate Series directly though. The real power of Polars is in <strong>expressions</strong>,
        which operate on columns <em>inside</em> a DataFrame context — the subject of the next lesson.
      </p>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What is the Polars equivalent of a pandas index?',
    options: ['`df.index`', 'There is none — rows are identified by column values', '`df.row_nr`', '`pl.Index`'],
    answer: 1,
    explain: 'Polars has no index. Use key columns with filter/join, and `with_row_index()` if you need a row number column.',
  },
  {
    type: 'mcq',
    prompt: '`pl.Series([1.0, None, 3.0]).mean()` returns:',
    options: ['`2.0`', '`None`', '`nan`', '`1.333…`'],
    answer: 0,
    explain: 'Aggregations skip nulls: (1 + 3) / 2.',
  },
  {
    type: 'mcq',
    prompt: 'Which statements about NaN and null in Polars are true?',
    options: [
      'null means “missing” and exists for every dtype',
      'NaN is a floating-point value, not a missing marker',
      '`fill_null` also replaces NaN',
      '`fill_nan(None)` turns NaNs into nulls',
    ],
    answer: [0, 1, 3],
    explain: '`fill_null` only touches nulls; use `fill_nan` for NaN.',
  },
  {
    type: 'mcq',
    prompt: 'When is `pl.Categorical` (or `pl.Enum`) a good choice for a string column?',
    options: [
      'For free text like news headlines',
      'For a low-cardinality column with many repeats, like tickers or venues',
      'For numeric IDs',
      'Never — it is deprecated',
    ],
    answer: 1,
    explain: 'Dictionary encoding stores each distinct string once; rows store small integer codes.',
  },
  {
    type: 'code',
    prompt: 'Build a DataFrame from the lists below, cast `px` from string to float, and return the number of rows where `px` is null after casting.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def count_bad_prices(symbols, prices):',
      {
        options: [
          '    df = pl.DataFrame({"symbol": symbols, "px": prices})',
          '    df = pl.DataFrame([symbols, prices])',
          '    df = pl.Series({"symbol": symbols, "px": prices})',
        ],
        answer: 0,
        explain: 'A dict of name → values creates named columns.',
      },
      {
        options: [
          '    df = df.with_columns(pl.col("px").cast(pl.Float64, strict=False))',
          '    df = df.with_columns(pl.col("px").cast(pl.Float64))',
          '    df["px"] = df["px"].astype(float)',
        ],
        answer: 0,
        explain: '`strict=False` turns unparsable values into null instead of raising. Polars frames are immutable — no item assignment.',
      },
      {
        options: ['    return df["px"].null_count()', '    return df["px"].is_nan().sum()', '    return df["px"].is_null().any()'],
        answer: 0,
        explain: '`null_count()` counts missing values. `is_nan()` misses nulls entirely, and `.any()` returns a bool, not a count.',
      },
    ],
    harness: `n = count_bad_prices(["A", "B", "C", "D"], ["1.5", "n/a", "2.25", None])
print(n)
assert n == 2
print("✓ all tests passed")`,
    explain: 'Polars is strict by default: failing casts raise, unless you opt into `strict=False`.',
  },
];
