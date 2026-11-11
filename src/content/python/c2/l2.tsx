import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { ContextsWidget } from '../../../widgets/python/ContextsWidget';

export default function Lesson() {
  return (
    <>
      <p>
        If you learn one thing about Polars, learn this: <strong>an expression is a lazy recipe for a column</strong>.{' '}
        <code>pl.col("px") * 2</code> doesn’t compute anything — it describes a computation. You hand expressions to a{' '}
        <strong>context</strong> (<code>select</code>, <code>with_columns</code>, <code>filter</code>,{' '}
        <code>group_by().agg</code>), and the engine plans and executes them, in parallel, in Rust.
      </p>
      <PyRunner
        code={`
          import polars as pl

          expr = (pl.col("px") * pl.col("qty")).alias("notional")
          print(type(expr))
          print(expr)          # just a description — no data involved yet
        `}
      />

      <h2>Contexts</h2>
      <ContextsWidget />
      <PyRunner
        code={`
          import polars as pl

          df = pl.DataFrame({
              "sym": ["AAPL", "MSFT", "AAPL", "NVDA", "MSFT"],
              "px":  [190.0, 410.0, 192.0, 120.0, 412.0],
              "qty": [100, 50, 300, 200, 25],
          })

          out = (
              df.with_columns(notional=pl.col("px") * pl.col("qty"))   # keyword syntax = alias
                .filter(pl.col("notional") > 10_000)
                .select("sym", "notional", pl.col("px").round(0).cast(pl.Int64).alias("px_int"))
                .sort("notional", descending=True)
          )
          out
        `}
      />
      <p>
        Note how a whole pipeline reads top-to-bottom as a chain of methods — <strong>method chaining</strong> is
        idiomatic Polars. DataFrames are immutable: every method returns a new frame (sharing unchanged column buffers,
        so this is cheap).
      </p>

      <h2>Expressions are evaluated in parallel</h2>
      <p>
        All expressions inside one <code>with_columns</code> (or <code>select</code>) are independent and evaluated
        against the <em>input</em> frame — in parallel. So a column created in a call can’t be used in the same call:
      </p>
      <PyRunner
        code={`
          import polars as pl

          df = pl.DataFrame({"px": [10.0, 11.0, 12.1]})
          try:
              df.with_columns(
                  ret=pl.col("px").pct_change(),
                  ret_pct=pl.col("ret") * 100,      # 'ret' doesn't exist yet in the input!
              )
          except Exception as e:
              print(type(e).__name__, "->", str(e).splitlines()[0])

          # Fix: chain a second with_columns
          (df.with_columns(ret=pl.col("px").pct_change())
             .with_columns(ret_pct=pl.col("ret") * 100))
        `}
      />

      <h2>Selecting many columns at once</h2>
      <p>
        <code>pl.col</code> accepts several names, regular expressions (<code>"^...$"</code>) and dtypes. One expression
        then <strong>expands</strong> into one expression per matching column. The <code>polars.selectors</code> module
        offers composable selectors.
        <Help title="Expression expansion in detail">
          <p>
            When the engine sees <code>pl.col("a", "b") * 2</code>, it rewrites it into two expressions:{' '}
            <code>pl.col("a") * 2</code> and <code>pl.col("b") * 2</code>, each keeping its column name.
          </p>
          <ul>
            <li>
              <code>pl.col("^close_.*$")</code> — regex (must start with <code>^</code> and end with <code>$</code>).
            </li>
            <li>
              <code>pl.col(pl.Float64)</code> — all columns of a dtype.
            </li>
            <li>
              <code>pl.all()</code>, <code>pl.exclude("id")</code>.
            </li>
            <li>
              <code>cs.numeric() - cs.by_name("id")</code>, <code>cs.starts_with("px_")</code>,{' '}
              <code>cs.temporal()</code> — selectors support set operations (<code>|</code>, <code>&amp;</code>,{' '}
              <code>-</code>, <code>~</code>).
            </li>
          </ul>
          <p>
            Because expanded expressions keep the original names, use <code>.name.suffix("_z")</code>,{' '}
            <code>.name.prefix()</code> or <code>.name.map(fn)</code> to avoid overwriting.
          </p>
        </Help>
      </p>
      <PyRunner
        code={`
          import polars as pl
          import polars.selectors as cs

          df = pl.DataFrame({
              "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
              "close_aapl": [185.6, 184.3, 181.9],
              "close_msft": [370.9, 370.6, 367.9],
              "volume_aapl": [82_488_700, 58_414_500, 71_983_600],
          })

          print(df.select(pl.col("^close_.*$").pct_change().name.suffix("_ret")))
          print(df.select(cs.starts_with("close_")).mean())
          df.with_columns((cs.numeric() - cs.starts_with("volume")).round(0))
        `}
      />

      <h2>Conditionals: when / then / otherwise</h2>
      <p>
        The vectorised <code>if</code>. Conditions are checked in order; the first true branch wins. Without{' '}
        <code>otherwise</code>, unmatched rows get <code>null</code>.
      </p>
      <PyRunner
        code={`
          import polars as pl

          df = pl.DataFrame({"sym": ["A", "B", "C", "D"], "ret": [0.031, -0.004, -0.027, 0.008]})

          df.with_columns(
              signal=pl.when(pl.col("ret") > 0.02).then(pl.lit("strong buy"))
                       .when(pl.col("ret") > 0).then(pl.lit("buy"))
                       .when(pl.col("ret") < -0.02).then(pl.lit("sell"))
                       .otherwise(pl.lit("hold")),
              capped=pl.col("ret").clip(-0.02, 0.02),
              abs_bp=(pl.col("ret").abs() * 10_000).cast(pl.Int32),
          )
        `}
      />
      <Callout kind="warn" title="Strings are column names">
        In most places, a bare string means a column: <code>.then("buy")</code> would look for a column called{' '}
        <em>buy</em>. Wrap literal values in <code>pl.lit("buy")</code>.
      </Callout>

      <h2>Namespaces: .str, .dt, .list …</h2>
      <PyRunner
        code={`
          import polars as pl
          from datetime import datetime

          df = pl.DataFrame({
              "ric": ["AAPL.OQ", "VOD.L", "SAP.DE"],
              "ts": [datetime(2024, 3, 1, 14, 30), datetime(2024, 3, 1, 8, 0), datetime(2024, 3, 4, 9, 15)],
          })
          df.with_columns(
              ticker=pl.col("ric").str.split(".").list.first(),
              venue=pl.col("ric").str.extract(r"\\.(\\w+)$"),
              weekday=pl.col("ts").dt.weekday(),           # Monday = 1
              hour=pl.col("ts").dt.hour(),
              day=pl.col("ts").dt.truncate("1d"),
          )
        `}
      />

      <h2>Why expressions beat Python functions</h2>
      <p>
        You <em>can</em> apply arbitrary Python with <code>map_elements</code>, but then each value crosses into the
        Python interpreter and back — single-threaded and orders of magnitude slower, and the optimiser can’t see inside.
        Almost everything has a native expression; look for it first.
      </p>
      <PyRunner
        code={`
          import polars as pl, time

          df = pl.DataFrame({"x": range(300_000)})

          t = time.perf_counter()
          a = df.select(pl.col("x").map_elements(lambda v: v * 2 + 1, return_dtype=pl.Int64))
          t1 = time.perf_counter() - t

          t = time.perf_counter()
          b = df.select(pl.col("x") * 2 + 1)
          t2 = time.perf_counter() - t

          print(f"map_elements: {t1:.4f}s   native expression: {t2:.4f}s   speed-up ×{t1 / t2:.0f}")
          print(a.equals(b))
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What does `pl.col("a") + 1` evaluate to when executed on its own (outside any DataFrame)?',
    options: ['A Series', 'An `Expr` object describing a computation — no data is touched', 'An error', 'The integer 1'],
    answer: 1,
    explain: 'Expressions are lazy recipes; they need a context to run.',
  },
  {
    type: 'mcq',
    prompt: 'Which context keeps all existing columns and adds new ones?',
    options: ['`select`', '`with_columns`', '`filter`', '`agg`'],
    answer: 1,
    explain: '`select` returns only the listed expressions; `with_columns` appends/replaces.',
  },
  {
    type: 'mcq',
    prompt: 'Why does `df.with_columns(b=pl.col("a")*2, c=pl.col("b")+1)` fail if `b` doesn’t already exist?',
    options: [
      'Keyword arguments are not supported',
      'Expressions in one call are evaluated in parallel against the input frame, where `b` doesn’t exist',
      'Columns must be created in alphabetical order',
      'It doesn’t fail',
    ],
    answer: 1,
    explain: 'Chain a second `with_columns` to use `b`.',
  },
  {
    type: 'mcq',
    prompt: 'What does `pl.when(pl.col("x") > 0).then(pl.lit(1))` produce for rows where x ≤ 0?',
    options: ['0', 'null', 'The original x', 'An error'],
    answer: 1,
    explain: 'Without `.otherwise(...)`, unmatched rows are null.',
  },
  {
    type: 'mcq',
    prompt: 'Which selects every Float64 column except `id_score`?',
    options: ['`pl.col(pl.Float64).exclude("id_score")`', '`pl.col("Float64") - "id_score"`', '`cs.float() - cs.by_name("id_score")`', '`pl.all(pl.Float64, not="id_score")`'],
    answer: [0, 2],
    explain: '`pl.col(dtype).exclude(...)` and set difference of selectors both work. (`cs.float()` also matches Float32.)',
  },
  {
    type: 'code',
    prompt: 'Add a `side` column ("buy" if qty > 0, "sell" if qty < 0, otherwise "flat") and a `notional` column (|qty| × px), then keep only non-flat rows.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def label_trades(df: pl.DataFrame) -> pl.DataFrame:',
      '    return (',
      '        df.with_columns(',
      {
        options: [
          '            side=pl.when(pl.col("qty") > 0).then(pl.lit("buy"))',
          '            side=pl.when(pl.col("qty") > 0).then("buy")',
          '            side=pl.col("qty").apply(lambda q: "buy" if q > 0 else "sell")',
        ],
        answer: 0,
        explain: '`.then("buy")` would look for a column named buy — use `pl.lit`. Python lambdas are slow and `apply` no longer exists on Expr.',
      },
      '                     .when(pl.col("qty") < 0).then(pl.lit("sell"))',
      '                     .otherwise(pl.lit("flat")),',
      {
        options: ['            notional=pl.col("qty").abs() * pl.col("px"),', '            notional=abs(pl.col("qty") * pl.col("px")).sum(),', '            notional=pl.col("qty") * pl.col("px"),'],
        answer: 0,
        explain: 'Absolute quantity times price. `.sum()` would aggregate to a single value broadcast to all rows; without `.abs()` sells are negative.',
      },
      '        )',
      {
        options: ['        .filter(pl.col("side") != "flat")', '        .filter(pl.col("side") != pl.col("flat"))', '        .select(pl.col("side") != "flat")'],
        answer: 0,
        explain: 'In comparisons, a plain string on the right is treated as a literal. `select` would return just a boolean column.',
      },
      '    )',
    ],
    harness: `df = pl.DataFrame({"qty": [100, 0, -50], "px": [10.0, 11.0, 12.0]})
out = label_trades(df)
print(out)
assert out["side"].to_list() == ["buy", "sell"]
assert out["notional"].to_list() == [1000.0, 600.0]
print("✓ all tests passed")`,
    explain: 'Chaining `with_columns` → `filter` is the bread and butter of Polars data cleaning.',
  },
];
