import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { Code } from '../../../components/ui/Code';

export default function Lesson() {
  return (
    <>
      <p>
        Everything so far used the <strong>eager</strong> API: each method runs immediately. Polars’ real superpower is
        the <strong>lazy</strong> API: you describe the whole query, Polars builds a <em>logical plan</em>, optimises it,
        and only then executes — reading less data, doing less work, and optionally streaming datasets larger than
        memory.
      </p>

      <h2>LazyFrame</h2>
      <p>
        Call <code>.lazy()</code> on a DataFrame, or start from <code>pl.scan_*</code>. Methods now return new{' '}
        <code>LazyFrame</code>s instantly; nothing runs until <code>.collect()</code>.
      </p>
      <PyRunner
        code={`
          import polars as pl
          import numpy as np

          rng = np.random.default_rng(0)
          n = 200_000
          df = pl.DataFrame({
              "sym": rng.choice(["AAPL", "MSFT", "NVDA", "TSLA"], n),
              "px": rng.uniform(90, 110, n),
              "qty": rng.integers(1, 1000, n),
              "venue": rng.choice(["XNAS", "XNYS", "BATS"], n),
          })

          q = (
              df.lazy()
                .with_columns(notional=pl.col("px") * pl.col("qty"))
                .filter(pl.col("sym") == "NVDA")
                .group_by("venue")
                .agg(pl.col("notional").sum(), pl.len())
                .sort("notional", descending=True)
          )
          print(type(q).__name__)   # LazyFrame — nothing computed yet
          q.collect()
        `}
      />

      <h2>Inspecting the plan with explain()</h2>
      <p>
        <code>explain()</code> prints the optimised plan (read it bottom-up). Compare with{' '}
        <code>explain(optimized=False)</code>: notice how the <code>FILTER</code> moved below the{' '}
        <code>WITH_COLUMNS</code>, so notional is only computed for NVDA rows, and the scan now only reads the columns
        the query needs.
        <Help title="The main optimisations Polars applies">
          <ul>
            <li>
              <strong>Predicate pushdown</strong>: filters are moved as early as possible — ideally into the scan, so
              rows (or whole Parquet row groups, using their min/max statistics) are skipped while reading.
            </li>
            <li>
              <strong>Projection pushdown</strong>: only the columns that are actually used are read. With Parquet that
              means whole column chunks are never decompressed.
            </li>
            <li>
              <strong>Slice pushdown</strong>: <code>head(n)</code> stops reading early.
            </li>
            <li>
              <strong>Common subplan / subexpression elimination</strong>: identical sub-queries or expressions are
              computed once and cached.
            </li>
            <li>
              <strong>Simplification and type coercion</strong>: constant folding, removing redundant casts, etc.
            </li>
            <li>
              <strong>Join ordering / filter through joins</strong>: predicates on join keys are pushed into both
              inputs.
            </li>
          </ul>
          <p>
            In eager mode none of this can happen, because each step is executed before Polars knows what comes next.
          </p>
        </Help>
      </p>
      <PyRunner
        code={`
          import polars as pl

          df = pl.DataFrame({"sym": ["A", "B"], "px": [1.0, 2.0], "qty": [10, 20], "venue": ["X", "Y"], "notes": ["", ""]})
          q = (
              df.lazy()
                .with_columns(notional=pl.col("px") * pl.col("qty"))
                .filter(pl.col("sym") == "A")
                .select("venue", "notional")
          )
          print("---- unoptimised ----")
          print(q.explain(optimized=False))
          print("---- optimised ----")
          print(q.explain())
        `}
      />

      <h2>Scanning files</h2>
      <p>
        With <code>scan_parquet</code> / <code>scan_csv</code> / <code>scan_ipc</code> the pushdowns reach the file
        reader itself. On your machine, this is how you should read any non-trivial dataset:
      </p>
      <Code lang="python" title="run this locally (pip install polars)">{`
        import polars as pl

        daily = (
            pl.scan_parquet("data/trades/2024-*.parquet")      # many files, one lazy table
              .filter(pl.col("sym").is_in(["AAPL", "MSFT"]))    # pushed into the reader: row groups skipped
              .select("ts", "sym", "px", "qty")                 # only these column chunks are decompressed
              .group_by(pl.col("ts").dt.date().alias("date"), "sym")
              .agg(vwap=(pl.col("px") * pl.col("qty")).sum() / pl.col("qty").sum())
              .collect()
        )
      `}</Code>
      <Callout kind="info" title="About the in-browser Polars">
        The WebAssembly build of Polars used on this site omits Parquet support and the streaming engine, so file{' '}
        <em>scans</em> can be planned (and <code>explain</code>ed) here but not executed. Everything else — expressions,
        joins, windows, time series — runs for real. The cell below writes a CSV to the browser’s virtual filesystem
        and shows the optimised plan of a scan over it.
      </Callout>
      <PyRunner
        code={`
          import polars as pl

          pl.DataFrame({
              "ts": range(6), "sym": ["AAPL", "MSFT", "NVDA"] * 2,
              "px": [190.1, 410.2, 120.3, 190.4, 410.5, 120.6], "qty": [1, 2, 3, 4, 5, 6],
              "comment": ["-"] * 6,
          }).write_csv("/tmp/trades.csv")

          plan = (pl.scan_csv("/tmp/trades.csv")
                    .filter(pl.col("sym") == "AAPL")
                    .select("ts", "px")
                    .explain())
          print(plan)   # note: SELECTION inside the CSV SCAN, and PROJECT 3/6 COLUMNS
        `}
      />

      <h2>Schemas without running</h2>
      <p>
        A LazyFrame knows its output schema without reading data: <code>lf.collect_schema()</code>. This makes errors
        like a misspelled column appear when you <em>build</em> the query, not after minutes of processing.
      </p>
      <PyRunner
        code={`
          import polars as pl

          lf = pl.LazyFrame({"px": [1.0], "qty": [3]}).with_columns(notional=pl.col("px") * pl.col("qty"))
          print(lf.collect_schema())
          try:
              lf.select(pl.col("notionl")).collect_schema()
          except Exception as e:
              print(type(e).__name__, "->", str(e).splitlines()[0])
        `}
      />

      <h2>Streaming and sinks</h2>
      <p>
        For data larger than memory, the streaming engine processes the query in batches:{' '}
        <code>lf.collect(engine="streaming")</code>, or write results straight to disk with{' '}
        <code>lf.sink_parquet("out.parquet")</code> without ever materialising the full result.
      </p>
      <Code lang="python" title="run this locally">{`
        import polars as pl

        (pl.scan_parquet("data/ticks/*.parquet")                 # e.g. 200 GB of ticks
           .group_by_dynamic("ts", every="1m", group_by="sym")
           .agg(pl.col("px").last().alias("close"), pl.col("qty").sum().alias("volume"))
           .sink_parquet("bars_1m.parquet"))                     # streamed in batches, bounded memory

        result = big_query.collect(engine="streaming")
      `}</Code>

      <h2>Organising pipelines</h2>
      <p>
        Write reusable steps as functions from LazyFrame to LazyFrame and chain them with <code>pipe</code>. Because
        nothing runs until <code>collect</code>, the optimiser still sees the whole pipeline.
      </p>
      <PyRunner
        code={`
          import polars as pl

          def add_notional(lf: pl.LazyFrame) -> pl.LazyFrame:
              return lf.with_columns(notional=pl.col("px") * pl.col("qty"))

          def only_large(lf: pl.LazyFrame, min_notional: float) -> pl.LazyFrame:
              return lf.filter(pl.col("notional") >= min_notional)

          raw = pl.LazyFrame({"sym": ["A", "B", "C"], "px": [10.0, 200.0, 50.0], "qty": [5, 10, 100]})
          (raw.pipe(add_notional)
              .pipe(only_large, min_notional=1_000)
              .collect())
        `}
      />
      <Callout kind="tip" title="Rule of thumb">
        Use lazy by default for anything that reads files or chains more than a few steps; call <code>collect()</code>{' '}
        once at the end. Use <code>pl.collect_all([lf1, lf2])</code> to run several queries that share inputs together.
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'When does a LazyFrame query actually read data and compute?',
    options: ['At each method call', 'When `.collect()` (or a sink) is called', 'When `.explain()` is called', 'When the LazyFrame is garbage-collected'],
    answer: 1,
    explain: 'Lazy methods only build a plan. `explain` only prints it.',
  },
  {
    type: 'mcq',
    prompt: 'What is **predicate pushdown**?',
    options: [
      'Moving filters as early as possible, ideally into the file scan',
      'Pushing columns to the GPU',
      'Running filters in parallel',
      'Removing unused columns',
    ],
    answer: 0,
    explain: 'Removing unused columns is projection pushdown.',
  },
  {
    type: 'mcq',
    prompt: 'Which benefits does `scan_parquet(...).filter(...).select(...)` have over `read_parquet(...).filter(...).select(...)`?',
    options: [
      'Only the selected columns are read and decompressed',
      'Row groups whose statistics can’t satisfy the filter are skipped',
      'The result is a different value',
      'The whole query can be optimised before execution',
    ],
    answer: [0, 1, 3],
    explain: 'Results are identical; the lazy version just does far less I/O and work.',
  },
  {
    type: 'mcq',
    prompt: 'How do you find out the output column types of a LazyFrame without running it?',
    options: ['`lf.collect().schema`', '`lf.collect_schema()`', '`lf.dtypes()` always runs it', 'It’s impossible'],
    answer: 1,
    explain: 'Schema resolution happens on the plan.',
  },
  {
    type: 'code',
    prompt: 'Write a lazy pipeline over many Parquet files: for 2024 only, compute daily traded notional per symbol, and write it to a Parquet file without materialising it in memory.',
    lang: 'python',
    lines: [
      'import polars as pl',
      'from datetime import date',
      '',
      'def daily_notional(pattern: str, out_path: str) -> None:',
      '    (',
      {
        options: ['        pl.scan_parquet(pattern)', '        pl.read_parquet(pattern).lazy()', '        pl.concat([pl.read_parquet(p) for p in pattern])'],
        answer: 0,
        explain: 'Start lazily so the filter and projection are pushed into the readers.',
      },
      {
        options: [
          '        .filter(pl.col("ts").dt.year() == 2024)',
          '        .filter(pl.col("ts").dt.year() == "2024")',
          '        .collect().filter(pl.col("ts").dt.year() == 2024)',
        ],
        answer: 0,
        explain: 'Compare against an integer year; collecting early defeats the purpose.',
      },
      '        .group_by(pl.col("ts").dt.date().alias("date"), "sym")',
      '        .agg(notional=(pl.col("px") * pl.col("qty")).sum())',
      {
        options: ['        .sink_parquet(out_path)', '        .collect().write_parquet(out_path)', '        .write_parquet(out_path)'],
        answer: 0,
        explain: '`sink_parquet` streams results to disk. (`collect().write_parquet` works but materialises the result; LazyFrame has no `write_parquet`.)',
      },
      '    )',
    ],
    explain: 'Scan lazily, filter early so it is pushed into the readers, and stream the result to disk with a sink.',
  },
];
