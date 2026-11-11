import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { JoinWidget } from '../../../widgets/python/JoinWidget';

export default function Lesson() {
  return (
    <>
      <p>
        Real analyses combine many tables: trades with reference data, positions with prices, signals with future
        returns. Polars supports all the relational joins plus the time-series <strong>as-of join</strong> that market
        data work depends on.
      </p>
      <JoinWidget />

      <h2>Equi-joins</h2>
      <PyRunner
        code={`
          import polars as pl

          trades = pl.DataFrame({"sym": ["AAPL", "MSFT", "TSLA", "AAPL"], "qty": [100, 50, 20, 30]})
          ref = pl.DataFrame({"sym": ["AAPL", "MSFT", "XOM"], "sector": ["Tech", "Tech", "Energy"], "lot": [1, 1, 100]})

          print(trades.join(ref, on="sym", how="left"))
          print(trades.join(ref, on="sym", how="anti"))       # trades with missing reference data
          trades.join(ref, on="sym", how="full", coalesce=True)
        `}
      />
      <p>
        Keys with different names use <code>left_on</code>/<code>right_on</code>; several keys are passed as lists.
        Clashing non-key column names get a <code>suffix</code> (default <code>"_right"</code>).
      </p>

      <h2>Guard against row explosions with validate</h2>
      <p>
        The number one join bug: a key that you assumed unique on one side isn’t. Every duplicate multiplies rows, and
        sums silently double. Declare your assumption and let Polars check it:
        <Help title="Join cardinalities">
          <ul>
            <li>
              <code>"1:1"</code> — keys unique on both sides.
            </li>
            <li>
              <code>"1:m"</code> — unique on the left.
            </li>
            <li>
              <code>"m:1"</code> — unique on the right. The common “enrich facts with a dimension table” case.
            </li>
            <li>
              <code>"m:m"</code> — no check (default).
            </li>
          </ul>
          <p>
            Validation fails with a <code>ComputeError</code> before producing a wrong result. It costs a uniqueness
            check, which is cheap compared with debugging a P&amp;L that is off by a factor of two.
          </p>
          <p>
            Also beware of <strong>null keys</strong>: by default nulls never match each other (SQL semantics). Pass{' '}
            <code>nulls_equal=True</code> if you want them to.
          </p>
        </Help>
      </p>
      <PyRunner
        code={`
          import polars as pl

          trades = pl.DataFrame({"sym": ["AAPL", "MSFT"], "qty": [100, 50]})
          ref = pl.DataFrame({"sym": ["AAPL", "AAPL", "MSFT"], "sector": ["Tech", "Technology", "Tech"]})  # oops: dup

          print(trades.join(ref, on="sym").select(pl.col("qty").sum()))   # 250, not 150!
          try:
              trades.join(ref, on="sym", how="left", validate="m:1")
          except Exception as e:
              print(type(e).__name__, "->", str(e).splitlines()[0])
        `}
      />

      <h2>As-of joins: aligning asynchronous time series</h2>
      <p>
        Trades and quotes arrive at different timestamps. To know the prevailing mid when each trade happened, you need
        the <em>last quote at or before</em> each trade — an as-of join. Exact equi-joins on timestamps would almost
        never match.
      </p>
      <PyRunner
        code={`
          import polars as pl
          from datetime import datetime

          def ts(s): return datetime.fromisoformat("2024-03-01T09:30:" + s)

          quotes = pl.DataFrame({
              "ts":  [ts("00.000"), ts("00.400"), ts("00.900"), ts("01.300"), ts("00.100"), ts("01.000")],
              "sym": ["AAPL", "AAPL", "AAPL", "AAPL", "MSFT", "MSFT"],
              "bid": [179.60, 179.62, 179.65, 179.61, 415.00, 415.10],
              "ask": [179.64, 179.66, 179.68, 179.65, 415.08, 415.16],
          }).sort("ts")

          trades = pl.DataFrame({
              "ts":  [ts("00.450"), ts("01.200"), ts("00.050"), ts("01.100")],
              "sym": ["AAPL", "AAPL", "MSFT", "MSFT"],
              "px":  [179.66, 179.65, 415.05, 415.16],
          }).sort("ts")

          (trades.join_asof(quotes, on="ts", by="sym", strategy="backward", tolerance="500ms")
                 .with_columns(mid=(pl.col("bid") + pl.col("ask")) / 2)
                 .with_columns(side=pl.when(pl.col("px") >= pl.col("mid")).then(pl.lit("buy")).otherwise(pl.lit("sell"))))
        `}
      />
      <ul>
        <li>
          <code>by="sym"</code> matches within each symbol (like an equi-join on sym, plus as-of on time).
        </li>
        <li>
          <code>strategy</code>: <code>"backward"</code> (last at or before — no look-ahead!), <code>"forward"</code>{' '}
          (first at or after) or <code>"nearest"</code>.
        </li>
        <li>
          <code>tolerance</code> rejects stale matches (here, quotes older than 500 ms give null). The MSFT trade at
          00.050 has no earlier MSFT quote, so its quote columns are null.
        </li>
        <li>
          Both frames must be <strong>sorted</strong> by the <code>on</code> key.
        </li>
      </ul>
      <Callout kind="warn" title="Look-ahead bias">
        In research, joining features to returns with <code>"forward"</code> or <code>"nearest"</code> can leak future
        information into your signal. When labelling a decision time with market state, use <code>"backward"</code> and
        think about latency (you can shift timestamps by your reaction time before joining).
      </Callout>

      <h2>Other joins you’ll meet</h2>
      <PyRunner
        code={`
          import polars as pl

          syms = pl.DataFrame({"sym": ["A", "B"]})
          dates = pl.DataFrame({"date": [1, 2, 3]})
          grid = syms.join(dates, how="cross")           # every (sym, date) pair — e.g. to fill gaps
          print(grid.height)

          bands = pl.DataFrame({"lo": [0, 100, 1000], "hi": [100, 1000, 10**9], "fee_bp": [3.0, 2.0, 1.0]})
          orders = pl.DataFrame({"id": [1, 2, 3], "notional": [50, 400, 25_000]})
          # inequality join: which fee band does each order fall into?
          orders.join_where(bands, pl.col("notional") >= pl.col("lo"), pl.col("notional") < pl.col("hi"))
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Left frame has key "A" twice; right frame has key "A" three times. How many rows for "A" does an inner join produce?',
    options: ['2', '3', '5', '6'],
    answer: 3,
    explain: 'Each left row matches each right row: 2 × 3 = 6.',
  },
  {
    type: 'mcq',
    prompt: 'Which join keeps left rows that have **no** match on the right, without adding columns?',
    options: ['left', 'semi', 'anti', 'outer'],
    answer: 2,
    explain: 'anti = “not in”; semi = “in”. Both are filters on the left frame.',
  },
  {
    type: 'mcq',
    prompt: 'You enrich 1M trades with a symbol reference table that must have one row per symbol. What should you pass?',
    options: ['`validate="1:1"`', '`validate="m:1"`', '`validate="1:m"`', '`coalesce=True`'],
    answer: 1,
    explain: 'Many trades per symbol (m), one reference row per symbol (1).',
  },
  {
    type: 'mcq',
    prompt: 'Why must you use `strategy="backward"` when attaching the prevailing quote to each trade for a backtest?',
    options: [
      'It is faster',
      'Forward/nearest can match a quote that arrived after the trade — look-ahead bias',
      'Backward is the only strategy that supports `by`',
      'Forward joins require sorting descending',
    ],
    answer: 1,
    explain: 'At trade time you could only have known quotes that already existed.',
  },
  {
    type: 'code',
    prompt: 'Attach to each trade the latest quote for the same symbol at or before the trade (max 1 second old), then compute the trade’s signed slippage in bp vs the mid: (px − mid)/mid × 10 000.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def slippage(trades: pl.DataFrame, quotes: pl.DataFrame) -> pl.DataFrame:',
      '    return (',
      {
        options: [
          '        trades.sort("ts").join_asof(quotes.sort("ts"), on="ts", by="sym", strategy="backward", tolerance="1s")',
          '        trades.join(quotes, on=["ts", "sym"], how="left")',
          '        trades.sort("ts").join_asof(quotes.sort("ts"), on="ts", strategy="nearest")',
        ],
        answer: 0,
        explain: 'As-of on time, exact on sym, only past quotes, bounded staleness. An equi-join on ts would almost never match; `nearest` may peek into the future and ignores the symbol.',
      },
      '        .with_columns(mid=(pl.col("bid") + pl.col("ask")) / 2)',
      {
        options: [
          '        .with_columns(slip_bp=(pl.col("px") - pl.col("mid")) / pl.col("mid") * 10_000)',
          '        .with_columns(slip_bp=(pl.col("px") - pl.col("mid")) * 10_000)',
          '        .with_columns(slip_bp=pl.col("px") / pl.col("mid") * 10_000)',
        ],
        answer: 0,
        explain: 'Relative difference in basis points.',
      },
      '    )',
    ],
    harness: `from datetime import datetime, timedelta
t0 = datetime(2024, 1, 1, 10)
quotes = pl.DataFrame({"ts": [t0, t0 + timedelta(seconds=2), t0], "sym": ["A", "A", "B"], "bid": [99.0, 100.0, 49.0], "ask": [101.0, 102.0, 51.0]})
trades = pl.DataFrame({"ts": [t0 + timedelta(milliseconds=500), t0 + timedelta(seconds=5), t0 + timedelta(seconds=2, milliseconds=100)],
                       "sym": ["A", "B", "A"], "px": [100.5, 50.0, 101.0]})
out = slippage(trades, quotes)
print(out)
r = out.sort("ts")
assert abs(r["slip_bp"][0] - 50.0) < 1e-9          # A @ 100.5 vs mid 100
assert r["slip_bp"][1] == 0.0                      # A @ 101 vs mid 101 (the 2s quote)
assert r["mid"][2] is None                         # B quote is 5s old -> rejected by tolerance
print("✓ all tests passed")`,
  },
];
