import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'You run `lf.filter(...).select(["a", "b"]).collect()` on `pl.scan_parquet(...)`. Which optimisations apply?',
    options: ['Projection pushdown (only a, b and filter columns read)', 'Predicate pushdown (filter applied during the scan)', 'Automatic caching of the result across sessions', 'Row-group skipping using Parquet statistics'],
    answer: [0, 1, 3],
    explain: 'Polars doesn’t persist results between runs.',
  },
  {
    type: 'mcq',
    prompt: 'Which is the right tool for 5-minute OHLC bars from irregular ticks?',
    options: ['`rolling_mean(window_size=5)`', '`group_by_dynamic("ts", every="5m")`', '`group_by(pl.col("ts").dt.minute() // 5)`', '`upsample(every="5m")`'],
    answer: 1,
    explain: 'Tumbling time windows. Grouping by minute-of-hour // 5 would merge different hours and days.',
  },
  {
    type: 'mcq',
    prompt: 'A feature uses `pl.col("ret").rolling_mean(5).shift(-1).over("sym")`. What is the problem?',
    options: ['None', 'shift(-1) moves tomorrow’s value onto today’s row — look-ahead bias', 'rolling_mean needs min_periods', 'over can’t follow shift'],
    answer: 1,
    explain: 'Features must only use past information; shift(-1) is for labels only.',
  },
  {
    type: 'mcq',
    prompt: 'What does `upsample(time_column="ts", every="1m")` do on 1-minute bars with missing minutes?',
    options: ['Removes duplicate minutes', 'Inserts rows for missing minutes with nulls in other columns', 'Interpolates prices', 'Aggregates to 1-minute bars'],
    answer: 1,
    explain: 'You then choose how to fill each column (forward-fill prices, zero volume…).',
  },
  {
    type: 'mcq',
    prompt: 'What does `pl.corr("signal", "fwd_ret", method="spearman")` inside `group_by("date").agg` compute?',
    options: ['The Sharpe ratio per date', 'The rank correlation across symbols on each date (daily IC)', 'The autocorrelation of returns', 'The covariance matrix'],
    answer: 1,
    explain: 'That is the per-date information coefficient.',
  },
  {
    type: 'mcq',
    prompt: 'Which statement about time-based rolling windows (`rolling_*_by("ts", window_size="10s")`) is correct?',
    options: [
      'They require evenly spaced timestamps',
      'Each row’s window covers the previous 10 seconds of data, however many rows that is',
      'They always contain 10 rows',
      'They look 10 seconds into the future',
    ],
    answer: 1,
    explain: 'The window is defined by duration, not row count, and looks backward.',
  },
  {
    type: 'code',
    prompt: 'Compute a 20-day rolling, annualised volatility per symbol on a lazily scanned panel, keep the latest value per symbol, and collect.',
    lang: 'python',
    lines: [
      'import polars as pl',
      'import numpy as np',
      '',
      'def latest_vol(lf: pl.LazyFrame) -> pl.DataFrame:',
      '    return (',
      '        lf.with_columns(ret=pl.col("close").log().diff().over("sym", order_by="date"))',
      {
        options: [
          '        .with_columns(vol=(pl.col("ret").rolling_std(20) * np.sqrt(252)).over("sym", order_by="date"))',
          '        .with_columns(vol=pl.col("ret").rolling_std(20) * 252)',
          '        .with_columns(vol=pl.col("ret").std().over("sym") * np.sqrt(252))',
        ],
        answer: 0,
        explain: 'Rolling std within each symbol in date order, scaled by √252. Variance scales with time, so volatility scales with its square root.',
      },
      {
        options: [
          '        .filter(pl.col("date") == pl.col("date").max().over("sym"))',
          '        .filter(pl.col("date") == pl.col("date").max())',
          '        .head(1)',
        ],
        answer: 0,
        explain: 'Latest row per symbol (symbols may have different last dates).',
      },
      '        .select("sym", "vol")',
      {
        options: ['        .collect()', '        .lazy()', '        .explain()'],
        answer: 0,
        explain: 'Execute the optimised plan.',
      },
      '    )',
    ],
    harness: `rng = np.random.default_rng(0)
n = 60
lf = pl.LazyFrame({"date": list(range(n)) * 2, "sym": ["A"] * n + ["B"] * n,
                   "close": np.concatenate([100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), 100 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))])})
out = latest_vol(lf).sort("sym")
print(out)
assert out.height == 2 and 0.05 < out["vol"][0] < 0.35 and out["vol"][1] > out["vol"][0]
print("✓ all tests passed")`,
  },
  {
    type: 'code',
    prompt: 'Resample per-symbol trades into 1-minute VWAP bars and forward-fill the VWAP on a regular 1-minute grid (volume 0 for empty minutes) for a single symbol frame.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def vwap_grid(trades: pl.DataFrame) -> pl.DataFrame:',
      '    bars = (',
      '        trades.sort("ts")',
      {
        options: ['        .group_by_dynamic("ts", every="1m")', '        .rolling(index_column="ts", period="1m")', '        .upsample(time_column="ts", every="1m")'],
        answer: 0,
        explain: 'Aggregate into tumbling 1-minute windows first.',
      },
      '        .agg(vwap=(pl.col("px") * pl.col("qty")).sum() / pl.col("qty").sum(), volume=pl.col("qty").sum())',
      '    )',
      '    return (',
      {
        options: ['        bars.upsample(time_column="ts", every="1m")', '        bars.group_by_dynamic("ts", every="1m")', '        bars.fill_null(strategy="backward")'],
        answer: 0,
        explain: 'Insert the missing minutes as null rows.',
      },
      {
        options: [
          '        .with_columns(pl.col("vwap").forward_fill(), pl.col("volume").fill_null(0))',
          '        .with_columns(pl.col("vwap").backward_fill(), pl.col("volume").forward_fill())',
          '        .fill_null(0)',
        ],
        answer: 0,
        explain: 'Carry the last known price forward; empty minutes traded zero volume. Backward-filling would use future information, and a zero price is nonsense.',
      },
      '    )',
    ],
    harness: `from datetime import datetime, timedelta
t0 = datetime(2024, 1, 1, 10)
tr = pl.DataFrame({"ts": [t0 + timedelta(seconds=s) for s in [5, 30, 200]], "px": [10.0, 11.0, 12.0], "qty": [1, 1, 2]})
out = vwap_grid(tr)
print(out)
assert out["vwap"].to_list() == [10.5, 10.5, 10.5, 12.0]
assert out["volume"].to_list() == [2, 0, 0, 2]
print("✓ all tests passed")`,
  },
];

export default quiz;
