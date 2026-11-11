import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { DynamicWindowWidget } from '../../../widgets/python/DynamicWindowWidget';

export default function Lesson() {
  return (
    <>
      <p>
        Market data is time series data: ticks, quotes, bars, fills. Polars has native temporal types with nanosecond
        precision and time zones, and a set of time-aware operations — resampling into bars, rolling windows defined in
        time units, upsampling and as-of joins.
      </p>

      <h2>Temporal types and time zones</h2>
      <PyRunner
        code={`
          import polars as pl
          from datetime import datetime

          df = pl.DataFrame({"ts": pl.datetime_range(datetime(2024, 3, 8, 14, 30), datetime(2024, 3, 8, 15, 0), "10m", eager=True)})

          df.with_columns(
              utc=pl.col("ts").dt.replace_time_zone("UTC"),                       # declare: these are UTC
          ).with_columns(
              new_york=pl.col("utc").dt.convert_time_zone("America/New_York"),    # same instant, NY wall clock
              epoch_ms=pl.col("utc").dt.epoch("ms"),
              minute_of_day=pl.col("ts").dt.hour() * 60 + pl.col("ts").dt.minute(),
          )
        `}
      />
      <p>
        <code>replace_time_zone</code> attaches a zone to naive timestamps (same wall clock, different instant);{' '}
        <code>convert_time_zone</code> changes the zone keeping the instant (different wall clock).
        <Help title="Time-zone pitfalls in market data">
          <ul>
            <li>
              Store and compute in <strong>UTC</strong>; convert to exchange-local time only to derive session features
              (open/close, minute of day).
            </li>
            <li>
              Daylight saving time changes the UTC offset of the US and EU on <em>different</em> dates — for a few weeks
              a year, the gap between New York and London is 4 hours instead of 5. Hard-coded offsets break.
            </li>
            <li>
              A naive timestamp (no zone) is ambiguous. Polars refuses to compare naive and zone-aware datetimes, which
              catches many bugs.
            </li>
            <li>
              Use <code>Datetime("ns")</code> for exchange timestamps; microseconds (the default) can merge distinct
              events.
            </li>
          </ul>
        </Help>
      </p>

      <h2>Resampling ticks into bars: group_by_dynamic</h2>
      <DynamicWindowWidget />
      <PyRunner
        code={`
          import polars as pl
          import numpy as np
          from datetime import datetime, timedelta

          rng = np.random.default_rng(5)
          n = 2_000
          t0 = datetime(2024, 3, 8, 9, 30)
          ticks = pl.DataFrame({
              "ts": [t0 + timedelta(seconds=float(s)) for s in np.sort(rng.uniform(0, 1800, n))],
              "px": 100 + np.cumsum(rng.normal(0, 0.02, n)),
              "qty": rng.integers(1, 500, n),
          })

          bars = (
              ticks.group_by_dynamic("ts", every="5m", closed="left", label="left")
                   .agg(
                       open=pl.col("px").first(),
                       high=pl.col("px").max(),
                       low=pl.col("px").min(),
                       close=pl.col("px").last(),
                       volume=pl.col("qty").sum(),
                       vwap=(pl.col("px") * pl.col("qty")).sum() / pl.col("qty").sum(),
                       n_trades=pl.len(),
                   )
          )
          bars
        `}
      />
      <p>
        Add <code>group_by="sym"</code> to build bars per symbol in one pass. The column given as the index must be
        sorted (within each group).
      </p>

      <h2>Rolling windows in time units</h2>
      <p>
        Fixed-count windows (<code>rolling_mean(window_size=20)</code>) are wrong for irregular data: 20 ticks can be 2
        milliseconds or 2 hours. Time-based windows look back a fixed <em>duration</em>:
      </p>
      <PyRunner
        code={`
          import polars as pl
          from datetime import datetime, timedelta

          t0 = datetime(2024, 1, 1, 10)
          trades = pl.DataFrame({
              "ts":  [t0 + timedelta(seconds=s) for s in [0, 1, 2, 30, 31, 90]],
              "px":  [100.0, 100.2, 100.1, 101.0, 101.2, 99.5],
              "qty": [10, 20, 10, 50, 10, 30],
          })

          trades.with_columns(
              px_ma_10s=pl.col("px").rolling_mean_by("ts", window_size="10s"),
              vol_60s=pl.col("qty").rolling_sum_by("ts", window_size="60s"),
              px_max_60s=pl.col("px").rolling_max_by("ts", window_size="60s"),
          )
        `}
      />
      <p>
        For several statistics over the same window, <code>df.rolling(index_column="ts", period="60s")</code> gives a
        group per row (the window ending at that row), followed by <code>.agg(...)</code>.
      </p>
      <PyRunner
        code={`
          import polars as pl
          from datetime import datetime, timedelta

          t0 = datetime(2024, 1, 1, 10)
          trades = pl.DataFrame({
              "ts":  [t0 + timedelta(seconds=s) for s in [0, 1, 2, 30, 31, 90]],
              "px":  [100.0, 100.2, 100.1, 101.0, 101.2, 99.5],
              "qty": [10, 20, 10, 50, 10, 30],
          })
          trades.rolling(index_column="ts", period="60s").agg(
              n=pl.len(),
              vwap=(pl.col("px") * pl.col("qty")).sum() / pl.col("qty").sum(),
              hi=pl.col("px").max(),
          )
        `}
      />

      <h2>Upsampling and filling gaps</h2>
      <p>
        Bars from <code>group_by_dynamic</code> skip empty windows. To get a regular grid (e.g. for a strategy that
        acts every minute), upsample and forward-fill prices — but not volumes:
      </p>
      <PyRunner
        code={`
          import polars as pl
          from datetime import datetime

          bars = pl.DataFrame({
              "ts": [datetime(2024, 1, 1, 10, m) for m in [0, 1, 4, 5]],
              "close": [100.0, 100.5, 99.8, 100.1],
              "volume": [500, 300, 200, 700],
          })
          (bars.upsample(time_column="ts", every="1m")
               .with_columns(pl.col("close").forward_fill(), pl.col("volume").fill_null(0)))
        `}
      />
      <Callout kind="warn" title="Forward-fill with care">
        Forward-filling a price says “the last trade price is still valid”. That’s reasonable for marking positions, but
        filling <em>returns</em> or <em>volumes</em> invents data. And never <code>backward_fill</code> in research
        features — that is look-ahead.
      </Callout>

      <h2>Lagging by time, not rows</h2>
      <p>
        <code>shift(1)</code> means “previous row”. For “the price 5 minutes ago” on irregular data, shift the timestamps
        and as-of join the frame to itself:
      </p>
      <PyRunner
        code={`
          import polars as pl
          from datetime import datetime, timedelta

          t0 = datetime(2024, 1, 1, 10)
          px = pl.DataFrame({
              "ts": [t0 + timedelta(minutes=m) for m in [0, 2, 3, 7, 9, 12]],
              "px": [100.0, 100.4, 100.1, 101.0, 100.7, 101.5],
          })
          lagged = px.select(ts=pl.col("ts") + pl.duration(minutes=5), px_5m_ago=pl.col("px"))
          (px.join_asof(lagged, on="ts", strategy="backward")
             .with_columns(ret_5m=pl.col("px") / pl.col("px_5m_ago") - 1))
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'With `every="5m", closed="left"`, which bar contains a tick at exactly 09:35:00?',
    options: ['The 09:30 bar', 'The 09:35 bar', 'Both', 'Neither'],
    answer: 1,
    explain: 'closed="left" means windows are [start, end): 09:35 is the start of the 09:35 bar, excluded from 09:30.',
  },
  {
    type: 'mcq',
    prompt: 'What happens with `group_by_dynamic(every="1m", period="5m")`?',
    options: ['Gaps between windows', 'Overlapping windows: each tick can belong to up to 5 bars', 'An error', 'Same as every="5m"'],
    answer: 1,
    explain: 'A new window starts every minute and each spans 5 minutes.',
  },
  {
    type: 'mcq',
    prompt: 'Why prefer `rolling_mean_by("ts", window_size="10s")` over `rolling_mean(window_size=10)` for tick data?',
    options: ['It is faster', 'Ticks are irregular, so a fixed number of rows covers wildly different time spans', 'rolling_mean doesn’t exist', 'It ignores nulls'],
    answer: 1,
    explain: 'Time-based windows give a consistent look-back horizon.',
  },
  {
    type: 'mcq',
    prompt: 'You have naive timestamps that are known to be New York wall-clock times. How do you convert them to UTC?',
    options: [
      '`.dt.convert_time_zone("UTC")`',
      '`.dt.replace_time_zone("America/New_York").dt.convert_time_zone("UTC")`',
      '`.dt.replace_time_zone("UTC")`',
      'Add 5 hours',
    ],
    answer: 1,
    explain: 'First declare what the naive values mean (replace), then convert the instant to UTC. Adding 5 hours breaks across DST changes.',
  },
  {
    type: 'code',
    prompt: 'Build 1-minute OHLCV bars **per symbol** from ticks `(ts, sym, px, qty)`.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def bars(ticks: pl.DataFrame) -> pl.DataFrame:',
      '    return (',
      {
        options: ['        ticks.sort("sym", "ts")', '        ticks.sort("px")', '        ticks.unique("ts")'],
        answer: 0,
        explain: 'The index column must be sorted within each group.',
      },
      {
        options: [
          '        .group_by_dynamic("ts", every="1m", group_by="sym")',
          '        .group_by("sym", pl.col("ts").dt.minute())',
          '        .rolling(index_column="ts", period="1m", group_by="sym")',
        ],
        answer: 0,
        explain: 'Tumbling 1-minute windows per symbol. Grouping by minute-of-hour would merge different hours/days; rolling gives one window per row.',
      },
      '        .agg(',
      {
        options: ['            open=pl.col("px").first(), high=pl.col("px").max(),', '            open=pl.col("px").min(), high=pl.col("px").max(),', '            open=pl.col("px").mean(), high=pl.col("px").last(),'],
        answer: 0,
        explain: 'Open is the first price in the window (data is time-sorted).',
      },
      '            low=pl.col("px").min(), close=pl.col("px").last(),',
      '            volume=pl.col("qty").sum(),',
      '        )',
      '    )',
    ],
    harness: `from datetime import datetime, timedelta
t0 = datetime(2024, 1, 1, 10)
ticks = pl.DataFrame({"ts": [t0 + timedelta(seconds=s) for s in [70, 5, 30, 61, 10]],
                      "sym": ["A", "A", "A", "B", "B"], "px": [11.0, 10.0, 12.0, 50.0, 49.0], "qty": [1, 2, 3, 4, 5]})
out = bars(ticks)
print(out)
a = out.filter(pl.col("sym") == "A").sort("ts")
assert a.rows()[0][2:] == (10.0, 12.0, 10.0, 12.0, 5)
assert out.height == 4
print("✓ all tests passed")`,
  },
];
