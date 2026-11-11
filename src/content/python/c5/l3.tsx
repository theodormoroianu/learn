import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';

export default function Lesson() {
  return (
    <>
      <p>
        Time to put it all together on a typical quantitative research workflow: from a panel of daily prices to a
        signal, its predictive power, a simple long–short backtest, and the performance traps to avoid. The statistics
        behind these numbers are covered in the Statistics track (returns, Sharpe ratios, information coefficients).
      </p>

      <h2>A synthetic price panel</h2>
      <p>
        We generate 50 stocks × 500 days in long format, with a small built-in momentum effect so the signal has
        something to find.
      </p>
      <PyRunner
        code={`
          import polars as pl
          import numpy as np
          from datetime import date, timedelta

          rng = np.random.default_rng(42)
          n_sym, n_days = 50, 500
          all_days = (date(2022, 1, 3) + timedelta(days=i) for i in range(800))
          dates = np.array([d for d in all_days if d.weekday() < 5][:n_days], dtype="datetime64[D]")  # business days
          drift = rng.normal(0, 0.0004, n_sym)
          rets = np.zeros((n_days, n_sym))
          for t in range(1, n_days):
              rets[t] = drift + 0.05 * rets[t - 1] + rng.normal(0, 0.015, n_sym)
          closes = 100 * np.exp(np.cumsum(rets, axis=0))

          panel = pl.DataFrame({
              "date": np.repeat(dates, n_sym),
              "sym": np.tile([f"S{i:02d}" for i in range(n_sym)], n_days),
              "close": closes.ravel(),
          })
          print(panel.shape)
          panel.head()
        `}
      />

      <h2>Features: returns, volatility, momentum, z-scores</h2>
      <PyRunner
        code={`
          import polars as pl
          import numpy as np

          rng = np.random.default_rng(42)
          n_sym, n_days = 50, 500
          rets = np.zeros((n_days, n_sym))
          for t in range(1, n_days):
              rets[t] = rng.normal(0, 0.0004, n_sym) + 0.05 * rets[t - 1] + rng.normal(0, 0.015, n_sym)
          panel = pl.DataFrame({
              "date": np.repeat(np.arange(n_days), n_sym),
              "sym": np.tile([f"S{i:02d}" for i in range(n_sym)], n_days),
              "close": (100 * np.exp(np.cumsum(rets, axis=0))).ravel(),
          })

          feat = (
              panel.lazy()
              .with_columns(ret=pl.col("close").log().diff().over("sym", order_by="date"))
              .with_columns(
                  vol_20=(pl.col("ret").rolling_std(20) * np.sqrt(252)).over("sym", order_by="date"),
                  mom_20=pl.col("ret").rolling_sum(20).over("sym", order_by="date"),
                  fwd_ret=pl.col("ret").shift(-1).over("sym", order_by="date"),     # LABEL: tomorrow's return
              )
              .with_columns(
                  # risk-adjusted momentum, then cross-sectional z-score per date
                  signal=(pl.col("mom_20") / pl.col("vol_20")),
              )
              .with_columns(
                  z=((pl.col("signal") - pl.col("signal").mean()) / pl.col("signal").std()).over("date"),
              )
              .drop_nulls()
              .collect()
          )
          feat.select("date", "sym", "ret", "vol_20", "mom_20", "z", "fwd_ret").head(6)
        `}
      />
      <Callout kind="warn" title="Labels look forward, features must not">
        <code>fwd_ret = ret.shift(-1)</code> deliberately looks one day ahead — it is the <em>target</em>. Every feature
        must only use information available at the decision time. A single <code>shift(-1)</code> in a feature silently
        produces a fantastic, worthless backtest.
      </Callout>

      <h2>Does the signal predict? The information coefficient</h2>
      <p>
        The <strong>IC</strong> is the cross-sectional rank correlation between today’s signal and tomorrow’s return,
        computed per date. Its mean and t-statistic tell you whether the signal has predictive power.
        <Help title="Why rank (Spearman) correlation per date?">
          <p>
            Computing the correlation <em>per date</em> answers the question the strategy actually faces: “today,
            across stocks, do higher scores go with higher next-day returns?” Pooling all dates mixes in time-series
            effects (e.g. market-wide moves).
          </p>
          <p>
            <strong>Spearman</strong> correlation is the Pearson correlation of the ranks, so it is robust to outliers
            and only cares about the ordering — which is what a long–short ranking strategy uses.
          </p>
          <p>
            Daily ICs of 0.02–0.05 are typical of real equity signals. With hundreds of dates, even a small mean IC can
            be statistically significant: t ≈ mean(IC) / std(IC) × √(number of dates). (See the hypothesis testing
            lesson in the Statistics track — and beware of testing many signals!)
          </p>
        </Help>
      </p>
      <PyRunner
        code={`
          import polars as pl
          import numpy as np

          rng = np.random.default_rng(42)
          n_sym, n_days = 50, 500
          rets = np.zeros((n_days, n_sym))
          for t in range(1, n_days):
              rets[t] = rng.normal(0, 0.0004, n_sym) + 0.05 * rets[t - 1] + rng.normal(0, 0.015, n_sym)
          panel = pl.DataFrame({"date": np.repeat(np.arange(n_days), n_sym),
                                "sym": np.tile(np.arange(n_sym), n_days),
                                "ret": rets.ravel()})

          feat = (panel
              .with_columns(fwd_ret=pl.col("ret").shift(-1).over("sym", order_by="date"))
              .with_columns(signal=pl.col("ret"))           # yesterday->today return as a 1-day momentum signal
              .drop_nulls())

          ic = feat.group_by("date").agg(ic=pl.corr("signal", "fwd_ret", method="spearman")).sort("date")
          stats = ic.select(
              mean_ic=pl.col("ic").mean(),
              ic_std=pl.col("ic").std(),
              t_stat=pl.col("ic").mean() / pl.col("ic").std() * pl.len().sqrt(),
              hit_rate=(pl.col("ic") > 0).mean(),
          )
          stats
        `}
      />

      <h2>Quantile portfolios and a long–short backtest</h2>
      <PyRunner
        code={`
          import polars as pl
          import numpy as np

          rng = np.random.default_rng(42)
          n_sym, n_days = 50, 500
          rets = np.zeros((n_days, n_sym))
          for t in range(1, n_days):
              rets[t] = rng.normal(0, 0.0004, n_sym) + 0.05 * rets[t - 1] + rng.normal(0, 0.015, n_sym)
          feat = (pl.DataFrame({"date": np.repeat(np.arange(n_days), n_sym),
                                "sym": np.tile(np.arange(n_sym), n_days), "ret": rets.ravel()})
                  .with_columns(fwd_ret=pl.col("ret").shift(-1).over("sym", order_by="date"))
                  .drop_nulls())

          # quintiles of the signal, per date
          q = feat.with_columns(
              bucket=(pl.col("ret").rank("ordinal").over("date") * 5 / pl.len().over("date")).ceil().cast(pl.Int8)
          )
          print(q.group_by("bucket").agg(avg_fwd_bp=pl.col("fwd_ret").mean() * 1e4).sort("bucket"))

          # long top quintile, short bottom quintile, equal weights
          ls = (q.group_by("date")
                 .agg(pnl=pl.col("fwd_ret").filter(pl.col("bucket") == 5).mean()
                          - pl.col("fwd_ret").filter(pl.col("bucket") == 1).mean())
                 .sort("date"))
          ls.select(
              ann_return=pl.col("pnl").mean() * 252,
              ann_vol=pl.col("pnl").std() * np.sqrt(252),
              sharpe=pl.col("pnl").mean() / pl.col("pnl").std() * np.sqrt(252),
              max_dd=(pl.col("pnl").cum_sum() - pl.col("pnl").cum_sum().cum_max()).min(),
          )
        `}
      />
      <p>
        That’s a full research loop — features, labels, IC, quantile spreads, a backtest with Sharpe and drawdown — in a
        few dozen lines, all vectorised. (Real backtests also need transaction costs, which scale with{' '}
        <strong>turnover</strong>: how much the weights change day to day.)
      </p>

      <h2>Performance pitfalls</h2>
      <PyRunner
        code={`
          import polars as pl
          import numpy as np, time

          rng = np.random.default_rng(0)
          n_sym, n_days = 200, 1000
          df = pl.DataFrame({"sym": np.repeat(np.arange(n_sym), n_days), "t": np.tile(np.arange(n_days), n_sym),
                             "px": rng.uniform(50, 150, n_sym * n_days)})

          # ❌ loop over symbols in Python
          t = time.perf_counter()
          parts = [g.with_columns(ret=pl.col("px").pct_change()) for g in df.partition_by("sym")]
          slow = pl.concat(parts)
          t_loop = time.perf_counter() - t

          # ✅ one window expression
          t = time.perf_counter()
          fast = df.with_columns(ret=pl.col("px").pct_change().over("sym"))
          t_over = time.perf_counter() - t

          print(f"python loop over groups: {t_loop:.3f}s   .over(): {t_over:.3f}s   ×{t_loop / t_over:.0f}")
          print(slow.sort("sym", "t").equals(fast.sort("sym", "t")))
        `}
      />
      <table>
        <thead>
          <tr>
            <th>Anti-pattern</th>
            <th>Instead</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <code>map_elements</code> / Python lambdas
            </td>
            <td>Native expressions (<code>when/then</code>, <code>.str</code>, <code>.dt</code>, <code>.list</code>)</td>
          </tr>
          <tr>
            <td>
              <code>for row in df.iter_rows()</code>
            </td>
            <td>Vectorised expressions; <code>cum_sum</code>, <code>shift</code>, windows</td>
          </tr>
          <tr>
            <td>Looping over groups / <code>partition_by</code></td>
            <td>
              <code>group_by().agg()</code> or <code>.over()</code>
            </td>
          </tr>
          <tr>
            <td>
              <code>read_*</code> then filter
            </td>
            <td>
              <code>scan_*</code> + lazy + one <code>collect()</code>
            </td>
          </tr>
          <tr>
            <td>Converting to pandas mid-pipeline</td>
            <td>Stay in Polars; convert only at the edges</td>
          </tr>
          <tr>
            <td>Wide frames with thousands of columns</td>
            <td>Long format + <code>over</code>; pivot only at the end</td>
          </tr>
          <tr>
            <td>Strings for low-cardinality keys</td>
            <td>
              <code>Categorical</code> / <code>Enum</code>
            </td>
          </tr>
        </tbody>
      </table>
      <Callout kind="tip" title="Where to go from here">
        Read the Polars user guide sections on expressions and the lazy API, keep the API reference open, and practise
        by rewriting an old pandas notebook in Polars — idiomatic Polars code is usually shorter <em>and</em> faster.
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Which column would be a **label** (target), not a feature, in a daily prediction setup?',
    options: ['`ret.rolling_sum(20).over("sym")`', '`ret.shift(-1).over("sym")`', '`ret.shift(1).over("sym")`', '`vol_20.rank().over("date")`'],
    answer: 1,
    explain: 'shift(-1) pulls tomorrow’s value onto today’s row: only acceptable as the target.',
  },
  {
    type: 'mcq',
    prompt: 'How is the daily information coefficient computed?',
    options: [
      'Pooled correlation of all signals with all returns',
      'Per date, the (rank) correlation across symbols between signal and forward return',
      'The Sharpe ratio of the signal',
      'The autocorrelation of the signal',
    ],
    answer: 1,
    explain: '`group_by("date").agg(pl.corr("signal", "fwd_ret", method="spearman"))`.',
  },
  {
    type: 'mcq',
    prompt: 'Why is `df.partition_by("sym")` + a Python loop + `concat` slower than `.over("sym")`?',
    options: [
      'partition_by copies data and the loop runs per-group Python overhead without parallelism',
      'It isn’t slower',
      'over() uses the GPU',
      'concat sorts the data',
    ],
    answer: 0,
    explain: 'Each iteration crosses the Python boundary and builds a frame; `over` does it all in one native pass.',
  },
  {
    type: 'code',
    prompt: 'Compute the daily turnover of a weight panel `(date, sym, w)`: half the sum of absolute weight changes per date (a symbol absent on the previous date counts as weight 0).',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def turnover(w: pl.DataFrame) -> pl.DataFrame:',
      '    return (',
      {
        options: [
          '        w.with_columns(dw=(pl.col("w") - pl.col("w").shift(1).over("sym", order_by="date").fill_null(0)).abs())',
          '        w.with_columns(dw=(pl.col("w") - pl.col("w").shift(1)).abs())',
          '        w.with_columns(dw=pl.col("w").diff().over("date").abs())',
        ],
        answer: 0,
        explain: 'Previous weight of the same symbol (per-symbol shift in date order), 0 when absent. A plain shift crosses symbols; a diff over date compares different symbols.',
      },
      {
        options: ['        .group_by("date").agg(turnover=pl.col("dw").sum() / 2)', '        .group_by("sym").agg(turnover=pl.col("dw").sum() / 2)', '        .select(turnover=pl.col("dw").mean())'],
        answer: 0,
        explain: 'Aggregate per date: half of the total absolute change (buys = sells for a fully invested book).',
      },
      '        .sort("date")',
      '    )',
    ],
    harness: `w = pl.DataFrame({"date": [1, 1, 2, 2], "sym": ["A", "B", "A", "C"], "w": [0.5, 0.5, 0.5, 0.5]})
out = turnover(w)
print(out)
assert out["turnover"].to_list() == [0.5, 0.25]
print("✓ all tests passed")`,
    explain: 'Day 1: building from nothing → 0.5. Day 2: A unchanged, C +0.5 (and B −0.5 is not visible here because B is absent on day 2 — a full implementation would also count exits, e.g. by joining on a complete (date, sym) grid).',
  },
];
