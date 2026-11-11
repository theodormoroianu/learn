import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { AR1Widget } from '../../../widgets/stats/Trading';

export default function Lesson() {
  return (
    <>
      <p>
        Market data is ordered in time, and today depends on yesterday. Time-series statistics asks: how much memory
        does a series have? Does it wander off forever (a random walk) or get pulled back (mean reversion)? The answer
        decides whether you should trade momentum, mean reversion, or nothing at all.
      </p>

      <h2>Random walks</h2>
      <p>The simplest model of prices: each step adds an independent shock.</p>
      <MB>{'p_t = p_{t-1} + \\varepsilon_t \\qquad\\Longrightarrow\\qquad p_t = p_0 + \\sum_{s=1}^{t}\\varepsilon_s, \\quad \\operatorname{Var}(p_t) = t\\,\\sigma^2'}</MB>
      <p>
        Shocks are permanent and the variance grows without bound — a random walk has no “normal level” to return to.
        (Log-)prices of liquid assets are close to random walks; their <em>returns</em> <M>{'\\varepsilon_t'}</M> are close
        to unpredictable. That is the efficient-markets baseline every strategy has to beat.
      </p>

      <h2>Stationarity</h2>
      <p>
        A series is (weakly) <strong>stationary</strong> if its mean, variance and autocorrelations don’t change over
        time. Returns are roughly stationary (apart from volatility clustering); prices are not. Most statistical tools
        — sample means, correlations, regressions — assume stationarity, which is why you model returns or spreads, not
        price levels.
        <Help title="Testing for a unit root: the Dickey–Fuller idea">
          <p>Write the AR(1) model in differences:</p>
          <MB>{'\\Delta x_t = (\\phi - 1)\\,x_{t-1} + \\varepsilon_t = \\gamma\\, x_{t-1} + \\varepsilon_t'}</MB>
          <p>
            A random walk has <M>{'\\gamma = 0'}</M> (a “unit root”); a mean-reverting series has{' '}
            <M>{'\\gamma < 0'}</M>. The (augmented) Dickey–Fuller test regresses <M>{'\\Delta x_t'}</M> on{' '}
            <M>{'x_{t-1}'}</M> (plus lagged differences) and tests <M>{'\\gamma = 0'}</M>.
          </p>
          <p>
            The catch: under the null, the t-statistic does <strong>not</strong> follow the usual t-distribution — its
            critical values are more negative (about −2.86 at 5% with a constant, instead of −1.65). Using normal
            critical values would make you find mean reversion everywhere.
          </p>
        </Help>
      </p>

      <h2>Autocorrelation and the AR(1) model</h2>
      <p>
        The <strong>autocorrelation function</strong> <M>{'\\rho_k = \\operatorname{Corr}(x_t, x_{t-k})'}</M> measures
        memory at lag <M>k</M>. The workhorse model of short memory is the AR(1):
      </p>
      <MB>{'x_t = \\phi\\, x_{t-1} + \\varepsilon_t, \\qquad \\rho_k = \\phi^k, \\qquad \\text{half-life} = \\frac{\\ln 2}{-\\ln \\phi}'}</MB>
      <AR1Widget />
      <ul>
        <li>
          <strong>Momentum / trend</strong>: positive autocorrelation of returns at some horizon (time-series momentum in
          futures over months).
        </li>
        <li>
          <strong>Mean reversion</strong>: negative autocorrelation of returns, or a stationary spread between related
          assets. Short-horizon reversal in single stocks; bid–ask bounce at tick level.
        </li>
        <li>
          <strong>Volatility clustering</strong>: returns are nearly uncorrelated, but <em>squared</em> returns are
          strongly autocorrelated — the basis of GARCH models.
        </li>
      </ul>

      <h2>Cointegration and pairs trading</h2>
      <p>
        Two prices can each be random walks while a combination of them is stationary: they are{' '}
        <strong>cointegrated</strong>. Think of two share classes of the same company, an ETF and its basket, or two
        close competitors. Their spread <M>{'s_t = y_t - \\beta x_t'}</M> is mean-reverting, so you can short it when
        it is wide and buy it when it is narrow.
      </p>
      <ol>
        <li>
          Estimate the hedge ratio <M>\beta</M> by regressing <M>y</M> on <M>x</M> (prices, in a training window).
        </li>
        <li>Test the residual spread for stationarity (Engle–Granger: an ADF test on the residuals).</li>
        <li>Fit an AR(1) to the spread to estimate the half-life — it sets the holding period and the lookback.</li>
        <li>Trade the z-score of the spread: enter at ±2, exit near 0, with a stop if the relationship breaks.</li>
      </ol>
      <Callout kind="warn" title="Correlated ≠ cointegrated">
        Correlation is about short-term co-movement of <em>returns</em>; cointegration is about a long-run tie between{' '}
        <em>levels</em>. Two highly correlated stocks can drift apart forever, and relationships that were cointegrated
        in the past break (mergers, regime changes). Always test out-of-sample.
      </Callout>
      <PyRunner
        code={`
          import numpy as np

          rng = np.random.default_rng(21)
          n = 1000
          x = 50 + np.cumsum(rng.normal(0, 0.5, n))              # a random-walk price
          spread = np.zeros(n)
          for t in range(1, n):                                   # stationary AR(1) spread, phi = 0.95
              spread[t] = 0.95 * spread[t - 1] + rng.normal(0, 0.3)
          y = 10 + 1.5 * x + spread                               # cointegrated with x

          # 1) hedge ratio by OLS on the first half (training window)
          tr = slice(0, n // 2)
          beta, alpha = np.polyfit(x[tr], y[tr], 1)
          s = y - alpha - beta * x

          # 2) AR(1) on the spread: regress delta-s on lagged s (Dickey-Fuller regression)
          ds, lag = np.diff(s[tr]), s[tr][:-1]
          gamma = np.polyfit(lag, ds, 1)[0]
          resid = ds - np.polyval(np.polyfit(lag, ds, 1), lag)
          t_stat = gamma / (resid.std(ddof=2) / np.sqrt(((lag - lag.mean()) ** 2).sum()))
          half_life = np.log(2) / -np.log(1 + gamma)
          print(f"hedge ratio {beta:.3f}  DF t-stat {t_stat:.2f} (5% crit ~ -2.86)  half-life {half_life:.1f} days")

          # 3) z-score trading rule out-of-sample
          mu, sd = s[tr].mean(), s[tr].std()
          z = (s - mu) / sd
          pos = np.zeros(n)
          for t in range(n // 2, n):
              prev = pos[t - 1]
              pos[t] = -1 if z[t] > 2 else 1 if z[t] < -2 else 0 if abs(z[t]) < 0.5 else prev
          pnl = pos[:-1] * np.diff(s)                             # P&L of holding one unit of the spread
          oos = pnl[n // 2:]
          print(f"out-of-sample: {np.count_nonzero(np.diff(pos[n//2:]))} position changes, total P&L {oos.sum():.1f}, hit rate {np.mean(oos[oos != 0] > 0):.0%}")
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A spread follows AR(1) with φ = 0.9 per day. What is its half-life?',
    options: ['≈ 0.9 days', '≈ 6.6 days', '≈ 10 days', '≈ 90 days'],
    answer: 1,
    explain: '$\\ln 2 / -\\ln 0.9 = 0.693/0.105 \\approx 6.6$ days.',
  },
  {
    type: 'mcq',
    prompt: 'Which series is most likely stationary?',
    options: ['The S&P 500 index level', 'Daily returns of the S&P 500', 'The cumulative P&L of a strategy', 'A stock’s price'],
    answer: 1,
    explain: 'Levels and cumulative sums wander like random walks; returns fluctuate around a stable mean.',
  },
  {
    type: 'mcq',
    prompt: 'For a random walk, how does the variance of the level after t steps grow?',
    options: ['It stays constant', 'Linearly in t', 'Like √t', 'Exponentially'],
    answer: 1,
    explain: 'Independent shocks add: $\\operatorname{Var}(p_t) = t\\sigma^2$ (standard deviation grows like √t).',
  },
  {
    type: 'mcq',
    prompt: 'Daily returns have almost zero autocorrelation, but squared returns have autocorrelation 0.2 at lag 1. What does this indicate?',
    options: ['Momentum', 'Mean reversion', 'Volatility clustering', 'Nothing'],
    answer: 2,
    explain: 'Big moves follow big moves (of either sign): GARCH-type behaviour.',
  },
  {
    type: 'code',
    prompt: 'Estimate the half-life of a mean-reverting series by regressing $\\Delta x_t$ on $x_{t-1}$.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def half_life(x):',
      '    x = np.asarray(x, float)',
      {
        options: ['    dx, lag = np.diff(x), x[:-1]', '    dx, lag = np.diff(x), x[1:]', '    dx, lag = x[1:], x[:-1]'],
        answer: 0,
        explain: '$\\Delta x_t = x_t - x_{t-1}$ paired with the *previous* level $x_{t-1}$.',
      },
      {
        options: ['    gamma = np.polyfit(lag, dx, 1)[0]', '    gamma = np.polyfit(dx, lag, 1)[0]', '    gamma = np.corrcoef(lag, dx)[0, 1]'],
        answer: 0,
        explain: 'Slope of Δx on the lagged level: $\\gamma = \\phi - 1$ (with an intercept for a non-zero mean).',
      },
      {
        options: ['    return np.log(2) / -np.log(1 + gamma)', '    return np.log(2) / gamma', '    return 1 / (1 + gamma)'],
        answer: 0,
        explain: '$\\phi = 1 + \\gamma$, half-life $= \\ln 2 / (-\\ln\\phi)$. (Option 2 has the wrong sign; for small γ, $-\\ln 2/\\gamma$ is a fine approximation.)',
      },
    ],
    harness: `rng = np.random.default_rng(0)
x = np.zeros(20000)
for t in range(1, len(x)):
    x[t] = 0.9 * x[t - 1] + rng.normal()
hl = half_life(x + 5)
print(round(hl, 2), "theory", round(np.log(2) / -np.log(0.9), 2))
assert abs(hl - 6.58) < 0.4
print("✓ all tests passed")`,
  },
];
