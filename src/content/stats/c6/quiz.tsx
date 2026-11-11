import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Which aggregations are correct?',
    options: [
      'Multi-day log return = sum of daily log returns',
      'Multi-day simple return = sum of daily simple returns',
      'Portfolio simple return = weighted sum of asset simple returns',
      'Portfolio log return = weighted sum of asset log returns (exactly)',
    ],
    answer: [0, 2],
    explain: 'Log returns add over time; simple returns add across assets.',
  },
  {
    type: 'mcq',
    prompt: 'A 3× leveraged ETF on an index with 0 drift and 30% volatility. Approximate annual drag on the median outcome?',
    options: ['0%', '≈ 4.5%', '≈ 40%', '≈ 13.5%'],
    answer: 2,
    explain: 'Drag ≈ $\\sigma_L^2/2 = (0.9)^2/2 \\approx 40\\%$ per year of geometric growth lost — leveraged ETFs decay in volatile, trendless markets.',
  },
  {
    type: 'mcq',
    prompt: 'The lag-1 autocorrelation of a spread is 0.98 per day. What does that imply?',
    options: ['Fast mean reversion', 'Slow mean reversion (half-life ≈ 34 days) — or possibly a random walk', 'Momentum', 'No information'],
    answer: 1,
    explain: '$\\ln 2/-\\ln 0.98 \\approx 34$. Values near 1 are hard to distinguish from a unit root without lots of data.',
  },
  {
    type: 'mcq',
    prompt: 'Two years of daily data show Sharpe 2.0. Approximate 95% confidence interval for the true Sharpe?',
    options: ['1.9 – 2.1', '≈ −0.4 – 4.4', '−5 – 9', '2.0 exactly'],
    answer: 1,
    explain: 'SE ≈ $\\sqrt{(1 + 2^2/2)/2} \\approx 1.22$, so ±1.96·SE ≈ ±2.4. Two years can’t even rule out a zero Sharpe.',
  },
  {
    type: 'mcq',
    prompt: 'What does $g(L^*) = SR^2/2$ tell you?',
    options: [
      'The best achievable long-run growth rate depends only on the Sharpe ratio',
      'Higher volatility always means higher growth',
      'Leverage doesn’t matter',
      'Growth equals the Sharpe ratio',
    ],
    answer: 0,
    explain: 'At optimal leverage, compounded growth is half the squared Sharpe ratio — quality of edge, not size, sets the ceiling.',
  },
  {
    type: 'mcq',
    prompt: 'Which are signs that a backtest may be overfit?',
    options: [
      'Many parameters tuned on the same data that is reported',
      'Sharpe ratio collapses on an untouched out-of-sample period',
      'Performance is robust to small parameter changes',
      'Dozens of variants were tried and only the best is shown',
    ],
    answer: [0, 1, 3],
    explain: 'Robustness to parameter perturbations is a good sign, not a warning.',
  },
  {
    type: 'mcq',
    prompt: 'Your strategy (true Sharpe 1) is in a 9-month drawdown. What is the most statistically sound reaction?',
    options: [
      'Stop immediately — it is broken',
      'Compare with the drawdown distribution implied by its Sharpe and volatility; such drawdowns are common for Sharpe-1 strategies',
      'Double the size to make it back',
      'Ignore all risk limits',
    ],
    answer: 1,
    explain: 'Long underwater periods are expected; decide using pre-agreed statistical limits, not emotion.',
  },
  {
    type: 'code',
    prompt: 'Write a function that returns the annualised Sharpe ratio, maximum drawdown and Kelly leverage of a daily return series.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def report(r):',
      '    r = np.asarray(r, float)',
      {
        options: [
          '    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(252)',
          '    sharpe = r.mean() / r.std(ddof=1) * 252',
          '    sharpe = r.sum() / r.std(ddof=1)',
        ],
        answer: 0,
        explain: 'Mean scales with 252, volatility with √252, so the ratio scales with √252.',
      },
      '    wealth = np.cumprod(1 + r)',
      {
        options: [
          '    max_dd = (wealth / np.maximum.accumulate(wealth) - 1).min()',
          '    max_dd = wealth.min() / wealth.max() - 1',
          '    max_dd = r.min()',
        ],
        answer: 0,
        explain: 'Drawdown relative to the running peak. Global min/max ignores order (the max may come after the min); the worst day is not the worst drawdown.',
      },
      {
        options: ['    kelly = r.mean() / r.var(ddof=1)', '    kelly = r.mean() / r.std(ddof=1)', '    kelly = sharpe ** 2 / 2'],
        answer: 0,
        explain: 'Continuous Kelly leverage $\\mu/\\sigma^2$ (in consistent units: daily mean over daily variance). Option 3 is the optimal growth rate, not the leverage.',
      },
      '    return sharpe, max_dd, kelly',
    ],
    harness: `rng = np.random.default_rng(1)
r = rng.normal(0.0004, 0.01, 252 * 40)
s, dd, k = report(r)
print(round(s, 2), round(dd, 3), round(k, 2))
assert 0.4 < s < 0.9 and -0.8 < dd < -0.05 and 2 < k < 7
s2, dd2, _ = report([0.1, -0.5, 0.2])
assert abs(dd2 - (-0.5)) < 1e-12
print("✓ all tests passed")`,
  },
];

export default quiz;
