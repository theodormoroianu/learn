import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Which value minimises $\\sum_i (x_i - c)^2$ over $c$?',
    options: ['The median', 'The mean', 'The mode', 'The midrange'],
    answer: 1,
    explain: 'Setting the derivative to zero gives $c = \\bar x$. The median minimises the sum of absolute deviations.',
  },
  {
    type: 'mcq',
    prompt: 'Daily P&L: most days +$1k, but one day in fifty a −$60k loss. Which is true?',
    options: ['The mean is close to +$1k', 'The median is about +$1k but the mean is negative (≈ −$0.2k)', 'Mean and median are equal', 'The distribution is right-skewed'],
    answer: 1,
    explain: 'Mean ≈ 0.98·1 + 0.02·(−60) = −0.22. The median day is a +1k day. Negative skew.',
  },
  {
    type: 'mcq',
    prompt: 'Two series have the same mean and standard deviation. Which can still differ?',
    options: ['Skewness', 'Kurtosis', 'Median', 'Number of modes'],
    answer: [0, 1, 2, 3],
    explain: 'The first two moments say nothing about asymmetry, tails, the median or multimodality.',
  },
  {
    type: 'mcq',
    prompt: 'What is the 5% quantile of a P&L distribution commonly called in risk management?',
    options: ['Expected shortfall', 'Value-at-Risk (95%)', 'Sharpe ratio', 'Drawdown'],
    answer: 1,
    explain: 'VaR at 95% is the loss threshold exceeded on 5% of days. Expected shortfall is the average loss beyond it.',
  },
  {
    type: 'mcq',
    prompt: 'Which spread measure would you use to normalise a signal that has occasional huge spikes from bad ticks?',
    options: ['Standard deviation', 'Range (max − min)', 'MAD or IQR', 'Variance'],
    answer: 2,
    explain: 'Robust scale estimates aren’t distorted by a few bad points.',
  },
  {
    type: 'mcq',
    prompt: 'Under a normal distribution, roughly what fraction of observations lies within ±2 standard deviations?',
    options: ['68%', '95%', '99.7%', '50%'],
    answer: 1,
    explain: 'The 68–95–99.7 rule for ±1, ±2, ±3 σ.',
  },
  {
    type: 'code',
    prompt: 'Compute sample skewness and excess kurtosis (population-style moments of the standardised data).',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def shape_stats(x):',
      '    x = np.asarray(x, dtype=float)',
      {
        options: ['    z = (x - x.mean()) / x.std()', '    z = x / x.std()', '    z = (x - np.median(x)) / x.var()'],
        answer: 0,
        explain: 'Standardise: subtract the mean, divide by the standard deviation.',
      },
      {
        options: ['    skew = (z ** 3).mean()', '    skew = z.mean() ** 3', '    skew = (z ** 2).mean()'],
        answer: 0,
        explain: 'Third moment of the standardised data. (The mean of z is 0, so its cube is 0.)',
      },
      {
        options: ['    kurt = (z ** 4).mean() - 3', '    kurt = (z ** 4).mean()', '    kurt = (z ** 4).mean() + 3'],
        answer: 0,
        explain: 'Subtract 3 so that the normal distribution has excess kurtosis 0.',
      },
      '    return skew, kurt',
    ],
    harness: `rng = np.random.default_rng(0)
s, k = shape_stats(rng.normal(size=200_000))
print(round(s, 3), round(k, 3))
assert abs(s) < 0.03 and abs(k) < 0.05
s2, k2 = shape_stats(rng.exponential(size=200_000))
print(round(s2, 2), round(k2, 2))   # theory: 2 and 6
assert 1.8 < s2 < 2.2 and 5 < k2 < 7
print("✓ all tests passed")`,
  },
];

export default quiz;
