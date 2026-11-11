import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Daily returns: mean 0.04%, standard deviation 1.2%, over 900 days. What is the t-statistic for “mean > 0”?',
    options: ['≈ 0.03', '≈ 1.0', '≈ 3.3', '≈ 30'],
    answer: 1,
    explain: 'SE = 1.2%/√900 = 0.04%, so t = 0.04/0.04 = 1.0. Not significant.',
  },
  {
    type: 'mcq',
    prompt: 'What does the central limit theorem say about the average of n i.i.d. returns with finite variance?',
    options: [
      'It is exactly normal for any n',
      'It is approximately normal for large n, with standard deviation σ/√n',
      'It converges to zero',
      'Its variance grows with n',
    ],
    answer: 1,
    explain: 'The average is approximately $\\mathcal{N}(\\mu, \\sigma^2/n)$.',
  },
  {
    type: 'mcq',
    prompt: 'You run 20 independent tests on strategies with no edge at α = 5%. Probability of at least one “significant” result?',
    options: ['5%', '≈ 64%', '100%', '≈ 20%'],
    answer: 1,
    explain: '$1 - 0.95^{20} \\approx 0.64$.',
  },
  {
    type: 'mcq',
    prompt: 'What does a 95% confidence interval that excludes 0 imply for a two-sided test of “mean = 0”?',
    options: ['Nothing', 'p < 0.05: the test rejects at the 5% level', 'p > 0.05', 'The mean is exactly the midpoint'],
    answer: 1,
    explain: 'Confidence intervals and two-sided tests are dual: the CI contains exactly the values not rejected at α = 5%.',
  },
  {
    type: 'mcq',
    prompt: 'Why can a naive t-test on overlapping 20-day returns computed daily be badly overconfident?',
    options: [
      'The returns are not normal',
      'Consecutive observations share 19 days, so they are strongly correlated and the effective sample size is ~20× smaller',
      'The mean is biased',
      'It isn’t overconfident',
    ],
    answer: 1,
    explain: 'Dependence inflates the true variance of the mean; use non-overlapping data or Newey–West standard errors.',
  },
  {
    type: 'mcq',
    prompt: 'Which are good practices against backtest overfitting?',
    options: [
      'Keep an untouched out-of-sample period',
      'Record the number of variants tried and adjust for it (e.g. deflated Sharpe)',
      'Report only the best variant',
      'Prefer simple strategies with economic rationale',
    ],
    answer: [0, 1, 3],
    explain: 'Reporting only the best variant is exactly the problem.',
  },
  {
    type: 'mcq',
    prompt: 'Lowering α from 5% to 1% (same data) will…',
    options: ['increase power and decrease false positives', 'decrease false positives but also decrease power', 'increase both', 'change nothing'],
    answer: 1,
    explain: 'The type I / type II trade-off: a stricter threshold misses more real effects.',
  },
  {
    type: 'code',
    prompt: 'Write a one-sample t-test for “mean daily return > 0” returning the t-statistic and an approximate one-sided p-value (normal approximation).',
    lang: 'python',
    lines: [
      'import numpy as np',
      'from statistics import NormalDist',
      '',
      'def t_test_positive(r):',
      '    r = np.asarray(r, dtype=float)',
      '    n = len(r)',
      {
        options: ['    se = r.std(ddof=1) / np.sqrt(n)', '    se = r.std(ddof=1) / n', '    se = r.var(ddof=1) / np.sqrt(n)'],
        answer: 0,
        explain: 'Standard error of the mean: s/√n.',
      },
      '    t = r.mean() / se',
      {
        options: ['    p = 1 - NormalDist().cdf(t)', '    p = NormalDist().cdf(t)', '    p = 2 * (1 - NormalDist().cdf(abs(t)))'],
        answer: 0,
        explain: 'One-sided upper tail: P(T ≥ t | H₀). Option 3 is the two-sided p-value.',
      },
      '    return t, p',
    ],
    harness: `rng = np.random.default_rng(0)
t, p = t_test_positive(rng.normal(0.001, 0.01, 2000))
print(round(t, 2), round(p, 4))
assert t > 3 and p < 0.01
t0, p0 = t_test_positive(rng.normal(0, 0.01, 2000))
assert 0.0 < p0 < 1.0 and abs(t0) < 4
print("✓ all tests passed")`,
  },
];

export default quiz;
