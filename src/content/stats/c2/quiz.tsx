import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'In a backtest universe, 1 in 20 strategy ideas has a real edge. A test detects real edges with probability 0.9 and passes useless ideas with probability 0.1. A strategy passes. Probability it is real?',
    options: ['90%', '≈ 32%', '≈ 50%', '≈ 5%'],
    answer: 1,
    explain: '$\\frac{0.9 \\cdot 0.05}{0.9 \\cdot 0.05 + 0.1 \\cdot 0.95} = \\frac{0.045}{0.14} \\approx 0.32$.',
  },
  {
    type: 'mcq',
    prompt: 'What does $P(A \\mid B) = P(A)$ mean?',
    options: ['A and B are disjoint', 'A and B are independent', 'A implies B', 'B is impossible'],
    answer: 1,
    explain: 'Learning that B happened doesn’t change the probability of A.',
  },
  {
    type: 'mcq',
    prompt: 'A coin-flip bet: +100% or −50% of the stake, each with probability ½. Expected return per round?',
    options: ['0%', '+25%', '+50%', '−25%'],
    answer: 1,
    explain: '$0.5 \\cdot 1 + 0.5 \\cdot (-0.5) = 0.25$. (Yet repeatedly betting everything gives a typical growth factor of $\\sqrt{2 \\cdot 0.5} = 1$ per round: zero growth.)',
  },
  {
    type: 'mcq',
    prompt: 'You hold 100 equally weighted stocks with σ = 30% each and average pairwise correlation 0.3. Approximately what is the portfolio volatility?',
    options: ['30%', '≈ 16.6%', '3%', '≈ 9%'],
    answer: 1,
    explain: '$\\sigma_p^2 \\approx \\sigma^2/n + \\rho\\sigma^2 = 0.0009 + 0.027$, so $\\sigma_p \\approx 16.6\\%$. Correlation sets the floor.',
  },
  {
    type: 'mcq',
    prompt: 'Which equals $\\operatorname{Cov}(X, X)$?',
    options: ['0', '1', '$\\operatorname{Var}(X)$', '$\\mathbb{E}[X]^2$'],
    answer: 2,
    explain: 'Covariance of a variable with itself is its variance.',
  },
  {
    type: 'mcq',
    prompt: 'A strategy’s P&L in calm regimes (70% of days) has mean +2 and in stressed regimes (30%) mean −3. Unconditional mean?',
    options: ['−0.5', '+0.5', '−1', '+1.3'],
    answer: 1,
    explain: 'Law of total expectation: $0.7 \\cdot 2 + 0.3 \\cdot (-3) = 0.5$.',
  },
  {
    type: 'code',
    prompt: 'Estimate by simulation the probability that the sum of two dice is at least 10, and compare with the exact value 6/36.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def p_sum_at_least(k, n=200_000, seed=0):',
      '    rng = np.random.default_rng(seed)',
      {
        options: ['    d = rng.integers(1, 7, size=(n, 2))', '    d = rng.integers(1, 6, size=(n, 2))', '    d = rng.integers(0, 6, size=(n, 2))'],
        answer: 0,
        explain: '`integers(low, high)` excludes high, so 1..6 needs `integers(1, 7)`.',
      },
      {
        options: ['    s = d.sum(axis=1)', '    s = d.sum()', '    s = d.sum(axis=0)'],
        answer: 0,
        explain: 'Sum the two dice of each roll (across columns).',
      },
      {
        options: ['    return (s >= k).mean()', '    return (s >= k).sum()', '    return s.mean() >= k'],
        answer: 0,
        explain: 'The proportion of rolls satisfying the event estimates its probability.',
      },
    ],
    harness: `p = p_sum_at_least(10)
print(round(p, 4), "exact", round(6 / 36, 4))
assert abs(p - 6 / 36) < 0.005
print("✓ all tests passed")`,
  },
];

export default quiz;
