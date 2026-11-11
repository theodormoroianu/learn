import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Which distribution best models the number of limit orders cancelled in a minute in a liquid stock (as a first approximation)?',
    options: ['Normal', 'Poisson', 'Bernoulli', 'Lognormal'],
    answer: 1,
    explain: 'Counts of events per interval at a roughly constant rate → Poisson (real data is usually overdispersed).',
  },
  {
    type: 'mcq',
    prompt: 'A trader’s hit rate is 52% over 2,500 trades. Under no edge (p = 0.5), how many standard deviations above the mean is that?',
    options: ['≈ 0.4', '≈ 2', '≈ 4', '≈ 20'],
    answer: 1,
    explain: 'Mean 1250, sd $\\sqrt{2500 \\cdot 0.25} = 25$. 52% is 1300 winners: (1300 − 1250)/25 = 2.',
  },
  {
    type: 'mcq',
    prompt: 'Which property makes the normal distribution convenient for portfolio returns?',
    options: [
      'It has fat tails',
      'Linear combinations of jointly normal variables are normal',
      'It is skewed',
      'Its mean is always zero',
    ],
    answer: 1,
    explain: 'Weighted sums stay normal, so portfolio returns inherit normality with mean $w^\\top\\mu$ and variance $w^\\top\\Sigma w$.',
  },
  {
    type: 'mcq',
    prompt: 'A stock’s price is lognormal. Which is true?',
    options: ['The price can be negative', 'Log-price is normally distributed', 'Price returns are symmetric', 'The median equals the mean'],
    answer: 1,
    explain: 'That’s the definition: $\\log S_T$ is normal.',
  },
  {
    type: 'mcq',
    prompt: 'A risk model assumes normal returns. Real returns follow a t-distribution with ν = 3 (same variance). The model’s 99.9% VaR will most likely be:',
    options: ['Too conservative (too large)', 'Too small: it underestimates extreme losses', 'Exactly right', 'Undefined'],
    answer: 1,
    explain: 'At extreme quantiles the t has much more mass; normal-based VaR understates the tail.',
  },
  {
    type: 'mcq',
    prompt: 'Rare events arrive as Poisson with rate 0.5 per year. Probability of at least one in a year?',
    options: ['≈ 39%', '50%', '≈ 61%', '≈ 30%'],
    answer: 0,
    explain: '$1 - e^{-0.5} \\approx 0.393$.',
  },
  {
    type: 'code',
    prompt: 'Compute one-day 99% VaR for a position under (a) a normal model and (b) the empirical 1% quantile of historical returns.',
    lang: 'python',
    lines: [
      'import numpy as np',
      'from statistics import NormalDist',
      '',
      'def var_99(position, returns):',
      '    r = np.asarray(returns)',
      {
        options: [
          '    normal_var = -position * (r.mean() + r.std(ddof=1) * NormalDist().inv_cdf(0.01))',
          '    normal_var = position * r.std(ddof=1) * 0.99',
          '    normal_var = -position * NormalDist().inv_cdf(0.99)',
        ],
        answer: 0,
        explain: 'Loss at the 1% quantile of $\\mathcal{N}(\\hat\\mu, \\hat\\sigma^2)$: $\\hat\\mu + \\hat\\sigma\\,\\Phi^{-1}(0.01)$, negated to report a positive loss.',
      },
      {
        options: ['    hist_var = -position * np.quantile(r, 0.01)', '    hist_var = -position * np.quantile(r, 0.99)', '    hist_var = position * r.min()'],
        answer: 0,
        explain: 'Historical VaR: the empirical 1% quantile of returns (left tail).',
      },
      '    return normal_var, hist_var',
    ],
    harness: `rng = np.random.default_rng(0)
fat = rng.standard_t(3, 100_000) / np.sqrt(3) * 0.01
nv, hv = var_99(1_000_000, fat)
print(f"normal VaR {nv:,.0f}   historical VaR {hv:,.0f}")
assert 22_000 < nv < 25_000 and hv > nv * 0.9
nv2, hv2 = var_99(1_000_000, rng.normal(0, 0.01, 100_000))
assert abs(nv2 - hv2) / nv2 < 0.05
print("✓ all tests passed")`,
    explain: 'For fat-tailed data the two estimates diverge more and more as you go further into the tail (try 99.9%).',
  },
];

export default quiz;
