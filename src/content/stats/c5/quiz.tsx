import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Two assets each have 20% volatility and correlation −0.5. Volatility of a 50/50 portfolio?',
    options: ['20%', '10%', '0%', '14.1%'],
    answer: 1,
    explain: '$\\sigma_p^2 = 0.25(0.04) + 0.25(0.04) + 2(0.25)(-0.5)(0.04) = 0.01$, so σ = 10%.',
  },
  {
    type: 'mcq',
    prompt: 'Which statement is true?',
    options: ['Zero correlation implies independence', 'Independence implies zero correlation', 'Correlation implies causation', 'Correlation is unaffected by outliers'],
    answer: 1,
    explain: 'Independence ⇒ zero covariance; the converse fails (e.g. $y = x^2$).',
  },
  {
    type: 'mcq',
    prompt: 'In the regression $r_s = \\alpha + \\beta r_m + \\varepsilon$, what does $\\operatorname{Var}(\\varepsilon)$ represent?',
    options: ['Market risk', 'Idiosyncratic (diversifiable) risk', 'Alpha', 'Total risk'],
    answer: 1,
    explain: 'The part of the stock’s variance not explained by the market.',
  },
  {
    type: 'mcq',
    prompt: 'You fit a 30-feature model on 3 years of daily data; in-sample R² = 15%, out-of-sample R² = −2%. What happened?',
    options: ['The model is great', 'Overfitting: it learned noise specific to the training period', 'The test data is wrong', 'R² can’t be negative'],
    answer: 1,
    explain: 'Negative out-of-sample R² means the model predicts worse than the historical mean.',
  },
  {
    type: 'mcq',
    prompt: 'The OLS slope of y on x equals:',
    options: ['$r_{xy}$', '$r_{xy}\\, s_y / s_x$', '$s_y / s_x$', '$s_{xy}$'],
    answer: 1,
    explain: '$\\hat\\beta = s_{xy}/s_x^2 = r\\, s_y/s_x$.',
  },
  {
    type: 'mcq',
    prompt: 'What is the right way to validate a return-prediction model?',
    options: ['Random K-fold cross-validation with shuffled days', 'Walk-forward: train on the past, test on later data', 'Evaluate on the training data', 'Maximise in-sample R²'],
    answer: 1,
    explain: 'Shuffling leaks future information into training through autocorrelation and overlapping features.',
  },
  {
    type: 'code',
    prompt: 'Compute a rolling 60-day beta of a stock against the market with NumPy (cov/var over a sliding window).',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def rolling_beta(stock, mkt, window=60):',
      '    s, m = np.asarray(stock, float), np.asarray(mkt, float)',
      '    out = np.full(len(s), np.nan)',
      {
        options: ['    for t in range(window, len(s) + 1):', '    for t in range(len(s)):', '    for t in range(window):'],
        answer: 0,
        explain: 'The first full window ends at index window − 1 (slice end t = window).',
      },
      '        ss, mm = s[t - window:t], m[t - window:t]',
      {
        options: [
          '        out[t - 1] = np.cov(mm, ss)[0, 1] / mm.var(ddof=1)',
          '        out[t - 1] = np.corrcoef(mm, ss)[0, 1]',
          '        out[t] = np.cov(mm, ss)[0, 1] / mm.var(ddof=1)',
        ],
        answer: 0,
        explain: 'The beta of the window ending at t − 1 is stored at t − 1 (no look-ahead, no off-by-one past the array end).',
      },
      '    return out',
    ],
    harness: `rng = np.random.default_rng(3)
m = rng.normal(0, 0.01, 300)
s = np.concatenate([0.5 * m[:150], 1.5 * m[150:]]) + rng.normal(0, 0.002, 300)
b = rolling_beta(s, m)
print(np.round(b[[59, 149, 299]], 2))
assert np.isnan(b[58]) and abs(b[149] - 0.5) < 0.1 and abs(b[299] - 1.5) < 0.1
print("✓ all tests passed")`,
  },
];

export default quiz;
