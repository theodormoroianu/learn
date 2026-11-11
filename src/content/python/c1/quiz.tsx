import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What does `dict(zip(["a", "b"], [1, 2]))` produce?',
    options: ['`{"a": 1, "b": 2}`', '`[("a", 1), ("b", 2)]`', '`{"a": "b", 1: 2}`', 'An error'],
    answer: 0,
    explain: '`zip` pairs elements; `dict` turns pairs into key/value entries.',
  },
  {
    type: 'mcq',
    prompt: 'A generator expression is consumed once by `sum(g)`. What does a second `sum(g)` return?',
    options: ['The same total', '0 — the generator is exhausted', 'An error', 'None'],
    answer: 1,
    explain: 'Generators are single-pass iterators.',
  },
  {
    type: 'mcq',
    prompt: '`a = np.zeros((1000, 1000))`; `b = a.T`. How much extra memory does `b` use?',
    options: ['~8 MB (a full copy)', 'Almost none — it is a view with swapped strides', '~4 MB', 'Depends on the dtype'],
    answer: 1,
    explain: 'Transpose only swaps shape and strides metadata.',
  },
  {
    type: 'mcq',
    prompt: 'Which shapes are compatible for broadcasting with `(8, 1, 6)`?',
    options: ['`(7, 1)`', '`(6,)`', '`(8, 2)`', '`(1, 5, 6)`'],
    answer: [0, 1, 3],
    explain: 'Pad on the left and compare from the right. (7,1)→(1,7,1) ✓ → (8,7,6). (6,)→(1,1,6) ✓. (1,5,6) ✓ → (8,5,6). (8,2)→(1,8,2): last dims 6 vs 2 ✗.',
  },
  {
    type: 'mcq',
    prompt: 'Which statement about missing values is correct?',
    options: [
      'NumPy integer arrays can store NaN',
      'NaN propagates through `np.mean`; `np.nanmean` ignores it',
      'Polars can only represent missing values in float columns',
      '`None` in a NumPy float array becomes 0',
    ],
    answer: 1,
    explain: 'NaN is a float value; integer arrays have no NaN. Polars uses a validity bitmap so every dtype supports null.',
  },
  {
    type: 'code',
    prompt: 'Compute the maximum drawdown of a price array: the worst percentage drop from a running peak.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def max_drawdown(prices):',
      '    prices = np.asarray(prices, dtype=float)',
      {
        options: ['    peak = np.maximum.accumulate(prices)', '    peak = prices.max()', '    peak = np.cumsum(prices)'],
        answer: 0,
        explain: 'The running maximum up to each point. Using the global max would measure from a peak that may lie in the future.',
      },
      {
        options: ['    dd = prices / peak - 1', '    dd = peak / prices - 1', '    dd = prices - peak'],
        answer: 0,
        explain: 'Drawdown in percent relative to the running peak (≤ 0).',
      },
      {
        options: ['    return dd.min()', '    return dd.max()', '    return dd[-1]'],
        answer: 0,
        explain: 'The most negative value is the maximum drawdown.',
      },
    ],
    harness: `p = [100, 120, 90, 95, 130, 104]
md = max_drawdown(p)
print(round(md, 4))
assert abs(md - (-0.25)) < 1e-12, "expected -25% (120 -> 90)"
print("✓ all tests passed")`,
    explain: '`np.maximum.accumulate` is a ufunc “accumulate”: a vectorised running max.',
  },
  {
    type: 'code',
    prompt: 'Compute an equally weighted portfolio’s daily returns from a `(days, assets)` returns matrix, then its annualised Sharpe ratio (mean/std × √252).',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def portfolio_sharpe(R):',
      '    n_assets = R.shape[1]',
      {
        options: ['    w = np.full(n_assets, 1 / n_assets)', '    w = np.ones(R.shape[0])', '    w = 1 / n_assets'],
        answer: 0,
        explain: 'One weight per asset (column).',
      },
      {
        options: ['    port = R @ w', '    port = R * w', '    port = w @ R'],
        answer: 0,
        explain: '(days, assets) @ (assets,) → (days,): one portfolio return per day. `R * w` keeps the 2-D shape; `w @ R` has mismatched dimensions.',
      },
      {
        options: ['    return port.mean() / port.std(ddof=1) * np.sqrt(252)', '    return port.mean() / port.std(ddof=1) * 252', '    return port.sum() / port.std()'],
        answer: 0,
        explain: 'Mean scales with time, std with √time, so the ratio scales with √252.',
      },
    ],
    harness: `rng = np.random.default_rng(0)
R = rng.normal(0.0005, 0.01, size=(500, 4))
s = portfolio_sharpe(R)
print(round(s, 3))
port = R.mean(axis=1)
assert abs(s - port.mean() / port.std(ddof=1) * np.sqrt(252)) < 1e-9
print("✓ all tests passed")`,
  },
];

export default quiz;
