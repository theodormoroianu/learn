import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { CorrelationWidget } from '../../../widgets/stats/Regression';

export default function Lesson() {
  return (
    <>
      <p>
        Most questions in finance are about relationships: does this signal predict returns? How much does my portfolio
        move with the market? Do these two assets diversify each other? Covariance and correlation are the first tools
        — and among the most misused.
      </p>

      <h2>Covariance and correlation</h2>
      <p>The sample covariance measures whether two variables move together:</p>
      <MB>{'s_{xy} = \\frac{1}{n-1}\\sum_{i=1}^n (x_i - \\bar x)(y_i - \\bar y)'}</MB>
      <p>
        Its units are awkward (units of x × units of y), so we normalise by the standard deviations to get the{' '}
        <strong>Pearson correlation</strong>:
      </p>
      <MB>{'r_{xy} = \\frac{s_{xy}}{s_x\\, s_y} \\in [-1, 1]'}</MB>
      <p>
        <M>{'r = \\pm 1'}</M> means the points lie exactly on a line; <M>{'r = 0'}</M> means no <em>linear</em>{' '}
        association. <M>{'r^2'}</M> is the fraction of the variance of y explained by a linear function of x.
      </p>
      <CorrelationWidget />

      <h2>The many ways correlation misleads</h2>
      <ul>
        <li>
          <strong>Nonlinearity</strong>: <M>{'y = x^2'}</M> has zero correlation with <M>x</M> (for symmetric x) but is
          perfectly dependent on it. Zero correlation ≠ independence.
        </li>
        <li>
          <strong>Outliers</strong>: one extreme point can create or destroy a correlation. Use Spearman (rank)
          correlation as a robustness check.
        </li>
        <li>
          <strong>Confounders / regimes</strong>: two assets can look correlated because both respond to a common driver
          (rates, risk-on/risk-off), not to each other.
        </li>
        <li>
          <strong>Spurious correlation of trending series</strong>: two independent random walks routinely show
          correlations of ±0.5 or more in their <em>levels</em>. Always correlate <strong>returns</strong> (changes), not
          prices.
          <Help title="Why price levels give spurious correlations">
            <p>
              A random walk wanders far from its starting point and has a long memory: today’s level is yesterday’s level
              plus noise. Two independent walks each drift in some direction over the sample, and two drifting series
              look correlated (both up, or one up one down), even though their increments are independent.
            </p>
            <p>
              The sample correlation of two independent random walks does <em>not</em> converge to 0 as the sample grows;
              its distribution stays wide. This is the “spurious regression” problem (Granger &amp; Newbold, 1974). The
              cure is to work with returns — or, if you believe two prices are tied together in the long run, to test
              for <strong>cointegration</strong> (last chapter).
            </p>
          </Help>
        </li>
        <li>
          <strong>Instability</strong>: correlations change over time and tend to rise towards 1 in crises — exactly when
          diversification is needed most.
        </li>
        <li>
          <strong>Correlation ≠ causation</strong>: even a robust, stable correlation doesn’t tell you which way the
          influence runs, or whether a third factor drives both.
        </li>
      </ul>

      <h2>Correlation matrices</h2>
      <p>
        For many assets, the correlation matrix summarises all pairwise relationships. It must be symmetric and positive
        semi-definite; estimated from short samples with many assets it is very noisy (with N assets and T observations,
        you estimate N(N−1)/2 numbers from N·T data points). Shrinkage estimators (Ledoit–Wolf) and factor models are the
        standard fixes.
      </p>
      <PyRunner
        code={`
          import numpy as np

          rng = np.random.default_rng(11)
          T = 1000

          # Two INDEPENDENT random walks: correlation of levels vs returns
          level_corrs, ret_corrs = [], []
          for _ in range(500):
              a, b = rng.normal(size=(2, T))
              level_corrs.append(np.corrcoef(a.cumsum(), b.cumsum())[0, 1])
              ret_corrs.append(np.corrcoef(a, b)[0, 1])
          level_corrs, ret_corrs = np.abs(level_corrs), np.abs(ret_corrs)
          print(f"|corr| of price LEVELS : median {np.median(level_corrs):.2f}, 90th pct {np.percentile(level_corrs, 90):.2f}")
          print(f"|corr| of RETURNS      : median {np.median(ret_corrs):.2f}, 90th pct {np.percentile(ret_corrs, 90):.2f}")

          # Correlations rise in a crisis: a common shock hits everyone
          calm = rng.normal(0, 0.01, (500, 5)) + rng.normal(0, 0.005, (500, 1))
          crisis = rng.normal(0, 0.01, (60, 5)) + rng.normal(0, 0.03, (60, 1))
          avg_corr = lambda X: np.corrcoef(X, rowvar=False)[np.triu_indices(5, 1)].mean()
          print(f"average pairwise correlation: calm {avg_corr(calm):.2f}, crisis {avg_corr(crisis):.2f}")
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'x is symmetric around 0 and y = x². What is the correlation between x and y?',
    options: ['1', '≈ 0', '−1', '0.5'],
    answer: 1,
    explain: 'The relationship is perfectly deterministic but not linear; positive and negative x cancel out.',
  },
  {
    type: 'mcq',
    prompt: 'Why should you compute correlations on returns rather than prices?',
    options: [
      'Prices are too large',
      'Trending price levels produce large spurious correlations even for independent assets',
      'Returns are always normal',
      'It doesn’t matter',
    ],
    answer: 1,
    explain: 'Random-walk levels have a wide distribution of sample correlations that doesn’t shrink with more data.',
  },
  {
    type: 'mcq',
    prompt: 'What does $r^2 = 0.25$ between a signal and next-day returns mean?',
    options: ['The signal is right 25% of the time', 'A linear function of the signal explains 25% of the variance of returns', 'Returns are 25% of the signal', 'The correlation is 0.0625'],
    answer: 1,
    explain: '(In practice daily r² values of 0.0004 — r = 0.02 — can already be valuable!)',
  },
  {
    type: 'mcq',
    prompt: 'Which are reasons a historical correlation of 0.2 between two assets may underestimate risk?',
    options: ['Correlations tend to rise in crises', 'A few outliers may have pulled the estimate down', 'Correlation is always biased upward', 'The relationship may be nonlinear in the tails'],
    answer: [0, 1, 3],
    explain: 'Tail dependence and regime shifts are classic failures of a single correlation number.',
  },
  {
    type: 'code',
    prompt: 'Implement Pearson correlation from scratch, then Spearman as Pearson of the ranks.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def pearson(x, y):',
      '    x, y = np.asarray(x, float), np.asarray(y, float)',
      {
        options: ['    dx, dy = x - x.mean(), y - y.mean()', '    dx, dy = x / x.std(), y / y.std()', '    dx, dy = x - y, y - x'],
        answer: 0,
        explain: 'Centre both variables.',
      },
      {
        options: ['    return (dx * dy).sum() / np.sqrt((dx**2).sum() * (dy**2).sum())', '    return (dx * dy).mean()', '    return (dx * dy).sum() / len(x)'],
        answer: 0,
        explain: 'Covariance normalised by both standard deviations (the n − 1 factors cancel). The other options are covariances, not correlations.',
      },
      '',
      'def spearman(x, y):',
      {
        options: [
          '    rank = lambda a: np.argsort(np.argsort(a))',
          '    rank = lambda a: np.argsort(a)',
          '    rank = lambda a: np.sort(a)',
        ],
        answer: 0,
        explain: '`argsort` gives the order of indices; applying it twice gives each element’s rank (ties ignored here).',
      },
      '    return pearson(rank(x), rank(y))',
    ],
    harness: `rng = np.random.default_rng(0)
x = rng.normal(size=500); y = 0.6 * x + 0.8 * rng.normal(size=500)
assert abs(pearson(x, y) - np.corrcoef(x, y)[0, 1]) < 1e-12
z = np.exp(3 * x)               # monotonic but very nonlinear
print(round(pearson(x, z), 3), round(spearman(x, z), 3))
assert spearman(x, z) > 0.999 and pearson(x, z) < 0.8
print("✓ all tests passed")`,
  },
];
