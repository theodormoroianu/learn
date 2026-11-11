import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { MeanMedianWidget } from '../../../widgets/stats/Describe';

export default function Lesson() {
  return (
    <>
      <p>
        Statistics starts with a simple problem: you have a pile of numbers — daily returns, trade sizes, latencies — and
        you want to describe them with a few numbers that don’t lie. The two most important questions are{' '}
        <strong>“where is the middle?”</strong> and <strong>“how spread out is it?”</strong>.
      </p>

      <h2>Measures of centre</h2>
      <p>
        For observations <M>{'x_1, \\dots, x_n'}</M>, the <strong>(arithmetic) mean</strong> is
      </p>
      <MB>{'\\bar{x} = \\frac{1}{n}\\sum_{i=1}^{n} x_i'}</MB>
      <p>
        The <strong>median</strong> is the middle value once the data is sorted (the average of the two middle values if{' '}
        <M>n</M> is even). The <strong>mode</strong> is the most frequent value — mostly useful for categorical or
        discrete data.
      </p>
      <p>
        The mean is the “balance point” of the data: it minimises the sum of <em>squared</em> distances{' '}
        <M>{'\\sum (x_i - c)^2'}</M>. The median minimises the sum of <em>absolute</em> distances{' '}
        <M>{'\\sum |x_i - c|'}</M>.
        <Help title="Why the mean minimises squared error and the median absolute error">
          <p>
            Take <M>{'f(c) = \\sum_i (x_i - c)^2'}</M>. Its derivative is <M>{'-2\\sum_i (x_i - c)'}</M>, which is zero
            exactly when <M>{'c = \\frac{1}{n}\\sum x_i'}</M>: the mean.
          </p>
          <p>
            For <M>{'g(c) = \\sum_i |x_i - c|'}</M>, moving <M>c</M> slightly to the right decreases the distance to every
            point above <M>c</M> and increases it for every point below. The total only stops improving when there are as
            many points above as below: the median.
          </p>
          <p>
            This is why squared-error methods (least squares regression, variance) are sensitive to outliers — a point
            far away contributes its distance <em>squared</em> — while absolute-error methods (median, quantile
            regression) are robust.
          </p>
        </Help>{' '}
        That difference matters when the data has outliers:
      </p>
      <MeanMedianWidget />
      <Callout kind="info" title="In trading">
        P&amp;L distributions are often dominated by a few large days. A strategy’s <em>mean</em> daily P&amp;L can be
        positive while its <em>median</em> day is a loss (many small losses, a few big wins — like buying options), or
        vice versa (many small wins and rare blow-ups — like selling options). Always look at both.
      </Callout>

      <h2>Measures of spread</h2>
      <p>
        The <strong>variance</strong> is the average squared distance from the mean, and the{' '}
        <strong>standard deviation</strong> is its square root (back in the original units):
      </p>
      <MB>{'s^2 = \\frac{1}{n-1}\\sum_{i=1}^{n} (x_i - \\bar{x})^2, \\qquad s = \\sqrt{s^2}'}</MB>
      <p>
        Why divide by <M>{'n-1'}</M> instead of <M>n</M>?
        <Help title="Bessel's correction: why n − 1?">
          <p>
            If you knew the true mean <M>\mu</M>, then <M>{'\\frac{1}{n}\\sum (x_i-\\mu)^2'}</M> would be an unbiased
            estimate of the variance. But you use the sample mean <M>{'\\bar{x}'}</M>, which is computed from the same
            data and is therefore always <em>closer</em> to the data points than <M>\mu</M> is. (Indeed{' '}
            <M>{'\\bar x'}</M> is the value that minimises the sum of squares.) So the squared deviations from{' '}
            <M>{'\\bar{x}'}</M> are systematically too small.
          </p>
          <p>
            One can show <M>{'\\mathbb{E}\\left[\\sum (x_i - \\bar{x})^2\\right] = (n-1)\\sigma^2'}</M>. Dividing by{' '}
            <M>{'n-1'}</M> makes the estimator unbiased. Intuition: the <M>n</M> deviations{' '}
            <M>{'x_i - \\bar x'}</M> must sum to zero, so only <M>{'n-1'}</M> of them are free — “<M>{'n-1'}</M> degrees of
            freedom”.
          </p>
          <p>
            In code: NumPy’s <code>np.std</code> defaults to <code>ddof=0</code> (divide by <M>n</M>), while pandas and
            Polars default to <code>ddof=1</code>. For large <M>n</M> it barely matters; for 20 observations it is a 2.5%
            difference in the standard deviation.
          </p>
        </Help>
      </p>
      <p>
        Robust alternatives: the <strong>interquartile range</strong> (IQR = <M>{'Q_3 - Q_1'}</M>, the range of the
        middle 50%) and the <strong>median absolute deviation</strong> (MAD).
      </p>

      <h2>Quantiles and percentiles</h2>
      <p>
        The <M>p</M>-quantile is the value below which a fraction <M>p</M> of the data lies. The median is the 0.5
        quantile; <M>{'Q_1'}</M> and <M>{'Q_3'}</M> are the 0.25 and 0.75 quantiles. In risk management, the 1% or 5%
        quantile of the P&amp;L distribution is the <strong>Value-at-Risk</strong> — you’ll meet it again in the last
        chapter.
      </p>

      <h2>Standardising: z-scores</h2>
      <p>To compare values measured on different scales, express them in standard deviations from the mean:</p>
      <MB>{'z_i = \\frac{x_i - \\bar{x}}{s}'}</MB>
      <p>
        A z-score of 2 means “two standard deviations above average”. Z-scores are everywhere in quant work:
        cross-sectional signal normalisation, spread trading (“the spread is 2.5σ wide”), anomaly detection.
      </p>
      <PyRunner
        code={`
          import numpy as np

          rng = np.random.default_rng(1)
          pnl = np.concatenate([rng.normal(1.0, 3.0, 245), [-45.0, -30.0, 25.0]])   # a year with a few big days

          print(f"mean   {pnl.mean():7.2f}    median {np.median(pnl):7.2f}")
          print(f"std    {pnl.std(ddof=1):7.2f}    MAD*1.4826 {1.4826 * np.median(np.abs(pnl - np.median(pnl))):7.2f}")
          q1, q3 = np.percentile(pnl, [25, 75])
          print(f"IQR    {q3 - q1:7.2f}    5% quantile (a VaR-like number) {np.percentile(pnl, 5):7.2f}")

          z = (pnl - pnl.mean()) / pnl.std(ddof=1)
          print("days beyond 3 sigma:", np.sum(np.abs(z) > 3))
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'The data is `1, 2, 3, 4, 100`. What are the mean and the median?',
    options: ['mean 22, median 3', 'mean 3, median 22', 'mean 22, median 4', 'mean 20, median 3'],
    answer: 0,
    explain: 'Mean = 110/5 = 22 (pulled up by 100); median = the middle value, 3.',
  },
  {
    type: 'mcq',
    prompt: 'Which statistics are **robust** to a single extreme outlier?',
    options: ['Mean', 'Median', 'Standard deviation', 'Interquartile range'],
    answer: [1, 3],
    explain: 'Order-based statistics (median, quantiles, IQR, MAD) are robust; mean and standard deviation can be moved arbitrarily far by one point.',
  },
  {
    type: 'mcq',
    prompt: 'Why does the sample variance divide by $n-1$?',
    options: [
      'To make it larger for safety',
      'Deviations are measured from the sample mean, which makes them systematically too small; $n-1$ corrects the bias',
      'Because the first observation is discarded',
      'It is a convention with no reason',
    ],
    answer: 1,
    explain: 'Bessel’s correction makes $s^2$ an unbiased estimator of $\\sigma^2$.',
  },
  {
    type: 'mcq',
    prompt: 'A stock’s return today is +3%. Its mean daily return is 0.1% and its standard deviation 1.5%. What is the z-score?',
    options: ['≈ 2.0', '≈ 1.93', '≈ 3.0', '≈ 0.5'],
    answer: 1,
    explain: '(3 − 0.1) / 1.5 ≈ 1.93.',
  },
  {
    type: 'code',
    prompt: 'Implement a robust z-score using the median and the MAD (scaled by 1.4826 so it matches σ for normal data).',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def robust_z(x):',
      '    x = np.asarray(x, dtype=float)',
      {
        options: ['    med = np.median(x)', '    med = x.mean()', '    med = np.percentile(x, 75)'],
        answer: 0,
        explain: 'A robust centre: the median.',
      },
      {
        options: ['    mad = np.median(np.abs(x - med))', '    mad = np.abs(x - med).mean()', '    mad = x.std()'],
        answer: 0,
        explain: 'Median of absolute deviations from the median.',
      },
      {
        options: ['    return (x - med) / (1.4826 * mad)', '    return (x - med) / mad ** 2', '    return x / (1.4826 * mad)'],
        answer: 0,
        explain: 'Centre, then scale by the σ-consistent MAD.',
      },
    ],
    harness: `z = robust_z([1, 2, 3, 4, 100])
print(z.round(3))
assert abs(z[2]) < 1e-12 and z[-1] > 30
print("✓ all tests passed")`,
  },
];
