import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { HistogramWidget } from '../../../widgets/stats/Describe';

export default function Lesson() {
  return (
    <>
      <p>
        Two datasets can share the same mean and standard deviation and still look completely different. The{' '}
        <strong>shape</strong> of a distribution — symmetric or lopsided, one peak or two, thin or fat tails — often
        matters more than its centre, especially for risk.
      </p>

      <h2>Histograms</h2>
      <p>
        A histogram is the first thing to plot for any numeric variable. Explore how the shape, the sample size and the
        number of bins change what you see:
      </p>
      <HistogramWidget />
      <p>
        With small samples the histogram is noisy — it takes thousands of observations to see the tails clearly. That
        is a recurring theme: the rarer the event you care about, the more data you need to estimate its frequency.
      </p>

      <h2>Skewness</h2>
      <p>The third standardised moment measures asymmetry:</p>
      <MB>{'\\text{skew} = \\frac{1}{n}\\sum_{i=1}^n \\left(\\frac{x_i - \\bar x}{s}\\right)^3'}</MB>
      <ul>
        <li>
          <strong>Positive skew</strong> (right tail): mean &gt; median. Examples: incomes, trade sizes, option-buying
          P&amp;L, individual stock returns over long horizons.
        </li>
        <li>
          <strong>Negative skew</strong> (left tail): mean &lt; median. Examples: equity index returns (crashes are
          sharper than rallies), short-volatility strategies, carry trades.
        </li>
      </ul>
      <Callout kind="warn" title="Negative skew hides risk">
        A negatively skewed strategy earns small, steady profits most of the time and occasionally suffers a large
        loss. Its track record looks great — until it doesn’t. A short sample may contain none of the rare losses, so
        the sample mean overstates its true performance. (“Picking up pennies in front of a steamroller.”)
      </Callout>

      <h2>Kurtosis and fat tails</h2>
      <p>The fourth standardised moment measures how much probability sits in the tails:</p>
      <MB>{'\\text{excess kurtosis} = \\frac{1}{n}\\sum_{i=1}^n \\left(\\frac{x_i - \\bar x}{s}\\right)^4 - 3'}</MB>
      <p>
        The normal distribution has excess kurtosis 0. Daily stock returns typically show excess kurtosis between 3 and
        20: moves of 5 standard deviations or more happen several times a decade, where a normal model predicts them
        once in thousands of years.
        <Help title="How bad is the normal model for tail events?">
          <p>Under a normal distribution, the probability of a daily move beyond k standard deviations is:</p>
          <table>
            <thead>
              <tr>
                <th>k</th>
                <th>P(|Z| &gt; k)</th>
                <th>expected once every</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>2</td>
                <td>4.6%</td>
                <td>~1 month</td>
              </tr>
              <tr>
                <td>3</td>
                <td>0.27%</td>
                <td>~1.5 years</td>
              </tr>
              <tr>
                <td>4</td>
                <td>0.0063%</td>
                <td>~63 years</td>
              </tr>
              <tr>
                <td>5</td>
                <td>5.7 × 10⁻⁷</td>
                <td>~7,000 years</td>
              </tr>
              <tr>
                <td>20</td>
                <td>~10⁻⁸⁸</td>
                <td>never, ever</td>
              </tr>
            </tbody>
          </table>
          <p>
            The S&amp;P 500 fell about 20 standard deviations (of typical daily volatility) on 19 October 1987. Real
            markets produce 4–5σ days every few years. Models that assume normality systematically underestimate the
            probability of large losses.
          </p>
        </Help>
      </p>
      <Callout kind="tip" title="Sample kurtosis is itself noisy">
        Higher moments are dominated by the few most extreme points, so estimates of skewness and especially kurtosis
        are very unstable. Resample the fat-tailed distribution in the widget a few times and watch the kurtosis jump
        around.
      </Callout>

      <h2>Box plots and the five-number summary</h2>
      <p>
        A compact summary that is robust to outliers: minimum, <M>{'Q_1'}</M>, median, <M>{'Q_3'}</M>, maximum. Box
        plots draw exactly that, flagging points beyond <M>{'1.5 \\times \\text{IQR}'}</M> from the box as outliers.
      </p>
      <PyRunner
        code={`
          import numpy as np

          rng = np.random.default_rng(0)
          samples = {
              "normal": rng.normal(0, 1, 100_000),
              "t (df=3)": rng.standard_t(3, 100_000) / np.sqrt(3),      # scaled to unit variance
              "lognormal": rng.lognormal(0, 0.6, 100_000),
          }

          def moments(x):
              z = (x - x.mean()) / x.std()
              return (z ** 3).mean(), (z ** 4).mean() - 3

          for name, x in samples.items():
              sk, ku = moments(x)
              tail = np.mean(np.abs((x - x.mean()) / x.std()) > 4)
              print(f"{name:10s} skew {sk:6.2f}   excess kurtosis {ku:7.2f}   P(|z|>4) = {tail:.5f}")
          print("normal theory P(|z|>4) = 0.00006")
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A distribution has mean 5 and median 2. It is most likely:',
    options: ['Symmetric', 'Right-skewed (long right tail)', 'Left-skewed (long left tail)', 'Bimodal'],
    answer: 1,
    explain: 'The long right tail pulls the mean above the median.',
  },
  {
    type: 'mcq',
    prompt: 'What does a large positive excess kurtosis tell you about daily returns?',
    options: ['Returns are always positive', 'Extreme moves happen much more often than a normal distribution predicts', 'The distribution is skewed', 'Volatility is low'],
    answer: 1,
    explain: 'Excess kurtosis measures tail heaviness relative to the normal.',
  },
  {
    type: 'mcq',
    prompt: 'A strategy that sells out-of-the-money options typically has which return profile?',
    options: ['Positive skew', 'Negative skew: frequent small gains, rare large losses', 'Zero skew', 'Uniform returns'],
    answer: 1,
    explain: 'It collects premiums most days and occasionally pays out a large amount.',
  },
  {
    type: 'mcq',
    prompt: 'You estimate kurtosis from 60 daily returns. How much should you trust it?',
    options: ['Completely', 'Very little — higher moments are dominated by a few extreme points and are very noisy', 'It is exact for 60 points', 'Only if the mean is zero'],
    answer: 1,
    explain: 'Kurtosis estimates converge slowly and may not exist at all for very fat-tailed data.',
  },
  {
    type: 'code',
    prompt: 'Flag outliers with the box-plot rule: values below $Q_1 - 1.5\\,IQR$ or above $Q_3 + 1.5\\,IQR$.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def iqr_outliers(x):',
      '    x = np.asarray(x, dtype=float)',
      {
        options: ['    q1, q3 = np.percentile(x, [25, 75])', '    q1, q3 = x.min(), x.max()', '    q1, q3 = np.percentile(x, [5, 95])'],
        answer: 0,
        explain: 'The quartiles define the box.',
      },
      '    iqr = q3 - q1',
      {
        options: ['    return (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)', '    return (x < q1 - 1.5 * iqr) & (x > q3 + 1.5 * iqr)', '    return np.abs(x - x.mean()) > 1.5 * iqr'],
        answer: 0,
        explain: 'A point is an outlier if it is beyond either fence — use `|` (or), not `&` (which can never be true).',
      },
    ],
    harness: `flags = iqr_outliers([1, 2, 3, 4, 5, 6, 7, 8, 50, -40])
print(flags)
assert flags.tolist() == [False] * 8 + [True, True]
print("✓ all tests passed")`,
  },
];
