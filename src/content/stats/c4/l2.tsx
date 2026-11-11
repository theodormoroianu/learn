import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { CIWidget } from '../../../widgets/stats/Inference';

export default function Lesson() {
  return (
    <>
      <p>
        An estimate without an error bar is just a number. This lesson shows how to quantify the uncertainty of an
        estimate — with formulas when they exist, and with the bootstrap when they don’t.
      </p>

      <h2>Estimators and their sampling distribution</h2>
      <p>
        An <strong>estimator</strong> is a recipe that turns data into a guess of an unknown quantity: the sample mean{' '}
        <M>{'\\bar x'}</M> estimates <M>\mu</M>, the sample standard deviation <M>s</M> estimates <M>\sigma</M>, the
        sample Sharpe ratio estimates the true Sharpe. Because the data is random, so is the estimate. Its distribution
        over hypothetical repeated samples is the <strong>sampling distribution</strong>, and its standard deviation is
        the <strong>standard error</strong> (SE).
      </p>
      <p>Two properties we want:</p>
      <ul>
        <li>
          <strong>Unbiased</strong>: on average it hits the target, <M>{'\\mathbb{E}[\\hat\\theta] = \\theta'}</M>.
        </li>
        <li>
          <strong>Low variance</strong>: it doesn’t jump around much from sample to sample. Mean squared error = bias² +
          variance, and a little bias can be worth a large reduction in variance (shrinkage).
        </li>
      </ul>

      <h2>Confidence intervals</h2>
      <p>For a mean, the CLT gives an approximate 95% confidence interval</p>
      <MB>{'\\bar x \\;\\pm\\; t_{n-1,\\,0.975} \\cdot \\frac{s}{\\sqrt{n}} \\qquad (t_{n-1,\\,0.975} \\approx 1.96 \\text{ for large } n)'}</MB>
      <p>
        The interpretation is subtle: the <em>procedure</em> captures the true value in 95% of repeated samples. It is not
        “a 95% probability that <M>\mu</M> is in this particular interval” — <M>\mu</M> is fixed; the interval is what’s
        random.
        <Help title="Confidence intervals vs. Bayesian credible intervals">
          <p>
            In frequentist statistics, the parameter is a fixed unknown number, so probability statements are about the
            data-generating procedure. A 95% CI is an interval-producing rule with 95% coverage.
          </p>
          <p>
            A Bayesian puts a prior distribution on the parameter and computes the posterior given the data; a 95%{' '}
            <em>credible</em> interval then really does contain the parameter with 95% posterior probability. With
            vague priors and lots of data the two intervals are often numerically similar, but they answer different
            questions.
          </p>
          <p>
            Why the t-distribution? Because we estimate σ by s. The ratio <M>{'(\\bar x - \\mu)/(s/\\sqrt n)'}</M> follows
            a Student-t with <M>{'n-1'}</M> degrees of freedom (for normal data), whose fatter tails widen small-sample
            intervals: 2.26 instead of 1.96 for n = 10.
          </p>
        </Help>
      </p>
      <CIWidget />

      <h2>The standard error of a Sharpe ratio</h2>
      <p>
        The (annualised) Sharpe ratio <M>{'\\widehat{SR} = \\sqrt{252}\\,\\bar r / s'}</M> is an estimate too. For i.i.d.
        normal returns over <M>T</M> years, Lo (2002) gives
      </p>
      <MB>{'\\operatorname{SE}(\\widehat{SR}) \\approx \\sqrt{\\frac{1 + \\tfrac{1}{2}SR^2}{T}}'}</MB>
      <p>
        With 3 years of data, a measured Sharpe of 1.0 has a standard error of about 0.7: the 95% interval runs from
        roughly −0.4 to 2.4. Track records are far less informative than they look. (Fat tails and autocorrelation make
        the error larger still.)
      </p>

      <h2>The bootstrap</h2>
      <p>
        For many statistics — medians, Sharpe ratios of non-normal returns, maximum drawdowns, correlations — there is no
        simple SE formula. The <strong>bootstrap</strong> estimates the sampling distribution by resampling your own
        data with replacement:
      </p>
      <ol>
        <li>
          Draw <M>n</M> observations from your sample, with replacement.
        </li>
        <li>Compute the statistic on that resample.</li>
        <li>Repeat thousands of times. The spread of the results approximates the sampling distribution.</li>
      </ol>
      <Callout kind="warn" title="Time series need a block bootstrap">
        Resampling individual days destroys autocorrelation and volatility clustering. For returns, resample contiguous{' '}
        <em>blocks</em> (e.g. 20 days) — the block bootstrap — so the dependence structure within blocks survives.
      </Callout>
      <PyRunner
        code={`
          import numpy as np

          rng = np.random.default_rng(42)
          T = 3 * 252
          rets = rng.standard_t(4, T) / np.sqrt(2) * 0.01 + 0.0004       # fat-tailed, true Sharpe ~ 0.64

          def sharpe(r):
              return r.mean() / r.std(ddof=1) * np.sqrt(252)

          sr = sharpe(rets)
          se_formula = np.sqrt((1 + 0.5 * sr**2) / 3)

          # i.i.d. bootstrap
          boot = np.array([sharpe(rng.choice(rets, T, replace=True)) for _ in range(2000)])

          # block bootstrap (20-day blocks)
          B = 20
          starts = np.arange(T - B)
          def block_resample():
              idx = np.concatenate([np.arange(s, s + B) for s in rng.choice(starts, T // B)])
              return rets[idx]
          boot_block = np.array([sharpe(block_resample()) for _ in range(2000)])

          print(f"sample Sharpe {sr:.2f}")
          print(f"SE formula {se_formula:.2f}   bootstrap SE {boot.std():.2f}   block-bootstrap SE {boot_block.std():.2f}")
          print("95% bootstrap CI:", np.percentile(boot, [2.5, 97.5]).round(2))
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A 95% confidence interval for the mean daily return is [0.01%, 0.09%]. Which interpretation is correct?',
    options: [
      'There is a 95% probability that the true mean lies in this interval',
      'The procedure that produced it captures the true mean in 95% of repeated samples',
      '95% of daily returns lie in this interval',
      'The sample mean is within this interval 95% of the time',
    ],
    answer: 1,
    explain: 'Frequentist CIs are statements about the procedure. (Option 3 confuses a CI for the mean with the spread of the data.)',
  },
  {
    type: 'mcq',
    prompt: 'Why use a t critical value instead of 1.96 for small samples?',
    options: ['The data is t-distributed', 'Estimating σ by s adds uncertainty; the t-distribution’s fatter tails account for it', 'It makes intervals narrower', 'It corrects for skewness'],
    answer: 1,
    explain: 'With n − 1 = 9 degrees of freedom the 97.5% t quantile is 2.26.',
  },
  {
    type: 'mcq',
    prompt: 'A strategy shows a Sharpe of 1.5 over 1 year of daily data. Roughly what is the standard error?',
    options: ['≈ 0.05', '≈ 0.3', '≈ 1.5', '≈ 5'],
    answer: 2,
    explain: '$\\sqrt{(1 + 0.5 \\cdot 1.5^2)/1} \\approx 1.46$: the uncertainty is as large as the estimate itself — one year proves almost nothing.',
  },
  {
    type: 'mcq',
    prompt: 'Why use a block bootstrap for daily return series?',
    options: ['It is faster', 'It preserves short-range dependence like volatility clustering that the i.i.d. bootstrap destroys', 'It removes outliers', 'It makes returns normal'],
    answer: 1,
    explain: 'Resampling contiguous blocks keeps the dependence structure within each block.',
  },
  {
    type: 'code',
    prompt: 'Implement a percentile bootstrap confidence interval for the median.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def bootstrap_ci_median(x, level=0.95, reps=5000, seed=0):',
      '    rng = np.random.default_rng(seed)',
      '    x = np.asarray(x)',
      {
        options: [
          '    stats = [np.median(rng.choice(x, size=len(x), replace=True)) for _ in range(reps)]',
          '    stats = [np.median(rng.choice(x, size=len(x), replace=False)) for _ in range(reps)]',
          '    stats = [np.median(x) for _ in range(reps)]',
        ],
        answer: 0,
        explain: 'Resample with replacement, same size as the data. Without replacement you’d just get a permutation of the same data — the same median every time.',
      },
      {
        options: [
          '    lo, hi = np.percentile(stats, [100 * (1 - level) / 2, 100 * (1 + level) / 2])',
          '    lo, hi = np.percentile(stats, [5, 95])',
          '    lo, hi = min(stats), max(stats)',
        ],
        answer: 0,
        explain: 'For a 95% interval take the 2.5% and 97.5% percentiles of the bootstrap distribution.',
      },
      '    return lo, hi',
    ],
    harness: `rng = np.random.default_rng(1)
data = rng.normal(10, 2, 400)
lo, hi = bootstrap_ci_median(data)
print(round(lo, 3), round(hi, 3))
assert lo < np.median(data) < hi and 0.2 < hi - lo < 0.8
print("✓ all tests passed")`,
  },
];
