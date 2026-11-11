import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { CLTWidget } from '../../../widgets/stats/Inference';

export default function Lesson() {
  return (
    <>
      <p>
        Statistics is possible because averages are much better behaved than individual observations. Two theorems make
        this precise: the <strong>law of large numbers</strong> says averages converge to the expected value; the{' '}
        <strong>central limit theorem</strong> says how they fluctuate around it on the way there.
      </p>

      <h2>The law of large numbers (LLN)</h2>
      <p>
        If <M>{'X_1, X_2, \\dots'}</M> are independent with the same distribution and mean <M>\mu</M>, the sample mean
        converges to <M>\mu</M>:
      </p>
      <MB>{'\\bar X_n = \\frac{1}{n}\\sum_{i=1}^n X_i \\;\\xrightarrow{n \\to \\infty}\\; \\mu'}</MB>
      <p>
        This is why casinos always win in the long run, why insurance works, and why a strategy with a small genuine
        edge, applied over many independent bets, makes money. It says nothing about <em>how long</em> the long run
        is — that’s the CLT’s job.
      </p>

      <h2>The central limit theorem (CLT)</h2>
      <p>
        If the <M>{'X_i'}</M> are independent and identically distributed with mean <M>\mu</M> and finite variance{' '}
        <M>{'\\sigma^2'}</M>, then for large <M>n</M>
      </p>
      <MB>{'\\bar X_n \\;\\approx\\; \\mathcal{N}\\!\\left(\\mu,\\; \\frac{\\sigma^2}{n}\\right) \\qquad\\text{equivalently}\\qquad \\frac{\\bar X_n - \\mu}{\\sigma/\\sqrt{n}} \\;\\xrightarrow{d}\\; \\mathcal{N}(0, 1)'}</MB>
      <p>
        whatever the shape of the original distribution. The quantity <M>{'\\sigma/\\sqrt{n}'}</M> is the{' '}
        <strong>standard error</strong> of the mean.
      </p>
      <CLTWidget />
      <Callout kind="info" title="The √n law">
        Uncertainty shrinks like <M>{'1/\\sqrt{n}'}</M>, not <M>{'1/n'}</M>. Ten times more precision costs a hundred
        times more data. For trading: daily returns have a volatility around 1% and a mean around 0.05%; to estimate the
        mean to ±0.05% (one standard error) you need <M>{'(1/0.05)^2 = 400'}</M> days, and to make it statistically
        clearly positive, several times that.
      </Callout>

      <h2>When the CLT fails or converges slowly</h2>
      <ul>
        <li>
          <strong>Infinite variance</strong>: for very fat tails (Student-t with <M>{'\\nu \\le 2'}</M>, Cauchy) the
          average never settles down. Averages of Cauchy variables are Cauchy, at any <M>n</M>.
        </li>
        <li>
          <strong>Strong skewness</strong>: convergence is slower. Try the exponential source in the widget with small
          <M>n</M> — the averages are still visibly skewed at <M>n = 5</M>.
        </li>
        <li>
          <strong>Dependence</strong>: if observations are positively autocorrelated (trending returns, overlapping
          windows), the effective number of independent observations is smaller than <M>n</M> and the naive standard
          error is too small.
          <Help title="Overlapping returns and the effective sample size">
            <p>
              A classic mistake: computing 20-day returns <em>every day</em> (overlapping windows) and treating them as
              independent. Consecutive 20-day returns share 19 days of data, so they are highly correlated. With 1,000
              days you have only about 50 independent 20-day returns, not 1,000.
            </p>
            <p>
              For a series with autocorrelations <M>{'\\rho_k'}</M>, the variance of the mean is approximately{' '}
              <M>{'\\frac{\\sigma^2}{n}\\left(1 + 2\\sum_{k\\ge1}\\rho_k\\right)'}</M>. Newey–West standard errors estimate
              this correction from the data.
            </p>
          </Help>
        </li>
      </ul>
      <PyRunner
        code={`
          import numpy as np

          rng = np.random.default_rng(0)
          # running mean of daily returns with a true mean of 0.05% and vol 1%
          r = rng.normal(0.0005, 0.01, 5000)
          running = np.cumsum(r) / np.arange(1, len(r) + 1)
          for n in [10, 100, 1000, 5000]:
              se = 0.01 / np.sqrt(n)
              print(f"n={n:5d}  mean={running[n-1]:+.5f}  standard error={se:.5f}  ({running[n-1]/se:+.2f} SE from 0)")

          # Cauchy: the LLN fails — the running mean keeps jumping
          c = rng.standard_cauchy(100_000)
          print("Cauchy running means:", [round(float(np.mean(c[:n])), 2) for n in (100, 1_000, 10_000, 100_000)])
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'The standard error of a sample mean of n i.i.d. observations with standard deviation σ is:',
    options: ['$\\sigma$', '$\\sigma / n$', '$\\sigma / \\sqrt{n}$', '$\\sigma^2 / n$'],
    answer: 2,
    explain: '$\\operatorname{Var}(\\bar X) = \\sigma^2/n$, so its standard deviation is $\\sigma/\\sqrt n$.',
  },
  {
    type: 'mcq',
    prompt: 'You want to halve the standard error of an estimated mean. How much more data do you need?',
    options: ['2×', '4×', '√2×', '10×'],
    answer: 1,
    explain: 'SE ∝ 1/√n, so halving it needs 4× the data.',
  },
  {
    type: 'mcq',
    prompt: 'Which conditions can make the CLT fail or converge slowly?',
    options: ['Infinite variance (very fat tails)', 'Strong dependence between observations', 'Strong skewness', 'A large sample size'],
    answer: [0, 1, 2],
    explain: 'The classic CLT needs finite variance and independence; skewness slows convergence.',
  },
  {
    type: 'mcq',
    prompt: 'Daily returns have σ = 2%. After 100 days, the standard error of the mean daily return is:',
    options: ['2%', '0.2%', '0.02%', '0.4%'],
    answer: 1,
    explain: '$2\\% / \\sqrt{100} = 0.2\\%$.',
  },
  {
    type: 'code',
    prompt: 'Verify the CLT numerically: draw many samples of size n from an exponential(1) distribution and compare the standard deviation of the sample means with $1/\\sqrt{n}$.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def sd_of_means(n, reps=20_000, seed=0):',
      '    rng = np.random.default_rng(seed)',
      {
        options: ['    samples = rng.exponential(1.0, size=(reps, n))', '    samples = rng.exponential(1.0, size=n)', '    samples = rng.normal(1.0, 1.0, size=(reps, n))'],
        answer: 0,
        explain: 'One row per repetition, n draws per row.',
      },
      {
        options: ['    means = samples.mean(axis=1)', '    means = samples.mean(axis=0)', '    means = samples.mean()'],
        answer: 0,
        explain: 'Average within each row (each sample).',
      },
      '    return means.std(ddof=1), 1 / np.sqrt(n)',
    ],
    harness: `for n in (4, 25, 100):
    got, theory = sd_of_means(n)
    print(n, round(got, 4), round(theory, 4))
    assert abs(got - theory) / theory < 0.03
print("✓ all tests passed")`,
  },
];
