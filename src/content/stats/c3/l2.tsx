import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { TailsWidget } from '../../../widgets/stats/Distributions';

export default function Lesson() {
  return (
    <>
      <p>
        The normal distribution is the most important distribution in statistics — and, applied naively to market
        returns, one of the most dangerous. This lesson covers the normal, the lognormal model of prices, and the
        fat-tailed Student-t.
      </p>

      <h2>The normal distribution</h2>
      <MB>{'f(x) = \\frac{1}{\\sigma\\sqrt{2\\pi}} \\exp\\!\\left(-\\frac{(x-\\mu)^2}{2\\sigma^2}\\right), \\qquad X \\sim \\mathcal{N}(\\mu, \\sigma^2)'}</MB>
      <p>
        Symmetric, bell-shaped, fully described by its mean and variance. About 68% of the mass lies within{' '}
        <M>{'\\pm 1\\sigma'}</M>, 95% within <M>{'\\pm 1.96\\sigma'}</M>, 99.7% within <M>{'\\pm 3\\sigma'}</M>. It is
        the limit of sums of many small independent effects (the central limit theorem, next chapter), which is why it
        shows up everywhere — and why it’s the default assumption in many models.
      </p>
      <p>Useful properties:</p>
      <ul>
        <li>
          Standardising: if <M>{'X \\sim \\mathcal{N}(\\mu, \\sigma^2)'}</M> then{' '}
          <M>{'Z = (X - \\mu)/\\sigma \\sim \\mathcal{N}(0, 1)'}</M>, with CDF <M>\Phi</M>.
        </li>
        <li>
          Sums of independent normals are normal, with means and variances adding.
        </li>
        <li>
          Quantiles: <M>{'\\Phi^{-1}(0.95) = 1.645'}</M>, <M>{'\\Phi^{-1}(0.975) = 1.96'}</M>,{' '}
          <M>{'\\Phi^{-1}(0.99) = 2.326'}</M> — numbers you’ll use constantly for confidence intervals and VaR.
        </li>
      </ul>

      <h2>Lognormal prices</h2>
      <p>
        Prices can’t go below zero and returns compound, so a common model says <em>log</em>-returns are normal. Then
        the price <M>{'S_T = S_0 e^{X}'}</M> with <M>{'X \\sim \\mathcal{N}(\\mu, \\sigma^2)'}</M> is{' '}
        <strong>lognormal</strong>: right-skewed, strictly positive, with
      </p>
      <MB>{'\\operatorname{median}(S_T) = S_0 e^{\\mu}, \\qquad \\mathbb{E}[S_T] = S_0 e^{\\mu + \\sigma^2/2}'}</MB>
      <p>
        The mean exceeds the median: a few paths go very high, most end lower than the mean. This gap{' '}
        <M>{'\\sigma^2/2'}</M> is the “volatility drag” you’ll study in the last chapter.
        <Help title="Why the lognormal mean includes σ²/2">
          <p>
            For a normal <M>X</M>, the moment generating function is{' '}
            <M>{'\\mathbb{E}[e^{tX}] = e^{\\mu t + \\sigma^2 t^2 / 2}'}</M>. Setting <M>{'t = 1'}</M> gives{' '}
            <M>{'\\mathbb{E}[e^X] = e^{\\mu + \\sigma^2/2}'}</M>.
          </p>
          <p>
            Intuitively, the exponential is convex: an upward deviation of the log-return increases the price by more
            than an equal downward deviation decreases it (e<sup>+0.5</sup> = 1.65 vs e<sup>−0.5</sup> = 0.61), so
            symmetric noise in the exponent raises the average. This is Jensen’s inequality:{' '}
            <M>{'\\mathbb{E}[g(X)] \\ge g(\\mathbb{E}X)'}</M> for convex <M>g</M>.
          </p>
          <p>
            This is the basis of the Black–Scholes model (geometric Brownian motion), in which log-prices are normal at
            every horizon.
          </p>
        </Help>
      </p>

      <h2>Fat tails: the Student-t</h2>
      <p>
        Real returns have far more extreme observations than the normal allows. The Student-t distribution with{' '}
        <M>\nu</M> degrees of freedom has power-law tails <M>{'f(x) \\sim |x|^{-(\\nu+1)}'}</M>; its variance exists only
        for <M>{'\\nu > 2'}</M> and its kurtosis only for <M>{'\\nu > 4'}</M>.
      </p>
      <TailsWidget />
      <p>
        At <M>{'\\nu = 3'}</M>, a 5σ day is <em>hundreds of times</em> more likely than under the normal. Turn on the log
        scale: on that view, the normal falls off a cliff while the t decays gently.
      </p>
      <Callout kind="warn" title="Consequences for risk">
        <ul style={{ margin: 0 }}>
          <li>Normal-based VaR underestimates extreme losses, especially at 99% and beyond.</li>
          <li>Volatility estimates jump around because a single huge day dominates the sample variance.</li>
          <li>Position sizing that assumes normality leads to unexpectedly frequent “impossible” losses.</li>
        </ul>
      </Callout>

      <h2>Checking normality: QQ plots and tests</h2>
      <p>
        A QQ plot compares sample quantiles with theoretical normal quantiles: normal data falls on a straight line, fat
        tails bend away at both ends (an S-shape). Formal tests (Jarque–Bera uses skewness and kurtosis,
        Shapiro–Wilk, Kolmogorov–Smirnov) reject normality for virtually every daily return series long enough to test.
      </p>
      <PyRunner
        code={`
          import numpy as np
          from statistics import NormalDist

          rng = np.random.default_rng(3)
          n = 5000
          t_rets = rng.standard_t(3, n) / np.sqrt(3) * 0.01     # fat-tailed daily returns, 1% vol
          norm_rets = rng.normal(0, 0.01, n)

          N = NormalDist()
          probs = np.array([0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999])
          theo = np.array([N.inv_cdf(p) for p in probs]) * 0.01
          print("quantile   theory(normal)   normal sample   t(3) sample")
          for p, th, a, b in zip(probs, theo, np.quantile(norm_rets, probs), np.quantile(t_rets, probs)):
              print(f"{p:7.3f}  {th:+12.4f}   {a:+12.4f}   {b:+12.4f}")

          def jarque_bera(x):
              z = (x - x.mean()) / x.std()
              s, k = (z**3).mean(), (z**4).mean() - 3
              return len(x) / 6 * (s**2 + k**2 / 4)     # ~ chi2(2) under normality: 5% critical value 5.99
          print(f"JB normal sample: {jarque_bera(norm_rets):.1f}   JB t(3) sample: {jarque_bera(t_rets):.1f}")
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Daily returns are $\\mathcal{N}(0, 1\\%^2)$. What daily loss is exceeded with 5% probability (one-sided)?',
    options: ['≈ 1.0%', '≈ 1.645%', '≈ 1.96%', '≈ 2.33%'],
    answer: 1,
    explain: '$\\Phi^{-1}(0.05) = -1.645$, so the 95% one-day VaR is about 1.645%.',
  },
  {
    type: 'mcq',
    prompt: 'If log-returns over a year are $\\mathcal{N}(0, 0.3^2)$, how do the mean and median of the year-end price compare?',
    options: ['Equal', 'Mean > median', 'Mean < median', 'Depends on the starting price'],
    answer: 1,
    explain: 'Median $= S_0 e^0$, mean $= S_0 e^{0.045}$: lognormal distributions are right-skewed.',
  },
  {
    type: 'mcq',
    prompt: 'Which statements about the Student-t distribution are true?',
    options: [
      'It has heavier tails than the normal',
      'It approaches the normal as degrees of freedom grow',
      'Its variance exists for any ν > 0',
      'With ν = 1 it is the Cauchy distribution, which has no mean',
    ],
    answer: [0, 1, 3],
    explain: 'The variance exists only for ν > 2.',
  },
  {
    type: 'mcq',
    prompt: 'On a QQ plot of daily returns against the normal, what shape indicates fat tails?',
    options: ['A straight line', 'An S-shape: points below the line on the left and above it on the right', 'A horizontal line', 'A circle'],
    answer: 1,
    explain: 'Extreme sample quantiles are more extreme than the normal quantiles at both ends.',
  },
  {
    type: 'code',
    prompt: 'Simulate a lognormal price after one year and verify $\\mathbb{E}[S_T] = S_0 e^{\\mu + \\sigma^2/2}$.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def simulate_mean(S0, mu, sigma, n=1_000_000, seed=0):',
      '    rng = np.random.default_rng(seed)',
      {
        options: ['    X = rng.normal(mu, sigma, n)', '    X = rng.lognormal(mu, sigma, n) - 1', '    X = rng.normal(mu, sigma**2, n)'],
        answer: 0,
        explain: 'Log-returns are normal with mean μ and standard deviation σ (NumPy takes the std, not the variance).',
      },
      {
        options: ['    ST = S0 * np.exp(X)', '    ST = S0 * (1 + X)', '    ST = S0 + np.exp(X)'],
        answer: 0,
        explain: 'Exponentiate the log-return.',
      },
      '    return ST.mean(), S0 * np.exp(mu + sigma**2 / 2)',
    ],
    harness: `sim, theory = simulate_mean(100, 0.0, 0.3)
print(round(sim, 3), round(theory, 3))
assert abs(sim - theory) / theory < 0.003
print("✓ all tests passed")`,
  },
];
