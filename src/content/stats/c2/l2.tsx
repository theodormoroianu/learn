import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { DiceWidget } from '../../../widgets/stats/Probability';

export default function Lesson() {
  return (
    <>
      <p>
        A <strong>random variable</strong> is a number whose value depends on chance: tomorrow’s return, the number of
        fills in the next minute, the P&amp;L of a trade. Its <strong>distribution</strong> says which values are possible
        and how likely each is. Expectation and variance condense a distribution into its centre and spread — and their
        algebra is the foundation of portfolio theory.
      </p>

      <h2>Discrete and continuous random variables</h2>
      <ul>
        <li>
          A <strong>discrete</strong> variable has a probability mass function (pmf): <M>{'p(x) = P(X = x)'}</M>, with{' '}
          <M>{'\\sum_x p(x) = 1'}</M>.
        </li>
        <li>
          A <strong>continuous</strong> variable has a probability density function (pdf) <M>{'f(x)'}</M>: probabilities
          are areas, <M>{'P(a \\le X \\le b) = \\int_a^b f(x)\\,dx'}</M>. Any single exact value has probability 0.
        </li>
        <li>
          Both have a cumulative distribution function <M>{'F(x) = P(X \\le x)'}</M>.
        </li>
      </ul>

      <h2>Expectation</h2>
      <MB>{'\\mathbb{E}[X] = \\sum_x x\\,p(x) \\qquad\\text{or}\\qquad \\mathbb{E}[X] = \\int x\\,f(x)\\,dx'}</MB>
      <p>
        The expected value is the probability-weighted average — the long-run average over many independent repetitions
        (that’s the law of large numbers, chapter 4). It need not be a possible value: the expected roll of a die is 3.5.
      </p>
      <DiceWidget />

      <h3>Linearity: the most useful property in probability</h3>
      <MB>{'\\mathbb{E}[aX + bY + c] = a\\,\\mathbb{E}[X] + b\\,\\mathbb{E}[Y] + c'}</MB>
      <p>
        This holds <strong>always</strong> — even if <M>X</M> and <M>Y</M> are dependent. The expected return of a
        portfolio is the weighted average of the expected returns of its assets, no matter how they are correlated.
      </p>
      <Callout kind="warn" title="Expected value is not what typically happens">
        A bet that doubles your money with probability 50% and loses 60% otherwise has expected return{' '}
        <M>{'0.5(1) + 0.5(-0.6) = +20\\%'}</M> per round. Yet if you bet everything repeatedly, your wealth almost surely
        goes to zero: the typical outcome after two rounds is <M>{'2 \\times 0.4 = 0.8'}</M>, a 20% loss. Expectations add
        across rounds; wealth <em>multiplies</em>. The fix — betting a fraction — is the Kelly criterion (last chapter).
      </Callout>

      <h2>Variance and standard deviation</h2>
      <MB>{'\\operatorname{Var}(X) = \\mathbb{E}\\big[(X - \\mathbb{E}X)^2\\big] = \\mathbb{E}[X^2] - (\\mathbb{E}X)^2, \\qquad \\sigma_X = \\sqrt{\\operatorname{Var}(X)}'}</MB>
      <MB>{'\\operatorname{Var}(aX + c) = a^2 \\operatorname{Var}(X)'}</MB>
      <p>
        Shifting doesn’t change spread; scaling by <M>a</M> scales the standard deviation by <M>{'|a|'}</M>. Leverage{' '}
        <M>{'2\\times'}</M> doubles both expected return and volatility.
      </p>

      <h2>Covariance and the variance of a sum</h2>
      <MB>{'\\operatorname{Cov}(X, Y) = \\mathbb{E}\\big[(X - \\mathbb{E}X)(Y - \\mathbb{E}Y)\\big]'}</MB>
      <MB>{'\\operatorname{Var}(X + Y) = \\operatorname{Var}(X) + \\operatorname{Var}(Y) + 2\\operatorname{Cov}(X, Y)'}</MB>
      <p>
        If <M>X</M> and <M>Y</M> are independent the covariance is zero and <strong>variances add</strong> (standard
        deviations do not!). For a portfolio with weights <M>w</M> and covariance matrix <M>\Sigma</M>:
        <Help title="Portfolio variance and diversification">
          <p>For weights <M>{'w_i'}</M> and returns <M>{'R_i'}</M>, the portfolio return is <M>{'R_p = \\sum_i w_i R_i'}</M>, and</p>
          <MB>{'\\operatorname{Var}(R_p) = \\sum_i \\sum_j w_i w_j \\operatorname{Cov}(R_i, R_j) = w^\\top \\Sigma\\, w'}</MB>
          <p>
            With <M>n</M> equally weighted assets that each have variance <M>{'\\sigma^2'}</M> and pairwise correlation{' '}
            <M>\rho</M>:
          </p>
          <MB>{'\\operatorname{Var}(R_p) = \\frac{\\sigma^2}{n} + \\frac{n-1}{n}\\rho\\,\\sigma^2 \\;\\xrightarrow{n\\to\\infty}\\; \\rho\\,\\sigma^2'}</MB>
          <p>
            Diversification removes the idiosyncratic part, but the correlated part <M>{'\\rho\\sigma^2'}</M> remains no
            matter how many assets you hold. That residual is market (systematic) risk.
          </p>
        </Help>
      </p>
      <MB>{'\\sigma_p^2 = w^\\top \\Sigma\\, w'}</MB>
      <PyRunner
        code={`
          import numpy as np

          vols = np.array([0.20, 0.25, 0.30])                 # annual volatilities
          corr = np.array([[1.0, 0.3, 0.1],
                           [0.3, 1.0, 0.5],
                           [0.1, 0.5, 1.0]])
          cov = np.outer(vols, vols) * corr                    # Sigma_ij = rho_ij * s_i * s_j
          w = np.array([0.5, 0.3, 0.2])

          port_vol = np.sqrt(w @ cov @ w)
          print(f"portfolio vol {port_vol:.2%}  vs weighted average of vols {w @ vols:.2%}")

          # diversification with n equal-weighted assets, sigma = 30%, rho = 0.2
          for n in [1, 2, 5, 10, 50, 1000]:
              var = 0.3**2 / n + (n - 1) / n * 0.2 * 0.3**2
              print(f"n={n:5d}  vol={np.sqrt(var):.2%}")
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A trade makes +$300 with probability 0.4 and loses −$150 otherwise. Expected P&L?',
    options: ['+$30', '+$150', '+$75', '−$30'],
    answer: 0,
    explain: '$0.4 \\cdot 300 + 0.6 \\cdot (-150) = 120 - 90 = 30$.',
  },
  {
    type: 'mcq',
    prompt: 'X has standard deviation 2. What is the standard deviation of $-3X + 10$?',
    options: ['6', '−6', '16', '36'],
    answer: 0,
    explain: '$\\operatorname{Var}(-3X+10) = 9 \\cdot 4 = 36$, so σ = 6.',
  },
  {
    type: 'mcq',
    prompt: 'Two **independent** strategies have daily P&L standard deviations of $3k and $4k. Standard deviation of their combined P&L?',
    options: ['$7k', '$5k', '$1k', '$12k'],
    answer: 1,
    explain: 'Variances add: $\\sqrt{9 + 16} = 5$.',
  },
  {
    type: 'mcq',
    prompt: 'Which statements are true for any random variables X and Y?',
    options: [
      '$\\mathbb{E}[X + Y] = \\mathbb{E}[X] + \\mathbb{E}[Y]$',
      '$\\operatorname{Var}(X + Y) = \\operatorname{Var}(X) + \\operatorname{Var}(Y)$',
      '$\\mathbb{E}[XY] = \\mathbb{E}[X]\\,\\mathbb{E}[Y]$',
      '$\\operatorname{Var}(X) = \\mathbb{E}[X^2] - (\\mathbb{E}X)^2$',
    ],
    answer: [0, 3],
    explain: 'Linearity of expectation always holds; the variance-sum and product rules need zero covariance / independence.',
  },
  {
    type: 'code',
    prompt: 'Compute the annualised volatility of a portfolio from weights, asset vols and a correlation matrix.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def portfolio_vol(w, vols, corr):',
      '    w, vols, corr = map(np.asarray, (w, vols, corr))',
      {
        options: ['    cov = np.outer(vols, vols) * corr', '    cov = vols @ corr', '    cov = corr * vols'],
        answer: 0,
        explain: '$\\Sigma_{ij} = \\rho_{ij}\\sigma_i\\sigma_j$: outer product of vols, element-wise times correlations.',
      },
      {
        options: ['    return np.sqrt(w @ cov @ w)', '    return w @ cov @ w', '    return np.sqrt(w @ vols)'],
        answer: 0,
        explain: 'Variance is the quadratic form $w^\\top\\Sigma w$; volatility is its square root.',
      },
    ],
    harness: `v = portfolio_vol([0.5, 0.5], [0.2, 0.2], [[1, 0], [0, 1]])
print(round(v, 6))
assert abs(v - 0.2 / np.sqrt(2)) < 1e-12
assert abs(portfolio_vol([0.5, 0.5], [0.2, 0.2], [[1, 1], [1, 1]]) - 0.2) < 1e-12
print("✓ all tests passed")`,
  },
];
