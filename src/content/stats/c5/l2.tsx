import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { RegressionWidget } from '../../../widgets/stats/Regression';

export default function Lesson() {
  return (
    <>
      <p>
        Linear regression fits a line (or hyperplane) through data. It is the workhorse of empirical finance: estimating
        a stock’s beta, hedging ratios, factor exposures, signal combination, and the first model you should try for
        almost any prediction problem.
      </p>

      <h2>Ordinary least squares (OLS)</h2>
      <p>The simple linear model says</p>
      <MB>{'y_i = \\alpha + \\beta x_i + \\varepsilon_i'}</MB>
      <p>
        with noise <M>{'\\varepsilon_i'}</M> of mean zero. OLS picks <M>{'\\hat\\alpha, \\hat\\beta'}</M> to minimise the
        sum of squared residuals <M>{'\\sum_i (y_i - \\alpha - \\beta x_i)^2'}</M>, which gives
      </p>
      <MB>{'\\hat\\beta = \\frac{s_{xy}}{s_x^2} = r_{xy}\\frac{s_y}{s_x}, \\qquad \\hat\\alpha = \\bar y - \\hat\\beta\\,\\bar x'}</MB>
      <p>
        In matrix form with several regressors, <M>{'\\hat\\beta = (X^\\top X)^{-1}X^\\top y'}</M>.
        <Help title="Assumptions behind OLS standard errors">
          <p>
            The coefficient estimates are fine under weak conditions, but the usual standard errors{' '}
            <M>{'\\operatorname{SE}(\\hat\\beta) = \\hat\\sigma_\\varepsilon / (s_x\\sqrt{n-1})'}</M> assume:
          </p>
          <ul>
            <li>Errors have mean zero given x (no omitted variable correlated with x).</li>
            <li>
              Constant error variance (<strong>homoskedasticity</strong>) — violated by volatility clustering.
            </li>
            <li>
              Errors uncorrelated across observations — violated by overlapping returns and autocorrelation.
            </li>
          </ul>
          <p>
            In finance, use <strong>robust</strong> standard errors: White (heteroskedasticity-consistent) or Newey–West
            (heteroskedasticity- and autocorrelation-consistent). They don’t change the estimate, only its error bar —
            usually making it wider.
          </p>
        </Help>
      </p>
      <RegressionWidget />

      <h2>Beta and the market model</h2>
      <p>Regressing a stock’s returns on the market’s returns gives the market model:</p>
      <MB>{'r_{\\text{stock}} = \\alpha + \\beta\\, r_{\\text{mkt}} + \\varepsilon'}</MB>
      <ul>
        <li>
          <strong>β</strong> is the sensitivity to the market: β = 1.3 means the stock moves 1.3% on average when the
          market moves 1%. To hedge market exposure on $1M of the stock, short $1.3M of the index.
        </li>
        <li>
          <strong>α</strong> is the average return not explained by the market — the thing active managers are paid for.
        </li>
        <li>
          <strong>R²</strong> splits risk: <M>{'\\operatorname{Var}(r) = \\beta^2\\operatorname{Var}(r_m) + \\operatorname{Var}(\\varepsilon)'}</M>{' '}
          — systematic risk vs. idiosyncratic risk.
        </li>
      </ul>

      <h2>Residuals tell you what the model missed</h2>
      <p>
        Always look at residuals. Patterns in them (curvature, funnels of increasing spread, clusters in time) reveal
        nonlinearity, heteroskedasticity or regime changes the model ignores. In a hedged position, the residual{' '}
        <em>is</em> your P&amp;L.
      </p>

      <h2>Overfitting and how to avoid it</h2>
      <p>
        With enough parameters you can fit any training data perfectly — and predict nothing. In-sample R² always rises
        with model complexity; out-of-sample performance first rises, then falls. Defences:
      </p>
      <ul>
        <li>
          <strong>Hold-out / walk-forward validation</strong>: fit on the past, evaluate on later data only (never
          shuffle time series).
        </li>
        <li>
          <strong>Regularisation</strong>: ridge (L2) and lasso (L1) penalties shrink coefficients towards zero, trading
          a little bias for much less variance.
        </li>
        <li>
          <strong>Fewer, better-motivated features</strong>, and a healthy suspicion of anything with R² that looks too
          good for financial data.
        </li>
      </ul>
      <Callout kind="info" title="Realistic numbers">
        For predicting next-day stock returns, an out-of-sample R² of 0.5–1% is excellent. If your model claims 20%,
        look for look-ahead bias before celebrating.
      </Callout>
      <PyRunner
        code={`
          import numpy as np

          rng = np.random.default_rng(2)
          n = 750                                           # ~3 years of daily data
          mkt = rng.normal(0.0004, 0.011, n)
          stock = 0.0002 + 1.3 * mkt + rng.normal(0, 0.012, n)

          X = np.column_stack([np.ones(n), mkt])            # design matrix with an intercept column
          coef, *_ = np.linalg.lstsq(X, stock, rcond=None)
          resid = stock - X @ coef
          sigma2 = resid @ resid / (n - 2)
          se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
          r2 = 1 - resid.var() / stock.var()

          print(f"alpha = {coef[0]*252:+.2%}/yr  (t = {coef[0]/se[0]:.2f})")
          print(f"beta  = {coef[1]:.3f}  ± {se[1]:.3f}")
          print(f"R²    = {r2:.2f}   systematic vol {abs(coef[1])*mkt.std()*np.sqrt(252):.1%}   idiosyncratic vol {resid.std()*np.sqrt(252):.1%}")
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'corr(stock, market) = 0.6, σ_stock = 30%, σ_market = 15%. What is the stock’s beta?',
    options: ['0.3', '0.6', '1.2', '2.0'],
    answer: 2,
    explain: '$\\beta = r \\cdot \\sigma_s/\\sigma_m = 0.6 \\cdot 2 = 1.2$.',
  },
  {
    type: 'mcq',
    prompt: 'You are long $2M of a stock with β = 1.5. How much of the index do you short to be market-neutral?',
    options: ['$1.33M', '$2M', '$3M', '$1.5M'],
    answer: 2,
    explain: 'Dollar beta = 2M × 1.5 = $3M of index exposure to offset.',
  },
  {
    type: 'mcq',
    prompt: 'Increasing the polynomial degree of a regression always…',
    options: ['increases out-of-sample R²', 'increases (or keeps) in-sample R²', 'decreases in-sample R²', 'reduces overfitting'],
    answer: 1,
    explain: 'A richer model can always fit the training data at least as well; that says nothing about new data.',
  },
  {
    type: 'mcq',
    prompt: 'Residuals of a return regression show volatility clustering. What is affected?',
    options: ['The coefficient estimates become biased', 'The classical standard errors are unreliable; use robust (White/Newey–West) ones', 'R² becomes negative', 'Nothing'],
    answer: 1,
    explain: 'Heteroskedasticity affects inference (standard errors), not the unbiasedness of OLS coefficients.',
  },
  {
    type: 'code',
    prompt: 'Estimate α and β of a stock against the market with OLS (closed form) and return them with $R^2$.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def market_model(stock, mkt):',
      '    y, x = np.asarray(stock, float), np.asarray(mkt, float)',
      {
        options: [
          '    beta = np.cov(x, y, ddof=1)[0, 1] / x.var(ddof=1)',
          '    beta = np.corrcoef(x, y)[0, 1]',
          '    beta = y.std() / x.std()',
        ],
        answer: 0,
        explain: '$\\hat\\beta = s_{xy}/s_x^2$. Correlation alone ignores the volatility ratio; the vol ratio alone ignores correlation.',
      },
      {
        options: ['    alpha = y.mean() - beta * x.mean()', '    alpha = y.mean()', '    alpha = (y - x).mean()'],
        answer: 0,
        explain: 'The line passes through the point of means.',
      },
      '    resid = y - alpha - beta * x',
      {
        options: ['    r2 = 1 - resid.var() / y.var()', '    r2 = resid.var() / y.var()', '    r2 = beta ** 2'],
        answer: 0,
        explain: 'Fraction of variance explained.',
      },
      '    return alpha, beta, r2',
    ],
    harness: `rng = np.random.default_rng(5)
m = rng.normal(0, 0.01, 5000)
s = 0.0001 + 0.8 * m + rng.normal(0, 0.01, 5000)
a, b, r2 = market_model(s, m)
print(round(a, 5), round(b, 3), round(r2, 3))
assert abs(b - 0.8) < 0.05 and abs(r2 - 0.64 / 1.64) < 0.03
print("✓ all tests passed")`,
  },
];
