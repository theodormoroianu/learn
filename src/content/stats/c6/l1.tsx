import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { VolDragWidget } from '../../../widgets/stats/Trading';

export default function Lesson() {
  return (
    <>
      <p>
        Everything in quantitative trading starts with returns. Choosing the right kind of return, scaling volatility
        correctly across horizons, and understanding how compounding interacts with volatility will save you from a
        surprising number of errors.
      </p>

      <h2>Simple vs. log returns</h2>
      <MB>{'R_t = \\frac{P_t}{P_{t-1}} - 1 \\qquad\\qquad r_t = \\ln\\frac{P_t}{P_{t-1}} = \\ln(1 + R_t)'}</MB>
      <table>
        <thead>
          <tr>
            <th />
            <th>Simple return R</th>
            <th>Log return r</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Aggregating over <strong>time</strong></td>
            <td>
              multiply: <M>{'\\prod (1 + R_t) - 1'}</M>
            </td>
            <td>
              <strong>add</strong>: <M>{'\\sum r_t'}</M>
            </td>
          </tr>
          <tr>
            <td>Aggregating across <strong>assets</strong></td>
            <td>
              <strong>weighted sum</strong>: <M>{'R_p = \\sum w_i R_i'}</M>
            </td>
            <td>not additive</td>
          </tr>
          <tr>
            <td>Range</td>
            <td>
              <M>{'[-100\\%, \\infty)'}</M>
            </td>
            <td>
              <M>{'(-\\infty, \\infty)'}</M>, symmetric up/down
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        Use log returns for time-series modelling and statistics; use simple returns to compute portfolio returns and
        P&amp;L. For small daily moves they are nearly equal: <M>{'r \\approx R - R^2/2'}</M>.
        <Help title="Why +50% then −50% is not break-even">
          <p>
            Simple returns are asymmetric: a −50% loss needs a +100% gain to recover. In log terms, −50% is{' '}
            <M>{'\\ln 0.5 = -0.693'}</M> and +50% is <M>{'\\ln 1.5 = +0.405'}</M>; their sum is −0.288, i.e. you end at
            75% of the starting value.
          </p>
          <p>
            Log returns make this symmetry explicit and turn compounding into addition, which is why statistical models
            (and the central limit theorem across time) use them.
          </p>
        </Help>
      </p>

      <h2>Volatility and the square-root-of-time rule</h2>
      <p>
        If daily log returns are independent with standard deviation <M>{'\\sigma_d'}</M>, the variance over <M>h</M> days
        adds up: <M>{'\\sigma_h^2 = h\\,\\sigma_d^2'}</M>. So
      </p>
      <MB>{'\\sigma_{\\text{annual}} = \\sigma_{\\text{daily}}\\sqrt{252}, \\qquad \\mu_{\\text{annual}} = 252\\,\\mu_{\\text{daily}}'}</MB>
      <p>
        A 1% daily volatility is about 16% annualised. Mean scales with time, volatility with its square root — which is
        why the Sharpe ratio scales with <M>{'\\sqrt{252}'}</M> and why edges become visible only over long horizons.
      </p>
      <Callout kind="warn" title="When √t fails">
        The rule assumes independent returns. With positive autocorrelation (trending), long-horizon volatility is
        larger than √t predicts; with mean reversion, smaller. The <strong>variance ratio</strong>{' '}
        <M>{'\\operatorname{VR}(h) = \\sigma_h^2 / (h\\,\\sigma_1^2)'}</M> measures the gap (1 = random walk). Volatility
        also clusters: today’s vol predicts tomorrow’s, so use rolling or exponentially weighted (EWMA/GARCH)
        estimates rather than one full-sample number.
      </Callout>

      <h2>Volatility drag and the geometric mean</h2>
      <p>
        The <strong>arithmetic</strong> mean return is what you earn on average per period; the{' '}
        <strong>geometric</strong> mean is what your wealth actually compounds at. They differ by approximately half the
        variance:
      </p>
      <MB>{'g \\;\\approx\\; \\mu - \\frac{\\sigma^2}{2}'}</MB>
      <VolDragWidget />
      <p>
        This is why volatility is costly even for a fixed expected return, why leveraged ETFs decay in choppy markets,
        and why there is an optimal amount of leverage. With μ = 8% and σ = 20%, the growth-optimal leverage is{' '}
        <M>{'\\mu/\\sigma^2 = 2'}</M>; at 4× the median outcome is a loss.
      </p>

      <h2>Estimating volatility in practice</h2>
      <PyRunner
        code={`
          import numpy as np

          rng = np.random.default_rng(8)
          # simulate volatility clustering: a calm year then a stressed quarter
          vol = np.concatenate([np.full(252, 0.008), np.full(63, 0.025), np.full(189, 0.01)])
          r = rng.normal(0, vol)

          full_sample = r.std(ddof=1) * np.sqrt(252)

          # 21-day rolling and EWMA (RiskMetrics lambda = 0.94)
          rolling = np.array([r[max(0, t - 21):t].std(ddof=1) for t in range(2, len(r) + 1)]) * np.sqrt(252)
          ewma_var = np.empty(len(r)); ewma_var[0] = r[:21].var()
          for t in range(1, len(r)):
              ewma_var[t] = 0.94 * ewma_var[t - 1] + 0.06 * r[t - 1] ** 2
          ewma = np.sqrt(ewma_var * 252)

          for day in [200, 270, 330, 450]:
              print(f"day {day}: true {vol[day]*np.sqrt(252):.0%}  rolling-21d {rolling[day-2]:.0%}  EWMA {ewma[day]:.0%}  full-sample {full_sample:.0%}")

          # simple vs log returns, and the drag
          R = np.array([0.5, -0.5])
          print("simple mean", R.mean(), " compounded", np.prod(1 + R) - 1, " sum of log returns", np.log1p(R).sum().round(3))
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A stock goes from 100 to 110 to 99. What are the sum of log returns and the total simple return?',
    options: ['log sum ≈ −1.0%, simple −1%', 'log sum 0, simple 0', 'log sum −10%, simple −1%', 'log sum ≈ +1%, simple +1%'],
    answer: 0,
    explain: 'Log returns add: $\\ln(99/100) \\approx -1.005\\%$; total simple return is $99/100 - 1 = -1\\%$.',
  },
  {
    type: 'mcq',
    prompt: 'Daily volatility is 1.5%. Approximate annualised volatility (252 trading days)?',
    options: ['378%', '23.8%', '15%', '1.5%'],
    answer: 1,
    explain: '$1.5\\% \\times \\sqrt{252} \\approx 23.8\\%$.',
  },
  {
    type: 'mcq',
    prompt: 'An asset has arithmetic expected return 10% and volatility 30%. Approximate median long-run growth rate?',
    options: ['10%', '5.5%', '1%', '−3.5%'],
    answer: 1,
    explain: '$g \\approx 0.10 - 0.09/2 = 5.5\\%$.',
  },
  {
    type: 'mcq',
    prompt: 'Which return type should you use to compute a portfolio’s return from its constituents’ returns on a day?',
    options: ['Log returns, weighted sum', 'Simple returns, weighted sum', 'Log returns, product', 'Either, they are identical'],
    answer: 1,
    explain: 'Simple returns aggregate across assets linearly; log returns aggregate across time.',
  },
  {
    type: 'code',
    prompt: 'Compute the EWMA volatility (RiskMetrics) of a return series and annualise it.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def ewma_vol(r, lam=0.94, periods=252):',
      '    r = np.asarray(r, float)',
      '    var = np.empty(len(r))',
      '    var[0] = r[0] ** 2',
      '    for t in range(1, len(r)):',
      {
        options: [
          '        var[t] = lam * var[t - 1] + (1 - lam) * r[t] ** 2',
          '        var[t] = lam * r[t] ** 2 + (1 - lam) * var[t - 1]',
          '        var[t] = var[t - 1] + r[t] ** 2',
        ],
        answer: 0,
        explain: 'Old variance decays by λ; the new squared return enters with weight 1 − λ. (Option 2 puts almost all weight on today.)',
      },
      {
        options: ['    return np.sqrt(var * periods)', '    return var * np.sqrt(periods)', '    return np.sqrt(var) * periods'],
        answer: 0,
        explain: 'Annualise the variance, then take the square root (equivalently σ·√252).',
      },
    ],
    harness: `rng = np.random.default_rng(0)
v = ewma_vol(rng.normal(0, 0.01, 3000))
print(round(v[-1], 3))
assert 0.12 < v[-1] < 0.20
v2 = ewma_vol(np.concatenate([rng.normal(0, 0.01, 500), rng.normal(0, 0.03, 200)]))
assert v2[-1] > 0.35
print("✓ all tests passed")`,
  },
];
