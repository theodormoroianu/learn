import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { KellyWidget, SharpeDrawdownWidget } from '../../../widgets/stats/Trading';

export default function Lesson() {
  return (
    <>
      <p>
        The final lesson brings the track together: how to measure a strategy’s edge, its risk, and how much capital to
        put behind it — and how statistics keeps you honest about all three.
      </p>

      <h2>The Sharpe ratio</h2>
      <MB>{'SR = \\frac{\\mathbb{E}[R - R_f]}{\\sigma(R - R_f)}, \\qquad SR_{\\text{annual}} = SR_{\\text{daily}}\\sqrt{252}'}</MB>
      <p>
        Return per unit of risk. It is invariant to leverage (doubling the position doubles both numerator and
        denominator), so it measures the <em>quality</em> of an edge independently of its size. Rough benchmarks: equity
        index ≈ 0.3–0.5; a good diversified quant fund ≈ 1; high-frequency market making can exceed 5 — with tiny
        capacity.
      </p>
      <p>
        Remember the lessons of chapter 4: the standard error of an estimated Sharpe ratio is about{' '}
        <M>{'\\sqrt{(1 + SR^2/2)/T}'}</M>, so short track records say little — and if you tried many strategies, the best
        one’s Sharpe is biased upwards.
        <Help title="Sharpe ratio caveats">
          <ul>
            <li>
              <strong>Autocorrelation</strong>: positively autocorrelated returns (illiquid assets, smoothed marks) make
              the √252 annualisation overstate the Sharpe ratio; Lo (2002) gives the correction.
            </li>
            <li>
              <strong>Non-normality</strong>: Sharpe treats upside and downside volatility alike and ignores skew and
              tails. A short-volatility strategy can show a superb Sharpe right up to its blow-up. The{' '}
              <strong>Sortino ratio</strong> uses only downside deviation; the probabilistic Sharpe ratio accounts for skew
              and kurtosis.
            </li>
            <li>
              <strong>Selection bias</strong>: the deflated Sharpe ratio adjusts for the number of strategies tried.
            </li>
          </ul>
        </Help>
      </p>

      <h2>Drawdowns</h2>
      <p>
        The drawdown at time <M>t</M> is the loss from the running peak:{' '}
        <M>{'DD_t = \\frac{W_t}{\\max_{s \\le t} W_s} - 1'}</M>. The <strong>maximum drawdown</strong> and the{' '}
        <strong>time underwater</strong> are what investors actually feel — and what gets strategies shut down.
      </p>
      <SharpeDrawdownWidget />
      <p>
        For a strategy with Sharpe <M>S</M> and volatility <M>\sigma</M>, the expected maximum drawdown grows with the
        horizon, and drawdowns of several times the annual volatility are normal over a decade even for good
        strategies. Judge a drawdown against the distribution you’d expect from the strategy’s own statistics, not
        against zero.
      </p>

      <h2>Value-at-Risk and Expected Shortfall</h2>
      <ul>
        <li>
          <strong>VaR</strong> at level <M>\alpha</M>: the loss exceeded with probability <M>{'1-\\alpha'}</M> (e.g. the 1%
          worst day). Easy to communicate, but says nothing about how bad things get beyond it, and isn’t subadditive
          (diversification can appear to increase it).
        </li>
        <li>
          <strong>Expected Shortfall</strong> (CVaR): the average loss <em>given</em> that the VaR is exceeded. Coherent,
          sensitive to tail shape, and the regulatory standard (Basel FRTB uses 97.5% ES).
        </li>
      </ul>
      <MB>{'\\text{VaR}_{\\alpha} = -q_{1-\\alpha}(R), \\qquad \\text{ES}_{\\alpha} = -\\,\\mathbb{E}\\left[R \\mid R \\le q_{1-\\alpha}(R)\\right]'}</MB>

      <h2>Position sizing: the Kelly criterion</h2>
      <p>
        If you bet a fraction <M>f</M> of your wealth repeatedly, wealth compounds at the expected <em>log</em> growth
        rate. Maximising it gives the Kelly fraction. For a binary bet that wins <M>b</M> with probability <M>p</M>:
      </p>
      <MB>{'f^* = p - \\frac{1-p}{b}'}</MB>
      <p>For a continuous strategy with excess return μ and volatility σ, the growth rate of leverage L is</p>
      <MB>{'g(L) = L\\mu - \\tfrac{1}{2}L^2\\sigma^2 \\quad\\Longrightarrow\\quad L^* = \\frac{\\mu}{\\sigma^2}, \\qquad g(L^*) = \\tfrac{1}{2}SR^2'}</MB>
      <KellyWidget />
      <Callout kind="warn" title="Why everyone bets less than Kelly">
        <ul style={{ margin: 0 }}>
          <li>
            Your estimate of μ is noisy (see the Sharpe standard error). Overestimating the edge pushes you past{' '}
            <M>{'f^*'}</M>, where growth falls fast and ruin looms. Underbetting is much cheaper than overbetting.
          </li>
          <li>
            Full Kelly has brutal drawdowns: the probability of ever losing half your wealth is 50%. Half Kelly keeps 75%
            of the growth with half the volatility.
          </li>
          <li>Fat tails and correlated bets make the true optimum smaller still.</li>
        </ul>
      </Callout>

      <h2>A complete performance report</h2>
      <PyRunner
        code={`
          import numpy as np

          rng = np.random.default_rng(17)
          T = 5 * 252
          # a strategy with true Sharpe ~1.2 and some negative skew (occasional crash days)
          r = rng.normal(0.0006, 0.007, T)
          crash = rng.random(T) < 0.01
          r[crash] -= rng.exponential(0.02, crash.sum())

          ann = np.sqrt(252)
          sharpe = r.mean() / r.std(ddof=1) * ann
          downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
          sortino = r.mean() / downside * ann
          wealth = np.cumprod(1 + r)
          dd = wealth / np.maximum.accumulate(wealth) - 1
          var99 = -np.quantile(r, 0.01)
          es99 = -r[r <= np.quantile(r, 0.01)].mean()
          z = (r - r.mean()) / r.std()
          skew, kurt = (z**3).mean(), (z**4).mean() - 3
          kelly = r.mean() / r.var()

          print(f"annual return {r.mean()*252:6.1%}   annual vol {r.std()*ann:6.1%}")
          print(f"Sharpe {sharpe:5.2f} ± {np.sqrt((1 + sharpe**2 / 2) / 5):.2f}   Sortino {sortino:5.2f}")
          print(f"max drawdown {dd.min():6.1%}   Calmar {r.mean()*252 / -dd.min():.2f}")
          print(f"1-day 99% VaR {var99:.2%}   ES {es99:.2%}   (normal VaR would be {2.326 * r.std():.2%})")
          print(f"skew {skew:.2f}   excess kurtosis {kurt:.1f}")
          print(f"Kelly leverage mu/sigma^2 = {kelly:.1f}x  (half Kelly {kelly/2:.1f}x)")
        `}
      />
      <Callout kind="tip" title="Where to go next">
        You now have the toolkit used daily in quantitative research: distributions and their tails, estimation and its
        uncertainty, testing and its traps, regression, time-series dependence and risk-aware sizing. Natural next steps
        are GARCH volatility models, factor models and portfolio optimisation, and the literature on backtest overfitting
        (Bailey &amp; López de Prado, Harvey &amp; Liu).
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Daily mean excess return 0.05%, daily volatility 1%. Annualised Sharpe ratio?',
    options: ['0.05', '≈ 0.79', '12.6', '≈ 3.2'],
    answer: 1,
    explain: '$0.05/1 \\cdot \\sqrt{252} \\approx 0.79$.',
  },
  {
    type: 'mcq',
    prompt: 'You double the leverage of a strategy. What happens to its Sharpe ratio (ignoring financing costs)?',
    options: ['Doubles', 'Halves', 'Unchanged', 'Quadruples'],
    answer: 2,
    explain: 'Mean and volatility both double.',
  },
  {
    type: 'mcq',
    prompt: 'A bet pays 1:1 and wins 55% of the time. Kelly fraction?',
    options: ['55%', '10%', '5%', '45%'],
    answer: 1,
    explain: '$f^* = 0.55 - 0.45/1 = 0.10$.',
  },
  {
    type: 'mcq',
    prompt: 'Why is Expected Shortfall preferred to VaR for tail risk?',
    options: [
      'It is always smaller',
      'It measures the average loss beyond the VaR threshold, so it reflects how bad the tail is, and it is subadditive',
      'It ignores the tail',
      'It does not need data',
    ],
    answer: 1,
    explain: 'Two portfolios with the same VaR can have very different tails; ES sees the difference.',
  },
  {
    type: 'mcq',
    prompt: 'A strategy has μ = 6% and σ = 12% annually. Kelly-optimal leverage and the resulting growth rate?',
    options: ['0.5×, 3%', '≈ 4.2×, ≈ 12.5%', '1×, 6%', '50×, 150%'],
    answer: 1,
    explain: '$L^* = 0.06/0.0144 \\approx 4.17$; $g^* = SR^2/2 = 0.5^2/2 = 12.5\\%$. In practice you’d run a fraction of that.',
  },
  {
    type: 'code',
    prompt: 'Compute historical 99% VaR and Expected Shortfall (as positive loss fractions) from daily returns.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def var_es(r, level=0.99):',
      '    r = np.asarray(r, float)',
      {
        options: ['    q = np.quantile(r, 1 - level)', '    q = np.quantile(r, level)', '    q = r.mean() - r.std()'],
        answer: 0,
        explain: 'The 1% quantile of returns (left tail).',
      },
      {
        options: ['    tail = r[r <= q]', '    tail = r[r >= q]', '    tail = r[r < 0]'],
        answer: 0,
        explain: 'The returns at or beyond the VaR threshold.',
      },
      {
        options: ['    return -q, -tail.mean()', '    return q, tail.mean()', '    return -q, -tail.min()'],
        answer: 0,
        explain: 'Report losses as positive numbers; ES is the average of the tail, not the single worst day.',
      },
    ],
    harness: `rng = np.random.default_rng(0)
v, e = var_es(rng.normal(0, 0.01, 200_000))
print(round(v, 4), round(e, 4))
assert abs(v - 0.02326) < 0.0005 and abs(e - 0.02665) < 0.0005 and e > v
print("✓ all tests passed")`,
  },
];
