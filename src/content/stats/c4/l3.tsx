import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { MultipleTestingWidget, PowerWidget } from '../../../widgets/stats/Inference';

export default function Lesson() {
  return (
    <>
      <p>
        Hypothesis testing asks: <em>could this result plausibly be due to chance alone?</em> It is the main defence
        against fooling yourself with noise — and, misused, one of the main ways to fool yourself.
      </p>

      <h2>The recipe</h2>
      <ol>
        <li>
          State a <strong>null hypothesis</strong> <M>{'H_0'}</M> (“the strategy’s true mean return is 0”) and an{' '}
          <strong>alternative</strong> <M>{'H_1'}</M> (“it is positive”).
        </li>
        <li>
          Choose a <strong>test statistic</strong> whose distribution under <M>{'H_0'}</M> is known. For a mean:
          <MB>{'t = \\frac{\\bar x - 0}{s/\\sqrt{n}} \\;\\sim\\; t_{n-1} \\text{ under } H_0'}</MB>
        </li>
        <li>
          Compute the <strong>p-value</strong>: the probability, <em>assuming <M>{'H_0'}</M> is true</em>, of a statistic
          at least as extreme as the one observed.
        </li>
        <li>
          Reject <M>{'H_0'}</M> if <M>{'p < \\alpha'}</M> (the significance level, often 5%).
        </li>
      </ol>
      <p>
        For annualised Sharpe ratios there’s a handy shortcut: <M>{'t \\approx \\widehat{SR}\\sqrt{T}'}</M> with{' '}
        <M>T</M> in years. A Sharpe of 1 over 4 years gives <M>{'t \\approx 2'}</M>.
      </p>
      <Callout kind="warn" title="What a p-value is not">
        <ul style={{ margin: 0 }}>
          <li>
            It is <strong>not</strong> the probability that <M>{'H_0'}</M> is true. That needs a prior — remember Bayes:
            if real edges are rare, most “significant” results are still false positives.
          </li>
          <li>
            It is <strong>not</strong> a measure of effect size. A tiny, useless edge becomes “highly significant” with
            enough data.
          </li>
          <li>
            <M>{'p = 0.06'}</M> is not “no effect”; <M>{'p = 0.04'}</M> is not proof.
          </li>
        </ul>
      </Callout>

      <h2>Two kinds of error</h2>
      <table>
        <thead>
          <tr>
            <th />
            <th>
              <M>{'H_0'}</M> true (no edge)
            </th>
            <th>
              <M>{'H_1'}</M> true (real edge)
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Reject <M>{'H_0'}</M></td>
            <td>
              <strong>Type I error</strong> (false positive), probability α
            </td>
            <td>Correct — probability = power</td>
          </tr>
          <tr>
            <td>Don’t reject</td>
            <td>Correct</td>
            <td>
              <strong>Type II error</strong> (false negative), probability β = 1 − power
            </td>
          </tr>
        </tbody>
      </table>

      <h2>Power: can your test even see the effect?</h2>
      <p>
        <strong>Power</strong> is the probability of rejecting <M>{'H_0'}</M> when the effect is real. It grows with the
        effect size and the amount of data, and shrinks with a stricter α.
      </p>
      <PowerWidget />
      <p>
        The sobering result: to detect a true Sharpe of 0.5 (a good strategy) with 80% power at 5% one-sided needs about
        25 years of daily data. Most track records are too short to tell skill from luck on their own.
      </p>

      <h2>Multiple testing: the backtest overfitting trap</h2>
      <p>
        Test one useless strategy at α = 5% and you have a 5% chance of a false positive. Test 100 and you expect five —
        and the best of them will look excellent. Every parameter sweep, every variant tried, every “let’s also add this
        filter” is another test.
      </p>
      <MultipleTestingWidget />
      <p>
        The probability of at least one false positive among <M>K</M> independent tests is{' '}
        <M>{'1 - (1-\\alpha)^K'}</M>: 64% for <M>K = 20</M>.
        <Help title="Corrections: Bonferroni, Holm, Benjamini–Hochberg, deflated Sharpe">
          <ul>
            <li>
              <strong>Bonferroni</strong>: test each hypothesis at <M>{'\\alpha/K'}</M>. Controls the family-wise error
              rate (probability of any false positive). Simple and conservative.
            </li>
            <li>
              <strong>Holm</strong>: a step-down version of Bonferroni that is uniformly more powerful.
            </li>
            <li>
              <strong>Benjamini–Hochberg</strong>: controls the false discovery rate (expected fraction of false
              positives among discoveries). Sort p-values <M>{'p_{(1)} \\le \\dots \\le p_{(K)}'}</M> and reject the
              largest <M>k</M> with <M>{'p_{(k)} \\le \\tfrac{k}{K}\\alpha'}</M> (and all smaller ones).
            </li>
            <li>
              <strong>Deflated Sharpe ratio</strong> (Bailey &amp; López de Prado): adjusts the observed Sharpe for the
              number of trials, the variance of results across trials, skewness, kurtosis and sample length. The
              expected maximum Sharpe of <M>K</M> useless strategies grows roughly like{' '}
              <M>{'\\sqrt{2\\ln K / T}'}</M>.
            </li>
            <li>
              Best practice: decide the hypothesis before looking, keep a real <strong>out-of-sample</strong> period
              untouched, and record how many things you tried.
            </li>
          </ul>
        </Help>
      </p>
      <PyRunner
        code={`
          import numpy as np
          from statistics import NormalDist

          rng = np.random.default_rng(7)
          K, T = 100, 2 * 252
          rets = rng.normal(0, 0.01, size=(K, T))          # 100 strategies, zero true edge
          t = rets.mean(axis=1) / (rets.std(axis=1, ddof=1) / np.sqrt(T))
          p = 1 - np.array([NormalDist().cdf(x) for x in t])          # one-sided p-values

          print("naive discoveries (p < 0.05):", int((p < 0.05).sum()))
          print("Bonferroni discoveries:      ", int((p < 0.05 / K).sum()))

          # Benjamini-Hochberg at FDR 5%
          order = np.argsort(p)
          passed = p[order] <= 0.05 * np.arange(1, K + 1) / K
          k = passed.nonzero()[0].max() + 1 if passed.any() else 0
          print("Benjamini-Hochberg discoveries:", k)

          best = t.argmax()
          print(f"best 'strategy' Sharpe: {t[best] / np.sqrt(T / 252):.2f} (true Sharpe 0)")
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A backtest gives p = 0.03 for “mean return > 0”. What does this mean?',
    options: [
      'There is a 3% chance the strategy has no edge',
      'If the strategy had no edge, a result at least this good would occur 3% of the time',
      'The strategy will be profitable 97% of the time',
      'The edge is 3%',
    ],
    answer: 1,
    explain: 'A p-value is computed assuming H₀ is true. It is not P(H₀ | data).',
  },
  {
    type: 'mcq',
    prompt: 'A strategy has an annualised Sharpe of 0.8 over 4 years. Approximate t-statistic?',
    options: ['0.8', '1.6', '3.2', '0.2'],
    answer: 1,
    explain: '$t \\approx SR\\sqrt{T} = 0.8 \\cdot 2 = 1.6$ — not significant at 5% (one-sided critical value 1.645).',
  },
  {
    type: 'mcq',
    prompt: 'You try 50 parameter combinations and report the best one, which has p = 0.01. Why is that misleading?',
    options: [
      'p-values can’t be below 0.05',
      'With 50 tries you expect several p < 0.05 by luck; the selected p-value ignores the search',
      'The sample is too large',
      'It isn’t misleading',
    ],
    answer: 1,
    explain: 'Selection bias / data snooping. Adjust for the number of trials or validate out-of-sample.',
  },
  {
    type: 'mcq',
    prompt: 'Which actions increase the power of a test?',
    options: ['Collecting more data', 'A larger true effect', 'Lowering α from 5% to 0.1%', 'Reducing noise in the measurement'],
    answer: [0, 1, 3],
    explain: 'A stricter α moves the rejection threshold outwards and reduces power.',
  },
  {
    type: 'code',
    prompt: 'Implement the Benjamini–Hochberg procedure: return a boolean array marking which hypotheses are rejected at FDR level q.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def benjamini_hochberg(p, q=0.05):',
      '    p = np.asarray(p)',
      '    K = len(p)',
      {
        options: ['    order = np.argsort(p)', '    order = np.argsort(-p)', '    order = np.arange(K)'],
        answer: 0,
        explain: 'Sort p-values ascending.',
      },
      {
        options: [
          '    ok = p[order] <= q * np.arange(1, K + 1) / K',
          '    ok = p[order] <= q / K',
          '    ok = p[order] <= q * np.arange(K) / K',
        ],
        answer: 0,
        explain: 'Compare the k-th smallest p-value with k·q/K (k starting at 1). `q/K` would be Bonferroni.',
      },
      '    reject = np.zeros(K, dtype=bool)',
      '    if ok.any():',
      {
        options: ['        k = np.nonzero(ok)[0].max()', '        k = np.nonzero(ok)[0].min()', '        k = ok.sum()'],
        answer: 0,
        explain: 'Find the LARGEST k that passes; everything up to it is rejected, even if some smaller ones failed their own threshold.',
      },
      '        reject[order[: k + 1]] = True',
      '    return reject',
    ],
    harness: `p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
r = benjamini_hochberg(p, 0.05)
print(r)
assert r.tolist() == [True, True] + [False] * 8
r2 = benjamini_hochberg([0.01, 0.02, 0.03, 0.04], 0.05)
assert r2.all()
print("✓ all tests passed")`,
  },
];
