import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { BinomialWidget } from '../../../widgets/stats/Distributions';

export default function Lesson() {
  return (
    <>
      <p>
        A few named distribution families model a surprising amount of the world. Recognising them lets you compute
        probabilities in closed form, check whether data behaves as expected, and spot when it doesn’t. This lesson
        covers the discrete ones — counts of things.
      </p>

      <h2>Bernoulli: one yes/no trial</h2>
      <p>
        <M>{'X \\sim \\text{Bernoulli}(p)'}</M> is 1 with probability <M>p</M> and 0 otherwise.{' '}
        <M>{'\\mathbb{E}X = p'}</M>, <M>{'\\operatorname{Var} X = p(1-p)'}</M>. A trade being profitable, an order
        being filled, a day closing up — each is a Bernoulli trial.
      </p>

      <h2>Binomial: number of successes in n trials</h2>
      <MB>{'P(X = k) = \\binom{n}{k} p^k (1-p)^{n-k}, \\qquad \\mathbb{E}X = np, \\quad \\operatorname{Var}X = np(1-p)'}</MB>
      <p>
        <M>{'\\binom{n}{k}'}</M> counts the ways to choose which <M>k</M> of the <M>n</M> trials succeed; each specific
        arrangement has probability <M>{'p^k(1-p)^{n-k}'}</M>. The trials must be <strong>independent</strong> with the{' '}
        <strong>same</strong> <M>p</M>.
      </p>
      <BinomialWidget />
      <Callout kind="info" title="Is a 55% hit rate skill or luck?">
        Over 100 trades with no edge (p = 0.5), the number of winners has mean 50 and standard deviation 5. Getting 55
        winners is just one standard deviation above chance — entirely ordinary. Over 1,000 trades, 550 winners is 3.2
        standard deviations above 500: now it’s hard to explain by luck. The same hit rate means very different things
        depending on <M>n</M>.
      </Callout>

      <h2>Geometric: waiting for the first success</h2>
      <p>
        The number of trials until the first success: <M>{'P(X = k) = (1-p)^{k-1}p'}</M>, mean <M>{'1/p'}</M>. If each
        day has a 2% chance of a margin call, the expected wait is 50 days — but the distribution is very spread out,
        and it is <strong>memoryless</strong>: having survived 40 days doesn’t make the event any more “due”.
        <Help title="Memorylessness and the gambler's fallacy">
          <p>
            For a geometric variable, <M>{'P(X > s + t \\mid X > s) = P(X > t)'}</M>. The process has no memory: past
            failures don’t change future probabilities.
          </p>
          <p>
            The <strong>gambler’s fallacy</strong> is believing otherwise — “red has come up 8 times, black is due”. For
            independent trials nothing is ever due. In markets, though, outcomes are often <em>not</em> independent
            (volatility clusters, trends persist), so check the assumption against the data rather than taking either
            side on faith.
          </p>
        </Help>
      </p>

      <h2>Poisson: counts of rare events</h2>
      <MB>{'P(N = k) = e^{-\\lambda}\\frac{\\lambda^k}{k!}, \\qquad \\mathbb{E}N = \\operatorname{Var}N = \\lambda'}</MB>
      <p>
        The number of events in a fixed interval when events happen independently at a constant average rate{' '}
        <M>\lambda</M>: trades per second in a quiet stock, order cancellations per minute, defaults per year in a large
        portfolio. It is the limit of the binomial with many trials and a small <M>p</M> (<M>{'\\lambda = np'}</M>).
      </p>
      <p>
        A quick diagnostic: for Poisson counts, variance ≈ mean. Real trade counts usually show variance ≫ mean (
        <strong>overdispersion</strong>), because activity clusters — news, auctions, algorithms reacting to each other.
        Models like the Hawkes process capture that self-excitation.
      </p>
      <PyRunner
        code={`
          import numpy as np
          from math import comb

          # Probability of >= 55 winners out of 100 trades with no edge
          p_tail = sum(comb(100, k) * 0.5**100 for k in range(55, 101))
          print(f"P(X >= 55 | p=0.5, n=100)   = {p_tail:.3f}")
          p_tail_1000 = sum(comb(1000, k) * 0.5**1000 for k in range(550, 1001))
          print(f"P(X >= 550 | p=0.5, n=1000) = {p_tail_1000:.6f}")

          # Poisson check on simulated trade counts: clustered activity => variance >> mean
          rng = np.random.default_rng(1)
          calm = rng.poisson(5, 900)                  # constant rate
          busy = rng.poisson(rng.gamma(2, 2.5, 900))  # rate itself random (clustered)
          for name, c in [("constant rate", calm), ("clustered", busy)]:
              print(f"{name:14s} mean {c.mean():.2f}  var {c.var():.2f}  dispersion {c.var() / c.mean():.2f}")
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Each of 10 independent orders fills with probability 0.8. Expected number of fills and standard deviation?',
    options: ['8 and 1.26', '8 and 1.6', '8 and 0.4', '10 and 0.8'],
    answer: 0,
    explain: 'Mean $np = 8$, variance $np(1-p) = 1.6$, std ≈ 1.26.',
  },
  {
    type: 'mcq',
    prompt: 'Trades arrive at an average of 3 per second (Poisson). Probability of a second with no trades?',
    options: ['≈ 5%', '0', '≈ 33%', '≈ 22%'],
    answer: 0,
    explain: '$e^{-3} \\approx 0.0498$.',
  },
  {
    type: 'mcq',
    prompt: 'For a Poisson variable, what is the relationship between mean and variance?',
    options: ['Variance = mean²', 'Variance = mean', 'Variance = √mean', 'They are unrelated'],
    answer: 1,
    explain: 'Both equal λ. A variance much larger than the mean signals overdispersion (clustering).',
  },
  {
    type: 'mcq',
    prompt: 'A system has a 1% chance per day of failing, independently. It has run 200 days without failing. Probability it fails tomorrow?',
    options: ['1%', 'Higher — it’s overdue', 'Lower — it has proven reliable', '200%'],
    answer: 0,
    explain: 'Independence + constant probability ⇒ memoryless. (If you’re *unsure* of the true rate, 200 clean days should actually lower your estimate of it — that’s Bayesian updating.)',
  },
  {
    type: 'code',
    prompt: 'Compute the binomial probability $P(X \\ge k)$ exactly using `math.comb`.',
    lang: 'python',
    lines: [
      'from math import comb',
      '',
      'def binom_tail(k, n, p):',
      {
        options: [
          '    return sum(comb(n, j) * p**j * (1 - p)**(n - j) for j in range(k, n + 1))',
          '    return sum(comb(n, j) * p**j * (1 - p)**(n - j) for j in range(k, n))',
          '    return comb(n, k) * p**k * (1 - p)**(n - k)',
        ],
        answer: 0,
        explain: 'Sum the pmf over all j from k up to and including n. Option 3 is only $P(X = k)$.',
      },
    ],
    harness: `print(round(binom_tail(55, 100, 0.5), 4))
assert abs(binom_tail(0, 10, 0.3) - 1) < 1e-12
assert abs(binom_tail(10, 10, 0.5) - 0.5**10) < 1e-15
assert abs(binom_tail(55, 100, 0.5) - 0.1841) < 1e-3
print("✓ all tests passed")`,
  },
];
