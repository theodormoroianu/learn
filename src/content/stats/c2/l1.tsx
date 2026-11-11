import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { BayesWidget } from '../../../widgets/stats/Probability';

export default function Lesson() {
  return (
    <>
      <p>
        Probability is the mathematics of uncertainty. A handful of rules — and one theorem in particular — are enough
        to avoid most of the reasoning errors that cost traders money.
      </p>

      <h2>Events and the basic rules</h2>
      <p>
        An <strong>event</strong> is a set of outcomes (“the stock closes up”, “the order is filled”). Probabilities
        satisfy <M>{'0 \\le P(A) \\le 1'}</M>, the certain event has probability 1, and for events that can’t happen
        together (disjoint events) probabilities add. Everything else follows:
      </p>
      <MB>{'P(A^c) = 1 - P(A) \\qquad P(A \\cup B) = P(A) + P(B) - P(A \\cap B)'}</MB>
      <p>
        The complement rule is the workhorse: “at least one of 10 independent strategies blows up, each with probability
        5%” is <M>{'1 - 0.95^{10} \\approx 40\\%'}</M>.
      </p>

      <h2>Conditional probability</h2>
      <p>
        <M>{'P(A \\mid B)'}</M> is the probability of <M>A</M> given that <M>B</M> happened: we restrict attention to the
        outcomes in <M>B</M>.
      </p>
      <MB>{'P(A \\mid B) = \\frac{P(A \\cap B)}{P(B)} \\qquad\\Longleftrightarrow\\qquad P(A \\cap B) = P(A \\mid B)\\,P(B)'}</MB>
      <p>
        Conditioning is everywhere: the probability of a fill <em>given</em> our queue position, the return distribution{' '}
        <em>given</em> high volatility, the default probability <em>given</em> a downgrade.
      </p>
      <Callout kind="warn" title="P(A | B) ≠ P(B | A)">
        The probability that a stock that crashed had high short interest is not the probability that a stock with high
        short interest crashes. Confusing the two (the “prosecutor’s fallacy”) is one of the most common errors in
        interpreting data.
      </Callout>

      <h2>Independence</h2>
      <p>
        <M>A</M> and <M>B</M> are <strong>independent</strong> if knowing one doesn’t change the probability of the other:{' '}
        <M>{'P(A \\mid B) = P(A)'}</M>, equivalently <M>{'P(A \\cap B) = P(A)P(B)'}</M>.
        <Help title="Independence in markets — and why it fails when it matters">
          <p>
            Many risk models assume that defaults, strategy losses or asset moves are independent, which makes joint
            probabilities tiny: if each of 5 assets has a 1% chance of a crash, independence gives{' '}
            <M>{'10^{-10}'}</M> for all five crashing together.
          </p>
          <p>
            In reality, crises create <strong>dependence</strong>: correlations jump towards 1 when everyone sells at
            once. The 2007 “quant quake” and the 2008 CDO losses were both underestimated because of assumed
            independence (or too-low correlation) in the tails.
          </p>
          <p>
            Note also that <em>uncorrelated</em> does not imply independent — two variables can have zero correlation and
            still be strongly dependent (e.g. a return and its square). See the correlation lesson.
          </p>
        </Help>
      </p>

      <h2>The law of total probability</h2>
      <p>If <M>{'B_1, \\dots, B_k'}</M> split the world into disjoint cases (regimes), then</p>
      <MB>{'P(A) = \\sum_{j} P(A \\mid B_j)\\, P(B_j)'}</MB>
      <p>
        Example: a strategy wins 60% of the time in calm markets (80% of days) and 30% in volatile ones (20% of days).
        Overall win rate: <M>{'0.6 \\cdot 0.8 + 0.3 \\cdot 0.2 = 0.54'}</M>.
      </p>

      <h2>Bayes’ theorem</h2>
      <p>Combining the definition of conditional probability with the law of total probability:</p>
      <MB>{'P(H \\mid D) = \\frac{P(D \\mid H)\\,P(H)}{P(D)} = \\frac{P(D \\mid H)\\,P(H)}{P(D \\mid H)P(H) + P(D \\mid H^c)P(H^c)}'}</MB>
      <p>
        Read it as: <strong>posterior ∝ likelihood × prior</strong>. It tells you how to update a belief{' '}
        <M>H</M> (hypothesis) after seeing data <M>D</M>. Crucially, the answer depends on the <strong>prior</strong>{' '}
        — the base rate — which intuition tends to ignore.
      </p>
      <BayesWidget />
      <p>
        With a 2% base rate, a detector with 90% sensitivity and 95% specificity is right only about 27% of the time
        when it fires. This is exactly the situation in alpha research: genuinely profitable strategies are rare, so most
        strategies that “pass a backtest” are false positives. We’ll quantify this in the hypothesis testing lesson.
      </p>
      <PyRunner
        code={`
          def posterior(prior, sensitivity, specificity):
              p_fire = sensitivity * prior + (1 - specificity) * (1 - prior)
              return sensitivity * prior / p_fire

          # Of all backtested ideas, suppose 5% have a real edge. Our backtest process
          # detects a real edge 80% of the time and wrongly accepts a useless idea 10% of the time.
          print(f"P(real edge | backtest passed) = {posterior(0.05, 0.80, 0.90):.1%}")

          # Sequential updating: the posterior after one test is the prior for the next (independent) test
          p = 0.05
          for i in range(3):
              p = posterior(p, 0.80, 0.90)
              print(f"after {i + 1} independent confirmations: {p:.1%}")
        `}
      />
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Five independent strategies each lose money in a given month with probability 40%. Probability that **all five** lose?',
    options: ['40%', '≈ 1%', '≈ 8%', '≈ 92%'],
    answer: 1,
    explain: '$0.4^5 \\approx 0.0102$.',
  },
  {
    type: 'mcq',
    prompt: 'Same five strategies: probability that **at least one** loses?',
    options: ['≈ 92%', '≈ 40%', '≈ 60%', '≈ 8%'],
    answer: 0,
    explain: 'Complement: $1 - 0.6^5 \\approx 0.92$.',
  },
  {
    type: 'mcq',
    prompt: 'A fraud detector flags 99% of fraudulent trades and 1% of legitimate ones. 0.1% of trades are fraudulent. A trade is flagged. Probability it is fraud?',
    options: ['99%', '≈ 50%', '≈ 9%', '1%'],
    answer: 2,
    explain: '$\\frac{0.99 \\cdot 0.001}{0.99 \\cdot 0.001 + 0.01 \\cdot 0.999} \\approx 0.09$. False alarms from the huge majority of legitimate trades dominate.',
  },
  {
    type: 'mcq',
    prompt: 'Which statements are correct?',
    options: [
      '$P(A \\mid B) = P(B \\mid A)$ in general',
      'If A and B are independent, $P(A \\cap B) = P(A)P(B)$',
      'Disjoint events with positive probability are independent',
      '$P(A) = P(A \\mid B)P(B) + P(A \\mid B^c)P(B^c)$',
    ],
    answer: [1, 3],
    explain: 'Disjoint events are maximally *dependent*: if one happens, the other cannot.',
  },
  {
    type: 'code',
    prompt: 'Implement Bayes’ rule for a binary hypothesis and update sequentially over several independent signals.',
    lang: 'python',
    lines: [
      'def update(prior, p_signal_if_true, p_signal_if_false):',
      {
        options: [
          '    num = p_signal_if_true * prior',
          '    num = p_signal_if_true',
          '    num = prior * (1 - p_signal_if_true)',
        ],
        answer: 0,
        explain: 'Likelihood × prior.',
      },
      {
        options: [
          '    den = num + p_signal_if_false * (1 - prior)',
          '    den = p_signal_if_true + p_signal_if_false',
          '    den = 1 - num',
        ],
        answer: 0,
        explain: 'Total probability of seeing the signal: from the true case plus from the false case.',
      },
      '    return num / den',
      '',
      'def update_all(prior, signals):',
      '    p = prior',
      '    for p_true, p_false in signals:',
      {
        options: ['        p = update(p, p_true, p_false)', '        p = update(prior, p_true, p_false)', '        p *= p_true'],
        answer: 0,
        explain: 'Each posterior becomes the prior for the next (independent) signal.',
      },
      '    return p',
    ],
    harness: `print(round(update(0.02, 0.9, 0.05), 4))
assert abs(update(0.02, 0.9, 0.05) - 0.018 / (0.018 + 0.049)) < 1e-12
p = update_all(0.5, [(0.8, 0.2), (0.8, 0.2)])
print(round(p, 4))
assert abs(p - 16 / 17) < 1e-12
print("✓ all tests passed")`,
  },
];
