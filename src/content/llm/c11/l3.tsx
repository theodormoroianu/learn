import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { ApplicationsBenchNoiseWidget } from '../../../widgets/llm/ApplicationsBenchNoise';

export default function Lesson() {
  return (
    <>
      <p>
        Every model release comes with a table of numbers, and every architecture write-up ends with “how does it
        compare?”. Reading those numbers well is a skill of its own. A benchmark score is a measurement taken with a
        particular instrument — a set of questions, a prompt format, a grader, a harness, a reasoning setting — and it
        inherits all the instrument’s quirks. This lesson covers what the popular benchmarks measure, how they are
        scored, how noisy they are, how they get contaminated, and how to evaluate a model for your own use. It is the
        toolkit you need for the benchmark section of the capstone.
      </p>

      <h2>What benchmarks measure</h2>
      <p>
        Benchmarks have moved with the models. Each generation saturates the tests of the previous one, so the frontier
        keeps shifting toward harder, longer and more agentic tasks:
      </p>
      <table>
        <thead>
          <tr>
            <th>family</th>
            <th>examples</th>
            <th>format and grading</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>knowledge &amp; exam questions</td>
            <td>MMLU (2020), MMLU-Pro, GPQA Diamond (graduate-level science)</td>
            <td>multiple choice; exact match on the chosen letter</td>
          </tr>
          <tr>
            <td>maths</td>
            <td>GSM8K (grade school), MATH, AIME (competition problems)</td>
            <td>final numeric answer checked automatically</td>
          </tr>
          <tr>
            <td>hard frontier questions</td>
            <td>Humanity’s Last Exam (HLE)</td>
            <td>expert-written questions with short verifiable answers</td>
          </tr>
          <tr>
            <td>code generation</td>
            <td>HumanEval, LiveCodeBench</td>
            <td>generated function must pass hidden unit tests (pass@k)</td>
          </tr>
          <tr>
            <td>software engineering agents</td>
            <td>SWE-bench Verified, Terminal-Bench</td>
            <td>agent works in a container; success = the task’s tests pass</td>
          </tr>
          <tr>
            <td>long context</td>
            <td>needle-in-a-haystack, RULER</td>
            <td>retrieve or aggregate facts spread over a long input</td>
          </tr>
          <tr>
            <td>human preference</td>
            <td>LMArena (formerly Chatbot Arena)</td>
            <td>people vote between two anonymous answers; Elo / Bradley–Terry rating</td>
          </tr>
        </tbody>
      </table>
      <p>
        Two trends matter for 2026 reports. First, most headline benchmarks are now <strong>verifiable</strong>: an
        answer is checked by a program, not by a person, which makes them cheap to run — and also exactly the kind of
        signal RLVR trains on (chapter 9). Second, the most discriminating ones are <strong>agentic</strong>: the score
        belongs to a model <em>inside a harness</em> (lesson 2), not to the model alone.
      </p>

      <h2>How a score is computed</h2>
      <p>
        <strong>Multiple choice</strong> can be graded two ways. A base model is often scored by log-likelihood: compute{' '}
        <M>{'\\log p(\\text{option} \\mid \\text{question})'}</M> for each option (chapter 2, cross-entropy) and pick the
        highest. A chat model is instead asked to generate, and a parser extracts the letter. The two methods can differ by
        several points on the same model — one reason scores from different papers rarely match.
      </p>
      <p>
        <strong>Code</strong> is graded by running it. With sampling, a model may solve a problem in some attempts and
        not others, so code benchmarks report <strong>pass@k</strong>: the probability that at least one of <M>k</M>{' '}
        samples passes. Drawing exactly <M>k</M> samples gives a noisy estimate; the standard unbiased estimator draws{' '}
        <M>{'n \\ge k'}</M> samples, counts the <M>c</M> that pass, and computes
      </p>
      <MB>{'\\text{pass@}k = 1 - \\frac{\\binom{n-c}{k}}{\\binom{n}{k}}'}</MB>
      <p>
        — one minus the chance that a random subset of <M>k</M> of the <M>n</M> samples contains no passing one.
      </p>
      <p>
        <strong>Open-ended answers</strong> (summaries, chat) have no program to check them. The common solution is{' '}
        <strong>LLM-as-a-judge</strong>: a strong model compares or grades answers using a rubric. It correlates
        reasonably with human ratings but has known biases: it prefers the answer shown first (position bias), longer
        answers (verbosity bias) and answers in its own style (self-preference). Swap the order and average, and
        control for length.
      </p>
      <PyRunner
        title="pass@k and a bootstrap confidence interval"
        code={`
          import numpy as np
          from math import comb

          def pass_at_k(n, c, k):
              """Unbiased pass@k from n samples of which c passed."""
              if n - c < k: return 1.0
              return 1 - comb(n - c, k) / comb(n, k)

          # 10 samples per problem; how many passed, for 8 problems:
          passed = [10, 0, 3, 1, 7, 0, 10, 2]
          for k in (1, 5):
              print(f"pass@{k} =", round(np.mean([pass_at_k(10, c, k) for c in passed]), 3))

          # A benchmark of 200 questions, model right on 84 (42%). How sure are we?
          rng = np.random.default_rng(0)
          outcomes = np.array([1] * 84 + [0] * 116)
          boot = [rng.choice(outcomes, size=len(outcomes)).mean() for _ in range(5000)]
          lo, hi = np.percentile(boot, [2.5, 97.5])
          print(f"accuracy 42.0%, 95% bootstrap interval {100*lo:.1f}% .. {100*hi:.1f}%")
          print("normal approximation: +-", round(196 * np.sqrt(0.42 * 0.58 / 200), 1), "points")
        `}
      />

      <h2>Noise: how big a gap is a real gap?</h2>
      <p>
        A score on <M>n</M> questions is an average of <M>n</M> right/wrong outcomes. If the model’s “true” accuracy
        is <M>p</M>, the measured accuracy has standard error
      </p>
      <MB>{'\\mathrm{SE} = \\sqrt{\\frac{p(1-p)}{n}}'}</MB>
      <p>
        For <M>{'p = 0.42'}</M> and <M>{'n = 200'}</M> that is 3.5 points, so the 95% interval is about ±6.8 points —
        the bootstrap above agrees. Many headline benchmarks are this small: GPQA Diamond has 198 questions, and an
        AIME year has 30 problems, where one problem is 3.3 points. Agentic suites with a few dozen to a few hundred
        tasks are in the same range. Play with the widget to build intuition.
      </p>
      <ApplicationsBenchNoiseWidget />
      <p>
        On top of question sampling, there is <strong>run-to-run noise</strong>: reasoning models are sampled at
        temperature around 1 (the Mistral 5 card recommends <code>temperature=1.0</code>), so two runs of the same
        model on the same questions give different scores. Careful evaluators average several runs and report the
        number of repeats. Rules of thumb that follow:
      </p>
      <ul>
        <li>On a 200-question benchmark, treat gaps under about 5 points as “tied” unless a paired analysis says otherwise.</li>
        <li>An aggregate over many benchmarks is less noisy than any single one — but only if the components are independent measurements.</li>
        <li>Consistent wins across several unrelated benchmarks are much stronger evidence than one big win.</li>
      </ul>
      <Help title="Paired comparisons are tighter">
        <p>
          When models A and B answer the <em>same</em> questions, most questions are easy for both or hard for both.
          Those carry no information about the difference. A paired test (McNemar’s test, or a bootstrap over questions
          that resamples both models’ outcomes together) only looks at the questions where they disagree, and its
          interval is usually much narrower than the unpaired one in the widget.
        </p>
        <p>
          Example: on 200 questions, A is right on 84 and B on 76. If they disagree on only 20 questions (A wins 14, B
          wins 6), the gap of 8 points is fairly convincing (a sign test gives p ≈ 0.12 — still not decisive). If they
          disagree on 80 questions (44 vs 36) the same 8-point gap is plain noise.
        </p>
      </Help>

      <h2>Contamination</h2>
      <p>
        Pretraining corpora are scraped from the web (chapter 5, <em>Pretraining data</em>), and benchmark questions —
        with their answers — are on the web too: in the original repositories, in blog posts, in forum discussions. A
        model that saw a test question during training can score well by recall rather than skill. This is{' '}
        <strong>contamination</strong>, and it is hard to rule out because training data is rarely published.
      </p>
      <p>Signs and defences:</p>
      <ul>
        <li>
          <strong>Rephrased or fresh copies.</strong> GSM1k (Zhang et al., 2024) wrote 1,000 new problems in the style
          of GSM8K. Several models scored markedly lower on the new set than on the original — a sign of memorisation —
          while the strongest models held up.
        </li>
        <li>
          <strong>Time-stamped benchmarks.</strong> LiveCodeBench collects contest problems published <em>after</em> a
          model’s training cutoff. A drop in score for post-cutoff problems is a red flag.
        </li>
        <li>
          <strong>Private test sets.</strong> Independent evaluators keep some or all questions secret, so they cannot
          leak into training data (though repeated API evaluation can still leak them to a provider).
        </li>
        <li>
          <strong>n-gram overlap checks.</strong> Developers search their corpus for long overlaps with test items and
          remove them — the same deduplication machinery as in chapter 5.
        </li>
      </ul>
      <Callout kind="warn" title="Goodhart’s law, benchmark edition">
        “When a measure becomes a target, it ceases to be a good measure.” Even without literal contamination, a
        benchmark that everyone optimises for slowly stops measuring general ability: training data gets filtered to
        resemble it, RL environments get built around its task format, prompts get tuned for it. A model that is much
        better on the famous benchmarks than on fresh, private ones has probably been tuned to them.
      </Callout>

      <h2>Aggregate indices and independent evaluators</h2>
      <p>
        Model makers choose which benchmarks to report and how to run them, so independent evaluators have become the
        reference point. <strong>Artificial Analysis</strong> (AA), whose numbers the capstone uses, runs models
        through its own harness with fixed settings and combines several evaluations into indices. The Mistral 5 Nano
        model card lists, for example, the components of AA’s <em>Intelligence Index v5.0.2</em> (AA-Briefcase,
        AutomationBench-AA, GDP.pdf, FrontierCode 2.0-AA, Terminal-Bench 4.1, Terminal-Bench-Science, CritPt v2 Hard,
        AA-Omniscience and HLE-Diamond) and of its <em>Coding Agent Index v2.1</em>, defined as the equal-weight average
        of three agentic coding evaluations, each run in a coding-agent harness.
      </p>
      <p>Indices are convenient, but reading one correctly means checking a few things:</p>
      <table>
        <thead>
          <tr>
            <th>question</th>
            <th>why it matters</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Which version of the index?</td>
            <td>Versions change the set of benchmarks and weights. Scores from v4 and v5 are not comparable.</td>
          </tr>
          <tr>
            <td>Which settings?</td>
            <td>
              Reasoning effort (low / high / max), maximum output length, temperature. A “max” score uses many more
              tokens — and costs more — than a “low” score of the same model.
            </td>
          </tr>
          <tr>
            <td>Which harness, and what does it do at the limits?</td>
            <td>
              For agentic parts: tools, step limit, whether it compacts context (lesson 2). Failures caused by the harness
              are counted as model failures.
            </td>
          </tr>
          <tr>
            <td>Which components drive the gap?</td>
            <td>
              An index difference may come from one component. Look at the breakdown before concluding “model A is
              smarter”.
            </td>
          </tr>
          <tr>
            <td>Is the gap larger than the noise?</td>
            <td>The widget above applies to each component.</td>
          </tr>
        </tbody>
      </table>
      <p>
        Raschka’s notes, which you will read in lesson 4, do this nicely: they compare two models that are “pretty much
        tied” (40.38 vs 40.64), then immediately flag a harness caveat for one component, and later note that a gap on a
        second index cannot be attributed to the harnesses alone because the benchmark set also changed.
      </p>

      <h2>Evaluating a model yourself</h2>
      <p>
        Public benchmarks tell you about broad capability. Whether a model is good <em>for you</em> needs your own
        evaluation, and a small one goes a long way:
      </p>
      <ol>
        <li>
          <strong>Collect 50–300 real examples</strong> of the task, including hard and weird ones from your logs. Keep
          them private so they never leak into anyone’s training data.
        </li>
        <li>
          <strong>Write graders before prompts.</strong> Exact match, unit tests, a regex, a JSON-schema check, or an
          LLM judge with a written rubric. Spot-check the judge against your own labels on 30 items.
        </li>
        <li>
          <strong>Fix everything except the variable you test:</strong> prompt, temperature, reasoning effort, retrieval
          settings, harness.
        </li>
        <li>
          <strong>Report uncertainty</strong> (bootstrap interval) and run sampled models several times.
        </li>
        <li>
          <strong>Track cost and latency next to quality.</strong> A model 2 points better that is 3× slower and 5×
          more expensive may be the wrong choice — the capstone’s DGX Spark table is exactly this kind of comparison.
        </li>
        <li>
          <strong>Keep it as a regression test</strong> and rerun it whenever you change model, prompt or quantization
          (chapter 10): 4-bit weights rarely hurt general benchmarks much, but they can hurt your specific task.
        </li>
      </ol>
      <Code lang="python" title="The skeleton of a private eval">{`
        import json, statistics

        def evaluate(model, dataset, grader, runs=3):
            scores = []
            for _ in range(runs):                                   # average over sampling noise
                correct = [grader(model(ex["input"]), ex) for ex in dataset]
                scores.append(sum(correct) / len(correct))
            return statistics.mean(scores), statistics.stdev(scores) if runs > 1 else 0.0

        dataset = [json.loads(line) for line in open("my_eval.jsonl")]   # private, versioned
        grader = lambda out, ex: out.strip().lower() == ex["answer"].lower()
      `}</Code>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Two models score 44% and 40% on a 200-question benchmark. What is the most defensible conclusion?',
    options: ['The first model is clearly better', 'The gap is within the noise; you need a paired analysis or more questions', 'The second model is contaminated', 'The benchmark is broken'],
    answer: 1,
    explain: 'Each score has a standard error of about 3.5 points, so the 95% interval of the difference is roughly ±9.6 points (unpaired). A 4-point gap is not convincing on its own.',
  },
  {
    type: 'mcq',
    prompt: 'A model solves 3 of 10 samples on a coding problem. What is its unbiased pass@1 estimate for this problem?',
    options: ['0.1', '0.3', '0.7', '1.0'],
    answer: 1,
    explain: 'For $k=1$, $1 - \\binom{7}{1}/\\binom{10}{1} = 1 - 7/10 = 0.3$: pass@1 is simply the fraction of passing samples.',
  },
  {
    type: 'mcq',
    prompt: 'A model scores much higher on GSM8K than on GSM1k, a freshly written set of problems in the same style. What does this most suggest?',
    options: ['Contamination or over-fitting to the original benchmark', 'GSM1k is harder by design', 'The model has a short context window', 'Random noise always explains it'],
    answer: 0,
    explain: 'GSM1k was built to match GSM8K’s difficulty. A large drop on the fresh copy points to memorisation of, or tuning to, the original test set.',
  },
  {
    type: 'mcq',
    prompt: 'Which of these must match before you compare two models’ scores on an aggregate index? (select all that apply)',
    options: ['The index version', 'The reasoning-effort setting (or at least know it)', 'The harness for agentic components', 'The models’ parameter counts'],
    answer: [0, 1, 2],
    explain: 'Version, settings and harness define the measurement. Parameter counts are a property of the models, not of the measurement — comparing different-sized models is often the point.',
  },
  {
    type: 'mcq',
    prompt: 'An LLM judge prefers whichever answer is shown first. What is the standard mitigation?',
    options: ['Use a bigger judge', 'Evaluate each pair in both orders and average', 'Lower the temperature of the models being judged', 'Only judge short answers'],
    answer: 1,
    explain: 'Position bias cancels out if each comparison is run twice with the order swapped. Length and self-preference biases need separate controls.',
  },
];
