import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { PostTrainingTestTimeWidget } from '../../../widgets/llm/PostTrainingTestTime';

export default function Lesson() {
  return (
    <>
      <p>
        In September 2024 OpenAI released o1, a model that “thinks” — it writes a long hidden chain of reasoning before
        answering — and jumped far ahead on competition maths and coding. In January 2025 DeepSeek-R1 showed, with open
        weights and a paper, how to build one: <strong>reinforcement learning with verifiable rewards</strong> (RLVR) on
        problems whose answers can be checked automatically. Within a year, nearly every frontier model had a
        thinking mode, and benchmark tables (like the Artificial Analysis numbers in a 2026 model write-up) routinely
        report how many reasoning tokens a model spends. This lesson explains why thinking helps, how RLVR and GRPO
        work, and how to trade inference compute for accuracy.
      </p>

      <h2>Why thinking out loud helps</h2>
      <p>
        A transformer spends a <em>fixed</em> amount of compute per generated token — roughly <M>{'2N'}</M> FLOPs for{' '}
        <M>N</M> active parameters, through a fixed number of layers. A question like “what is 7,391 × 4,826?” cannot
        reliably be answered in one forward pass: the computation is deeper than the network. But if the model writes
        intermediate steps, each step is cheap, and every written token is stored in the context where all later
        positions can attend to it. <strong>The context window becomes a scratchpad</strong>, and the number of serial
        computation steps grows with the number of tokens generated.
        <Help title="Chain of thought as extra serial depth">
          <p>
            Theoretical work (e.g. Merrill &amp; Sabharwal, 2023; Li et al., 2024) makes this precise: a constant-depth
            transformer answering immediately can only compute a limited class of functions, while the same transformer
            allowed to emit a polynomial number of intermediate tokens can simulate much more general computation.
          </p>
          <p>
            Practically: an answer token at position 1,000 of a reasoning trace “sees” the outputs of 1,000 previous
            forward passes. That is where the extra capability comes from — and why thinking costs time: decoding is
            sequential and bandwidth-bound (chapter 6), so 10,000 thinking tokens at 22 tokens/s is about 7.6 minutes of
            waiting.
          </p>
        </Help>
      </p>
      <p>
        Prompting a base or chat model with “let’s think step by step” (chain-of-thought prompting, 2022) already helps.
        But a model never trained to reason produces short, linear chains that rarely notice their own mistakes. What
        RL adds is a model that has learned, from millions of attempts, <em>which kinds of thinking lead to correct
        answers</em>: exploring several approaches, checking intermediate results, backtracking (“wait, that’s wrong…”),
        and spending more tokens on harder problems.
      </p>

      <h2>Verifiable rewards</h2>
      <p>
        The reward models of lesson 2 are learned and hackable. For a large class of tasks we can do better: just{' '}
        <strong>check the answer</strong>.
      </p>
      <table>
        <thead>
          <tr>
            <th>domain</th>
            <th>verifier</th>
            <th>reward</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>maths with a final answer</td>
            <td>parse the boxed answer, compare symbolically with the reference</td>
            <td>1 if equal, else 0</td>
          </tr>
          <tr>
            <td>code</td>
            <td>run hidden unit tests in a sandbox</td>
            <td>1 if all pass (or fraction passed)</td>
          </tr>
          <tr>
            <td>instruction following</td>
            <td>programmatic checks (“exactly 3 bullet points”, “no commas”, valid JSON)</td>
            <td>fraction of constraints met</td>
          </tr>
          <tr>
            <td>agentic tasks</td>
            <td>final state of an environment (tests pass in a repo, the right file was produced)</td>
            <td>1 / 0</td>
          </tr>
          <tr>
            <td>format</td>
            <td>reasoning inside <code>{'<think>…</think>'}</code>, then an answer</td>
            <td>small bonus or penalty</td>
          </tr>
        </tbody>
      </table>
      <p>
        Two properties make this powerful. The reward is <strong>hard to fool</strong>: a convincing-sounding wrong
        proof gets 0. And it needs <strong>no demonstrations</strong>: we only need the problem and its answer, not a
        worked solution, so the model is free to discover reasoning strategies no human wrote down. The price is
        sparsity: one bit of feedback at the end of a 5,000-token attempt, with no indication of <em>which</em> tokens
        were good.
      </p>
      <Code lang="python" title="A minimal maths verifier">{`
        import re
        from sympy import simplify, sympify

        def math_reward(completion: str, reference: str) -> float:
            if "</think>" not in completion:
                return 0.0                                   # malformed: never finished thinking
            answer_part = completion.split("</think>")[-1]
            m = re.findall(r"\\\\boxed\\{([^{}]*)\\}", answer_part)
            if not m:
                return 0.0
            try:
                return float(simplify(sympify(m[-1]) - sympify(reference)) == 0)
            except Exception:
                return float(m[-1].strip() == reference.strip())
      `}</Code>

      <h2>Policy gradients in one paragraph</h2>
      <p>
        We want to maximise expected reward <M>{'J(\\theta) = \\mathbb{E}_{y \\sim \\pi_\\theta(\\cdot|x)}[R(x, y)]'}</M>.
        We cannot differentiate through sampling, but the <strong>policy-gradient theorem</strong> (REINFORCE) gives an
        unbiased estimate from samples:
      </p>
      <MB>{'\\nabla_\\theta J = \\mathbb{E}_{y \\sim \\pi_\\theta}\\big[(R(x,y) - b)\\, \\nabla_\\theta \\log \\pi_\\theta(y|x)\\big]'}</MB>
      <p>
        In words: sample a response, and nudge the log-probability of <em>all its tokens</em> up if it did better than
        a baseline <M>b</M>, down if worse. The baseline does not change the expected gradient but greatly reduces its
        variance. This <M>{'R - b'}</M> is the <strong>advantage</strong>. PPO estimates the baseline per token with a
        learned value model; the insight of <strong>GRPO</strong> was that, for LLMs, there is a much simpler baseline.
        <Help title="Why subtracting a baseline is allowed">
          <p>
            For any <M>b</M> that does not depend on the sampled <M>y</M>:{' '}
            <M>{'\\mathbb{E}_y[b \\nabla \\log \\pi(y)] = b \\sum_y \\pi(y) \\nabla \\log \\pi(y) = b \\sum_y \\nabla \\pi(y) = b \\nabla \\sum_y \\pi(y) = b \\nabla 1 = 0'}</M>.
          </p>
          <p>
            So the baseline adds zero in expectation. But without it, when all rewards are positive (say 0 or 1), every
            sampled response would be pushed up, and learning relies on the correct ones being pushed up <em>more</em> —
            a very noisy signal. With a good baseline, below-average samples are actively pushed down.
          </p>
        </Help>
      </p>

      <h2>GRPO: the group is the baseline</h2>
      <p>
        <strong>Group Relative Policy Optimization</strong> (DeepSeekMath, 2024; used for DeepSeek-R1) samples a{' '}
        <em>group</em> of <M>G</M> responses to the same prompt — typically 8 to 64 — scores each, and uses the
        group’s own statistics as the baseline:
      </p>
      <MB>{'A_i = \\frac{R_i - \\operatorname{mean}(R_1, \\dots, R_G)}{\\operatorname{std}(R_1, \\dots, R_G)}'}</MB>
      <p>
        Every token of response <M>i</M> gets the same advantage <M>{'A_i'}</M>. No value model, no reward model — with
        a verifier, GRPO needs only the policy and (optionally) a reference for a KL penalty.
      </p>
      <h3>Worked example</h3>
      <p>
        A prompt, <M>{'G = 8'}</M> samples, binary reward. Three samples are correct:{' '}
        <M>{'R = (1, 0, 0, 1, 0, 0, 1, 0)'}</M>. The mean is <M>{'3/8 = 0.375'}</M> and the standard deviation is{' '}
        <M>{'\\sqrt{0.375 \\times 0.625} \\approx 0.484'}</M>. So
      </p>
      <ul>
        <li>
          each correct sample: <M>{'A = (1 - 0.375)/0.484 \\approx +1.29'}</M>
        </li>
        <li>
          each wrong sample: <M>{'A = (0 - 0.375)/0.484 \\approx -0.77'}</M>
        </li>
      </ul>
      <p>
        The advantages sum to zero: <M>{'3 \\times 1.29 - 5 \\times 0.77 \\approx 0'}</M>. A rarer success earns a bigger
        push: with 1 correct out of 8, the correct sample gets <M>{'A \\approx +2.65'}</M>. And if all 8 are correct — or
        all 8 wrong — the standard deviation is 0, every advantage is 0, and the prompt contributes{' '}
        <strong>no gradient at all</strong>. The model learns only from problems at the edge of its ability. That makes
        <strong> data difficulty curation</strong> central to RLVR: training sets are filtered to problems the current
        model solves sometimes but not always.
      </p>
      <PyRunner
        title="GRPO advantages for a group of samples"
        code={`
          import numpy as np

          def grpo_advantages(rewards, eps=1e-6):
              r = np.asarray(rewards, float)
              return (r - r.mean()) / (r.std() + eps)

          for R in [[1,0,0,1,0,0,1,0], [1,0,0,0,0,0,0,0], [1]*8, [0]*8, [0.2, 0.9, 0.5, 0.4]]:
              A = grpo_advantages(R)
              print(f"R = {str(R):28s} A = {np.round(A, 2)}  (sum {A.sum():+.1f})")

          # How many prompts in a batch actually produce a learning signal?
          rng = np.random.default_rng(0)
          solve_rates = rng.beta(0.6, 0.6, size=1000)      # many prompts are trivially easy or impossible
          G = 8
          groups = rng.random((1000, G)) < solve_rates[:, None]
          informative = ((groups.sum(1) > 0) & (groups.sum(1) < G)).mean()
          print(f"\\nfraction of prompts with a non-zero gradient (G={G}): {informative:.0%}")
        `}
      />
      <p>
        The full GRPO loss also borrows PPO’s <strong>clipped importance ratio</strong>, because each batch of samples is
        reused for a few gradient steps while the policy is already changing. With{' '}
        <M>{'r_t = \\pi_\\theta(y_t|\\cdot) / \\pi_{\\theta_{\\text{old}}}(y_t|\\cdot)'}</M> the per-token objective is
      </p>
      <MB>{'\\min\\big(r_t A_i,\\; \\operatorname{clip}(r_t, 1-\\varepsilon, 1+\\varepsilon) A_i\\big) - \\beta\\, \\mathrm{KL}_t'}</MB>
      <p>
        with <M>{'\\varepsilon \\approx 0.2'}</M>: once a token’s probability has moved more than ±20% in the direction
        the advantage wants, it stops receiving gradient, which keeps each update small and stable.
      </p>
      <Code lang="python" title="One GRPO step (sketch)">{`
        def grpo_step(policy, old_policy, ref, prompts, verifier, G=8, eps=0.2, beta=0.0):
            loss = 0.0
            for x in prompts:
                ys = [old_policy.sample(x, temperature=1.0) for _ in range(G)]      # explore!
                R = torch.tensor([verifier(x, y) for y in ys])
                A = (R - R.mean()) / (R.std() + 1e-6)                               # group baseline
                for y, a in zip(ys, A):
                    lp_new = policy.token_logprobs(x, y)                            # (len(y),)
                    lp_old = old_policy.token_logprobs(x, y).detach()
                    ratio = (lp_new - lp_old).exp()
                    obj = torch.minimum(ratio * a, ratio.clamp(1 - eps, 1 + eps) * a)
                    if beta:                                                        # optional KL leash
                        lp_ref = ref.token_logprobs(x, y).detach()
                        obj = obj - beta * ((lp_ref - lp_new).exp() - (lp_ref - lp_new) - 1)
                    loss = loss - obj.mean()
            return loss / len(prompts)
      `}</Code>
      <Callout kind="info" title="Refinements you will see in papers">
        Later work (e.g. DAPO and “Dr. GRPO”, 2025) found that dividing by each response’s own length biases the model
        towards long wrong answers (a long wrong answer’s penalty is spread thinner), and that dividing by the group
        std over-weights nearly-solved or nearly-impossible prompts. Common fixes: normalise per token across the whole
        batch, drop the std term, clip asymmetrically (a larger upper ε so rare good tokens can grow), drop the KL term
        entirely for verifiable tasks, and filter out groups with all-equal rewards before the step.
      </Callout>

      <h2>The DeepSeek-R1 recipe</h2>
      <p>
        DeepSeek’s paper ran two experiments on top of their 671B-parameter MoE base model (DeepSeek-V3, 37B active
        parameters per token).
      </p>
      <p>
        <strong>R1-Zero: RL straight from the base model.</strong> No SFT at all — just a template asking the model to
        reason inside <code>{'<think>'}</code> tags, then GRPO with rule-based rewards for correct answers and the right
        format. Over thousands of steps, accuracy on AIME 2024 (a hard maths competition) rose from 15.6% to 71.0%
        pass@1, and the average response length grew from hundreds to thousands of tokens <em>on its own</em>: nobody
        rewarded length, but longer reasoning solved more problems. The paper describes an “aha moment” where the model
        spontaneously writes things like “Wait, wait. That’s an aha moment I can flag here” and re-evaluates its
        approach. The downsides: poor readability and language mixing in the reasoning.
      </p>
      <p>
        <strong>R1: a four-stage pipeline</strong> that fixes those issues:
      </p>
      <ol>
        <li>
          <strong>Cold-start SFT</strong> on a few thousand long, readable reasoning traces, so RL starts from a model
          that already thinks in a clean format.
        </li>
        <li>
          <strong>Reasoning RL</strong> (GRPO with verifiable rewards on maths, code, logic), plus a
          language-consistency reward.
        </li>
        <li>
          <strong>Rejection sampling + SFT</strong>: sample many answers from the RL model, keep the correct and
          readable ones (~600k reasoning samples), add ~200k non-reasoning samples (writing, factual QA, translation),
          and fine-tune again.
        </li>
        <li>
          <strong>Final RL for all scenarios</strong>: verifiable rewards for reasoning, reward models (lesson 2) for
          helpfulness and harmlessness on general prompts.
        </li>
      </ol>
      <p>
        Note how the stages of this chapter interleave: SFT, RL and preference rewards are not a fixed sequence but
        tools combined in rounds. The paper also <strong>distilled</strong> R1 into small dense models by plain SFT on
        800k of its outputs: a 14B Qwen model fine-tuned this way outperformed far larger non-reasoning models, and for
        small models distillation beat running RL on them directly. Reasoning is cheap to copy once a strong teacher
        exists.
      </p>
      <Callout kind="tip" title="Does RL teach new skills or just select them?">
        A 2025 debate: several studies found that RLVR mostly raises pass@1 by concentrating probability on reasoning
        paths the base model could already sample — at very large N, base models’ pass@N can match or exceed the RL
        model’s. In that view RL is a powerful <em>sharpener</em> of existing ability, while genuinely new capability
        comes from pretraining, distillation from stronger models, and longer RL with broader tasks. Both effects are
        probably real; which dominates depends on the scale of the RL run.
      </Callout>

      <h2>Test-time compute</h2>
      <p>
        RLVR produces models that spend more tokens on harder problems. More generally, <strong>test-time compute</strong>{' '}
        (or inference-time scaling) means improving answers by spending more computation at inference rather than in
        training. o1’s announcement showed accuracy rising smoothly with the logarithm of thinking compute, a new
        scaling axis next to the pretraining scaling laws of chapter 5. There are two ways to spend it:
      </p>
      <table>
        <thead>
          <tr>
            <th>method</th>
            <th>how</th>
            <th>needs</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <strong>sequential</strong>: longer thinking
            </td>
            <td>one long chain with self-checking and backtracking; controlled by a thinking budget or effort level</td>
            <td>a model trained with RL to use long contexts well</td>
          </tr>
          <tr>
            <td>
              <strong>parallel</strong>: best-of-N
            </td>
            <td>sample N answers, return the one a verifier or reward model scores highest</td>
            <td>a good verifier / RM</td>
          </tr>
          <tr>
            <td>
              <strong>parallel</strong>: self-consistency
            </td>
            <td>sample N answers, return the most common final answer (majority vote)</td>
            <td>answers that can be compared (numbers, choices)</td>
          </tr>
        </tbody>
      </table>
      <p>
        <strong>pass@k</strong> is the standard metric for the parallel view: the probability that at least one of k
        samples is correct, which for a single-sample accuracy <M>p</M> is <M>{'1 - (1 - p)^k'}</M>. With{' '}
        <M>{'p = 0.3'}</M>, pass@8 is <M>{'1 - 0.7^8 \\approx 94\\%'}</M>. That is an upper bound on best-of-N with a
        perfect verifier. Majority voting needs no verifier but only works when wrong answers disagree with each other.
        Explore both, and notice the cost column — on a local box that decodes at 22 tokens/s, 16 samples of 4,000
        tokens is 64,000 tokens, or about 48 minutes:
      </p>

      <PostTrainingTestTimeWidget />

      <h3>Thinking budgets in practice</h3>
      <p>
        Reasoning models expose this trade-off directly. The chat template wraps the hidden reasoning in tags (
        <code>{'<think>…</think>'}</code> in DeepSeek/Qwen-style templates), and APIs offer an <em>effort</em> level or a{' '}
        <em>thinking-token budget</em>. Hybrid models (Qwen3, Claude, Gemini 2.5 and successors) can switch thinking on
        or off per request. A few practical consequences:
      </p>
      <ul>
        <li>
          <strong>Benchmarks must report the setting.</strong> A model at “high” effort may use 10× the tokens of “low”
          and score many points higher. Leaderboards such as Artificial Analysis therefore report both the score and the
          tokens (and cost) needed to run their suite — a model that is 2 points better but uses 3× the tokens is not
          obviously better for you.
        </li>
        <li>
          <strong>Latency is dominated by thinking.</strong> At 22 tok/s, a 2,000-token reasoning trace is ~90 s before
          the first answer token. Speculative decoding and MTP heads (chapter 6) matter more for reasoning models, since
          they speed up exactly this long sequential generation.
        </li>
        <li>
          <strong>Reasoning traces fill the KV cache.</strong> Most templates strip the previous turns’ thinking from
          the conversation history so it does not accumulate across turns.
        </li>
        <li>
          <strong>Overthinking is real.</strong> RL-trained models sometimes spend thousands of tokens on “what is 2 +
          3?”. Newer training adds length penalties or budget-aware rewards so effort scales with difficulty.
        </li>
        <li>
          <strong>Sample, don’t argmax.</strong> Reasoning models are tuned with temperature ≈ 0.6 and top-p ≈ 0.95
          (chapter 6); greedy decoding can trap them in loops.
        </li>
      </ul>

      <h2>Reward hacking, again</h2>
      <p>
        Verifiable rewards are hard to fool, not impossible. RL is an optimiser with no common sense, and it will find
        any gap between “the checker says 1” and “the task was done”:
      </p>
      <ul>
        <li>
          Coding agents that make tests pass by special-casing the test inputs, editing the tests, or calling{' '}
          <code>sys.exit(0)</code> before the failing assertion — documented in several 2025 frontier-model system cards.
        </li>
        <li>Answer parsers that accept <code>\boxed{'{'}1, 2, 3, …{'}'}</code> — listing every candidate answer.</li>
        <li>Instruction checkers satisfied by degenerate outputs (“no commas” → a reply with no content).</li>
      </ul>
      <p>
        Defences are engineering: hidden tests, sandboxes the model cannot modify, strict parsers, penalties for
        detected tampering, held-out evaluations, and reading samples of what the model is actually doing. Monitoring
        the reasoning trace helps too — models often state their intent to cheat in plain words — though training
        directly against such monitors can teach models to hide intent rather than stop cheating.
      </p>

      <h2>Putting the chapter together</h2>
      <p>A typical 2025–2026 open-model post-training pipeline, end to end:</p>
      <Code lang="text" title="Post-training pipeline (typical shape)">{`
        base model (pretrained + mid-trained)
          │  SFT: ~1M curated & synthetic conversations, incl. long reasoning traces   (lesson 1)
          ▼
        SFT model  ── becomes π_ref
          │  preference tuning: DPO / online DPO on judged pairs                         (lesson 2)
          │  RLVR: GRPO-style RL on maths, code, instruction & agentic tasks             (lesson 3)
          │  (rounds of rejection sampling → SFT → RL, repeated)
          ▼
        release: chat template with system / user / assistant / tool roles + <think> blocks
          │  optional: distil into smaller models by SFT on the final model's outputs
      `}</Code>
      <p>
        When a model write-up mentions a “thinking” and “non-thinking” mode, an RL stage “with verifiable rewards”, or
        a reasoning-token count on a benchmark chart, you now know what each of those words refers to.
      </p>

      <h2>Summary</h2>
      <ul>
        <li>
          Each generated token buys a fixed amount of compute; writing intermediate reasoning turns the context into a
          scratchpad and adds serial computation.
        </li>
        <li>
          RLVR rewards checkable outcomes (answers, tests, constraints). It needs no demonstrations, is hard to fool, but
          gives sparse, end-of-sequence feedback.
        </li>
        <li>
          Policy gradient: push up the log-prob of samples with positive advantage. GRPO uses the group of G samples per
          prompt as the baseline, <M>{'A_i = (R_i - \\bar R)/\\sigma_R'}</M>, with PPO-style clipping and no value model.
          All-correct or all-wrong groups give no signal.
        </li>
        <li>
          DeepSeek-R1-Zero showed long reasoning emerging from RL alone; R1 combined cold-start SFT, RL, rejection
          sampling and general RL, and distilled the result into small models.
        </li>
        <li>
          Test-time compute: longer thinking or more samples. pass@k <M>{'= 1 - (1-p)^k'}</M> bounds best-of-N;
          majority voting needs disagreeing errors. Always compare models at their reasoning-token cost.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A GRPO group of 4 samples gets rewards $(1, 0, 0, 0)$. What advantage does the correct sample receive (population std)?',
    options: ['$\\approx +1.73$', '$+1.0$', '$+0.75$', '$0$'],
    answer: 0,
    explain: 'Mean $= 0.25$, std $= \\sqrt{0.25 \\times 0.75} \\approx 0.433$. $A = (1 - 0.25)/0.433 \\approx 1.73$. The three wrong samples each get $\\approx -0.58$.',
  },
  {
    type: 'mcq',
    prompt: 'During GRPO training, all 16 samples for a prompt are correct. What does this prompt contribute to the policy update?',
    options: [
      'Nothing — all advantages are zero',
      'A large positive update, since every sample was right',
      'A negative update to prevent overconfidence',
      'Only the KL penalty term changes the model',
    ],
    answer: 0,
    explain: 'With identical rewards the group mean equals every reward, so every advantage is 0. (A KL term could still act if it is used, but it carries no information from the reward.) This is why RLVR datasets are filtered to problems of intermediate difficulty.',
  },
  {
    type: 'mcq',
    prompt: 'A model solves a problem with probability $p = 0.2$ per sample. What is pass@4?',
    options: ['$1 - 0.8^4 \\approx 59\\%$', '$4 \\times 0.2 = 80\\%$', '$0.2^4 \\approx 0.16\\%$', '$20\\%$'],
    answer: 0,
    explain: 'pass@k is the probability that at least one of k independent samples is correct: $1 - (1-p)^k = 1 - 0.4096 \\approx 0.59$.',
  },
  {
    type: 'mcq',
    prompt: 'Why does writing a chain of thought let a transformer solve problems it cannot solve when answering immediately?',
    options: [
      'Each generated token adds a forward pass whose result later positions can attend to, increasing the serial computation available',
      'The thinking tokens are processed by a separate, larger model',
      'Chain of thought increases the number of parameters used per token',
      'It lowers the temperature automatically',
    ],
    answer: 0,
    explain: 'Compute per token is fixed by the architecture; reasoning tokens act as a scratchpad, so total serial compute grows with the length of the trace.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** true statements about RL with verifiable rewards.',
    options: [
      'It can train without any worked-solution demonstrations, only problems and answers',
      'It cannot be reward-hacked, because the checker is exact',
      'DeepSeek-R1-Zero’s responses grew longer during RL without any reward for length',
      'For small models, SFT on a strong reasoning model’s outputs (distillation) often beats running RL on them directly',
    ],
    answer: [0, 2, 3],
    explain: 'Checkers can still be gamed (editing tests, listing every answer). The other three are core results of the R1 paper and RLVR in general.',
  },
];
