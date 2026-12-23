import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { InferenceSamplingWidget } from '../../../widgets/llm/InferenceSampling';

export default function Lesson() {
  return (
    <>
      <p>
        A trained language model does not output text. Given a sequence of tokens it outputs one vector of{' '}
        <strong>logits</strong> — a score for every token in the vocabulary — which softmax turns into a probability
        distribution over the next token (chapter 2). Turning that stream of distributions into an actual piece of text
        is the job of the <strong>decoding strategy</strong>, and it is the first thing you control when you run a model.
        The same weights can produce crisp code, rambling repetition or creative prose depending on a few numbers:
        temperature, top-k, top-p, min-p. This lesson explains exactly what each of them does and why.
      </p>

      <h2>The generation loop</h2>
      <p>
        Every LLM generates text with the same <strong>autoregressive</strong> loop: run the model on the tokens so far,
        take the logits at the <em>last</em> position, choose a token, append it, repeat until a stop condition fires.
      </p>
      <Code lang="python" title="Autoregressive generation (no KV cache yet — that is lesson 2)">{`
        def generate(model, ids, max_new_tokens, choose, eos_id, stop_strings=()):
            for _ in range(max_new_tokens):
                logits = model(ids)[-1]          # (vocab,) scores for the NEXT token
                next_id = choose(logits)         # <- the decoding strategy lives here
                ids.append(next_id)
                if next_id == eos_id:            # model says "I am done"
                    break
                text = tokenizer.decode(ids)
                if any(text.endswith(s) for s in stop_strings):
                    break                        # caller-defined stop sequence
            return ids
      `}</Code>
      <p>Three things to notice:</p>
      <ul>
        <li>
          <strong>One forward pass per token.</strong> A 500-token answer needs 500 sequential passes; they cannot run
          in parallel, because each pass needs the token chosen by the previous one. This is why generation is slow, and
          why the rest of this chapter exists.
        </li>
        <li>
          <strong>Stopping is part of decoding.</strong> Generation ends on an end-of-sequence token (for chat models,
          the end-of-turn token of the chat template, chapter 9), on a user-supplied stop string, or when{' '}
          <code>max_new_tokens</code> runs out. A truncated answer usually means the last one.
        </li>
        <li>
          <strong>
            <code>choose</code> is a free design choice.
          </strong>{' '}
          Training only taught the model to predict distributions; nothing in training says how to pick from them.
        </li>
      </ul>

      <h2>Greedy decoding</h2>
      <p>
        The simplest choice: always take the most likely token, <M>{'\\arg\\max_i z_i'}</M>. It is deterministic, fast,
        and often fine for short, factual or highly constrained output (a number, a classification label, a code
        completion). But it has two problems.
      </p>
      <p>
        <strong>1. Greedy is not the most likely sequence.</strong> Picking the best token at each step can lead into a
        branch where every continuation is weak. A two-step example:
      </p>
      <table>
        <thead>
          <tr>
            <th>first token</th>
            <th>p(first)</th>
            <th>best second token</th>
            <th>p(second | first)</th>
            <th>sequence probability</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>A</td>
            <td>0.6</td>
            <td>A → x</td>
            <td>0.3 (the rest spread over many tokens)</td>
            <td>0.6 × 0.3 = 0.18</td>
          </tr>
          <tr>
            <td>B</td>
            <td>0.4</td>
            <td>B → y</td>
            <td>0.9</td>
            <td>
              <strong>0.4 × 0.9 = 0.36</strong>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        Greedy commits to A (0.6 &gt; 0.4) and ends with a sequence half as likely as “B y”.{' '}
        <strong>Beam search</strong> fixes this by keeping the <M>b</M> best partial sequences (by summed
        log-probability) at every step instead of one. With <M>{'b = 2'}</M> it would keep both A and B, extend both,
        and find “B y”.
      </p>
      <p>
        <strong>2. The most likely text is bad text.</strong> Surprisingly, finding higher-probability sequences makes
        open-ended generation <em>worse</em>. Holtzman et al. (2019, “The Curious Case of Neural Text Degeneration”)
        showed that greedy and beam search produce bland, generic text that falls into repetition loops (“I don’t know. I
        don’t know. I don’t know…”), while human text is full of individually unlikely word choices. Once a phrase has
        been repeated, the model — which has learned that text tends to stay consistent — rates repeating it again as
        even more likely, so the loop reinforces itself.
      </p>
      <Callout kind="info" title="Where beam search survived">
        Beam search remains standard in tasks with one “correct” output, such as machine translation and speech
        recognition. For chat models it is essentially unused: it multiplies the cost by the beam width, and the
        diversity of sampling turns out to be a feature. Reasoning models in particular are usually run with sampling
        — their model cards warn that greedy decoding can trap them in endless repetition.
      </Callout>

      <h2>Sampling and temperature</h2>
      <p>
        The alternative is to <strong>sample</strong>: draw the next token at random with the model’s probabilities.
        In the widget below, “toast” is then chosen about 29% of the time and “eggs” 21%, exactly as often as the
        model believes they should be. Sampling is how you get diverse
        answers to the same prompt, and it is what reinforcement learning and best-of-n selection rely on (chapter 9).
      </p>
      <p>
        The <strong>temperature</strong> <M>T</M> reshapes the distribution before sampling by dividing every logit:
      </p>
      <MB>{'p_i(T) = \\frac{e^{z_i / T}}{\\sum_j e^{z_j / T}}'}</MB>
      <p>Worked example with three logits <M>{'z = (2, 1, 0)'}</M>:</p>
      <table>
        <thead>
          <tr>
            <th>T</th>
            <th>
              <M>{'z/T'}</M>
            </th>
            <th>
              <M>{'e^{z/T}'}</M>
            </th>
            <th>probabilities</th>
            <th>effect</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>0.5</td>
            <td>(4, 2, 0)</td>
            <td>(54.6, 7.39, 1) → sum 63.0</td>
            <td>(0.867, 0.117, 0.016)</td>
            <td>sharper, towards greedy</td>
          </tr>
          <tr>
            <td>1</td>
            <td>(2, 1, 0)</td>
            <td>(7.39, 2.72, 1) → sum 11.1</td>
            <td>(0.665, 0.245, 0.090)</td>
            <td>the model’s own distribution</td>
          </tr>
          <tr>
            <td>2</td>
            <td>(1, 0.5, 0)</td>
            <td>(2.72, 1.65, 1) → sum 5.37</td>
            <td>(0.506, 0.307, 0.186)</td>
            <td>flatter, towards uniform</td>
          </tr>
        </tbody>
      </table>
      <p>
        A logit gap of <M>{'\\Delta'}</M> becomes a probability ratio of <M>{'e^{\\Delta/T}'}</M>. As{' '}
        <M>{'T \\to 0'}</M> the ratio explodes and sampling becomes greedy (so “temperature 0” in APIs means greedy); as{' '}
        <M>{'T \\to \\infty'}</M> every token becomes equally likely. Temperature never changes the <em>ranking</em> of
        tokens, only how much the leader is preferred.
        <Help title="Why it is called temperature">
          <p>
            In statistical physics, a system at temperature <M>T</M> occupies a state with energy <M>{'E_i'}</M> with the
            Boltzmann probability <M>{'\\propto e^{-E_i / kT}'}</M>. Set <M>{'E_i = -z_i'}</M> and <M>k = 1</M> and you
            have softmax with temperature. Cold systems sit in their lowest-energy state (greedy); hot systems explore
            everything (uniform).
          </p>
          <p>
            The same knob appears inside attention: the <M>{'1/\\sqrt{d_k}'}</M> scale is an inverse temperature on the
            attention scores (chapter 3).
          </p>
        </Help>
      </p>

      <h3>The problem with plain sampling: the long tail</h3>
      <p>
        A vocabulary has 100k–260k tokens. Most are absurd as the next token, but each still gets a tiny probability, and
        tiny times 100,000 is not tiny. Suppose the plausible tokens cover 97% of the mass and the remaining 3% is
        spread over the absurd tail. Over a 500-token answer you then expect <M>{'0.03 \\times 500 = 15'}</M> tokens
        drawn from the tail — and a single bizarre token can derail everything after it, because the model now
        conditions on its own mistake. Raising the temperature makes this worse by fattening the tail. The fix is{' '}
        <strong>truncation</strong>: cut the tail off before sampling, then renormalise.
      </p>
      <h2>Truncation: top-k, top-p and min-p</h2>
      <p>
        All three truncation methods keep a set of “plausible” tokens, set every other probability to zero, and
        renormalise. They differ in how they decide where plausible ends.
      </p>
      <ul>
        <li>
          <strong>Top-k</strong> (Fan et al., 2018): keep the <M>k</M> most likely tokens. Simple, but the right{' '}
          <M>k</M> depends on the context: after “The capital of France is” only one token is plausible; after “My
          favourite colour is” dozens are.
        </li>
        <li>
          <strong>Top-p</strong> or <strong>nucleus sampling</strong> (Holtzman et al., 2019): keep the smallest set of
          top tokens whose probabilities add up to at least <M>p</M>. The set adapts: one token when the model is sure,
          many when it is not. The most widely used method, typically with <M>{'p = 0.9'}</M>–<M>{'0.95'}</M>.
        </li>
        <li>
          <strong>Min-p</strong> (Nguyen et al., 2024): keep every token whose probability is at least{' '}
          <M>{'p_{\\min} \\times p_{\\text{top}}'}</M>. The threshold scales with the model’s confidence in its best
          guess, which keeps the tail out even at high temperature — popular for creative writing with local models.
        </li>
      </ul>
      <p>
        Worked example with probabilities <M>{'(0.50, 0.20, 0.15, 0.08, 0.04, 0.03)'}</M>:
      </p>
      <table>
        <thead>
          <tr>
            <th>method</th>
            <th>rule</th>
            <th>kept</th>
            <th>after renormalising</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>top-k, k = 3</td>
            <td>3 largest</td>
            <td>0.50, 0.20, 0.15 (sum 0.85)</td>
            <td>0.588, 0.235, 0.176</td>
          </tr>
          <tr>
            <td>top-p, p = 0.9</td>
            <td>running sums 0.50, 0.70, 0.85, 0.93 → stop at 0.93 ≥ 0.9</td>
            <td>4 tokens (sum 0.93)</td>
            <td>0.538, 0.215, 0.161, 0.086</td>
          </tr>
          <tr>
            <td>min-p, 0.1</td>
            <td>threshold 0.1 × 0.50 = 0.05</td>
            <td>4 tokens (0.04 and 0.03 drop)</td>
            <td>0.538, 0.215, 0.161, 0.086</td>
          </tr>
        </tbody>
      </table>
      <p>
        Now compare two extreme contexts. In a <em>flat</em> one (20 tokens at 5% each), top-k = 3 throws away 17
        perfectly good options, top-p = 0.9 keeps 18, min-p = 0.1 keeps all 20. In a <em>peaked</em> one (one token at
        95%, five at 1%), top-k = 3 still lets two junk tokens through, while top-p = 0.9 and min-p = 0.1 both keep only
        the winner. That adaptiveness is why top-p and min-p displaced top-k as the main filter; top-k survives mostly
        as a cheap first cut (sorting 20 tokens is faster than sorting 150k).
      </p>
      <InferenceSamplingWidget />
      <p>
        The <strong>order</strong> matters. Most engines apply penalties first, then temperature, then the truncation
        filters, so temperature changes which tokens survive top-p (a hotter distribution needs more tokens to reach the
        same cumulative mass). Engines differ in the details — llama.cpp, for instance, lets you reorder its sampler
        chain — so the same settings can behave slightly differently across servers.
      </p>

      <h2>Try it: a complete sampler in NumPy</h2>
      <p>
        Here is the whole pipeline in a dozen lines, applied to a flat and a peaked distribution. Change the settings and
        rerun; the last part draws 10,000 samples and checks that the empirical frequencies match the filtered
        probabilities.
      </p>
      <PyRunner
        title="Temperature, top-k, top-p and min-p"
        code={`
          import numpy as np

          def sample_probs(logits, T=1.0, top_k=0, top_p=1.0, min_p=0.0):
              z = np.asarray(logits, float) / max(T, 1e-6)
              p = np.exp(z - z.max()); p /= p.sum()            # softmax with temperature
              order = np.argsort(-p)                            # most likely first
              keep = np.zeros(len(p), bool)
              cum = np.cumsum(p[order])
              n = len(p) if top_k <= 0 else min(top_k, len(p))
              n = min(n, int(np.searchsorted(cum, top_p - 1e-12)) + 1)   # nucleus size
              keep[order[:n]] = True
              keep &= p >= min_p * p.max()                       # min-p
              q = np.where(keep, p, 0.0)
              return q / q.sum()

          flat   = np.log(np.full(20, 0.05))
          peaked = np.log(np.array([0.95] + [0.01] * 5))
          for name, lg in [("flat", flat), ("peaked", peaked)]:
              for kw in [dict(top_k=3), dict(top_p=0.9), dict(min_p=0.1)]:
                  q = sample_probs(lg, **kw)
                  print(f"{name:6s} {str(kw):14s} keeps {np.count_nonzero(q):2d} tokens")

          probs = np.array([0.50, 0.20, 0.15, 0.08, 0.04, 0.03])
          q = sample_probs(np.log(probs), top_p=0.9)
          rng = np.random.default_rng(0)
          draws = rng.choice(len(q), size=10_000, p=q)
          print("\\nfiltered :", q.round(3))
          print("empirical:", (np.bincount(draws, minlength=len(q)) / 10_000).round(3))
          print("T=0.5    :", sample_probs(np.log(probs), T=0.5).round(3))
        `}
      />

      <h2>Penalties, biases and other logit processors</h2>
      <p>
        Inference engines let you modify the logits before sampling with a chain of <strong>logit processors</strong>.
        The common ones:
      </p>
      <table>
        <thead>
          <tr>
            <th>processor</th>
            <th>what it does to logit <M>{'z_i'}</M></th>
            <th>use</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>repetition penalty θ (CTRL, 2019)</td>
            <td>
              for tokens already in the text: <M>{'z_i / \\theta'}</M> if positive, <M>{'z_i \\cdot \\theta'}</M> if negative
            </td>
            <td>break loops; θ ≈ 1.05–1.2</td>
          </tr>
          <tr>
            <td>frequency penalty</td>
            <td>
              <M>{'z_i - \\alpha \\cdot \\text{count}_i'}</M>
            </td>
            <td>discourage words used many times</td>
          </tr>
          <tr>
            <td>presence penalty</td>
            <td>
              <M>{'z_i - \\beta \\cdot [\\text{count}_i > 0]'}</M>
            </td>
            <td>nudge towards new topics</td>
          </tr>
          <tr>
            <td>logit bias / bans</td>
            <td>
              <M>{'z_i + b_i'}</M>; <M>{'b_i = -\\infty'}</M> bans a token
            </td>
            <td>forbid or favour specific tokens</td>
          </tr>
          <tr>
            <td>grammar mask</td>
            <td>
              <M>{'-\\infty'}</M> for every token that would break the format
            </td>
            <td>guaranteed JSON, regex, tool-call syntax</td>
          </tr>
        </tbody>
      </table>
      <p>
        Penalties are blunt instruments: they cannot tell a boring repetition from a necessary one (a variable name in
        code, “the” in English), so strong values damage quality. Modern instruction-tuned models need them far less
        than the base models of 2019–2022.
      </p>
      <h3>Structured output by masking</h3>
      <p>
        <strong>Constrained decoding</strong> is the most powerful processor. Compile the desired format (a JSON
        schema, a regular expression, a context-free grammar) into an automaton; at every step, compute which
        vocabulary tokens keep the text a valid prefix of the language, and set every other logit to{' '}
        <M>{'-\\infty'}</M>. The model can then only produce valid output — no “please answer in JSON” and hoping.
        Libraries such as Outlines, XGrammar and llama.cpp’s GBNF grammars do this, precomputing token masks per
        automaton state so the overhead is small.
        <Help title="The token-boundary subtlety">
          <p>
            Grammars are written over characters, but the model emits tokens that may span several characters — one
            token might be <code>{'"}'}</code> or <code>{'":'}</code>. The mask must therefore check whether each token’s{' '}
            <em>whole string</em> keeps the text valid, which is why engines precompute masks per grammar state rather
            than checking 150k tokens from scratch every step.
          </p>
          <p>
            Masking also changes the distribution: it forces the model down paths it might have rated as unlikely.
            Schemas that fight the model’s natural phrasing (e.g. forcing an answer field before a reasoning field) can
            measurably lower answer quality.
          </p>
        </Help>
      </p>

      <h2>Which settings to use</h2>
      <p>
        There is no universally best sampler, but there are well-worn defaults. Model cards increasingly publish
        recommended settings, and they are worth following — the post-training of chapter 9 was tuned with them.
      </p>
      <table>
        <thead>
          <tr>
            <th>task</th>
            <th>typical settings</th>
            <th>why</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>extraction, classification, short factual answers</td>
            <td>greedy (T = 0) or T ≤ 0.3</td>
            <td>one right answer; diversity only adds errors</td>
          </tr>
          <tr>
            <td>general chat, code</td>
            <td>T 0.6–1.0, top-p 0.9–0.95</td>
            <td>natural text without tail accidents</td>
          </tr>
          <tr>
            <td>creative writing</td>
            <td>T 1.0–1.3, min-p 0.05–0.1</td>
            <td>more variety, min-p keeps the tail out</td>
          </tr>
          <tr>
            <td>reasoning models (long chains of thought)</td>
            <td>e.g. T 0.6, top-p 0.95 (DeepSeek-R1, Qwen3 thinking mode, which adds top-k 20)</td>
            <td>greedy decoding tends to loop over thousands of tokens</td>
          </tr>
          <tr>
            <td>generating many candidates (best-of-n, RL rollouts)</td>
            <td>T ≈ 1, little or no truncation</td>
            <td>you want the samples to be genuinely different</td>
          </tr>
        </tbody>
      </table>
      <Callout kind="warn" title="Temperature 0 is not always deterministic">
        Even greedy decoding can give different answers to the same prompt on a server. The model’s floating-point
        arithmetic depends on how the kernels split their sums, and that in turn depends on how many other requests
        happen to share the batch; a tiny numeric difference flips a near-tie between two tokens, and from then on the
        texts diverge. “Batch-invariant” kernels fix this at some cost in speed. Sampling with a fixed seed is
        reproducible only under the same conditions.
      </Callout>

      <h2>Log-probabilities: what the model really thought</h2>
      <p>
        Many APIs can return the <strong>logprob</strong> of each generated token, <M>{'\\ln p(x_t \\mid x_{<t})'}</M>,
        often with the top alternatives. Summing them gives the log-probability of the whole sequence — exactly the
        quantity of chapter 2’s cross-entropy, so <M>{'\\exp(-\\text{mean logprob})'}</M> is the perplexity of the
        generated text. Logprobs are useful for confidence estimates (a classification answered with{' '}
        <M>{'p = 0.51'}</M> deserves less trust than one with <M>{'p = 0.99'}</M>), for scoring multiple-choice
        benchmarks without sampling (chapter 11), and for debugging a sampler: if a strange token appears with logprob
        −9, the sampler let a 1-in-8,000 tail token through.
      </p>
      <Code lang="python" title="Scoring fixed answers with logprobs (how many benchmarks are evaluated)">{`
        def sequence_logprob(model, prompt_ids, answer_ids):
            ids = prompt_ids + answer_ids
            logp = log_softmax(model(ids[:-1]), axis=-1)        # one pass, all positions
            start = len(prompt_ids) - 1                         # logits that predict the answer
            return sum(logp[start + i, tok] for i, tok in enumerate(answer_ids))

        options = [" Paris", " Lyon", " Marseille"]
        best = max(options, key=lambda o: sequence_logprob(model, p_ids, tok(o)))
      `}</Code>
      <p>
        Notice that scoring needs a single forward pass for the whole answer — all positions at once, as in training —
        whereas generating the same answer needs one pass per token. That asymmetry between <em>checking</em> and{' '}
        <em>producing</em> text is the seed of speculative decoding (lesson 3).
      </p>

      <h2>Summary</h2>
      <ul>
        <li>
          Generation is a loop: one forward pass, one token, append, repeat — until an end-of-sequence token, a stop
          string or the token limit.
        </li>
        <li>
          Greedy decoding is deterministic but neither finds the most likely sequence (beam search does better) nor
          produces good open-ended text: likely text is bland and loops.
        </li>
        <li>
          Temperature divides logits by <M>T</M>: a gap <M>{'\\Delta'}</M> becomes a ratio <M>{'e^{\\Delta/T}'}</M>.
          T → 0 is greedy, large T is uniform; the ranking never changes.
        </li>
        <li>
          Truncation removes the long tail before sampling: top-k (fixed count), top-p (smallest set with mass ≥ p) and
          min-p (relative to the top token) — the last two adapt to the model’s confidence.
        </li>
        <li>
          Logit processors add penalties, biases and grammar masks; masking with an automaton guarantees structured
          output.
        </li>
        <li>Logprobs expose the model’s confidence and let you score text in a single parallel pass.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Logits for three tokens are $(3, 1, 0)$. What happens to the probability ratio between the first two tokens when you go from $T = 1$ to $T = 0.5$?',
    options: ['It grows from $e^2 \\approx 7.4$ to $e^4 \\approx 54.6$', 'It halves', 'It stays the same, temperature only changes the tail', 'It shrinks from $e^2$ to $e^1$'],
    answer: 0,
    explain: 'The ratio is $e^{\\Delta / T}$ with $\\Delta = 2$: $e^{2}$ at $T = 1$, $e^{4}$ at $T = 0.5$. Lower temperature exaggerates gaps; it never reorders tokens.',
  },
  {
    type: 'mcq',
    prompt: 'The next-token probabilities are $(0.40, 0.30, 0.15, 0.10, 0.05)$. How many tokens does top-p with $p = 0.8$ keep?',
    options: ['3', '2', '4', '5'],
    answer: 0,
    explain: 'Running sums: 0.40, 0.70, 0.85. The smallest prefix reaching 0.8 has three tokens; they are renormalised by 0.85.',
  },
  {
    type: 'mcq',
    prompt: 'With the same probabilities $(0.40, 0.30, 0.15, 0.10, 0.05)$, which tokens survive min-p $= 0.3$?',
    options: ['The first three (threshold 0.12)', 'Only the first (threshold 0.3)', 'All five', 'The first two (threshold 0.3)'],
    answer: 0,
    explain: 'Min-p compares each probability with $0.3 \\times p_{\\text{top}} = 0.3 \\times 0.40 = 0.12$, so 0.40, 0.30 and 0.15 survive.',
  },
  {
    type: 'mcq',
    prompt: 'Why does greedy decoding of open-ended text tend to fall into repetition loops?',
    options: [
      'Once a phrase repeats, the model rates repeating it again as even more likely, and greedy always follows the most likely path',
      'Greedy decoding ignores the KV cache',
      'The softmax temperature rises over time',
      'Greedy decoding samples from the tail too often',
    ],
    answer: 0,
    explain: 'Models learn that text is self-consistent, so a repetition makes further repetition likelier. Greedy has no randomness to escape the self-reinforcing loop; sampling (plus truncation) usually breaks out.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** statements that are true.',
    options: [
      'Top-p adapts the number of kept tokens to how confident the model is',
      'Constrained decoding sets the logits of format-breaking tokens to $-\\infty$',
      'Temperature changes which token is the most likely',
      'Greedy decoding always returns the most likely complete sequence',
    ],
    answer: [0, 1],
    explain: 'Temperature preserves the ranking, and greedy can miss the most likely sequence (the 0.6 × 0.3 vs 0.4 × 0.9 example); beam search searches more broadly.',
  },
];
