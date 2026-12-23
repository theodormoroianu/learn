import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { InferenceSpeculativeWidget } from '../../../widgets/llm/InferenceSpeculative';

export default function Lesson() {
  return (
    <>
      <p>
        Lesson 2 ended with an embarrassing fact: while decoding a single sequence, an H100 uses well under 1% of its
        arithmetic. Each step streams all the weights through the chip to produce <em>one</em> token. There are two ways
        to put the idle FLOPs to work, and every production inference system uses both:
      </p>
      <ul>
        <li>
          <strong>More tokens per sequence per pass</strong> — guess several future tokens cheaply and let the big model
          check them all in one pass: speculative decoding and multi-token prediction (MTP). This cuts{' '}
          <em>latency</em>.
        </li>
        <li>
          <strong>More sequences per pass</strong> — batch many users together, which demands careful management of
          their KV caches: continuous batching, paged KV memory, prefix caching. This raises <em>throughput</em>.
        </li>
      </ul>

      <h2>Speculative decoding: guess cheaply, verify in parallel</h2>
      <p>
        Recall from lesson 1 that <em>scoring</em> a sequence takes one parallel pass while <em>generating</em> it takes
        one pass per token. And from lesson 2, a decode pass that processes 5 tokens of one sequence costs almost the
        same as one that processes 1, because both are dominated by reading the weights. Speculative decoding
        (Leviathan et al. and Chen et al., both 2023) exploits exactly this:
      </p>
      <ol>
        <li>
          A cheap <strong>drafter</strong> proposes the next <M>{'\\gamma'}</M> tokens, say “ the cat sat on”.
        </li>
        <li>
          The big <strong>target</strong> model runs <em>one</em> forward pass over the current token plus all{' '}
          <M>{'\\gamma'}</M> drafts — a tiny prefill against the KV cache — which yields its own distribution at every
          one of those positions.
        </li>
        <li>
          Walk through the drafts left to right, accepting each one the target agrees with. At the first disagreement,
          replace that draft with a token from the target and discard everything after it (and their KV entries).
        </li>
        <li>
          If all <M>{'\\gamma'}</M> drafts are accepted, the last position’s distribution gives one more{' '}
          <strong>bonus</strong> token for free.
        </li>
      </ol>
      <p>
        So one target pass yields between 1 and <M>{'\\gamma + 1'}</M> tokens — never fewer than plain decoding. With
        greedy decoding, “agrees” simply means the draft equals the target’s argmax, and the output is token-for-token
        identical to greedy decoding with the target alone. The draft only decides how many tokens you get per pass,
        never <em>which</em> tokens.
      </p>

      <h3>Speculative sampling: lossless even when sampling</h3>
      <p>
        With sampling, the target’s distribution at a position is <M>p</M> and the drafter sampled its token{' '}
        <M>x</M> from its own distribution <M>q</M>. The rule that keeps the output distributed <em>exactly</em> as{' '}
        <M>p</M>:
      </p>
      <ul>
        <li>
          accept <M>x</M> with probability <M>{'\\min\\left(1, \\; p(x) / q(x)\\right)'}</M>;
        </li>
        <li>
          if rejected, sample a replacement from the <strong>residual</strong>{' '}
          <M>{'r(x) \\propto \\max\\left(0,\\; p(x) - q(x)\\right)'}</M> — the tokens the drafter under-proposed.
        </li>
      </ul>
      <p>Why it works: the probability of emitting token <M>x</M> is</p>
      <MB>{'\\underbrace{q(x) \\min\\!\\left(1, \\tfrac{p(x)}{q(x)}\\right)}_{\\text{drafted and accepted}} + \\underbrace{\\Big(1 - \\textstyle\\sum_y \\min(p(y), q(y))\\Big)}_{\\text{some draft rejected}} \\cdot \\frac{\\max(0, p(x) - q(x))}{\\sum_y \\max(0, p(y) - q(y))} = \\min(p, q)(x) + \\max(0, p(x) - q(x)) = p(x)'}</MB>
      <p>
        because <M>{'\\sum_y \\max(0, p - q) = 1 - \\sum_y \\min(p, q)'}</M>, so the fraction cancels. Worked example with
        three tokens, <M>{'p = (0.6, 0.3, 0.1)'}</M> for the target and <M>{'q = (0.3, 0.6, 0.1)'}</M> for the drafter:
      </p>
      <table>
        <thead>
          <tr>
            <th>token</th>
            <th>q (draft)</th>
            <th>p (target)</th>
            <th>accept prob.</th>
            <th>P(drafted &amp; accepted)</th>
            <th>from residual</th>
            <th>total</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>A</td>
            <td>0.3</td>
            <td>0.6</td>
            <td>1</td>
            <td>0.30</td>
            <td>0.30 × 1 = 0.30</td>
            <td>
              <strong>0.6</strong>
            </td>
          </tr>
          <tr>
            <td>B</td>
            <td>0.6</td>
            <td>0.3</td>
            <td>0.5</td>
            <td>0.30</td>
            <td>0</td>
            <td>
              <strong>0.3</strong>
            </td>
          </tr>
          <tr>
            <td>C</td>
            <td>0.1</td>
            <td>0.1</td>
            <td>1</td>
            <td>0.10</td>
            <td>0</td>
            <td>
              <strong>0.1</strong>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        A draft is rejected with probability 0.6 × 0.5 = 0.3, and the residual <M>{'(0.3, 0, 0)'}</M> normalises to
        “always A”, topping A up from 0.3 to exactly 0.6. The acceptance rate is{' '}
        <M>{'\\alpha = \\sum \\min(p, q) = 0.3 + 0.3 + 0.1 = 0.7'}</M>: the closer the drafter is to the target, the
        higher it gets.
      </p>
      <PyRunner
        title="Speculative sampling reproduces the target distribution"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)
          p = np.array([0.6, 0.3, 0.1])          # target
          q = np.array([0.3, 0.6, 0.1])          # drafter

          def speculative_step(p, q):
              x = rng.choice(3, p=q)                         # drafter proposes
              if rng.random() < min(1.0, p[x] / q[x]):
                  return x, True                             # accepted
              r = np.maximum(p - q, 0); r /= r.sum()         # residual distribution
              return rng.choice(3, p=r), False               # corrected by the target

          out, acc = zip(*(speculative_step(p, q) for _ in range(100_000)))
          print("target p          :", p)
          print("empirical output  :", (np.bincount(out, minlength=3) / len(out)).round(3))
          print("acceptance rate   :", np.mean(acc).round(3), " (theory sum(min(p,q)) =", np.minimum(p, q).sum(), ")")

          # Expected tokens per target pass and speedup, for draft cost c (fraction of a target pass)
          def expected_tokens(a, g): return (1 - a ** (g + 1)) / (1 - a)
          for a in (0.6, 0.8, 0.9):
              row = [f"{expected_tokens(a, g) / (g * 0.05 + 1):.2f}x" for g in range(1, 9)]
              print(f"alpha={a}: speedup for gamma=1..8 ->", " ".join(row))
        `}
      />

      <h3>How much faster?</h3>
      <p>
        Treat each draft as accepted independently with probability <M>{'\\alpha'}</M>. A round yields the first
        draft with probability <M>{'\\alpha'}</M>, the first two with <M>{'\\alpha^2'}</M>, and so on, plus one token
        from the target in every case (a correction or the bonus). The expected number of tokens per target pass is
      </p>
      <MB>{'\\mathbb{E}[\\text{tokens}] = 1 + \\alpha + \\alpha^2 + \\dots + \\alpha^{\\gamma} = \\frac{1 - \\alpha^{\\gamma + 1}}{1 - \\alpha}'}</MB>
      <p>
        With <M>{'\\alpha = 0.8'}</M> and <M>{'\\gamma = 4'}</M>: <M>{'(1 - 0.8^5)/0.2 = 3.36'}</M> tokens per pass. Drafting
        is not free, so if one draft step costs a fraction <M>c</M> of a target pass, the speedup is{' '}
        <M>{'3.36 / (4c + 1)'}</M>: 2.8× with <M>{'c = 0.05'}</M>, 1.9× with <M>{'c = 0.2'}</M>. Diminishing returns are
        built in: even a perfect run cannot exceed <M>{'1/(1-\\alpha)'}</M> tokens per pass, 5 for <M>{'\\alpha = 0.8'}</M>.
      </p>
      <InferenceSpeculativeWidget />
      <Callout kind="warn" title="When speculation stops paying">
        The free lunch comes from idle FLOPs. In a heavily batched server, decode is already closer to compute-bound, so
        every rejected draft is real wasted work; engines reduce <M>{'\\gamma'}</M> or turn speculation off at high load.
        Acceptance also falls at high temperature and on open-ended creative text, and rises on predictable text such as
        code, structured output or answers that quote the prompt.
      </Callout>

      <h2>Where drafts come from</h2>
      <table>
        <thead>
          <tr>
            <th>drafter</th>
            <th>how it works</th>
            <th>trade-off</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>small draft model</td>
            <td>a 0.5–1 B model of the same family (it must share the tokenizer)</td>
            <td>easy; needs its own weights and KV cache; c ≈ 0.05–0.2</td>
          </tr>
          <tr>
            <td>n-gram / prompt lookup</td>
            <td>copy the continuation of the last few tokens from earlier in the context</td>
            <td>free; excellent when editing code or summarising a document, useless otherwise</td>
          </tr>
          <tr>
            <td>Medusa heads</td>
            <td>extra output heads on the target’s last hidden state, head <M>k</M> predicts token <M>{'t + k'}</M></td>
            <td>cheap; accuracy falls fast for later heads because they guess blindly</td>
          </tr>
          <tr>
            <td>EAGLE (1–3)</td>
            <td>a one-layer drafter that reads the target’s hidden features and runs autoregressively</td>
            <td>high acceptance; has to be trained per target model</td>
          </tr>
          <tr>
            <td>native MTP head</td>
            <td>a module trained <em>with</em> the model to predict further ahead</td>
            <td>best match to the target; part of the architecture</td>
          </tr>
        </tbody>
      </table>

      <h2>Multi-token prediction (MTP)</h2>
      <p>
        Next-token prediction (chapter 2) is not the only possible training target: a model can also learn to predict tokens further ahead. DeepSeek-V3 (2024) made
        this mainstream. Besides its normal output, the model has an <strong>MTP module</strong>: one extra
        transformer block that takes the main model’s final hidden state at position <M>t</M>, combines it with the
        embedding of token <M>{'t+1'}</M>, and predicts token <M>{'t+2'}</M> through the shared output head. Training adds
        its cross-entropy, with a small weight, to the main loss:
      </p>
      <MB>{'\\mathcal{L} = \\mathcal{L}_{\\text{next}} + \\lambda\\, \\mathcal{L}_{\\text{MTP}}, \\qquad \\mathcal{L}_{\\text{MTP}} = -\\tfrac{1}{n}\\textstyle\\sum_t \\ln p_{\\text{MTP}}(x_{t+2} \\mid h_t, x_{t+1})'}</MB>
      <p>
        Two motivations. During training, the extra target gives a denser learning signal and encourages hidden
        states that “plan ahead”. At inference, the module can simply be dropped — or used as a built-in drafter: the
        main model emits token <M>{'t+1'}</M>, the MTP module drafts <M>{'t+2'}</M> almost for free (one block versus
        the whole network), and the next pass verifies it. DeepSeek reported 85–90% acceptance for the drafted token
        and about 1.8× higher decoding speed. Several 2025 open models followed with MTP layers of their own, and the
        Mistral 5 notes list an MTP head for the same purpose; combined with the bandwidth arithmetic of lesson 2, that
        is how a model can decode faster than bandwidth ÷ bytes-per-pass would suggest.
        <Help title="Sequential versus parallel MTP">
          <p>
            Early multi-token prediction (Gloeckle et al., 2024) used <M>k</M> independent heads in parallel on the same
            hidden state, like Medusa. DeepSeek-V3’s modules are <em>sequential</em>: module <M>k</M> receives the
            output of module <M>{'k-1'}</M> and the embedding of the token just before its target, so each prediction
            is conditioned on the previous one and the causal chain is preserved. DeepSeek-V3 trained with a single
            module (depth 1), i.e. one extra predicted token.
          </p>
          <p>
            A drafter that reuses the target’s own hidden state is much better informed than a separate small model,
            which only sees the tokens. That is the same insight behind EAGLE.
          </p>
        </Help>
      </p>

      <h2>Continuous batching</h2>
      <p>
        Now the throughput side. A server receives requests at random times, with prompts and answers of wildly
        different lengths. The naive approach, <strong>static batching</strong>, collects a batch, runs it until the{' '}
        <em>longest</em> answer finishes, then starts the next batch. Sequences that finish early leave their slots
        idle, and new requests wait for the whole batch.
      </p>
      <p>
        <strong>Continuous batching</strong> (iteration-level scheduling, from the Orca paper, 2022) makes the batch a
        rolling set: after <em>every</em> decode step, finished sequences leave and waiting requests join. Since a decode
        step treats each sequence independently (each has its own KV cache and position), nothing forces the members
        of a batch to start or end together.
      </p>
      <Code lang="text" title="Four requests, batch capacity 3 (each column is one decode step; = is decoding, . is idle)">{`
        static:      step 1 2 3 4 5 6 7 8 9 10
          req A           = = = . . . . .           A finishes at step 3, slot idles
          req B           = = = = = = = =           batch ends when B ends
          req C           = = = = = . . .
          req D                           = = ...   D waits until step 9
        continuous:
          req A           = = =
          req B           = = = = = = = =
          req C           = = = = =
          req D                 = = = = ...         D joins at step 4, in A's slot
      `}</Code>
      <p>
        On real traffic this alone multiplies throughput several-fold. It is the default in every serious engine
        (vLLM, SGLang, TensorRT-LLM, Hugging Face TGI, and llama.cpp’s server).
      </p>

      <h2>PagedAttention: virtual memory for the KV cache</h2>
      <p>
        Continuous batching raises a memory problem. When a request arrives, the server does not know how long its
        answer will be. Early systems reserved a contiguous KV buffer for the maximum length per request; a reply of 200
        tokens in a slot sized for 4,096 wastes 95% of it, and freed slots of different sizes fragment memory. The vLLM
        paper (Kwon et al., 2023) measured that such systems effectively used only 20–40% of their KV memory.
      </p>
      <p>
        <strong>PagedAttention</strong> borrows the solution from operating systems. KV memory is cut into fixed-size{' '}
        <strong>blocks</strong> (e.g. 16 tokens each). Each sequence has a <strong>block table</strong> mapping its
        logical blocks to arbitrary physical blocks, and a new block is allocated only when the previous one is full.
        The attention kernel follows the table to gather keys and values. Waste is limited to the unfilled part of each
        sequence’s last block — under 4% in the paper — so many more sequences fit, and throughput rose 2–4× over the
        systems it was compared with.
      </p>
      <Code lang="text" title="Block tables (block size 4 tokens for readability)">{`
        physical blocks:  [0][1][2][3][4][5][6][7][8] ...

        seq A: "The cat sat on the mat and"   -> table [7, 1]      (7 tokens: block 7 full, block 1 has 3/4)
        seq B: "Write a haiku about"          -> table [4]          (4 tokens: block 4 full)
        next token of B -> allocate any free block, e.g. 2:  table [4, 2]
      `}</Code>
      <h3>Sharing prefixes</h3>
      <p>
        Block tables make <strong>sharing</strong> cheap. If 100 requests start with the same 2,000-token system prompt,
        their tables can all point at the same physical blocks (copied only if someone writes into a shared block,
        “copy-on-write”). <strong>Prefix caching</strong> goes further and keeps the KV blocks of recent prompts after the
        request ends, indexed by a hash of their tokens (SGLang organises them in a radix tree, “RadixAttention”). A new
        request whose prompt begins with a cached prefix skips that part of prefill entirely. This is why commercial
        APIs charge much less for “cached input tokens”, and why agents and chat apps should keep the stable part of
        their prompts (system prompt, tool definitions, earlier turns) byte-for-byte identical at the <em>start</em>.
      </p>

      <h2>Scheduling prefill and decode</h2>
      <p>
        Prefill and decode compete for the same GPU. A newly arrived 30k-token prompt is a huge compute-bound job; if
        the server runs it in one go, every user currently decoding sees their stream freeze for that long.
        Two remedies are common:
      </p>
      <ul>
        <li>
          <strong>Chunked prefill</strong>: split long prompts into chunks of, say, 512–2,048 tokens and run one chunk per
          step <em>alongside</em> the decode tokens of the other sequences. The step is then a mix of compute-heavy
          prefill rows and bandwidth-heavy decode rows, which uses both resources better and caps the stall.
        </li>
        <li>
          <strong>Disaggregated serving</strong>: run prefill and decode on <em>separate</em> pools of GPUs, each sized
          and parallelised for its own bottleneck, and ship the finished KV cache from the prefill pool to the decode
          pool over a fast network (DistServe, Mooncake; DeepSeek describes a similar split in its V3 deployment).
        </li>
      </ul>

      <h2>Spreading one model over many GPUs</h2>
      <p>The parallelism of chapter 5 reappears, with latency as the main concern:</p>
      <ul>
        <li>
          <strong>Tensor parallelism</strong> within a server splits every matrix over up to 8 GPUs. It divides the
          bytes each GPU must read per step — so it directly cuts decode latency — at the cost of two all-reduces per
          layer.
        </li>
        <li>
          <strong>Expert parallelism</strong> places a MoE model’s experts on different GPUs, with all-to-all exchanges
          of tokens in each MoE layer. With 512 routed experts, as in the Mistral 5 notes, large deployments spread
          experts over dozens of GPUs, and only a big batch gives every expert enough tokens to be efficient.
        </li>
        <li>
          <strong>Pipeline parallelism</strong> is used less for latency-sensitive serving, since a token must pass
          through every stage in turn, but it helps fit very large models across nodes.
        </li>
      </ul>

      <h2>Metrics, trade-offs and cost</h2>
      <table>
        <thead>
          <tr>
            <th>metric</th>
            <th>meaning</th>
            <th>dominated by</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>TTFT (time to first token)</td>
            <td>wait before the answer starts streaming</td>
            <td>queueing + prefill (prompt length, prefix-cache hits)</td>
          </tr>
          <tr>
            <td>TPOT / ITL (time per output token)</td>
            <td>gap between streamed tokens</td>
            <td>decode step time: bytes read, batch size, speculation</td>
          </tr>
          <tr>
            <td>end-to-end latency</td>
            <td>TTFT + (output tokens − 1) × TPOT</td>
            <td>mostly decode for long answers and reasoning traces</td>
          </tr>
          <tr>
            <td>throughput</td>
            <td>total tokens/s across all users</td>
            <td>batch size, KV memory, utilisation</td>
          </tr>
        </tbody>
      </table>
      <p>
        Throughput and per-user speed pull in opposite directions: bigger batches raise tokens per GPU-second (lowering
        cost) but make each step slower. A provider picks an operating point on this curve — the tokens/s that
        independent benchmarkers such as Artificial Analysis measure for an API is the per-user speed at that provider’s
        chosen load, not a property of the model alone.
      </p>
      <p>
        A back-of-the-envelope price: an H100 rented at $2 per hour that sustains 4,000 output tokens/s produces{' '}
        <M>{'4000 \\times 3600 = 14.4'}</M> million tokens per hour, i.e. about $0.14 per million tokens of raw GPU cost.
        Halve the batch to give each user faster tokens and the cost per token roughly doubles. Reasoning models, which
        emit thousands of hidden tokens per answer, make decode efficiency the dominant cost of serving.
      </p>
      <Callout kind="info" title="The engine landscape">
        <strong>vLLM</strong> and <strong>SGLang</strong> are the main open-source GPU servers (continuous batching,
        paged KV, prefix caching, speculative decoding, tensor and expert parallelism); <strong>TensorRT-LLM</strong> is
        NVIDIA’s optimised stack. For local use, <strong>llama.cpp</strong> (and tools built on it, like Ollama and LM
        Studio) runs quantised models on CPUs, Apple silicon and consumer GPUs, and Apple’s <strong>MLX</strong> targets
        Macs. Chapter 10 picks these up for running models yourself.
      </Callout>

      <h2>Summary</h2>
      <ul>
        <li>
          Decode leaves FLOPs idle; speculative decoding spends them verifying <M>{'\\gamma'}</M> cheap drafts in one
          target pass, yielding <M>{'(1-\\alpha^{\\gamma+1})/(1-\\alpha)'}</M> tokens per pass on average.
        </li>
        <li>
          Accepting with <M>{'\\min(1, p/q)'}</M> and resampling rejections from <M>{'\\max(0, p - q)'}</M> makes the
          output distribution exactly the target’s; the acceptance rate is <M>{'\\sum \\min(p, q)'}</M>.
        </li>
        <li>
          Drafts come from small models, n-gram lookup, Medusa/EAGLE heads or native MTP modules; DeepSeek-V3’s MTP
          drafts one token with 85–90% acceptance (~1.8× speed). Mistral 5 ships an MTP head for the same purpose.
        </li>
        <li>
          Continuous batching swaps sequences in and out every step; PagedAttention stores KV caches in fixed blocks
          with a block table, nearly eliminating fragmentation and enabling prefix sharing and caching.
        </li>
        <li>
          Chunked prefill and prefill/decode disaggregation keep long prompts from stalling streams; TTFT, TPOT and
          throughput trade off against each other and against cost.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'With greedy decoding, how does the output of speculative decoding compare with plain greedy decoding of the target model?',
    options: [
      'Identical — the drafter only changes how many tokens each target pass produces',
      'Slightly worse, because some draft tokens are kept',
      'Better, because two models vote',
      'Identical only if every draft is accepted',
    ],
    answer: 0,
    explain: 'A draft is kept only if it equals the target’s own argmax; at the first mismatch the target’s token is used. The result is the target’s greedy output, produced in fewer passes.',
  },
  {
    type: 'mcq',
    prompt: 'At some position the target has $p = (0.5, 0.5)$ and the drafter $q = (0.9, 0.1)$. The drafter proposes token 1 (the first). With what probability is it accepted, and what happens on rejection?',
    options: [
      'Accepted with probability 5/9; on rejection token 2 is emitted',
      'Accepted with probability 0.5; on rejection resample from $p$',
      'Always accepted, because $q > p$',
      'Accepted with probability 0.9; on rejection token 1 is resampled',
    ],
    answer: 0,
    explain: 'Accept with $\\min(1, p/q) = 0.5/0.9 = 5/9$. The residual $\\max(0, p - q) = (0, 0.4)$ normalises to “always token 2”. Check: P(token 1) $= 0.9 \\times 5/9 = 0.5$.',
  },
  {
    type: 'mcq',
    prompt: 'Acceptance rate $\\alpha = 0.9$, $\\gamma = 3$ draft tokens. How many tokens does one target pass produce on average?',
    options: ['≈ 3.44', '≈ 2.7', '4', '≈ 10'],
    answer: 0,
    explain: '$(1 - 0.9^4)/(1 - 0.9) = (1 - 0.6561)/0.1 = 3.439$: $1 + 0.9 + 0.81 + 0.729$.',
  },
  {
    type: 'mcq',
    prompt: 'What problem does PagedAttention solve?',
    options: [
      'KV memory wasted by reserving contiguous maximum-length buffers per request, and the fragmentation that follows',
      'The quadratic cost of attention over long prompts',
      'The numerical instability of softmax in FP8',
      'The need to recompute keys after RoPE',
    ],
    answer: 0,
    explain: 'Storing each sequence’s cache in fixed-size blocks mapped by a block table means memory is allocated on demand; only the last block of each sequence is partly empty. More sequences fit, so the batch — and throughput — grows.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** changes that typically reduce time to first token (TTFT) for a chat request.',
    options: [
      'A prefix-cache hit on the system prompt and earlier turns',
      'Chunked prefill of *other* users’ long prompts, so yours is not stuck behind one giant prefill',
      'Raising the number of speculative draft tokens',
      'Increasing the maximum number of output tokens',
    ],
    answer: [0, 1],
    explain: 'TTFT is queueing plus prefill. Cached prefixes skip prefill work, and chunking keeps others’ huge prefills from monopolising the GPU. Speculation speeds up decode (TPOT), and the output limit only affects when generation stops.',
  },
];
