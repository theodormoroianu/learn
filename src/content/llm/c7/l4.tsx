import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';

export default function Lesson() {
  return (
    <>
      <p>
        The previous three lessons left us with two kinds of token mixer that fail in opposite ways. Softmax attention
        remembers everything exactly but pays for it with a cache that grows with every token. Linear attention costs the
        same at token 1 and token 1,000,000 but forgets and blurs. The architectures of 2025–2026 stopped choosing:
        they <strong>stack both kinds in one network</strong>, mostly linear layers with a few softmax layers spread
        through the depth. This lesson explains why that works, how the layouts are chosen, and the second half of the
        long-context story: how positional encodings and training get a model from a few thousand tokens to a million.
      </p>

      <h2>Why mixing works</h2>
      <p>
        Recall the residual stream (chapter 4): every sublayer reads the running sum of all previous outputs and adds
        its own contribution. Layers do not have to be identical; they only need to read and write vectors of the same
        width. So a softmax-attention layer can sit between two Gated DeltaNet layers and each can do what it is good
        at:
      </p>
      <ul>
        <li>
          The <strong>linear layers</strong> do the bulk of the sequence modelling cheaply: local syntax, running
          summaries, keeping track of state (who is speaking, what the current variable holds). Being recurrences, they
          are order-aware on their own.
        </li>
        <li>
          The few <strong>softmax layers</strong> provide exact, content-addressed lookup over the whole context:
          copying a name, retrieving a number from page 3, an induction head that continues a pattern seen earlier.
          A handful of such layers is enough, because the lookup result is written to the residual stream and every
          later layer can use it.
        </li>
      </ul>
      <p>
        The experimental evidence is consistent across groups. Jamba (AI21, 2024; one attention layer per 7 Mamba
        layers), the Samba and Nemotron-H studies, the Gated DeltaNet paper, and Qwen3-Next all found that a hybrid
        matches or beats a pure transformer of the same size on language modelling and recall benchmarks, while pure
        linear models fall short on recall. The hybrid is often better than <em>either</em> pure form, not just cheaper.
      </p>

      <h2>Layouts in practice</h2>
      <table>
        <thead>
          <tr>
            <th>model</th>
            <th>linear layer</th>
            <th>softmax layer</th>
            <th>ratio (linear : softmax)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Jamba (2024)</td>
            <td>Mamba</td>
            <td>GQA</td>
            <td>7 : 1</td>
          </tr>
          <tr>
            <td>Nemotron-H (2025)</td>
            <td>Mamba-2</td>
            <td>GQA</td>
            <td>about 8% of layers are attention</td>
          </tr>
          <tr>
            <td>Qwen3-Next (2025)</td>
            <td>Gated DeltaNet</td>
            <td>gated GQA</td>
            <td>3 : 1</td>
          </tr>
          <tr>
            <td>Kimi Linear (2025)</td>
            <td>KDA (a Gated DeltaNet variant)</td>
            <td>MLA, no RoPE</td>
            <td>3 : 1</td>
          </tr>
          <tr>
            <td>Mistral 5 Nano / Flash (2026)</td>
            <td>Gated DeltaProduct (3 steps)</td>
            <td>sparse MQA, 2,048 positions via indexer</td>
            <td>32 : 8 and 40 : 12 (4 : 1 and 3.3 : 1)</td>
          </tr>
        </tbody>
      </table>
      <p>
        Two patterns stand out. First, the softmax layers are <strong>spread evenly</strong> through the depth rather
        than bunched, so every stage of processing has access to exact lookup. Second, the ratio settled around 3:1 to
        4:1 for models that care about long-context quality; very lean ratios (7:1 and beyond) save more memory but
        tend to cost recall. Both choices are found empirically with small-scale ablations.
      </p>
      <Code lang="text" title="A 3:1 hybrid stack, read as order of computation">{`
        layer:   1    2    3    4    5    6    7    8    9   10   11   12  ...
        mixer:  GDN  GDN  GDN  ATT  GDN  GDN  GDN  ATT  GDN  GDN  GDN  ATT ...
        cache:  S    S    S    KV   S    S    S    KV   S    S    S    KV
                fixed-size state ^^^          grows with context ^^

        every layer: x = x + mixer(norm(x));  x = x + ffn_or_moe(norm(x))
      `}</Code>
      <Help title="Hybrids are an old idea in a new form">
        <p>
          Combining recurrence and attention goes back to the very first attention models (chapter 3), which put
          attention on top of an LSTM. What changed is that the recurrent part is now <em>linear</em> in its state,
          which makes it trainable in parallel at transformer speed, and that the recurrence has a matrix-valued state
          with data-dependent gates, which makes it a far better memory than an LSTM’s vector.
        </p>
        <p>
          The sliding-window + global stacks of lesson 2 (Gemma 3, gpt-oss) are the same design with a different
          cheap layer: a local softmax layer instead of a linear one. A window layer still keeps <M>w</M> tokens per
          layer and is exact within the window; a linear layer keeps a fixed state and sees the whole past, lossily.
        </p>
      </Help>

      <h2>The memory bill of a hybrid</h2>
      <p>
        Now combine every trick of the chapter and count. Per sequence, a softmax layer costs bytes proportional to the
        context; a linear layer costs a constant. Using the configurations from the Mistral 5 Nano notes (8 sparse-MQA
        layers with a 256-dim key and value plus a 128-dim indexer key per token; 32 Gated DeltaProduct layers with 24
        heads of 64 × 128 state) and comparing with a classic 40-layer GQA transformer:
      </p>
      <PyRunner
        title="Cache per sequence: classic GQA vs a sparse-MQA + DeltaProduct hybrid"
        code={`
          GiB, MiB = 2**30, 2**20
          def classic(n):                       # 40 full-attention layers, GQA 8 x 128, FP16
              return 40 * 2 * 8 * 128 * 2 * n

          def hybrid(n):
              kv = 8 * (256 + 256 + 128) * 2 * n         # 8 sparse-MQA layers: K + V + indexer key, FP16
              state = 32 * 24 * 64 * 128 * 4             # 32 GDP layers, FP32 state, independent of n
              return kv + state, kv, state

          for n in [4_096, 131_072, 1_048_576]:
              tot, kv, st = hybrid(n)
              print(f"{n:>9,} tokens | classic {classic(n) / GiB:7.2f} GiB | hybrid {tot / GiB:6.2f} GiB "
                    f"(KV {kv / GiB:.2f} GiB + state {st / MiB:.0f} MiB) | {classic(n) / tot:4.1f}x smaller")

          # attention work per generated token at 1M context (score dot products, per layer, per head)
          n, k = 1_048_576, 2048
          print(f"\\nfull attention looks at {n:,} keys; sparse MQA at {k:,} ({k / n:.2%}) "
                f"plus a cheap FP8 indexer pass over all {n:,}")
        `}
      />
      <p>
        At 1M tokens the hybrid needs about 10 GiB, against 160 GiB for the classic layout — and of those 10 GiB, the
        32 linear layers contribute a constant 24 MiB. The ratio, 16×, comes from two multiplicative factors: only 8 of
        40 layers keep a cache (5×), and each of those caches is smaller than GQA’s (MQA, roughly 3×). The sparse
        indexer then caps the <em>compute</em> per token at 2,048 positions in those layers.
      </p>
      <Callout kind="tip" title="Reading a hybrid config">
        When you see a model card claim “1M context on a single machine”, find three numbers: how many layers keep a
        KV cache, how big each layer’s cache entry is per token (lesson 1), and what the other layers keep instead
        (lesson 3). Multiply. The Mistral 5 capstone in chapter 11 does exactly this for the DGX Spark measurements.
      </Callout>

      <h2>Long context, part 1: positions beyond training</h2>
      <p>
        A small cache is necessary for long context but not sufficient: the model must also <em>work</em> at lengths
        it has rarely seen. The first obstacle is positional encoding. With RoPE (chapter 4), dimension pair{' '}
        <M>i</M> rotates by angle <M>{'m\\theta_i'}</M> at position <M>m</M>, with{' '}
        <M>{'\\theta_i = b^{-2i/d}'}</M> for base <M>b</M>. A model trained on 8k-token sequences has seen every pair
        at offsets up to 8k only. For the fast pairs that is many full turns — they have seen every angle. For the slow
        pairs, whose wavelength <M>{'2\\pi/\\theta_i'}</M> exceeds 8k, part of the circle was <em>never</em> visited.
        Going past the training length feeds those pairs unseen angles, and quality collapses.
      </p>
      <p>
        The fixes, in increasing sophistication, change the mapping from positions to angles and then fine-tune
        briefly on long sequences:
      </p>
      <table>
        <thead>
          <tr>
            <th>method</th>
            <th>what changes</th>
            <th>effect</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>position interpolation (PI)</td>
            <td>
              every angle divided by <M>s</M>: <M>{'m\\theta_i \\to m\\theta_i / s'}</M>
            </td>
            <td>a 4× longer context maps onto trained angles, but neighbouring tokens become 4× harder to tell apart</td>
          </tr>
          <tr>
            <td>NTK-aware / base change</td>
            <td>
              larger base <M>b</M> (e.g. 10k → 500k in Llama 3)
            </td>
            <td>slow pairs slow down a lot, fast pairs barely change: local order stays sharp</td>
          </tr>
          <tr>
            <td>YaRN</td>
            <td>per-pair: fast pairs untouched, slow pairs interpolated by <M>s</M>, smooth ramp in between; plus a softmax temperature</td>
            <td>the standard recipe; extends 4–32× with a short fine-tune</td>
          </tr>
          <tr>
            <td>NoPE in the softmax layers</td>
            <td>no positional encoding at all</td>
            <td>nothing to extrapolate; positional information comes from other layers</td>
          </tr>
        </tbody>
      </table>
      <h3>YaRN in detail</h3>
      <p>
        YaRN (Peng et al., 2023) is what most <code>rope_scaling</code> blocks in 2024–2026 configs mean. With
        original training length <M>{'L_0'}</M> and scale factor <M>{'s = L_{\\text{new}}/L_0'}</M>, look at how many
        full turns pair <M>i</M> makes within <M>{'L_0'}</M>: <M>{'r_i = L_0 \\theta_i / 2\\pi'}</M>.
      </p>
      <ul>
        <li>
          <M>{'r_i > \\beta'}</M> (default 32 turns): a fast pair that has seen all angles many times —{' '}
          <strong>leave it alone</strong>. It encodes fine local order, which interpolation would blur.
        </li>
        <li>
          <M>{'r_i < \\alpha'}</M> (default 1 turn): a slow pair that never completed a turn —{' '}
          <strong>interpolate</strong>, <M>{'\\theta_i \\to \\theta_i / s'}</M>, so the longer context stays inside the
          trained angle range.
        </li>
        <li>In between: blend linearly between the two.</li>
      </ul>
      <p>As one formula, with a ramp <M>{'\\gamma_i'}</M> that is 1 for fast pairs and 0 for slow ones:</p>
      <MB>{'\\gamma_i = \\operatorname{clip}\\!\\Big(\\frac{r_i - \\alpha}{\\beta - \\alpha},\\, 0,\\, 1\\Big), \\qquad \\theta_i^{\\text{YaRN}} = \\gamma_i\\, \\theta_i + (1 - \\gamma_i)\\, \\frac{\\theta_i}{s}'}</MB>
      <p>
        Finally, the attention logits are multiplied by a small temperature factor, <M>{'(0.1 \\ln s + 1)^2'}</M>{' '}
        (implemented by scaling <M>q</M> and <M>k</M> by <M>{'0.1\\ln s + 1'}</M> each), which compensates for the
        softmax becoming flatter when spread over many more positions. DeepSeek-V3 used YaRN to go from 4k to 128k in
        two stages of extension training (4k → 32k → 128k), and Qwen models ship a YaRN factor of 4 to stretch a 32k
        native context to 128k at inference.
      </p>
      <PyRunner
        title="YaRN: which RoPE pairs get stretched?"
        code={`
          import numpy as np
          d, base, L0, s = 128, 10_000.0, 4_096, 32          # head dim, RoPE base, trained length, scale (4k -> 128k)
          alpha, beta = 1.0, 32.0
          theta = base ** (-np.arange(0, d, 2) / d)           # 64 frequencies
          turns = L0 * theta / (2 * np.pi)                    # full rotations within the trained length

          ramp = np.clip((turns - alpha) / (beta - alpha), 0, 1)   # 1 = keep, 0 = interpolate
          theta_yarn = theta * ramp + (theta / s) * (1 - ramp)
          temp = 0.1 * np.log(s) + 1                               # applied to both q and k

          for i in [0, 8, 16, 24, 32, 40, 48, 63]:
              kind = "keep" if ramp[i] == 1 else "interpolate" if ramp[i] == 0 else f"blend {ramp[i]:.2f}"
              print(f"pair {i:2d}: wavelength {2 * np.pi / theta[i]:>10,.0f} tok, {turns[i]:8.2f} turns in 4k -> {kind}")
          print(f"\\npairs kept: {(ramp == 1).sum()}, blended: {((ramp > 0) & (ramp < 1)).sum()}, interpolated: {(ramp == 0).sum()}")
          print(f"q, k scale factor: {temp:.3f}  (logits x {temp**2:.3f})")
          ok = (np.arange(1, 131_072) * theta_yarn[-1]).max() <= (L0 * theta[-1]) * 1.0001
          print("slowest pair stays within trained angles at 128k:", ok)
        `}
      />
      <Help title="Why do hybrids often drop RoPE entirely?">
        <p>
          In a pure transformer, RoPE is the only source of order information, so it cannot be removed (NoPE-only
          models train, but generalise poorly to unseen lengths). In a hybrid, the linear-attention layers process the
          sequence as a recurrence, with a short causal convolution in front: they are order-aware by construction and
          write positional information into the residual stream.
        </p>
        <p>
          The softmax layers then only need content-based lookup, and without RoPE there is nothing to extrapolate:
          the same layer works at 4k and 1M. Kimi Linear’s MLA layers use NoPE, and the Mistral 5 Nano config sets{' '}
          <code>rope_head_dim: 0</code> for its sparse-MQA layers. Llama 4’s “iRoPE” is the transformer version of the
          same idea: every fourth layer is NoPE.
        </p>
      </Help>

      <h2>Long context, part 2: training and evaluation</h2>
      <p>
        Positional schemes only make long inputs <em>possible</em>. To use them well, models are trained in stages,
        because attention cost and the scarcity of long documents make training at full length from the start
        wasteful:
      </p>
      <ol>
        <li>
          <strong>Pretraining</strong> at a short length (4k–8k tokens) for almost all tokens: cheap, and most of
          language is local.
        </li>
        <li>
          <strong>Long-context extension</strong>: a few percent of the training budget at 32k, then 128k (and for
          1M-context models, longer), with RoPE scaling switched on and a data mix up-weighting genuinely long
          documents — books, code repositories, long papers — plus synthetic retrieval tasks. Short data stays in the
          mix so short-context quality does not regress.
        </li>
        <li>
          <strong>Long-context post-training</strong>: instruction data that actually requires the whole context
          (summarise this repository, answer from page 300).
        </li>
      </ol>
      <p>
        Hybrids help twice here: the extension stages are cheaper because most layers are linear, and with NoPE
        softmax layers there is no positional scheme to re-tune.
      </p>
      <h3>Claimed versus effective context</h3>
      <p>
        A context window is the length a model accepts, not the length it uses well. The classic test,{' '}
        <strong>needle in a haystack</strong>, hides one fact (“the magic number is 7341”) in a long filler text and
        asks for it; most modern models pass it at their full window, so it no longer discriminates. Harder suites —
        RULER (multiple needles, variable tracking, aggregation), multi-hop questions over long documents, and
        long-conversation benchmarks — show that effective context is often well below the advertised figure, and
        that quality typically degrades gradually with length. When comparing models, look at those curves, not the
        maximum.
      </p>
      <Callout kind="warn" title="Lost in the middle">
        Many models recall facts at the start and end of a long prompt better than in the middle (Liu et al., 2023).
        For practical use (chapter 11): put instructions and the question at the end, and do not assume a 1M window
        means 1M tokens of reliable reasoning.
      </Callout>

      <h2>The chapter in one picture</h2>
      <table>
        <thead>
          <tr>
            <th>technique</th>
            <th>cuts cache memory?</th>
            <th>cuts attention work per token?</th>
            <th>exact?</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>GQA / MQA / MLA (lesson 1)</td>
            <td>yes, 4–60×</td>
            <td>fewer bytes read</td>
            <td>exact attention, smaller model of K/V</td>
          </tr>
          <tr>
            <td>sliding window (lesson 2)</td>
            <td>
              yes, capped at <M>w</M>
            </td>
            <td>
              yes, <M>w</M> keys
            </td>
            <td>exact within the window</td>
          </tr>
          <tr>
            <td>DSA top-k (lesson 2)</td>
            <td>no (slightly larger)</td>
            <td>yes, 2,048 keys + cheap indexer</td>
            <td>approximate selection</td>
          </tr>
          <tr>
            <td>FlashAttention (lesson 2)</td>
            <td>no</td>
            <td>same FLOPs, far fewer HBM bytes</td>
            <td>exact</td>
          </tr>
          <tr>
            <td>linear attention / SSM (lesson 3)</td>
            <td>yes, constant state</td>
            <td>yes, constant</td>
            <td>a different, lossy memory</td>
          </tr>
          <tr>
            <td>hybrid (this lesson)</td>
            <td>only the few softmax layers grow</td>
            <td>mostly constant</td>
            <td>exact lookup where it matters</td>
          </tr>
        </tbody>
      </table>

      <h2>Summary</h2>
      <ul>
        <li>
          Hybrids interleave many linear-attention layers with a few softmax layers (3:1 to 4:1 in recent models),
          spread evenly through the depth. They match or beat pure transformers while most layers have a fixed-size
          state.
        </li>
        <li>
          The cache bill of a hybrid is (softmax layers) × (small per-token entry) × context + a constant: about 10 GiB
          at 1M tokens for Mistral 5 Nano vs 160 GiB for a classic 40-layer GQA model.
        </li>
        <li>
          RoPE models extend context by remapping angles: interpolation, a larger base, or YaRN (keep fast pairs,
          interpolate slow ones, adjust temperature), followed by staged long-context training. Hybrids can drop RoPE
          in their softmax layers altogether.
        </li>
        <li>Advertised context ≠ effective context: check multi-needle and long-reasoning benchmarks.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Why do hybrid models keep a few softmax-attention layers instead of going fully linear?',
    options: [
      'Linear layers cannot be trained in parallel',
      'Softmax layers give exact, content-addressed recall of any earlier token, which a fixed-size state cannot guarantee',
      'Softmax layers are cheaper at long context',
      'Linear layers need positional encodings that do not extrapolate',
    ],
    answer: 1,
    explain: 'The linear layers do most of the work cheaply but their memory is lossy. A few softmax layers with a full cache provide precise lookup, and their results flow to every later layer through the residual stream.',
  },
  {
    type: 'mcq',
    prompt: 'A hybrid has 48 layers: 12 softmax layers that cache 1 KiB per token each, and 36 linear layers with a 1 MiB state each. Roughly how much memory does one 256k-token sequence need?',
    options: ['About 3 GiB + 36 MiB', 'About 12 GiB + 36 MiB', 'About 48 GiB', 'About 36 MiB'],
    answer: 0,
    explain: '$12 \\times 1\\,\\text{KiB} \\times 262{,}144 = 3\\,\\text{GiB}$ of KV cache, plus a constant $36 \\times 1\\,\\text{MiB}$ of state that does not depend on context length.',
  },
  {
    type: 'mcq',
    prompt: 'What does YaRN do to the fastest-rotating RoPE pairs when extending a 4k model to 128k?',
    options: [
      'Divides their frequency by 32',
      'Leaves them unchanged, because they already saw every angle during training and encode fine local order',
      'Removes them',
      'Doubles their frequency',
    ],
    answer: 1,
    explain: 'Fast pairs make many full turns within 4k tokens, so no angle is new. Interpolating them would only blur local order. YaRN interpolates the slow pairs, blends the middle ones and rescales the attention temperature.',
  },
  {
    type: 'mcq',
    prompt: 'Select every true statement about long-context models. (select all that apply)',
    options: [
      'They are usually pretrained at a short length and extended in later, smaller training stages',
      'Passing needle-in-a-haystack at 1M tokens proves reliable reasoning over 1M tokens',
      'Softmax layers without positional encoding (NoPE) have no RoPE range to extrapolate',
      'Many models recall information in the middle of a long prompt worse than at its ends',
    ],
    answer: [0, 2, 3],
    explain: 'Staged extension is standard; NoPE layers sidestep positional extrapolation; “lost in the middle” is a well-documented effect. A single-needle test is far easier than multi-hop reasoning, so it says little about effective context.',
  },
];
