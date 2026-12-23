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
        Chapter 3 built multi-head causal self-attention. A transformer is that layer plus a handful of deceptively
        simple ingredients: a <strong>residual connection</strong> around everything, a <strong>normalisation</strong>{' '}
        before everything, and a <strong>feed-forward network</strong> that alternates with attention. Stack that
        “block” 30–100 times and you have the body of every GPT, Llama, Qwen, DeepSeek and Mistral model. This lesson
        explains each ingredient, why it is there, and the mental model that ties them together: the{' '}
        <strong>residual stream</strong>.
      </p>

      <h2>The residual stream: one shared workspace</h2>
      <p>
        Every token position carries a single <M>d</M>-dimensional vector through the whole network (<M>{'d = 4{,}096'}</M>{' '}
        in Llama 3 8B). It starts as the token’s embedding. Then each sublayer <em>reads</em> from it and <em>adds</em>{' '}
        its result back:
      </p>
      <MB>{'x_{\\ell+1} = x_\\ell + f_\\ell(x_\\ell)'}</MB>
      <p>
        Unroll this over all sublayers and the final vector is simply a <em>sum</em>:
      </p>
      <MB>{'x_{\\text{final}} = \\underbrace{x_0}_{\\text{embedding}} + f_1(\\cdot) + f_2(\\cdot) + \\dots + f_{2L}(\\cdot)'}</MB>
      <p>
        That is the key mental model. The vector is not repeatedly <em>replaced</em>; it is a shared scratchpad, and each
        sublayer writes a small correction into it. Nothing is lost unless a later layer actively writes the opposite.
        Two kinds of sublayers take turns:
      </p>
      <table>
        <thead>
          <tr>
            <th>sublayer</th>
            <th>reads from</th>
            <th>job</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <strong>attention</strong>
            </td>
            <td>its own position and every earlier position</td>
            <td>
              <em>communication</em>: move information <em>between</em> tokens (“it” fetches features of “the key”)
            </td>
          </tr>
          <tr>
            <td>
              <strong>feed-forward (MLP)</strong>
            </td>
            <td>only its own position</td>
            <td>
              <em>computation</em>: transform what is already at the position (look up facts, combine features)
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        Attention gathers, the MLP thinks, and the residual stream is the bus that connects them. At the end, a final
        norm and the unembedding (chapter 2) read the stream at each position and turn it into next-token logits.
      </p>
      <Help title="Why residual connections make deep networks trainable">
        <p>
          Differentiate one step: <M>{'\\partial x_{\\ell+1} / \\partial x_\\ell = I + \\partial f_\\ell / \\partial x_\\ell'}</M>.
          The identity term means the gradient from the loss reaches layer 1 through a direct path, no matter how many
          layers sit on top. Without it (a plain stack <M>{'x_{\\ell+1} = f_\\ell(x_\\ell)'}</M>) the gradient is a
          product of 64+ Jacobians, which shrinks or explodes exponentially — the same problem that crippled RNNs
          (chapter 3, lesson 1).
        </p>
        <p>
          Residuals (He et al., ResNet, 2015) also make the <em>starting point</em> sensible: if every <M>{'f_\\ell'}</M>{' '}
          outputs roughly zero at initialisation, the whole network is roughly the identity, and training only has to
          learn useful corrections. GPT-2 helps this along by scaling the initial weights of each sublayer’s output
          projection by <M>{'1/\\sqrt{2L}'}</M> so the sum of <M>{'2L'}</M> contributions starts small.
        </p>
        <p>
          A nice consequence for interpretability: because the stream is a sum, you can apply the final norm and
          unembedding to it <em>halfway through</em> the network and read off “what the model would predict now”. This
          “logit lens” shows predictions sharpening layer by layer.
        </p>
      </Help>

      <h2>The block, in two lines</h2>
      <p>
        A modern <strong>pre-norm</strong> transformer block is exactly two residual updates:
      </p>
      <MB>{'\\begin{aligned} h &= x + \\operatorname{Attn}\\big(\\operatorname{Norm}_1(x)\\big) \\\\ x\' &= h + \\operatorname{FFN}\\big(\\operatorname{Norm}_2(h)\\big) \\end{aligned}'}</MB>
      <p>
        The norm sits <em>inside</em> the branch: the sublayer sees a normalised copy, but what gets added back is
        un-normalised, and the stream itself (the “highway”) is never touched by a norm until the very end. Input and
        output have the same shape <code>(B, n, d)</code>, which is what lets us stack blocks.
      </p>
      <Code lang="python" title="A Llama-style transformer block in PyTorch">{`
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class SwiGLU(nn.Module):                      # chapter 1, lesson 2
            def __init__(self, d, d_ff):
                super().__init__()
                self.gate = nn.Linear(d, d_ff, bias=False)
                self.up   = nn.Linear(d, d_ff, bias=False)
                self.down = nn.Linear(d_ff, d, bias=False)
            def forward(self, x):
                return self.down(F.silu(self.gate(x)) * self.up(x))

        class Block(nn.Module):
            def __init__(self, d, n_heads, d_ff):
                super().__init__()
                self.norm1 = nn.RMSNorm(d)
                self.attn  = CausalSelfAttention(d, n_heads)   # chapter 3, lesson 3
                self.norm2 = nn.RMSNorm(d)
                self.ffn   = SwiGLU(d, d_ff)

            def forward(self, x):                      # x: (B, n, d) — the residual stream
                x = x + self.attn(self.norm1(x))       # communicate across positions
                x = x + self.ffn(self.norm2(x))        # compute at each position
                return x
      `}</Code>
      <p>
        That is genuinely all. Everything that distinguishes a 2026 model from GPT-2 is a substitution <em>inside</em>{' '}
        one of these lines: a different attention (GQA, sparse, linear), a different FFN (mixture of experts), a different
        norm, or positions injected inside attention (next lesson).
      </p>

      <h2>Normalisation: LayerNorm and RMSNorm</h2>
      <p>
        Because every sublayer <em>adds</em> to the stream, its magnitude tends to grow with depth, and it can differ
        wildly between tokens. A matrix multiply is sensitive to scale: feed it a vector ten times larger and its output
        is ten times larger, which pushes softmaxes into saturation and SiLU gates into odd regimes. A normalisation layer
        hands each sublayer a vector of predictable size, whatever the stream currently looks like.
      </p>
      <p>
        The original transformer used <strong>LayerNorm</strong>: per token, subtract the mean of the <M>d</M> features,
        divide by their standard deviation, then apply a learned per-feature gain <M>{'\\gamma'}</M> and bias{' '}
        <M>{'\\beta'}</M>. Nearly all models since Llama (2023) use the simpler <strong>RMSNorm</strong> (Zhang &amp;
        Sennrich, 2019), which skips the mean and the bias:
      </p>
      <MB>{'\\operatorname{LayerNorm}(x) = \\gamma \\odot \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} + \\beta \\qquad \\operatorname{RMSNorm}(x) = g \\odot \\frac{x}{\\sqrt{\\tfrac{1}{d}\\sum_i x_i^2 + \\epsilon}}'}</MB>

      <h3>Worked example</h3>
      <p>
        Take one token with <M>{'d = 4'}</M>: <M>{'x = (1, 2, 3, 6)'}</M>, with gains of 1 and bias 0.
      </p>
      <table>
        <thead>
          <tr>
            <th></th>
            <th>RMSNorm</th>
            <th>LayerNorm</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>statistic</td>
            <td>
              <M>{'\\text{rms} = \\sqrt{(1+4+9+36)/4} = \\sqrt{12.5} = 3.54'}</M>
            </td>
            <td>
              <M>{'\\mu = 3'}</M>, <M>{'\\sigma = \\sqrt{(4+1+0+9)/4} = 1.87'}</M>
            </td>
          </tr>
          <tr>
            <td>output</td>
            <td>(0.28, 0.57, 0.85, 1.70)</td>
            <td>(−1.07, −0.53, 0.00, 1.60)</td>
          </tr>
          <tr>
            <td>property</td>
            <td>mean square = 1; direction unchanged</td>
            <td>mean 0, variance 1</td>
          </tr>
          <tr>
            <td>learned params</td>
            <td>
              <M>d</M> (gain)
            </td>
            <td>
              <M>{'2d'}</M> (gain + bias)
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        RMSNorm only rescales: the output points in exactly the same direction as the input, it is just put on a sphere
        of radius <M>{'\\sqrt{d}'}</M>. Experiments showed that the re-centring step of LayerNorm contributes little, while
        RMSNorm saves a reduction and is slightly faster — a free win that everyone adopted. Then the learned gain{' '}
        <M>g</M> lets the model re-emphasise individual features (and is often where a few huge “outlier features” live,
        which matters for quantization in chapter 10).
      </p>
      <Callout kind="info" title="Normalisation is per token">
        Both norms compute their statistics over the <M>d</M> features of <em>one</em> token, never across the batch or
        the sequence (unlike BatchNorm in vision models). So a token’s normalisation does not depend on other tokens,
        which keeps causality intact and works for batch size 1 at inference. The norm layers are tiny — <M>d</M>{' '}
        parameters each — but run in full precision even in heavily quantized models, because the division is sensitive.
      </Callout>
      <Help title="What is ε for, and why compute norms in FP32?">
        <p>
          <M>{'\\epsilon'}</M> (typically <M>{'10^{-5}'}</M> or <M>{'10^{-6}'}</M>) prevents division by zero for an
          all-zero vector and caps the amplification of tiny vectors. It is a <code>rms_norm_eps</code> entry in every
          Hugging Face config.
        </p>
        <p>
          The sum of squares over 4,096 features can overflow FP16 (max ≈ 65,504) if a few features are around 100,
          and BF16 has only 8 bits of mantissa, so the mean is computed with poor accuracy. Implementations therefore
          upcast to FP32 inside the norm, then cast back. This is one reason models keep norms (and often the embedding
          and output layers) in higher precision even when the big matrices are in 4 bits — the “BF16 backbone” in a
          mixed-precision checkpoint.
        </p>
      </Help>

      <h2>Where to put the norm: post-norm, pre-norm and friends</h2>
      <p>
        The 2017 transformer normalised <em>after</em> the residual addition: <M>{'x\' = \\operatorname{Norm}(x + f(x))'}</M>.
        That puts a norm on the highway itself, so the gradient to early layers must pass through every norm. Post-norm
        models were notoriously hard to train deep: they needed long learning-rate warm-ups and careful tuning, and
        diverged otherwise. GPT-2 (2019) moved the norm inside the branch (pre-norm) and added one final norm after the
        last block. Pre-norm trains stably at large depth with little fuss, which is why it became the default.
      </p>
      <table>
        <thead>
          <tr>
            <th>placement</th>
            <th>update</th>
            <th>used by</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>post-norm</td>
            <td>
              <M>{'\\operatorname{Norm}(x + f(x))'}</M>
            </td>
            <td>original Transformer, BERT</td>
          </tr>
          <tr>
            <td>pre-norm</td>
            <td>
              <M>{'x + f(\\operatorname{Norm}(x))'}</M>
            </td>
            <td>GPT-2/3, Llama, Mistral, Qwen, DeepSeek — the default</td>
          </tr>
          <tr>
            <td>sandwich (“peri”) norm</td>
            <td>
              <M>{'x + \\operatorname{Norm}(f(\\operatorname{Norm}(x)))'}</M>
            </td>
            <td>Gemma 2 and 3</td>
          </tr>
          <tr>
            <td>norm on the output only</td>
            <td>
              <M>{'x + \\operatorname{Norm}(f(x))'}</M>
            </td>
            <td>OLMo 2</td>
          </tr>
        </tbody>
      </table>
      <p>
        The newer variants address a weakness of pure pre-norm: nothing limits how large a sublayer’s <em>output</em>{' '}
        can get, so the stream can be dominated by a few big writes and late layers can contribute less and less. Norming
        the output keeps every write bounded. A related, now very common trick is <strong>QK-norm</strong> (OLMo 2,
        Gemma 3, Qwen 3): an RMSNorm applied to each head’s queries and keys right before the dot product, which stops
        attention logits from growing huge and the softmax from collapsing onto one token — a frequent cause of loss
        spikes in large runs.
      </p>
      <Callout kind="tip" title="Reading architecture notes">
        When a write-up says “pre-norm with RMSNorm and QK-norm”, you now know it means: an RMSNorm before each sublayer,
        one more after the last block, plus RMSNorms on <M>Q</M> and <M>K</M> inside attention. It is a stability choice,
        not a change in what the model computes.
      </Callout>

      <h2>The feed-forward sublayer</h2>
      <p>
        The second half of the block is the per-position MLP you met in chapter 1: in modern models a gated{' '}
        <strong>SwiGLU</strong> with three matrices,
      </p>
      <MB>{'\\operatorname{FFN}(x) = W_{\\text{down}}\\big(\\operatorname{SiLU}(W_{\\text{gate}}\\,x) \\odot W_{\\text{up}}\\,x\\big), \\qquad W_{\\text{gate}}, W_{\\text{up}} \\in \\mathbb{R}^{d_{ff} \\times d},\\ W_{\\text{down}} \\in \\mathbb{R}^{d \\times d_{ff}}'}</MB>
      <p>
        It expands each token to a wider hidden size <M>{'d_{ff}'}</M>, applies the gated non-linearity, and projects
        back. The classic GPT MLP had two matrices with <M>{'d_{ff} = 4d'}</M>, i.e. <M>{'8d^2'}</M> parameters; to keep
        the same budget with three matrices, SwiGLU models use <M>{'d_{ff} \\approx \\tfrac{8}{3}d'}</M>, though many go
        wider (Llama 3 8B: <M>{'d_{ff} = 14{,}336 = 3.5d'}</M>).
      </p>
      <p>
        Why is it there at all, when attention already mixes information? Attention outputs are weighted averages of
        value vectors — linear in the values. The MLP supplies the heavy, non-linear, per-token processing, and it holds
        most of the parameters. A useful picture (Geva et al., 2021) is a giant <strong>key–value memory</strong>: each
        of the <M>{'d_{ff}'}</M> hidden units is a “key” (a row of <M>{'W_{\\text{gate}}'}</M>/<M>{'W_{\\text{up}}'}</M>) that
        fires on a pattern in the stream, and its column of <M>{'W_{\\text{down}}'}</M> is the “value” written back —
        e.g. “Eiffel Tower … located in” fires units that write “Paris”-ish directions. Much factual knowledge appears to
        be stored this way.
      </p>
      <Callout kind="info" title="This is where mixture-of-experts plugs in">
        Because the FFN acts on each token independently, you can replace it with <em>many</em> FFNs (“experts”) and let
        a small router send each token to only a few of them (chapter 8). The Mistral 5 notes’ “512 routed experts, top-10
        + 1 shared expert” describes exactly this substitution: the second line of the block becomes “add the weighted
        outputs of 10 chosen expert FFNs plus one always-on FFN”. Attention and the residual stream stay as they are.
      </Callout>

      <h2>Counting one block</h2>
      <p>
        Let’s count a Llama 3 8B block: <M>{'d = 4{,}096'}</M>, 32 query heads and 8 key/value heads of size 128 (GQA,
        chapter 3), <M>{'d_{ff} = 14{,}336'}</M>, no biases.
      </p>
      <table>
        <thead>
          <tr>
            <th>component</th>
            <th>shape</th>
            <th>parameters</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <M>{'W_Q'}</M>, <M>{'W_O'}</M>
            </td>
            <td>4096 × 4096 each</td>
            <td>2 × 16.8 M = 33.6 M</td>
          </tr>
          <tr>
            <td>
              <M>{'W_K'}</M>, <M>{'W_V'}</M>
            </td>
            <td>4096 × 1024 each</td>
            <td>2 × 4.2 M = 8.4 M</td>
          </tr>
          <tr>
            <td>SwiGLU (gate, up, down)</td>
            <td>3 × 4096 × 14336</td>
            <td>176.2 M</td>
          </tr>
          <tr>
            <td>2 RMSNorm gains</td>
            <td>2 × 4096</td>
            <td>8,192</td>
          </tr>
          <tr>
            <td>
              <strong>block total</strong>
            </td>
            <td></td>
            <td>
              <strong>218.1 M</strong> (FFN ≈ 81%)
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        Thirty-two blocks give 6.98 B parameters; the embedding and unembedding add about 1.05 B for the familiar 8.0 B
        total (lesson 3 does the full count). Two takeaways: the FFN dominates parameters, and normalisation is
        negligible in size but essential in effect. In a big MoE model the imbalance is even more extreme — the experts
        hold the vast majority of all weights, which is why the Mistral 5 notes quantize <em>experts</em> to 4 bits
        while keeping the “backbone” (attention, norms, embeddings) in BF16.
      </p>

      <h2>Variation: parallel blocks</h2>
      <p>
        The standard block is sequential: the FFN reads the stream <em>after</em> attention has written to it. GPT-J and
        PaLM used a <strong>parallel</strong> block instead, where both sublayers read the same input:
      </p>
      <MB>{'x\' = x + \\operatorname{Attn}(\\operatorname{Norm}(x)) + \\operatorname{FFN}(\\operatorname{Norm}(x))'}</MB>
      <p>
        The two matrix-heavy computations can then run concurrently (and their input projections can be fused), which
        PaLM reported as roughly 15% faster training at large scale with little quality loss. The cost: the FFN cannot
        use what this layer’s attention just gathered — it only sees it one layer later. The Mistral 5 notes describe a
        partial version of this idea: the routed experts are fed from the stream <em>before</em> attention, so the
        expensive expert computation runs in parallel with the attention sublayer instead of waiting for it.
      </p>
      <Help title="Why order and wiring matter less than you might think">
        <p>
          Because everything communicates through an additive stream, the network is surprisingly tolerant of rewiring.
          Swapping adjacent layers, deleting a middle layer, or running attention and FFN in parallel usually degrades a
          trained model only modestly, and models trained that way from the start lose little. Many sublayers write small
          updates; the information each needs was usually placed in the stream several layers earlier.
        </p>
        <p>
          That robustness is also why research on “depth” keeps finding redundancy: the last few layers of many large
          models can be pruned with small losses, and the early-exit / logit-lens view shows many tokens are already
          predicted correctly halfway through.
        </p>
      </Help>

      <h2>Try it: why the wiring matters</h2>
      <p>
        The cell checks the worked norm example, then pushes a token through 48 random FFN sublayers wired two ways: as a
        plain stack <M>{'x \\leftarrow f(x)'}</M> and as a pre-norm residual stack{' '}
        <M>{'x \\leftarrow x + f(\\operatorname{Norm}(x))'}</M>. It prints the size of the stream and its{' '}
        <em>sensitivity</em> — how much the output moves when the input is nudged, a stand-in for how much gradient
        reaches the first layer.
      </p>
      <PyRunner
        code={`
          import numpy as np
          rng = np.random.default_rng(0)
          np.set_printoptions(precision=2, suppress=True)

          def rmsnorm(x, eps=1e-6):
              return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps)

          def layernorm(x, eps=1e-6):
              mu = x.mean(-1, keepdims=True)
              return (x - mu) / np.sqrt(x.var(-1, keepdims=True) + eps)

          x = np.array([1., 2., 3., 6.])
          print("RMSNorm  :", rmsnorm(x))
          print("LayerNorm:", layernorm(x))
          print("scale-invariant?", np.allclose(rmsnorm(10 * x), rmsnorm(x)))

          # 48 random FFN sublayers (d=64, hidden 128, SiLU)
          d, L = 64, 48
          silu = lambda z: z / (1 + np.exp(-z))
          Ws = [(rng.normal(size=(d, 2 * d)) / np.sqrt(d),
                 rng.normal(size=(2 * d, d)) / np.sqrt(2 * d)) for _ in range(L)]
          f = lambda h, W: silu(h @ W[0]) @ W[1]
          rms = lambda h: np.sqrt((h**2).mean())

          def run(x, wiring, log=False):
              h = x.copy()
              for l, W in enumerate(Ws, 1):
                  if wiring == "plain":
                      h = f(h, W)                       # replace the stream
                  else:
                      h = h + f(rmsnorm(h), W)          # pre-norm residual: add to it
                  if log and l in (1, 6, 12, 24, 48):
                      print(f"  after layer {l:2d}: stream rms = {rms(h):.3g}")
              return h

          x0 = rng.normal(size=d)
          nudge = 1e-4 * rng.normal(size=d)
          for wiring in ["plain", "pre-norm"]:
              print(wiring)
              out = run(x0, wiring, log=True)
              sens = rms(run(x0 + nudge, wiring) - out) / rms(nudge)
              print(f"  sensitivity of output to input: {sens:.3g}\\n")
        `}
      />
      <p>
        The plain stack’s signal shrinks every layer and is essentially zero after 48 — and so is its sensitivity: the
        first layer would receive no gradient. The residual stack keeps the signal, its stream grows slowly as layers add
        their writes (exactly why each sublayer needs a norm on its input), and a nudge to the input still visibly moves
        the output. Try replacing <code>rmsnorm(h)</code> with <code>h</code>: without the norm, each layer’s write grows with
        the stream, the growth compounds, and the values blow up to overflow (NumPy will warn and print{' '}
        <code>inf</code>/<code>nan</code>).
      </p>

      <h2>Summary</h2>
      <ul>
        <li>
          The <strong>residual stream</strong> is a <M>d</M>-vector per token that sublayers read from and add to; the final
          representation is the embedding plus the sum of all sublayer outputs. Attention moves information between
          positions; the FFN processes each position.
        </li>
        <li>
          A pre-norm block is <M>{'x \\mathrel{+}= \\operatorname{Attn}(\\operatorname{Norm}(x))'}</M>, then{' '}
          <M>{'x \\mathrel{+}= \\operatorname{FFN}(\\operatorname{Norm}(x))'}</M>, with one final norm after the last block.
        </li>
        <li>
          <strong>RMSNorm</strong> divides each token by its root-mean-square and applies a learned gain; it replaced
          LayerNorm (no mean, no bias). Variants add norms on sublayer outputs (Gemma, OLMo 2) and on <M>Q</M>/<M>K</M>{' '}
          (QK-norm).
        </li>
        <li>
          The SwiGLU FFN holds ~80% of a dense block’s parameters (218 M per Llama 3 8B block, 176 M of it FFN) and is
          the part that mixture-of-experts replaces.
        </li>
        <li>Parallel blocks feed attention and FFN from the same input so they can run concurrently.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'In a pre-norm transformer, what is the update performed by the attention sublayer?',
    options: [
      '$x \\leftarrow x + \\operatorname{Attn}(\\operatorname{Norm}(x))$',
      '$x \\leftarrow \\operatorname{Norm}(x + \\operatorname{Attn}(x))$',
      '$x \\leftarrow \\operatorname{Attn}(\\operatorname{Norm}(x))$',
      '$x \\leftarrow \\operatorname{Norm}(\\operatorname{Attn}(x))$',
    ],
    answer: 0,
    explain:
      'The sublayer sees a normalised copy, and its output is added to the un-normalised stream. Option 2 is the original post-norm; options 3 and 4 drop the residual connection.',
  },
  {
    type: 'mcq',
    prompt: 'What is $\\operatorname{RMSNorm}(x)$ for $x = (3, 4, 0, 0)$, with gain 1 and $\\epsilon \\approx 0$?',
    options: ['$(1.2, 1.6, 0, 0)$', '$(0.6, 0.8, 0, 0)$', '$(0.75, 1, 0, 0)$', '$(1.06, 1.63, -0.82, -0.82)$'],
    answer: 0,
    explain:
      'Mean square $= (9 + 16)/4 = 6.25$, rms $= 2.5$, so $x / 2.5 = (1.2, 1.6, 0, 0)$. Option 2 divides by the L2 norm (5) instead of the rms; option 4 is LayerNorm-like (it subtracts the mean).',
  },
  {
    type: 'mcq',
    prompt: 'Which sublayer moves information **between** token positions?',
    options: ['Attention', 'The feed-forward network', 'RMSNorm', 'All three'],
    answer: 0,
    explain:
      'Only attention reads other positions. The FFN and the norms act on each token’s vector independently — which is also why the FFN can be swapped for a per-token mixture of experts.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** reasons residual connections help train deep transformers.',
    options: [
      'The gradient has an identity path from the loss to every layer',
      'At initialisation each block is close to the identity, so training learns small corrections',
      'They remove the need for any normalisation',
      'Later layers can read what earlier layers wrote, because nothing is overwritten',
    ],
    answer: [0, 1, 3],
    explain:
      '$\\partial(x + f(x))/\\partial x = I + f\'$ keeps gradients alive; near-zero sublayer outputs make the network start near the identity; and the additive stream preserves earlier writes. Norms are still needed because the stream’s scale drifts as writes accumulate.',
  },
  {
    type: 'mcq',
    prompt: 'A dense model has $d = 2{,}048$ and a SwiGLU FFN with $d_{ff} = 8{,}192$. Roughly what share of a block’s parameters is in the FFN, if attention is standard MHA ($4d^2$)?',
    options: ['75%', '50%', '90%', '25%'],
    answer: 0,
    explain:
      'FFN: $3 \\cdot 2048 \\cdot 8192 = 12d^2$ ($d_{ff} = 4d$). Attention: $4d^2$. Share $= 12/16 = 75\\%$.',
  },
];
