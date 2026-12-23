import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { ApplicationsCapstoneMemoryWidget } from '../../../widgets/llm/ApplicationsCapstoneMemory';

const ARTICLE = 'https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html';

export default function Lesson() {
  return (
    <>
      <p>
        This is the lesson the whole track has been building towards. On December 18, 2026 Sebastian Raschka published{' '}
        <a href={ARTICLE} target="_blank" rel="noreferrer">
          “Mistral 5 Architecture Notes”
        </a>
        , a short write-up of two new open-weight models: <strong>Mistral 5 Flash (422B-A24B)</strong> and{' '}
        <strong>Mistral 5 Nano (95B-A7B)</strong>. It is about a page and a half long, and almost every sentence packs in
        an idea that took a whole lesson to explain. Open it in another tab and read along: we go through it section by
        section, in the article’s order, and for every term we name the lesson where you learned it. Where the notes
        stay brief, we fill in the numbers ourselves from the published model configs (<code>params.json</code>), which
        is exactly what you would do when reading a write-up like this for real.
      </p>
      <Callout kind="tip" title="How to use this lesson">
        Each section starts with a short quote or paraphrase from the notes, then unpacks it. If a step feels shaky,
        go back to the lesson named in brackets: this is a review of the whole track, not new material. The few things
        that are new (the DeltaProduct product form, the memory accounting of the DGX Spark run) are worked out step
        by step.
      </Callout>

      <h2>1. Two models, two pairs of numbers</h2>
      <p>
        The names follow the convention from chapter 8 (<em>Experts, routers &amp; active parameters</em>):{' '}
        <strong>422B-A24B</strong> means 422 billion parameters in total, of which about 24 billion are{' '}
        <em>active</em> for each token. Total parameters decide how much memory you need to hold the model; active
        parameters decide the compute per token and — at batch size 1 — how many bytes each decoded token must read
        (chapter 6, <em>The KV cache, prefill &amp; decode</em>). Nano’s model card gives the precise values: 95.2 B
        total and 6.7 B active, about 7% of the model per token.
      </p>
      <p>
        The notes also say the drawings omit “the vision encoder and the multi-token prediction head”. Both models
        accept images (a separate vision transformer turns image patches into embedding vectors that enter the language
        model like tokens) and both ship an <strong>MTP head</strong> — keep that in mind for section 7.
      </p>

      <h2>2. Why 92 sublayers? Counting blocks</h2>
      <blockquote>
        “Why does the model card list 92 sublayers when I only drew 52 decoder blocks? […] 36 blocks have a
        mixture-of-experts (MoE) layer, 4 have a dense feed-forward layer, and 12 skip the feed-forward layer
        altogether. Counting the feed-forward layers separately, we get 52 + 36 + 4 = 92.”
      </blockquote>
      <p>
        Recall chapter 4 (<em>The transformer block &amp; residual stream</em>): a standard block has two sublayers,
        each reading from and adding back to the residual stream — a <strong>token mixer</strong> (attention, which
        moves information between positions) and a <strong>channel mixer</strong> (the feed-forward network, which
        transforms each position on its own). A “block” in Raschka’s drawing is one mixer plus whatever FFN follows it.
        NVIDIA’s Megatron convention, which Mistral’s config uses, instead counts every mixer and every FFN as its own
        layer. The config encodes the whole stack as one string, one character per sublayer:
      </p>
      <Code lang="text" title="hybrid_layer_pattern from the Nano and Flash params.json">{`
        Nano  (72): M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
        Flash (92): M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-

        M = linear-attention mixer (Gated DeltaProduct)    * = softmax-attention mixer (sparse MQA)
        E = MoE feed-forward                               - = dense feed-forward
      `}</Code>
      <p>
        Read it left to right as the order of computation. Each token mixer (<code>M</code> or <code>*</code>) starts a
        new “block”; an <code>E</code> or <code>-</code> right after it is that block’s FFN; a mixer followed directly by
        another mixer is a block with no FFN. Run the cell to check both counts.
      </p>
      <PyRunner
        title="Decoding the layer pattern"
        code={`
          patterns = {
              "Nano":  "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
              "Flash": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
          }
          for name, p in patterns.items():
              blocks = []                      # one entry per mixer: (mixer, ffn or None)
              for c in p:
                  if c in "M*":
                      blocks.append([c, None])
                  else:
                      blocks[-1][1] = c        # FFN belongs to the preceding mixer
              n_soft = sum(m == "*" for m, _ in blocks)
              n_moe  = sum(f == "E" for _, f in blocks)
              n_mlp  = sum(f == "-" for _, f in blocks)
              n_none = sum(f is None for _, f in blocks)
              print(f"{name}: {len(blocks)} blocks ({n_soft} softmax, {len(blocks) - n_soft} linear) | "
                    f"{n_moe} MoE + {n_mlp} dense + {n_none} without FFN | "
                    f"sublayers = {len(blocks)} + {n_moe} + {n_mlp} = {len(p)}")
        `}
      />
      <p>
        Flash: 52 blocks, of which 12 use softmax attention and 40 linear attention; 36 MoE + 4 dense FFNs + 12 blocks
        without an FFN, so 52 + 36 + 4 = 92. Nano: 40 + 28 + 4 = 72, exactly the figure in the notes. The pattern also
        shows the rhythm of the design: the softmax layers (<code>*</code>) are spread evenly through the depth, every
        softmax mixer is directly preceded by a linear mixer that has no FFN of its own (that is where the 8 or 12
        FFN-less blocks come from), and the dense FFNs sit only at the very start and end of the stack.
      </p>
      <Help title="Why would a block skip the FFN?">
        <p>
          In chapter 4 (<em>The full decoder-only model</em>) every block had both sublayers, but nothing forces that.
          The residual stream is just a running sum; any sequence of sublayers that read from it and add to it is a
          valid model. Here, the linear mixer just before each softmax-attention mixer has no FFN, so the two token mixers run
          back to back. Skipping an FFN saves its parameters and compute; where to spend sublayers is simply another
          design knob, tuned by the model makers with small-scale experiments.
        </p>
        <p>
          The practical lesson for reading configs: “layers” is ambiguous. Always check whether a number counts blocks
          or sublayers before comparing two models’ depths.
        </p>
      </Help>

      <h2>3. Hybrid attention: 8 of 40</h2>
      <blockquote>
        “Only 8 of Nano’s 40 decoder blocks use softmax attention. The other 32 use linear attention.”
      </blockquote>
      <p>
        This is the hybrid recipe from chapter 7 (<em>Hybrid architectures &amp; long context</em>). The two kinds of
        layer have opposite strengths:
      </p>
      <table>
        <thead>
          <tr>
            <th />
            <th>softmax attention (8 layers)</th>
            <th>linear attention (32 layers)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>memory per sequence</td>
            <td>KV cache, grows with every token</td>
            <td>fixed-size state matrix, independent of length</td>
          </tr>
          <tr>
            <td>decode cost per token</td>
            <td>grows with context (here: capped by sparsity)</td>
            <td>constant</td>
          </tr>
          <tr>
            <td>strength</td>
            <td>exact lookup of any earlier token (copying, retrieval)</td>
            <td>cheap, smooth summarisation of the past</td>
          </tr>
          <tr>
            <td>lesson</td>
            <td>chapter 3, chapter 7 lessons 1–2</td>
            <td>chapter 7, <em>Linear attention, SSMs &amp; DeltaNet</em></td>
          </tr>
        </tbody>
      </table>
      <p>
        A few softmax layers give the model precise recall; the many linear layers do most of the work at a fixed cost.
        The ratio 1 : 4 (8 of 40 in Nano, 12 of 52 in Flash) is in the range that Qwen3-Next and the Nemotron hybrids
        also use. Then Mistral makes the softmax layers themselves cheaper in two ways at once: MQA and sparsity.
      </p>

      <h2>4. Sparse MQA with a 2,048-position indexer</h2>
      <blockquote>
        “For the softmax attention layers, Nemotron uses grouped-query attention (GQA), and Mistral uses multi-query
        attention (MQA). […] for each new token, an indexer selects up to 2,048 token positions, which are also shared
        across all query heads.”
      </blockquote>
      <h3>The MQA half</h3>
      <p>
        From chapter 7 (<em>Shrinking the KV cache: MQA, GQA &amp; MLA</em>): in multi-head attention every query head
        has its own key and value head; GQA lets groups of query heads share one K/V head; <strong>MQA</strong> is the
        extreme where all query heads share a single K head and a single V head. Nano’s config says exactly that:{' '}
        <code>n_heads: 16</code>, <code>n_kv_heads: 1</code>, <code>head_dim: 256</code> (Flash: 32 query heads, still 1
        K/V head). The KV cache per token and layer is therefore just one 256-dim key and one 256-dim value — 16× less
        than full multi-head attention with the same heads. The usual worry about MQA is lost quality, but with only 8
        softmax layers doing the precise lookups and big 256-dim heads, the trade is cheap.
      </p>
      <h3>The sparse half: a DSA-style indexer</h3>
      <p>
        From chapter 7 (<em>Sliding windows, sparse attention &amp; FlashAttention</em>): DeepSeek Sparse Attention
        (DSA) adds a small, cheap <strong>indexer</strong> that scores every earlier position, keeps the top <M>k</M>,
        and runs normal softmax attention over only those. The indexer has its own tiny queries and keys. In
        DeepSeek-V3.2’s formulation the score of earlier position <M>s</M> for the current token <M>t</M> is
      </p>
      <MB>{'I_{t,s} = \\sum_{j=1}^{H^I} w_{t,j}\\,\\operatorname{ReLU}\\!\\big(q^{I}_{t,j} \\cdot k^{I}_{s}\\big), \\qquad \\mathcal{S}_t = \\operatorname{top\\text{-}k}_{s \\le t}\\, I_{t,s}, \\quad k = 2048'}</MB>
      <p>
        Nano’s <code>dsa</code> block matches this shape: <code>topk: 2048</code>, <code>n_heads: 4</code>,{' '}
        <code>head_dim: 128</code>, and <code>fp8_indexer: true</code>. Per earlier position the indexer costs{' '}
        <M>{'4 \\times 128 = 512'}</M> multiply-adds in FP8; full attention over that position would cost{' '}
        <M>{'16 \\times 256 = 4096'}</M> for the scores plus as many for the weighted values, in BF16. So the indexer
        still looks at <em>every</em> position — it is linear per token and quadratic over a prefill — but roughly
        16–30× more cheaply, and the expensive attention touches only 2,048 positions.
      </p>
      <p>
        Here is what makes sparse attention and MQA a natural pair: the selected set <M>{'\\mathcal{S}_t'}</M> is{' '}
        <strong>shared by all query heads</strong>. With a single K/V head, the kernel gathers one block of 2,048 keys
        and values per layer and every head reuses it, a dense, GPU-friendly memory access. Each head still computes its
        own softmax over those positions, so the heads can weight them differently. Figure 3 in the notes draws this with
        3 instead of 2,048 positions; the cell below rebuilds it.
      </p>
      <PyRunner
        title="Figure 3 in code: one shared selection, 16 heads, per-head weights"
        code={`
          import numpy as np
          rng = np.random.default_rng(3)
          T, d, H, topk = 6, 256, 16, 3          # 6 tokens, MQA with 16 query heads, keep 3 positions
          Hi, di = 4, 128                         # indexer: 4 small heads of 128 dims

          K = rng.normal(size=(T, d)); V = rng.normal(size=(T, d))   # ONE key and ONE value head (MQA)
          Q = rng.normal(size=(H, d))                                # 16 query heads for token 6
          kI = rng.normal(size=(T, di))                              # one indexer key per position
          qI = rng.normal(size=(Hi, di)); w = rng.random(Hi)         # indexer queries and head weights

          score = (w[:, None] * np.maximum(qI @ kI.T, 0)).sum(0)     # I_{6,s} for s = 1..6
          sel = np.sort(np.argsort(-score)[:topk])
          print("indexer scores:", np.round(score, 1))
          print("selected positions (1-based):", sel + 1)

          logits = Q @ K[sel].T / np.sqrt(d)                         # (16 heads, 3 positions)
          A = np.exp(logits - logits.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
          out = A @ V[sel]                                           # (16, 256)
          for h in range(3):
              print(f"head {h}: weights over positions {(sel + 1).tolist()} =", np.round(A[h], 2))
          print("output shape:", out.shape, "| K/V rows read:", len(sel), "of", T)
        `}
      />
      <h3>What 0.2% buys — and what it does not</h3>
      <p>
        “If we fill up the 1M-token context window, each query head attends to about 0.2% of the tokens”:{' '}
        <M>{'2048 / 1{,}048{,}576 = 0.195\\%'}</M>. That is a statement about <em>compute</em>, not memory. The notes
        add the important parenthesis: “We still have to keep the other keys and values in the KV cache since we may
        need them for the next token.” The next token’s indexer may choose a different set, so nothing can be thrown
        away. Let us compute the cache, as promised in lesson 1, using the config values:
      </p>
      <table>
        <thead>
          <tr>
            <th>per token, per sparse-MQA layer</th>
            <th>values</th>
            <th>FP16 bytes</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>one key (256) + one value (256)</td>
            <td>512</td>
            <td>1,024</td>
          </tr>
          <tr>
            <td>one indexer key (128)</td>
            <td>128</td>
            <td>256</td>
          </tr>
          <tr>
            <td>× 8 layers (Nano)</td>
            <td>5,120</td>
            <td>10 KiB</td>
          </tr>
          <tr>
            <td>× 1,048,576 tokens</td>
            <td>5.4 billion</td>
            <td>
              <strong>10 GiB</strong> (5 GiB with the FP8 cache the vLLM config enables)
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        For comparison, a classic model with 40 full-attention layers and GQA with 8 K/V heads of 128 dimensions would
        need <M>{'40 \\times 2 \\times 8 \\times 128 \\times 2'}</M> bytes = 160 KiB per token, i.e. 160 GiB at 1M
        tokens — 16× more. The 32 linear-attention layers contribute no per-token cache at all (next section). Keep the
        10 GiB in mind: you will see it again in Raschka’s DGX Spark measurements.
      </p>
      <Help title="No positional encoding in the attention layers">
        <p>
          Nano’s config sets <code>"nope": "nope"</code> and <code>rope_head_dim: 0</code>: the attention layers use no
          rotary embedding at all (“NoPE”). Chapter 4 (<em>Positional information: sinusoids to RoPE</em>) explained why
          that can work in a hybrid. The linear-attention layers process tokens as a recurrence (and with a short causal
          convolution), so they are order-aware by construction and write positional information into the residual
          stream. The softmax layers then only have to do content-based lookup, and there is no RoPE frequency range
          to stretch when the context is extended to 1M tokens (chapter 7, <em>Hybrid architectures &amp; long
          context</em>).
        </p>
      </Help>

      <h2>5. Gated DeltaProduct: three delta-rule steps per token</h2>
      <blockquote>
        “In Gated DeltaNet, we apply the delta rule once per token to update a fixed-size memory matrix. In Mistral 5,
        we update the same matrix 3 times in a row, each time with a different key, value, and update strength. We then
        read from the matrix once.”
      </blockquote>
      <p>
        Recall chapter 7 (<em>Linear attention, SSMs &amp; DeltaNet</em>). Linear attention keeps a state matrix{' '}
        <M>{'S \\in \\mathbb{R}^{d_v \\times d_k}'}</M> that acts as an associative memory: reading with a query is{' '}
        <M>{'o_t = S_t q_t'}</M>. Plain linear attention just adds <M>{'v_t k_t^\\top'}</M> each step, so old
        associations pile up. The <strong>delta rule</strong> first asks what the memory currently returns for the key,{' '}
        <M>{'S k_t'}</M>, and corrects it toward the new value with strength <M>{'\\beta_t \\in (0, 1]'}</M>; Gated
        DeltaNet also decays the whole memory with a gate <M>{'\\alpha_t \\in (0, 1)'}</M>:
      </p>
      <MB>{'S_t = \\alpha_t S_{t-1} + \\beta_t\\,(v_t - \\alpha_t S_{t-1} k_t)\\,k_t^\\top = \\alpha_t S_{t-1}\\big(I - \\beta_t k_t k_t^\\top\\big) + \\beta_t v_t k_t^\\top'}</MB>
      <p>
        The matrix <M>{'I - \\beta k k^\\top'}</M> (with unit-length <M>k</M>) is the <strong>state transition</strong>:
        it shrinks the memory along the direction <M>k</M> and leaves every other direction alone. A Householder
        reflection is the special case <M>{'\\beta = 2'}</M>. DeltaProduct (Siems et al., 2025) simply takes{' '}
        <M>{'n_h'}</M> such steps per token, each with its own key, value and strength, produced by separate
        projections of the same token. Mistral’s config: <code>num_householder: 3</code>. Writing out three steps,
        with the decay applied once:
      </p>
      <MB>{'S_t = \\alpha_t S_{t-1} \\underbrace{\\prod_{j=1}^{3} \\big(I - \\beta_{t,j} k_{t,j} k_{t,j}^\\top\\big)}_{\\text{product of 3 transitions}} + \\sum_{j=1}^{3} \\beta_{t,j} v_{t,j} k_{t,j}^\\top \\prod_{l=j+1}^{3} \\big(I - \\beta_{t,l} k_{t,l} k_{t,l}^\\top\\big)'}</MB>
      <p>
        That product of three transition matrices is the name: Delta<em>Product</em>. Why bother? A single factor can
        only change the memory along one direction per token; a product of three can rotate and reflect it in a
        3-dimensional subspace. The DeltaProduct paper shows this makes linear RNNs markedly better at{' '}
        <em>state tracking</em> (following a changing situation, like the order of items after several swaps), one of
        the classic weaknesses of linear attention compared with softmax attention. The costs: three keys, values and
        strengths per token instead of one, and three sequential updates — but the state stays the same size and is
        read only once.
      </p>
      <PyRunner
        title="Three delta steps = one product-form update"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)
          dk, dv, nh = 128, 64, 3                     # Nano: qk_head_dim 128, v_head_dim 64, num_householder 3
          unit = lambda x: x / np.linalg.norm(x)
          S_prev = rng.normal(size=(dv, dk)) * 0.1
          alpha = 0.97
          ks = [unit(rng.normal(size=dk)) for _ in range(nh)]
          vs = [rng.normal(size=dv) for _ in range(nh)]
          betas = [0.9, 0.5, 0.7]
          I = np.eye(dk)

          # (a) what the code does: decay once, then three delta-rule steps
          S = alpha * S_prev
          for k, v, b in zip(ks, vs, betas):
              S = S + b * np.outer(v - S @ k, k)      # correct the memory's answer for key k toward v

          # (b) the same thing as one equation: a product of transition matrices
          A = I.copy()
          for k, b in zip(ks, betas):
              A = A @ (I - b * np.outer(k, k))
          B = np.zeros((dv, dk))
          for j, (k, v, b) in enumerate(zip(ks, vs, betas)):
              tail = I.copy()
              for k2, b2 in zip(ks[j + 1:], betas[j + 1:]):
                  tail = tail @ (I - b2 * np.outer(k2, k2))
              B += b * np.outer(v, k) @ tail
          print("max |sequential - product form| =", np.abs(S - (alpha * S_prev @ A + B)).max())

          # one delta step with beta = 1 stores a pair exactly: afterwards S k = v
          k, v = ks[0], vs[0]
          S1 = S_prev + np.outer(v - S_prev @ k, k)
          print("beta = 1:  max |S k - v| =", np.abs(S1 @ k - v).max())
          q = rng.normal(size=dk)
          print("one read per token: o = S q has shape", (S @ q).shape)
          print("state size per head:", S.size, "numbers, independent of how many tokens came before")
        `}
      />
      <p>
        Now the memory bill. Nano has 32 GDP layers with 24 heads each, and every head keeps a{' '}
        <M>{'64 \\times 128'}</M> state:
      </p>
      <MB>{'32 \\times 24 \\times 64 \\times 128 = 6.3\\text{ M numbers} \\;\\approx\\; 24\\text{ MiB in FP32}'}</MB>
      <p>
        per conversation — at 100 tokens or at a million. (Flash, 40 layers × 40 heads: 50 MiB.) That is why 32 of the
        40 blocks can be linear attention without growing the 10 GiB cache from the previous section by a single byte
        per token.
      </p>
      <Help title="The other details in Figure 4: convolution, gate and norm placement">
        <p>
          Like Gated DeltaNet in Qwen3-Next, each GDP layer first passes its queries, keys and values through a short
          causal convolution over the last few tokens (<code>conv_kernel_size: 4</code>), a cheap way to give the layer
          local context before the recurrence. The decay gate <M>{'\\alpha_t'}</M> comes from a softplus-parameterised
          projection (<code>decay.activation: "softplus"</code>), which keeps it in <M>(0, 1)</M>.
        </p>
        <p>
          The small difference Raschka points out is the order of the last two operations. Qwen3-Next normalises the
          read-out and then multiplies by the output gate, <M>{'\\operatorname{RMSNorm}(o) \\odot g'}</M>; Mistral 5
          applies the gate first and normalises afterwards, <M>{'\\operatorname{RMSNorm}(o \\odot g)'}</M> — the
          “gated RMSNorm” of Mamba-2, which is what the config’s <code>output_gate: "mamba2"</code> refers to. Speaking
          of Mamba-2: the notes mention that Nemotron 3.5 uses Mamba-2 layers in this slot. Mamba-2’s update is the
          simpler <M>{'S_t = a_t S_{t-1} + v_t k_t^\\top'}</M> (a scalar decay, no delta correction), so DeltaProduct
          is the more expressive — and more expensive — choice of linear mixer.
        </p>
      </Help>

      <h2>6. Shortcut Latent MoE</h2>
      <blockquote>
        “They modify the Latent MoE from Nemotron and add a shortcut connection […] the routed experts operate in a
        lower-dimensional space (1,536 instead of 5,632 dimensions in Mistral 5 Flash). […] the router and the routed
        experts get their input before the attention module […] So, we can run 10 of the 11 active experts in parallel
        with the attention module. Only the shared expert has to wait for the attention output.”
      </blockquote>
      <p>Three ideas from chapter 8 are stacked here. Take them one at a time.</p>
      <ol>
        <li>
          <strong>Fine-grained experts with a shared expert</strong> (<em>Modern MoE designs</em>): 512 small routed
          experts per MoE layer, top-10 per token, plus 1 shared expert that every token runs. Nemotron 3 Super also has
          512 routed experts but picks 22. The router uses normalised sigmoid gates and the aux-loss-free bias balancing
          of <em>Load balancing &amp; expert parallelism</em> (config: <code>NORMALIZED_SIGMOID</code>,{' '}
          <code>use_load_balancing_bias</code>).
        </li>
        <li>
          <strong>Latent experts</strong>: a shared down-projection maps the token from <M>d</M> to a smaller latent
          width <M>\ell</M>, the routed experts work there, and an up-projection maps the combined result back. Flash:{' '}
          <M>{'d = 5632 \\to \\ell = 1536'}</M> (3.7× smaller); Nano: <M>{'3072 \\to 768'}</M> (4×). Each expert and
          each token sent to an expert shrinks by that factor.
        </li>
        <li>
          <strong>The shortcut</strong>: the router and the routed experts read the residual stream from{' '}
          <em>before</em> the block’s attention, while the shared expert reads it after.
        </li>
      </ol>
      <MB>{'h = x + \\operatorname{Mixer}(\\operatorname{Norm}(x)), \\qquad x_{\\text{out}} = h + \\operatorname{FFN}^{\\text{shared}}(\\operatorname{Norm}(h)) + \\underbrace{W_\\uparrow \\sum_{i \\in \\operatorname{top10}(x)} g_i(x)\\, E_i\\big(W_\\downarrow \\operatorname{Norm}(x)\\big)}_{\\text{depends only on } x}'}</MB>
      <p>
        Because the routed part depends only on <M>x</M>, the GPU can route, dispatch, run the 10 routed experts and
        combine <em>while</em> it computes the mixer (the orange arrow in the notes’ Figure 5). On a multi-GPU server,
        that is when the slow all-to-all exchanges of expert parallelism happen, so their latency hides behind
        attention. Chapter 4 already met the reason this costs little quality: in a residual stream, most of what a
        sublayer reads was written many layers earlier, so letting the routed experts see the stream one sublayer
        early barely matters, and the shared expert still sees the fresh attention output.
      </p>
      <Code lang="python" title="One block with a Shortcut Latent MoE (sketch, norms simplified)">{`
        def block(x):                                   # x: (tokens, d)
            xn = norm(x)
            gates, idx = router(xn, k=10)               # \\
            z = W_down(xn)                              #  | depends only on x:
            routed = W_up(combine(experts(z, idx), gates))  # /  can run concurrently with the mixer
            h = x + mixer(xn)                           # sparse MQA or Gated DeltaProduct
            return h + shared_expert(norm(h)) + routed  # only the shared expert waits for h
      `}</Code>
      <Help title="How the parameters split (Nano, from params.json)">
        <p>
          One routed expert in Nano is a squared-ReLU MLP with two matrices of <M>{'768 \\times 4096'}</M>: 6.3 M
          parameters. All routed experts together: <M>{'28 \\times 512 \\times 6.3\\text{ M} \\approx 90.2\\text{ B}'}</M>{' '}
          of the 95.2 B total. Per token only <M>{'28 \\times 10'}</M> of them run, about 1.76 B parameters. The other
          ~5 B parameters — embeddings, the mixers, the shared and dense FFNs, the latent projections, the MTP head —
          are the <strong>backbone</strong>, and most of the backbone runs for every token. Remember this split; it
          explains the DGX Spark numbers below.
        </p>
      </Help>

      <h2>7. The part the drawings leave out: the MTP head</h2>
      <p>
        Both models ship a multi-token prediction head (config: <code>mtp.depth: 3</code>), and the model card’s vLLM
        command enables it as a drafter: <code>{'--speculative-config \'{"method": "mtp", "num_speculative_tokens": 3}\''}</code>
        . This is chapter 6 (<em>Speculative decoding, MTP &amp; serving</em>): the small head proposes the next 3
        tokens, the full model verifies all of them in one forward pass, and every accepted draft token is a token that
        did not need its own pass. Decoding at batch 1 is bandwidth-bound, so verifying 4 positions costs barely more
        than computing 1. Keep in mind that Raschka’s llama.cpp measurements below were made{' '}
        <strong>without</strong> speculative decoding, so they are a lower bound on what the model can do on that
        machine.
      </p>

      <h2>8. The benchmarks, and how to read them</h2>
      <blockquote>
        “Mistral 5 Flash and DeepSeek V4.1 Flash 1214 are pretty much tied on the Intelligence Index (40.38 vs.
        40.64). The much smaller Mistral 5 Nano scores 35.64.”
      </blockquote>
      <p>
        Everything from lesson 3 (<em>Benchmarks &amp; evaluation</em>) applies. Go through the checklist from that
        lesson for this sentence:
      </p>
      <table>
        <thead>
          <tr>
            <th>question</th>
            <th>answer in the notes</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Who measured?</td>
            <td>Artificial Analysis, an independent evaluator with its own harness — not the model makers</td>
          </tr>
          <tr>
            <td>Which index and version, which date?</td>
            <td>Intelligence Index v5.0.2, as of December 17, 2026</td>
          </tr>
          <tr>
            <td>Which settings?</td>
            <td>
              max reasoning effort for both Mistral 5 models (chapter 9, <em>Reasoning models, RLVR &amp; test-time
              compute</em>: more thinking tokens, higher cost)
            </td>
          </tr>
          <tr>
            <td>Is the gap bigger than the noise?</td>
            <td>
              0.26 points between the Flash models: no. “Pretty much tied” is the correct reading. Nano is about 5
              points behind with a quarter of the total and less than a third of the active parameters.
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        The figure itself is a time plot whose steps “connect each model family’s best scores to date” — a running
        maximum per family, which shows how fast each lab improves rather than individual releases.
      </p>
      <h3>Caveat 1: a harness without compaction</h3>
      <blockquote>
        “AA ran mini-swe-agent without context compaction on Terminal-Bench-Science. DeepSeek ran out of context in
        about 41% of its attempts, and AA counted those as failures.”
      </blockquote>
      <p>
        You know exactly what this means from lesson 2 (<em>Tool use &amp; agents</em>): an agent’s context grows with
        every tool call; a harness that compacts would summarise old steps and keep going; mini-swe-agent, run this
        way, simply stops. A failure caused by the harness is counted as a failure of the model. Notice what Raschka
        does <em>not</em> conclude: “How many of these tasks would DeepSeek have solved with compaction? We don’t
        know.” Some of those runs might have failed anyway; none were given the chance. Because the Intelligence Index
        averages many components, one component depressed by a harness limit can shift the total by enough to turn a
        tie into a “win”. That is why you look at the breakdown before reading the headline.
      </p>
      <h3>Caveat 2: a different index, a different harness, a different benchmark set</h3>
      <blockquote>
        “On AA’s Coding Agent Index, the gap widens to almost 6 points. DeepSeek V4.1 Flash 1214 in DeepSeek Harness
        scores 48.99 vs. 43.07 for Mistral 5 Flash in Mistral Vibe. […] Since AA also changed the set of benchmarks
        compared to Figure 6, we can’t attribute the larger gap to the harnesses alone.”
      </blockquote>
      <p>
        The Coding Agent Index v2.1 is, per the Nano model card, the equal-weight average of three agentic coding
        evaluations (Terminal-Bench 4.1, SWE-Atlas-QnA-AA and FrontierCode 2.0), each model run in its own maker’s
        coding harness. Two things changed at once compared with the Intelligence Index — the harness <em>and</em> the
        benchmarks — so the 5.92-point gap cannot be pinned on either. This is the classic confound: to attribute a
        difference to one variable, hold everything else fixed (lesson 3, “fix everything except the variable you
        test”). Nano scores 31.27 here, in Mistral Vibe.
      </p>
      <Help title="Is 5.92 points on three agentic benchmarks real?">
        <p>
          A rough check with the formula from lesson 3. Suppose — just for the estimate — each component had about 100
          tasks and scores around 45%. One component’s standard error is <M>{'\\sqrt{0.45 \\cdot 0.55 / 100} \\approx 5'}</M>{' '}
          points; the average of three independent components has <M>{'5/\\sqrt 3 \\approx 2.9'}</M>; the difference
          of two models has <M>{'2.9 \\sqrt 2 \\approx 4.1'}</M>, so a 95% interval of about ±8 points. A 6-point gap
          would then be suggestive, not conclusive — and run-to-run sampling noise at temperature 1 adds more.
        </p>
        <p>
          Paired analysis (both models on the same tasks) would tighten this; so would knowing the actual task counts.
          The general habit is what matters: before believing a gap, estimate its noise.
        </p>
      </Help>
      <Callout kind="info" title="Numbers move between sources">
        Nano’s model card lists its Coding Agent Index as 31.1 and its Intelligence Index as 35.6; the notes, citing
        the leaderboard as of December 17, give 31.27 and 35.64. Small differences like these come from reruns,
        rounding and leaderboard updates. Always cite the source, date and version — as the notes do in every figure
        caption.
      </Callout>

      <h2>9. Mistral 5 Nano on a DGX Spark</h2>
      <blockquote>
        “Using llama.cpp and this text-only GGUF version (4-bit MXFP4 expert weights and a BF16 backbone), I’m getting
        about 22 tokens/sec.”
      </blockquote>
      <p>
        Every word here is from chapter 10. A <strong>GGUF</strong> is llama.cpp’s single-file model format;
        “text-only” means the vision encoder was left out. <strong>MXFP4</strong> (chapter 10, <em>Quantization: from
        BF16 to MXFP4</em>) stores each weight as a 4-bit float (E2M1) and every block of 32 weights shares one 8-bit
        power-of-two scale: <M>{'4 + 8/32 = 4.25'}</M> bits per weight. The routed experts — 95% of the parameters —
        get this treatment; the backbone that every token uses stays in BF16, where quantization errors would hurt
        most. (Nano’s config even says <code>experts_fake_quant: "mxfp4"</code>: the experts were trained with
        simulated MXFP4 rounding, so the model learned to tolerate it.)
      </p>
      <h3>Predicting the memory and the speed before looking at the table</h3>
      <p>
        With the parameter split from section 6, the memory math of chapter 10 (<em>Hardware &amp; memory math</em>)
        gives an estimate in two lines:
      </p>
      <table>
        <thead>
          <tr>
            <th>part</th>
            <th>parameters</th>
            <th>format</th>
            <th>to hold</th>
            <th>read per decoded token</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>routed experts</td>
            <td>90.2 B (1.76 B active)</td>
            <td>MXFP4, 4.25 bit</td>
            <td>47.9 GB</td>
            <td>0.94 GB</td>
          </tr>
          <tr>
            <td>backbone</td>
            <td>≈ 5 B (≈ 4.9 B active)</td>
            <td>BF16, 16 bit</td>
            <td>≈ 10 GB</td>
            <td>≈ 9.9 GB</td>
          </tr>
          <tr>
            <td>total</td>
            <td>95.2 B (6.7 B active)</td>
            <td />
            <td>≈ 58 GB = 54 GiB</td>
            <td>≈ 10.8 GB</td>
          </tr>
        </tbody>
      </table>
      <p>
        Measured: 55.9 GiB above idle with the model loaded — our 54 GiB plus llama.cpp’s compute buffers and a small
        8k-token cache. For speed, the DGX Spark’s unified memory delivers about 273 GB/s, and decoding at batch 1 is
        bandwidth-bound (chapter 6):
      </p>
      <MB>{'\\text{ceiling} \\approx \\frac{273\\ \\text{GB/s}}{10.8\\ \\text{GB/token}} \\approx 25\\ \\text{tokens/s} \\qquad \\text{measured: } 22.2'}</MB>
      <p>
        About 88% of the theoretical ceiling, a very efficient run. (The split is approximate: how the 6.7 B active
        parameters treat the embedding table, of which only one row is read per token, shifts it by a few percent.) And the table reveals something that is easy to
        miss: although the experts are 95% of the <em>model</em>, the BF16 backbone is about 90% of the{' '}
        <em>bytes read per token</em>. Quantizing the experts made the model fit; quantizing the backbone too would be
        the next lever for speed (at some risk to quality).
      </p>
      <h3>Table 1, row by row</h3>
      <p>
        Raschka compares Nano with Qwen4-35B-A3B in 4-bit (Q4_K_M), whose 20 B-parameter n-gram table is either kept in
        RAM or loaded lazily from the SSD (<code>--lazy-mode</code>):
      </p>
      <table>
        <thead>
          <tr>
            <th />
            <th>Mistral 5 Nano 95B-A7B</th>
            <th>Qwen4 4-bit, SSD</th>
            <th>Qwen4 4-bit, RAM</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>AA Intelligence Index</td>
            <td>35.64</td>
            <td>24.71</td>
            <td>24.71</td>
          </tr>
          <tr>
            <td>RAM above idle, model loaded (GiB)</td>
            <td>55.9</td>
            <td>21.2</td>
            <td>32.0</td>
          </tr>
          <tr>
            <td>RAM above idle, peak during inference (GiB)</td>
            <td>56.2</td>
            <td>21.8</td>
            <td>32.7</td>
          </tr>
          <tr>
            <td>512-token input: prompt processing / generation (tok/s)</td>
            <td>896 / 22.2</td>
            <td>1,814 / 54.7</td>
            <td>1,867 / 57.5</td>
          </tr>
          <tr>
            <td>4,096-token input: prompt processing / generation (tok/s)</td>
            <td>1,034 / 21.9</td>
            <td>2,413 / 54.8</td>
            <td>2,432 / 56.8</td>
          </tr>
        </tbody>
      </table>
      <p>
        <small>
          Source: Table 1 of the notes. 8,192-token context window, FP16 KV cache, no speculative decoding, 256
          generated tokens per prompt; Nano: one warm run per prompt length, Qwen4: median of 6; different llama.cpp
          builds for the two models; Nano at max and Qwen4 at xhigh reasoning effort for the index.
        </small>
      </p>
      <p>What each row teaches, with the chapter that explains it:</p>
      <ul>
        <li>
          <strong>Generation speed tracks active bytes.</strong> Qwen4 has about 3 B active parameters in 4-bit;
          Nano ~6.7 B with most of the active part in BF16. That is several times fewer bytes per token for Qwen4, and
          it generates ~2.5× faster (54.7 vs 22.2). Not the full byte ratio: a small model spends relatively more time
          on fixed per-token overheads (kernel launches, attention, sampling) — chapter 6’s bandwidth model is a
          ceiling, not a prediction.
        </li>
        <li>
          <strong>Generation speed barely depends on prompt length.</strong> 22.2 → 21.9 tok/s from 512 to 4,096 input
          tokens. Most layers are linear attention with constant cost per token, and the few attention layers read a
          small single-head cache — the hybrid design of chapter 7 at work.
        </li>
        <li>
          <strong>Prompt processing is a different regime.</strong> 896–1,034 tok/s is compute-bound prefill (chapter
          6): all prompt tokens go through the weights together. It gets <em>faster</em> with the longer prompt
          because bigger batches of tokens use the hardware more efficiently. Even so, a 30k-token prompt takes about
          half a minute before the first output token on this machine.
        </li>
        <li>
          <strong>Offloading to SSD is nearly free here.</strong> Qwen4’s n-gram table is a giant lookup table: each
          token reads only a few rows, so loading rows on demand from the SSD saves 10.9 GiB at peak (32.7 − 21.8) and
          costs only ~5% generation speed. Memory that is <em>held</em> and memory that is <em>read</em> are different
          budgets.
        </li>
        <li>
          <strong>The trade-off is the point.</strong> “Even with the n-gram table offloaded to the SSD, Qwen4
          generated tokens about 2.5× as fast as Nano and used 34.4 GiB less RAM at peak” (56.2 − 21.8 = 34.4). In
          exchange Nano scores 11 points higher on the index. Which is better depends on your task — lesson 3’s
          advice to track quality, cost and latency side by side, in one table.
        </li>
        <li>
          <strong>Read the footnotes.</strong> One warm run versus a median of six, different builds: small speed
          differences in such a table are within measurement noise, just as small benchmark gaps are.
        </li>
      </ul>

      <h3>The 1M-token experiment</h3>
      <blockquote>
        “I measured 77.5 GiB with the context window set to 1,048,576 tokens vs. 56.2 GiB at 8,192 tokens. […] My
        longest prompt was 30,720 tokens. I ran that same prompt with a 32k context window, and peak RAM usage dropped
        to 56.8 GiB. Of the 20.7 GiB I saved, about half came from the smaller KV cache and the other half from smaller
        compute buffers in llama.cpp.”
      </blockquote>
      <p>
        llama.cpp reserves the KV cache for the whole configured window up front, so the window setting, not the
        prompt, decides the memory. From 8k to 1M the peak grows by <M>{'77.5 - 56.2 = 21.3'}</M> GiB; going from 1M down
        to 32k saves <M>{'77.5 - 56.8 = 20.7'}</M> GiB, “about half” from the cache. Our prediction from section 4: 10
        KiB per token in FP16, i.e. <strong>10 GiB</strong> at 1M tokens and 0.3 GiB at 32k — a saving of 9.7 GiB,
        which is exactly “about half” of 20.7. The architecture math and the measurement agree. The 24 MiB of GDP state
        is invisible at this scale. Explore it in the widget, including what a hypothetical all-softmax model would
        need.
      </p>
      <ApplicationsCapstoneMemoryWidget />
      <p>
        One more detail from the measurement: the other half of the saving is llama.cpp’s <em>compute buffers</em>,
        scratch memory sized for the worst-case attention over the configured window (for example the indexer scores
        and selection over up to 1M positions). Engines differ a lot here, which is why a real measurement beats any
        formula — and why the formula is still worth knowing: it tells you which half of the measurement is the model
        and which is the engine.
      </p>

      <h2>10. The whole write-up on one page</h2>
      <p>
        You can now read every sentence of the notes and say where it comes from. As a final check, here is the article
        compressed into one table — try covering the right-hand columns and explaining each line yourself.
      </p>
      <table>
        <thead>
          <tr>
            <th>phrase in the notes</th>
            <th>what it means</th>
            <th>where you learned it</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>422B-A24B, 95B-A7B</td>
            <td>total vs active parameters per token</td>
            <td>ch. 8, Experts, routers &amp; active parameters</td>
          </tr>
          <tr>
            <td>52 + 36 + 4 = 92 sublayers</td>
            <td>mixers + MoE FFNs + dense FFNs; 12 blocks without an FFN</td>
            <td>ch. 4, The transformer block &amp; residual stream</td>
          </tr>
          <tr>
            <td>8 of 40 blocks softmax, 32 linear</td>
            <td>hybrid attention, ~1 : 4</td>
            <td>ch. 7, Hybrid architectures &amp; long context</td>
          </tr>
          <tr>
            <td>MQA</td>
            <td>16 (Flash: 32) query heads share one K and one V head</td>
            <td>ch. 7, Shrinking the KV cache: MQA, GQA &amp; MLA</td>
          </tr>
          <tr>
            <td>indexer selects up to 2,048 positions, shared across heads</td>
            <td>DSA-style top-k sparse attention; ~0.2% of a 1M context; full KV cache still kept</td>
            <td>ch. 7, Sliding windows, sparse attention &amp; FlashAttention</td>
          </tr>
          <tr>
            <td>Gated DeltaProduct, 3 updates per token</td>
            <td>delta-rule memory updated 3× then read once; product of 3 transitions; fixed-size state</td>
            <td>ch. 7, Linear attention, SSMs &amp; DeltaNet</td>
          </tr>
          <tr>
            <td>512 routed experts, top-10 + 1 shared</td>
            <td>fine-grained MoE with a shared expert</td>
            <td>ch. 8, Modern MoE designs</td>
          </tr>
          <tr>
            <td>Latent MoE (1,536 instead of 5,632)</td>
            <td>experts work in a projected low-dimensional space</td>
            <td>ch. 8, Modern MoE designs</td>
          </tr>
          <tr>
            <td>Shortcut: input from before attention</td>
            <td>10 of 11 active experts run in parallel with the mixer; hides all-to-all latency</td>
            <td>ch. 8, Load balancing &amp; expert parallelism</td>
          </tr>
          <tr>
            <td>MTP head</td>
            <td>built-in drafter for speculative decoding (3 tokens)</td>
            <td>ch. 6, Speculative decoding, MTP &amp; serving</td>
          </tr>
          <tr>
            <td>40.38 vs 40.64, “pretty much tied”</td>
            <td>gap far below benchmark noise</td>
            <td>ch. 11, Benchmarks &amp; evaluation</td>
          </tr>
          <tr>
            <td>no compaction, 41% out of context</td>
            <td>harness limits counted as model failures</td>
            <td>ch. 11, Tool use &amp; agents</td>
          </tr>
          <tr>
            <td>benchmark set also changed</td>
            <td>confounded comparison: two variables changed at once</td>
            <td>ch. 11, Benchmarks &amp; evaluation</td>
          </tr>
          <tr>
            <td>MXFP4 experts + BF16 backbone</td>
            <td>4.25-bit block-scaled experts; sensitive shared part kept at 16 bits</td>
            <td>ch. 10, Quantization: from BF16 to MXFP4</td>
          </tr>
          <tr>
            <td>~22 tok/s, 55.9 GiB, 77.5 GiB at 1M</td>
            <td>bandwidth ÷ active bytes; weights + KV cache + buffers</td>
            <td>ch. 10, Hardware &amp; memory math; ch. 6, The KV cache, prefill &amp; decode</td>
          </tr>
        </tbody>
      </table>
      <Callout kind="tip" title="Where to go from here">
        The same reading method works for any new model: find the config, count the sublayers, identify the token
        mixers and their cache, the FFN type and its active parameters, the number formats, then do the memory and
        bandwidth arithmetic and compare it with real measurements. Read benchmark claims with the lesson 3 checklist.
        Raschka’s{' '}
        <a href="https://sebastianraschka.com/llm-architecture-gallery/" target="_blank" rel="noreferrer">
          LLM Architecture Gallery
        </a>{' '}
        has drawings of dozens of models to practise on.
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Mistral 5 Nano has 40 blocks (token mixers), 28 MoE layers and 4 dense FFNs. How many sublayers does the model card list, and how many blocks have no FFN?',
    options: ['72 sublayers; 8 blocks without an FFN', '68 sublayers; 4 blocks without an FFN', '40 sublayers; none', '72 sublayers; 12 blocks without an FFN'],
    answer: 0,
    explain: 'Counting every mixer and every FFN: $40 + 28 + 4 = 72$. Blocks without an FFN: $40 - 28 - 4 = 8$ (Flash: $52 - 36 - 4 = 12$).',
  },
  {
    type: 'mcq',
    prompt: 'The indexer selects 2,048 of 1,048,576 earlier positions for each new token. Which statements are true? (select all that apply)',
    options: [
      'The expensive attention computation covers about 0.2% of the context',
      'The KV cache only needs to store the 2,048 selected positions',
      'The selection is shared by all query heads, but each head computes its own attention weights',
      'The indexer still scores every earlier position, only more cheaply',
    ],
    answer: [0, 2, 3],
    explain: '$2048/1048576 \\approx 0.2\\%$. All keys and values must stay cached because the next token may select different positions. The selection is shared (one K/V head in MQA), the softmax weights are per head, and the small FP8 indexer looks at every position.',
  },
  {
    type: 'mcq',
    prompt: 'What does Gated DeltaProduct do differently from Gated DeltaNet?',
    options: [
      'It applies 3 delta-rule updates per token (different keys, values, strengths) to the same fixed-size state, then reads once',
      'It keeps a KV cache like softmax attention',
      'It reads the state 3 times per token and averages',
      'It uses 3 times larger state matrices',
    ],
    answer: 0,
    explain: 'Three successive updates multiply three transition matrices $I - \\beta k k^\\top$, which makes the recurrence more expressive (better state tracking) while the state size stays constant.',
  },
  {
    type: 'mcq',
    prompt: 'In Shortcut Latent MoE, why can 10 of the 11 active experts run in parallel with the attention module?',
    options: [
      'The router and routed experts read the residual stream from before attention, so they do not depend on its output',
      'The experts are quantized to 4 bits',
      'The experts work in a smaller latent dimension',
      'The shared expert computes the routing',
    ],
    answer: 0,
    explain: 'Only data dependencies decide what can run concurrently. The routed path depends only on the block input $x$; only the shared expert reads $h = x + \\text{Attn}(\\cdot)$. The latent dimension reduces cost but not the dependency.',
  },
  {
    type: 'mcq',
    prompt: 'Nano runs at ~22 tok/s on a DGX Spark (≈ 273 GB/s) and its 1M-token context raises peak RAM by about 21 GiB. Which explanations fit the course’s math? (select all that apply)',
    options: [
      'Each token reads roughly 11 GB, mostly the BF16 backbone, giving a ceiling of about 25 tok/s',
      'About 10 GiB of the increase is the KV + indexer cache of the 8 sparse-MQA layers in FP16',
      'The 32 Gated DeltaProduct layers add about 10 GiB of state at 1M tokens',
      'The rest of the increase is llama.cpp compute buffers sized for the configured window',
    ],
    answer: [0, 1, 3],
    explain: '$8 \\times (512 + 128) \\times 2$ bytes $= 10$ KiB per token, 10 GiB at $2^{20}$ tokens. The GDP state is fixed at about 24 MiB regardless of context. Raschka attributes about half the saving to the KV cache and half to compute buffers.',
  },
];
