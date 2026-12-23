import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { AttentionHeadsWidget } from '../../../widgets/llm/AttentionHeads';

export default function Lesson() {
  return (
    <>
      <p>
        Scaled dot-product attention from the last lesson is almost what a GPT-style model uses, but two ingredients are
        missing. A language model must never let a position see the future it is supposed to predict — that is the{' '}
        <strong>causal mask</strong>. And one attention pattern per layer is too little: real layers run many{' '}
        <strong>heads</strong> in parallel, each with its own queries, keys and values. Together they give{' '}
        <em>multi-head causal self-attention</em>, the exact layer inside every decoder-only LLM.
      </p>

      <h2>Causal masking: no peeking</h2>
      <p>
        Recall training (chapter 2): one forward pass predicts every next token of a sequence at once, with position{' '}
        <M>t</M> scored against token <M>{'t+1'}</M>. If position <M>t</M> could attend to position <M>{'t+1'}</M>, it
        would simply copy the answer; the loss would drop to nearly zero and the model would learn nothing usable for
        generation, where the future does not exist yet. So we enforce:
      </p>
      <MB>{'\\text{query } i \\text{ may attend to key } j \\iff j \\le i.'}</MB>
      <p>
        The implementation is a one-liner: before the softmax, set every score above the diagonal to <M>{'-\\infty'}</M>.
        Since <M>{'e^{-\\infty} = 0'}</M>, those keys get exactly zero weight, and the remaining weights still sum to 1.
      </p>
      <MB>{'\\operatorname{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}} + M\\right)V, \\qquad M_{ij} = \\begin{cases} 0 & j \\le i \\\\ -\\infty & j > i \\end{cases}'}</MB>

      <h3>Worked example: masking the three-token case</h3>
      <p>
        Reuse the numbers from the previous lesson. The scaled scores were
      </p>
      <MB>{'S = \\begin{pmatrix} 0.71 & 0 & 1.41 \\\\ 0.71 & 1.41 & 0 \\\\ 2.12 & 1.41 & 2.83 \\end{pmatrix} \\;\\xrightarrow{\\;+M\\;}\\; \\begin{pmatrix} 0.71 & -\\infty & -\\infty \\\\ 0.71 & 1.41 & -\\infty \\\\ 2.12 & 1.41 & 2.83 \\end{pmatrix}'}</MB>
      <table>
        <thead>
          <tr>
            <th>query</th>
            <th>weights (unmasked)</th>
            <th>weights (causal)</th>
            <th>output (causal)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>token 1</td>
            <td>(0.28, 0.14, 0.58)</td>
            <td>(1, 0, 0)</td>
            <td>(1.00, 0.00) = v₁</td>
          </tr>
          <tr>
            <td>token 2</td>
            <td>(0.28, 0.58, 0.14)</td>
            <td>(0.33, 0.67, 0)</td>
            <td>(0.33, 0.67)</td>
          </tr>
          <tr>
            <td>token 3</td>
            <td>(0.28, 0.14, 0.58)</td>
            <td>(0.28, 0.14, 0.58)</td>
            <td>(2.01, 1.87)</td>
          </tr>
        </tbody>
      </table>
      <p>
        The first token can only attend to itself, so its output is just its own value. Token 2 renormalises over two keys:{' '}
        <M>{'e^{0.71} : e^{1.41} = 2.03 : 4.11 \\approx 1 : 2'}</M>. The last token sees everything and is unchanged.
      </p>
      <Callout kind="info" title="A crucial consequence: the past never changes">
        With a causal mask, the output at position <M>i</M> depends only on tokens <M>{'1..i'}</M>. Appending a new
        token cannot change anything computed for earlier positions — in any layer. That is what makes the{' '}
        <strong>KV cache</strong> (chapter 6) possible: when generating token 1,001, the keys and values of tokens 1–1,000
        are reused from memory and only the new token’s query, key and value are computed.
      </Callout>
      <Help title="Why −∞ and not just zeroing the weights afterwards?">
        <p>
          Zeroing weights <em>after</em> the softmax would leave rows that no longer sum to 1, and you would need to
          renormalise anyway. Adding <M>{'-\\infty'}</M> (in practice the most negative finite float, or a boolean mask
          handled inside the kernel) does masking and renormalisation in one step. The gradient to masked scores is
          exactly zero, so no information leaks backward from the future either.
        </p>
        <p>
          Masks are also used for other purposes: <strong>padding masks</strong> hide padding tokens in a batch;{' '}
          <strong>document masks</strong> stop packed sequences from attending across document boundaries;{' '}
          <strong>sliding-window masks</strong> additionally hide keys older than <M>w</M> positions (chapter 7). Sparse
          attention like the 2,048-position selection in the Mistral 5 notes can be viewed as a per-query mask chosen on
          the fly. Bidirectional encoders such as BERT use no causal mask at all — they’re not generators.
        </p>
        <p>
          FlashAttention-style kernels exploit causality too: whole blocks above the diagonal are skipped, so causal
          attention costs roughly half the FLOPs of full attention.
        </p>
      </Help>

      <h2>Why one head is not enough</h2>
      <p>
        A single head produces one probability distribution per query, so each position gets <em>one</em> weighted
        average. But a token usually needs several different things at once. To predict what follows “Then Anna lost it”,
        it helps to know the previous word, who “it” refers to (“the key”), who “Anna” is in this text, and that the
        sentence is past tense. A softmax that splits its weight across all of those would blur them into one average and
        mix incompatible information.
      </p>
      <p>
        <strong>Multi-head attention</strong> runs <M>h</M> attention operations in parallel, each with its own,
        smaller projections. Each head can specialise on one relationship, and the results are concatenated and mixed:
      </p>
      <MB>{'\\text{head}_i = \\operatorname{Attention}(XW_Q^{(i)},\\ XW_K^{(i)},\\ XW_V^{(i)}), \\qquad \\operatorname{MHA}(X) = \\operatorname{concat}(\\text{head}_1, \\dots, \\text{head}_h)\\, W_O'}</MB>
      <p>
        Each head uses <M>{'d_{\\text{head}} = d / h'}</M> dimensions, so the total cost is about the same as one
        full-width head. The <strong>output projection</strong> <M>{'W_O \\in \\mathbb{R}^{d \\times d}'}</M> combines
        what the heads found and writes it back into the model’s <M>d</M>-dimensional representation (the residual
        stream, chapter 4).
      </p>
      <AttentionHeadsWidget />
      <Help title="Heads people have actually found">
        <p>
          Interpretability research (e.g. Anthropic’s “transformer circuits” work, 2021–2022) has identified recurring
          head types in trained models:
        </p>
        <ul>
          <li>
            <strong>Previous-token heads</strong> attend to position <M>{'i-1'}</M>, giving each token knowledge of its
            neighbour.
          </li>
          <li>
            <strong>Induction heads</strong> implement “find the last time the current token appeared and predict what
            came after it”: [A][B] … [A] → [B]. They need two layers — a previous-token head first writes “my predecessor
            was A” into each position, then a second-layer head matches on it. Induction heads appear abruptly during
            training and are thought to underlie much of in-context learning.
          </li>
          <li>
            <strong>Attention sinks</strong>: many heads dump most of their weight on the first token when they have
            nothing useful to do, because softmax weights must sum to 1. This matters in practice (streaming inference
            keeps the first tokens in the cache), and some 2025 models add a learned “sink” logit or an output gate per
            head to allow attending to nothing.
          </li>
        </ul>
        <p>
          Many heads are not cleanly interpretable, and pruning studies show that a good fraction can be removed with
          little loss — another hint that heads are partly redundant, which motivates sharing keys and values across
          heads (below).
        </p>
      </Help>

      <h2>The shapes, step by step</h2>
      <p>
        Implementations never loop over heads. They compute all queries with one big <M>{'d \\times d'}</M> matrix, then
        reshape the last dimension into <M>{'(h, d_{\\text{head}})'}</M> and treat heads as an extra batch dimension. For a
        batch of <M>B</M> sequences of length <M>n</M>:
      </p>
      <table>
        <thead>
          <tr>
            <th>step</th>
            <th>tensor</th>
            <th>shape</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>input</td>
            <td>
              <M>X</M>
            </td>
            <td>(B, n, d)</td>
          </tr>
          <tr>
            <td>project</td>
            <td>
              <M>{'Q = XW_Q'}</M> (same for K, V)
            </td>
            <td>(B, n, d)</td>
          </tr>
          <tr>
            <td>split heads</td>
            <td>view + transpose</td>
            <td>(B, h, n, d_head)</td>
          </tr>
          <tr>
            <td>scores</td>
            <td>
              <M>{'QK^\\top / \\sqrt{d_{\\text{head}}} + M'}</M>
            </td>
            <td>(B, h, n, n)</td>
          </tr>
          <tr>
            <td>weights × values</td>
            <td>
              <M>{'\\operatorname{softmax}(\\cdot)\\,V'}</M>
            </td>
            <td>(B, h, n, d_head)</td>
          </tr>
          <tr>
            <td>merge heads</td>
            <td>transpose + reshape (= concat)</td>
            <td>(B, n, d)</td>
          </tr>
          <tr>
            <td>output projection</td>
            <td>
              <M>{'\\cdot\\, W_O'}</M>
            </td>
            <td>(B, n, d)</td>
          </tr>
        </tbody>
      </table>
      <p>
        Input and output have the same shape — which is what lets us stack dozens of these layers. Note that the scaling
        uses the <em>head</em> size: with <M>{'d = 4{,}096'}</M> and 32 heads, <M>{'d_{\\text{head}} = 128'}</M> and the
        divisor is <M>{'\\sqrt{128} \\approx 11.3'}</M>.
      </p>
      <Code lang="python" title="Multi-head causal self-attention (the GPT layer)">{`
        import math, torch
        import torch.nn as nn
        import torch.nn.functional as F

        class CausalSelfAttention(nn.Module):
            def __init__(self, d_model: int, n_heads: int):
                super().__init__()
                assert d_model % n_heads == 0
                self.h, self.dh = n_heads, d_model // n_heads
                self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)  # W_Q, W_K, W_V fused
                self.out = nn.Linear(d_model, d_model, bias=False)      # W_O

            def forward(self, x):                                  # (B, n, d)
                B, n, d = x.shape
                q, k, v = self.qkv(x).split(d, dim=-1)              # 3 × (B, n, d)
                # split heads: (B, n, d) -> (B, n, h, dh) -> (B, h, n, dh)
                q, k, v = (t.view(B, n, self.h, self.dh).transpose(1, 2) for t in (q, k, v))

                scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)   # (B, h, n, n)
                mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), 1)
                scores = scores.masked_fill(mask, float("-inf"))        # hide the future
                y = scores.softmax(dim=-1) @ v                           # (B, h, n, dh)

                # merge heads = concatenation: (B, h, n, dh) -> (B, n, h*dh)
                y = y.transpose(1, 2).reshape(B, n, d)
                return self.out(y)

        # Production code replaces the four middle lines with one fused, memory-efficient kernel:
        # y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
      `}</Code>
      <p>
        <code>torch.triu(…, 1)</code> is <code>True</code> strictly above the diagonal, i.e. where <M>{'j > i'}</M>. The{' '}
        <code>.transpose(1, 2).reshape</code> after attention needs a contiguous copy, which <code>reshape</code> makes
        automatically (<code>view</code> would fail here).
      </p>

      <h2>Counting parameters and memory</h2>
      <p>
        Take a Llama-3-8B-sized layer: <M>{'d = 4{,}096'}</M>, <M>{'h = 32'}</M>, <M>{'d_{\\text{head}} = 128'}</M>. Each
        of <M>{'W_Q, W_K, W_V, W_O'}</M> is <M>{'4096 \\times 4096 \\approx 16.8'}</M> M parameters, so standard multi-head
        attention has <M>{'4d^2 \\approx 67'}</M> M parameters per layer — about 2.1 B over 32 layers. The number of heads
        does not change this: more heads just means narrower ones.
      </p>
      <p>
        At inference time, the keys and values of every past token must be kept (the KV cache). Per token and per layer
        that is <M>{'2 \\times h \\times d_{\\text{head}}'}</M> numbers:
      </p>
      <MB>{'2 \\times 32 \\times 128 \\times 2\\text{ bytes (BF16)} \\times 32 \\text{ layers} = 512\\text{ KiB per token}'}</MB>
      <p>
        That is 4 GiB for a single 8,192-token conversation — comparable to the weights themselves at 4-bit precision.
        This is why almost no modern model uses plain multi-head attention any more:
      </p>
      <table>
        <thead>
          <tr>
            <th>variant</th>
            <th>K/V heads</th>
            <th>KV cache per token (example above)</th>
            <th>used by</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>multi-head (MHA)</td>
            <td>32 — one per query head</td>
            <td>512 KiB</td>
            <td>GPT-2, GPT-3, Llama 1</td>
          </tr>
          <tr>
            <td>grouped-query (GQA)</td>
            <td>8 — each shared by 4 query heads</td>
            <td>128 KiB</td>
            <td>Llama 3 (actual config), Mistral, Qwen</td>
          </tr>
          <tr>
            <td>multi-query (MQA)</td>
            <td>1 — shared by all query heads</td>
            <td>16 KiB</td>
            <td>PaLM, Falcon; the sparse layers in the Mistral 5 notes</td>
          </tr>
        </tbody>
      </table>
      <p>
        With GQA the parameter count drops too: <M>{'W_K'}</M> and <M>{'W_V'}</M> shrink to <M>{'4096 \\times 1024'}</M>,
        giving ≈ 42 M instead of 67 M per layer. Chapter 7 covers these variants (and DeepSeek’s MLA, which compresses
        keys and values instead of sharing them). When the Mistral 5 notes say “sparse MQA”, read it as: many query heads,
        a single shared key/value head, and each query reads only 2,048 selected positions.
      </p>
      <Callout kind="tip" title="Reading a config file">
        A Hugging Face <code>config.json</code> now tells you everything about a model’s attention:{' '}
        <code>hidden_size</code> = <M>d</M>, <code>num_attention_heads</code> = <M>h</M>,{' '}
        <code>num_key_value_heads</code> = number of K/V heads (equal to <M>h</M> for MHA, 1 for MQA),{' '}
        <code>head_dim</code> = <M>{'d_{\\text{head}}'}</M> (sometimes not <M>{'d/h'}</M> in recent models), and{' '}
        <code>num_hidden_layers</code>. From those you can compute the KV cache size yourself.
      </Callout>

      <h2>Try it: causal multi-head attention in NumPy</h2>
      <p>
        The cell builds the layer from scratch and verifies the two properties that matter most: each row of weights sums
        to 1 over the visible keys only, and changing a <em>later</em> token never changes an earlier output.
      </p>
      <PyRunner
        code={`
          import numpy as np
          rng = np.random.default_rng(0)
          np.set_printoptions(precision=2, suppress=True)

          def softmax(s):
              s = s - s.max(axis=-1, keepdims=True)
              e = np.exp(s)
              return e / e.sum(axis=-1, keepdims=True)

          def mha_causal(X, Wq, Wk, Wv, Wo, h):
              n, d = X.shape
              dh = d // h
              split = lambda T: T.reshape(n, h, dh).transpose(1, 0, 2)    # (h, n, dh)
              Q, K, V = split(X @ Wq), split(X @ Wk), split(X @ Wv)
              S = Q @ K.transpose(0, 2, 1) / np.sqrt(dh)                 # (h, n, n)
              S = np.where(np.triu(np.ones((n, n), bool), 1), -np.inf, S)  # causal mask
              A = softmax(S)
              Y = (A @ V).transpose(1, 0, 2).reshape(n, d)               # concat heads
              return Y @ Wo, A

          n, d, h = 5, 16, 4
          X = rng.normal(size=(n, d))
          Wq, Wk, Wv, Wo = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(4))
          Y, A = mha_causal(X, Wq, Wk, Wv, Wo, h)

          print("head 0 weights (upper triangle is masked):\\n", A[0])
          print("row sums:", A.sum(-1)[0])

          # Change the LAST token only: outputs 0..n-2 must not move.
          X2 = X.copy(); X2[-1] += 10.0
          Y2, _ = mha_causal(X2, Wq, Wk, Wv, Wo, h)
          print("max change in earlier outputs:", np.abs(Y2[:-1] - Y[:-1]).max())
          print("change in last output:        ", np.abs(Y2[-1] - Y[-1]).max().round(2))

          # Parameter and KV-cache arithmetic for a Llama-3-8B-sized layer
          d, h, dh, L, kv = 4096, 32, 128, 32, 8
          print(f"\\nMHA params/layer: {4 * d * d / 1e6:.1f} M")
          print(f"GQA params/layer: {(2 * d * d + 2 * d * kv * dh) / 1e6:.1f} M")
          for name, heads in [("MHA", h), ("GQA", kv), ("MQA", 1)]:
              per_tok = 2 * heads * dh * 2 * L       # K and V, BF16 bytes, all layers
              print(f"{name}: {per_tok / 1024:6.0f} KiB/token, {per_tok * 8192 / 2**30:5.2f} GiB for 8k tokens")
        `}
      />
      <p>
        The earlier outputs don’t change at all (difference exactly 0), which is the property the KV cache relies on.
        Remove the mask line and run again: every output now changes when the last token does — the model would be
        reading the future.
      </p>

      <h2>Putting it in context</h2>
      <p>
        You now have the complete attention sublayer of a GPT. A transformer block wraps it with normalisation, a residual
        connection and a feed-forward network; positions are injected by rotating <M>Q</M> and <M>K</M> (RoPE). Those are
        chapter 4. Everything later — KV caching, GQA/MLA, sliding windows, the DSA-style indexer that picks 2,048
        positions, linear attention — is a modification of the layer you just built, so it is worth being fluent with its
        shapes and costs.
      </p>

      <h2>Summary</h2>
      <ul>
        <li>
          The causal mask adds <M>{'-\\infty'}</M> to scores where <M>{'j > i'}</M>, so each position sees only itself and
          the past; this makes parallel next-token training honest and enables the KV cache.
        </li>
        <li>
          Multi-head attention runs <M>h</M> heads of size <M>{'d/h'}</M> in parallel, concatenates them and mixes with{' '}
          <M>{'W_O'}</M>; heads specialise (previous-token, induction, sinks, content).
        </li>
        <li>
          Implementation: one fused QKV projection, reshape to <code>(B, h, n, d_head)</code>, masked softmax, merge,
          output projection. Scaling uses <M>{'\\sqrt{d_{\\text{head}}}'}</M>.
        </li>
        <li>
          MHA has <M>{'4d^2'}</M> parameters per layer and a KV cache of <M>{'2 h\\, d_{\\text{head}}'}</M> values per token
          per layer; GQA and MQA share K/V heads to shrink it.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'In causal self-attention over 6 tokens, how many keys can the query at position 4 (1-based) attend to?',
    options: ['4', '3', '6', '1'],
    answer: 0,
    explain: 'Positions 1–4: itself and the three before it. Keys 5 and 6 are masked with $-\\infty$.',
  },
  {
    type: 'mcq',
    prompt: 'What would happen if you trained a GPT-style model on next-token prediction *without* the causal mask?',
    options: [
      'Training loss would collapse to near zero by copying the next token, and the model would fail at generation',
      'Training would be slower but the model would be better',
      'Nothing — the mask only matters at inference',
      'The softmax rows would no longer sum to 1',
    ],
    answer: 0,
    explain: 'Position $t$ could simply read token $t+1$, its own target. At generation time that future token does not exist, so the learned shortcut is useless.',
  },
  {
    type: 'mcq',
    prompt: 'A model has $d = 2{,}048$ and 16 attention heads. What is $d_{\\text{head}}$, and what are the scores divided by?',
    options: ['128, $\\sqrt{128} \\approx 11.3$', '2,048, $\\sqrt{2048} \\approx 45$', '16, $4$', '128, $128$'],
    answer: 0,
    explain: '$2048 / 16 = 128$, and the scaling uses the size of the vectors actually dotted together, the head dimension.',
  },
  {
    type: 'mcq',
    prompt: 'How many parameters do $W_Q, W_K, W_V, W_O$ of a standard multi-head attention layer with $d = 4{,}096$ have together, and how does this change if you double the number of heads?',
    options: [
      '≈ 67 M; unchanged, because each head gets narrower',
      '≈ 67 M; it doubles',
      '≈ 16.8 M; unchanged',
      '≈ 134 M; it halves',
    ],
    answer: 0,
    explain: '$4 d^2 = 4 \\times 4096^2 \\approx 67$ M. Heads split the same $d$ dimensions, so their number doesn’t change the parameter count.',
  },
  {
    type: 'mcq',
    prompt: 'Why does the causal mask make a KV cache possible during generation?',
    options: [
      'Earlier positions never depend on later tokens, so their keys and values can be computed once and reused',
      'The mask makes keys and values constant across layers',
      'The mask removes the need for values',
      'It halves the number of heads',
    ],
    answer: 0,
    explain: 'With causality, appending a token cannot change any earlier activation, so only the new token’s Q, K, V need computing; the old K and V are read from the cache.',
  },
];
