import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { EfficientAttentionMasksWidget } from '../../../widgets/llm/EfficientAttentionMasks';

export default function Lesson() {
  return (
    <>
      <p>
        Lesson 1 made each cached token smaller. It did not change how many tokens attention looks at: a query at
        position <M>n</M> still scores against all <M>n</M> earlier keys. That gives the familiar scaling of softmax
        attention — <M>{'O(n)'}</M> work per generated token, <M>{'O(n^2)'}</M> for a prefill or a training sequence —
        and, implemented naively, an <M>{'n \\times n'}</M> score matrix in memory. At 128k tokens that matrix has 17
        billion entries <em>per head</em>.
      </p>
      <p>
        This lesson covers the two complementary answers. <strong>Sparse attention</strong> computes fewer scores:
        each query looks only at a subset of keys, either a fixed pattern (a sliding window) or a learned, content-based
        selection (DeepSeek Sparse Attention, the “indexer” of the Mistral 5 notes). <strong>FlashAttention</strong>{' '}
        computes <em>all</em> the scores, exactly, but never writes the score matrix to memory. Every modern model uses
        the second, and an increasing number use the first on top.
      </p>

      <h2>Sliding-window attention</h2>
      <p>
        The simplest sparsity pattern: each query attends only to the last <M>w</M> positions, itself included. In the
        mask from chapter 3 that is a band along the diagonal:
      </p>
      <MB>{'\\text{query } i \\text{ may see key } j \\iff i - w < j \\le i'}</MB>
      <p>
        Work per token drops from <M>n</M> to <M>w</M>, and — the big win — the KV cache stops growing: a token older
        than <M>w</M> will never be looked at again by this layer, so it can be evicted. Mistral 7B (2023) used{' '}
        <M>{'w = 4096'}</M> in every layer with a <strong>rolling buffer</strong> cache:
      </p>
      <Code lang="python" title="A rolling-buffer KV cache for one sliding-window layer">{`
        class RollingKV:
            def __init__(self, w, n_kv, dh):
                self.k = torch.zeros(w, n_kv, dh)       # fixed size: w slots, never grows
                self.v = torch.zeros(w, n_kv, dh)
                self.w, self.n = w, 0                   # n = tokens seen so far

            def append(self, k_t, v_t):
                slot = self.n % self.w                  # token n overwrites token n - w
                self.k[slot], self.v[slot] = k_t, v_t
                self.n += 1

            def visible(self):                          # the last min(n, w) tokens (order does not matter
                m = min(self.n, self.w)                 # for attention once RoPE is already applied to k)
                return self.k[:m], self.v[:m]
      `}</Code>
      <p>
        Is a 4096-token window a 4096-token model? No. Information moves forward one window per layer: token 10,000
        cannot see token 1 directly, but token 4,000 saw token 1 in layer 1, and token 8,000 saw token 4,000 in layer
        2, and so on. After <M>L</M> layers the theoretical <strong>receptive field</strong> is <M>{'L \\times w'}</M> —
        for Mistral 7B, <M>{'32 \\times 4096 \\approx 131'}</M>k tokens. In practice, information relayed through many
        hops is blurry: a window model is good at local coherence, weak at exact recall from far away (“what was the
        number in the first paragraph?”).
      </p>

      <h3>Interleaving local and global layers</h3>
      <p>
        The fix that stuck is to <strong>mix</strong> window layers with a few full (“global”) layers. Gemma 2 alternated
        them 1:1 with <M>{'w = 4096'}</M>; Gemma 3 uses five local layers per global layer with <M>{'w = 1024'}</M>;
        gpt-oss alternates full layers with very narrow 128-token windows. The global layers do long-range retrieval,
        the local ones do the bulk of the work cheaply.
      </p>
      <p>
        Worked example: a Gemma-3-style 5:1 stack at 128k context. A global layer caches all 131,072 tokens; a local
        layer caches 1,024. Relative to all-global, the cache is
      </p>
      <MB>{'\\tfrac{1}{6} \\cdot 1 + \\tfrac{5}{6} \\cdot \\tfrac{1024}{131072} = 0.167 + 0.0065 \\approx 17\\%'}</MB>
      <p>
        almost a 6× saving that comes entirely from the global layers being rare. Remember this shape of argument — in
        lesson 4 the “local” layers will be replaced by linear-attention layers whose cost is fixed regardless of{' '}
        <M>w</M>.
      </p>
      <Help title="Attention sinks: why the first tokens are special">
        <p>
          Xiao et al. (2023, “StreamingLLM”) noticed something odd: if you run a model trained with full attention using
          a sliding window cache, quality collapses the moment the <em>first</em> few tokens are evicted — even though
          those tokens (often just the start-of-sequence token) carry almost no information.
        </p>
        <p>
          The reason is the softmax. Its weights must sum to 1, so a head that has “nothing to look at” for the current
          token still has to put its weight somewhere. Trained models learn to dump that excess weight on the first
          token, which every query can always see: an <strong>attention sink</strong>. Evict it and the weight is
          spread over random recent tokens instead, adding noise to every head.
        </p>
        <p>
          The fix is to always keep the first ~4 tokens in the cache plus the window. Newer models build the sink in:
          gpt-oss gives every head a learned “sink” logit that joins the softmax denominator but has no value vector, so
          a head can attend to “nothing”. The gated attention of Qwen3-Next (an output gate after attention) attacks the
          same problem from the other side.
        </p>
      </Help>

      <EfficientAttentionMasksWidget />

      <h2>Fixed sparse patterns, and why they faded</h2>
      <p>
        Between 2019 and 2021 many papers designed richer fixed patterns: the Sparse Transformer (strided patterns),
        Longformer and BigBird (a local window, plus a few “global” tokens that see and are seen by everything, plus
        random links). They gave <M>{'O(n)'}</M> or <M>{'O(n\\sqrt n)'}</M> attention with theoretical guarantees, yet
        none of the large LLMs adopted them. Two reasons:
      </p>
      <ul>
        <li>
          <strong>The pattern is decided before seeing the content.</strong> Which earlier token matters depends on
          the text: a variable defined 50k tokens ago, the question at the top of the prompt. A fixed pattern guesses.
        </li>
        <li>
          <strong>Irregular access is slow on GPUs.</strong> GPUs love dense blocks. Scattered sparse patterns need
          custom kernels that rarely beat a well-tuned dense kernel at the lengths people used then (2k–8k tokens).
        </li>
      </ul>
      <p>
        Sliding windows survived because they are as regular as it gets. The modern revival of sparse attention instead
        picks positions <strong>based on content</strong>, at runtime, and in GPU-friendly blocks or shared sets.
      </p>

      <h2>Content-based sparsity: DeepSeek Sparse Attention</h2>
      <p>
        Measured attention is extremely concentrated: for most heads and queries, a few hundred keys carry nearly all of
        the softmax mass and the other hundred thousand get almost nothing. If you knew which keys those were, you could
        compute attention over only them and lose almost nothing. Finding them exactly requires computing all the
        scores — which is what we wanted to avoid. So: estimate them with something much cheaper.
      </p>
      <p>
        <strong>DeepSeek Sparse Attention (DSA)</strong>, introduced with DeepSeek-V3.2-Exp in September 2025, does
        exactly this with a <strong>lightning indexer</strong>: a tiny attention-like module with its own few query
        heads and a single small key per position. For the current token <M>t</M> and every earlier position{' '}
        <M>s</M>:
      </p>
      <MB>{'I_{t,s} = \\sum_{j=1}^{H^I} w_{t,j}\\, \\operatorname{ReLU}\\!\\big(q^I_{t,j} \\cdot k^I_s\\big), \\qquad \\mathcal{S}_t = \\operatorname{top\\text{-}k}_{s \\le t}\\; I_{t,s}, \\quad k = 2048'}</MB>
      <p>
        Then the real attention runs as usual, but only over the selected keys and values{' '}
        <M>{'\\{(k_s, v_s) : s \\in \\mathcal{S}_t\\}'}</M>. A few design choices make the indexer cheap:
      </p>
      <ul>
        <li>
          <strong>Few, small heads, in FP8.</strong> DeepSeek-V3.2 uses 64 indexer heads of 128 dims; the Mistral 5
          Nano config has just 4. The indexer key <M>{'k^I_s'}</M> is one 128-dim vector per position, shared by all
          indexer heads, cached alongside the KV cache.
        </li>
        <li>
          <strong>ReLU instead of softmax.</strong> Only a ranking is needed, not a probability distribution, so there
          is no normalisation over all positions. The per-head weights <M>{'w_{t,j}'}</M> come from the current token.
        </li>
        <li>
          <strong>One selection shared by all heads.</strong> DeepSeek runs DSA on MLA in its MQA form (lesson 1): one
          gathered block of 2,048 latents serves all 128 heads. Each head still computes its own softmax over the
          selected positions.
        </li>
      </ul>
      <PyRunner
        title="A toy DSA layer: indexer, top-k, attention over the selection"
        code={`
          import numpy as np
          rng = np.random.default_rng(1)
          n, d, H, topk = 4096, 64, 8, 256         # context, head dim, query heads (MQA), positions kept
          Hi, di = 4, 32                           # indexer: 4 small heads, 32 dims

          # one shared K/V head (MQA); plant 5 "relevant" positions the query should find
          K = rng.normal(size=(n, d)); V = rng.normal(size=(n, d))
          relevant = np.array([17, 900, 2048, 3001, 4000])
          direction = rng.normal(size=d)
          K[relevant] += 3 * direction
          Q = rng.normal(size=(H, d)) * 0.3 + direction          # every head is looking for that direction

          # indexer: cheap projections that roughly preserve the same signal
          P = rng.normal(size=(di, d)) / np.sqrt(d)
          kI = K @ P.T                                          # (n, di)  one small key per position, cached
          qI = (Q[:Hi] @ P.T); w = np.full(Hi, 1 / Hi)          # (Hi, di) indexer queries and weights
          I = (w[:, None] * np.maximum(qI @ kI.T, 0)).sum(0)    # (n,) score per earlier position
          sel = np.argsort(-I)[:topk]
          print("relevant positions found by the indexer:", np.isin(relevant, sel).sum(), "of", len(relevant))

          def attn(Q, K, V):
              z = Q @ K.T / np.sqrt(d)
              a = np.exp(z - z.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
              return a @ V, a
          full, A = attn(Q, K, V)
          sparse, _ = attn(Q, K[sel], V[sel])
          mass = A[:, sel].sum(1).mean()
          print(f"softmax mass inside the selection (full attention): {mass:.3f}")
          print(f"relative error of sparse output: {np.linalg.norm(full - sparse) / np.linalg.norm(full):.3f}")
          print(f"score work: indexer {n * Hi * di:,} + attention {topk * H * d:,} vs full {n * H * d:,}")
        `}
      />
      <p>
        At decode time the cost per token becomes “cheap score for every position + expensive attention over{' '}
        <M>k</M> positions”. The first term is still <M>{'O(n)'}</M> per token — DSA does not make attention
        sub-linear — but with a much smaller constant; the second is <M>{'O(k)'}</M>, constant in context length.
        DeepSeek reported that at 128k context this makes V3.2 decoding and prefill several times cheaper than V3.1
        with essentially unchanged benchmark scores.
      </p>
      <Callout kind="warn" title="Sparse compute, dense memory">
        DSA reduces <em>compute and reads</em>, not cache size. Every key and value must stay in memory, because the
        next token’s indexer may select any position — the cache even grows a little, by one indexer key per token.
        This is exactly the parenthesis in the Mistral 5 notes: each head attends to about 0.2% of a 1M-token context
        (<M>{'2048 / 1{,}048{,}576'}</M>), but “we still have to keep the other keys and values in the KV cache”.
        That is why DSA pairs so well with a small-cache scheme like MLA or MQA.
      </Callout>
      <Help title="How is the indexer trained? Top-k is not differentiable">
        <p>
          The top-k choice has no gradient, so the indexer cannot be trained by the language-modelling loss through the
          selection. DeepSeek trains it to <em>imitate</em> the main attention instead. In a short dense warm-up stage
          (main model frozen, full attention), the indexer’s scores, softmaxed over positions, are pushed toward the
          main attention distribution (summed over heads, renormalised) with a KL-divergence loss.
        </p>
        <p>
          Then the sparse stage switches on top-k selection and trains the whole model, still with the KL loss on the
          indexer, now restricted to the selected positions; the indexer’s input is detached so this auxiliary loss does
          not disturb the main model. Because V3.2 was continued from V3.1 this way, DSA could be added to an existing
          checkpoint with a fraction of the original training compute.
        </p>
      </Help>
      <p>
        Other content-based schemes work at the level of <strong>blocks</strong> rather than single tokens: Native
        Sparse Attention (DeepSeek, 2025) and MoBA (Moonshot) score compressed summaries of blocks of, say, 64 tokens
        and attend fully inside the chosen blocks, which suits GPU memory access even better. The principle is the same
        — a cheap first pass decides where the expensive pass looks.
      </p>

      <h2>FlashAttention: exact attention without the score matrix</h2>
      <p>
        All of the above changes <em>what</em> is computed. FlashAttention (Dao et al., 2022) changes only{' '}
        <em>how</em>: same mathematical result to within floating-point rounding, but much faster, and with memory
        linear in <M>n</M>. It is not an approximation, which is why every training and serving stack uses it.
      </p>
      <p>
        The problem with the textbook implementation is memory traffic, not FLOPs. A GPU has a few tens of megabytes
        of very fast on-chip SRAM (registers and shared memory) and tens of gigabytes of slower HBM. The naive code
      </p>
      <Code lang="python" title="Naive attention: three round trips through HBM">{`
        S = Q @ K.T / math.sqrt(d)      # (n, n) written to HBM
        P = softmax(S, dim=-1)          # (n, n) read, then written again
        O = P @ V                       # (n, n) read once more
      `}</Code>
      <p>
        writes and re-reads an <M>{'n \\times n'}</M> matrix. For <M>n</M> = 32k and 32 heads in BF16 that is{' '}
        <M>{'32 \\times 32768^2 \\times 2 \\approx 69'}</M> GB per layer — it does not even fit, and if it did, moving it
        would take far longer than the matrix multiplications themselves.
      </p>
      <h3>Tiling and the online softmax</h3>
      <p>
        FlashAttention splits <M>Q</M> into blocks of rows and <M>K, V</M> into blocks of, say, 128 positions. A
        block of queries is loaded into SRAM once; key/value blocks stream past it; the output for those queries is
        accumulated on-chip and written to HBM once. The <M>{'n \\times n'}</M> matrix only ever exists one small tile
        at a time.
      </p>
      <p>
        The obstacle is the softmax: normalising a row needs the maximum and the sum over <em>all</em> keys, which you
        have not seen yet when processing the first block. The <strong>online softmax</strong> fixes this by keeping,
        per query row, a running maximum <M>m</M>, a running denominator <M>\ell</M> and an unnormalised output{' '}
        <M>o</M>, and rescaling them whenever a larger maximum shows up. For a new block of scores <M>{'s_j'}</M> with
        values <M>{'v_j'}</M>:
      </p>
      <MB>{'m\' = \\max(m, \\max_j s_j), \\qquad \\ell\' = e^{m - m\'}\\,\\ell + \\sum_j e^{s_j - m\'}, \\qquad o\' = e^{m - m\'}\\, o + \\sum_j e^{s_j - m\'}\\, v_j'}</MB>
      <p>
        At the end, <M>{'o / \\ell'}</M> is exactly the softmax-weighted sum. The factor <M>{"e^{m - m'}"}</M>
        corrects everything accumulated so far to the new reference maximum. A two-block example with one query and
        scalar values: block 1 has scores (1, 2) and values (10, 20); block 2 has score 3 and value 30.
      </p>
      <table>
        <thead>
          <tr>
            <th>step</th>
            <th>
              <M>m</M>
            </th>
            <th>
              <M>\ell</M>
            </th>
            <th>
              <M>o</M>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>after block 1</td>
            <td>2</td>
            <td>
              <M>{'e^{-1} + e^{0} = 1.368'}</M>
            </td>
            <td>
              <M>{'10e^{-1} + 20 = 23.68'}</M>
            </td>
          </tr>
          <tr>
            <td>after block 2 (rescale by <M>{'e^{2-3}'}</M>)</td>
            <td>3</td>
            <td>
              <M>{'1.368e^{-1} + 1 = 1.503'}</M>
            </td>
            <td>
              <M>{'23.68e^{-1} + 30 = 38.71'}</M>
            </td>
          </tr>
          <tr>
            <td>result <M>{'o/\\ell'}</M></td>
            <td colSpan={3}>
              <M>{'38.71 / 1.503 = 25.75'}</M> — the same as <M>{'\\operatorname{softmax}(1,2,3) \\cdot (10,20,30)'}</M>
            </td>
          </tr>
        </tbody>
      </table>
      <PyRunner
        title="Tiled attention with an online softmax equals the naive version"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)
          n, d, Bk = 1000, 64, 128                  # sequence, head dim, key-block size
          Q, K, V = (rng.normal(size=(n, d)) for _ in range(3))

          def naive(Q, K, V):
              S = Q @ K.T / np.sqrt(d)              # the full (n, n) matrix
              P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
              return P @ V

          def flash(Q, K, V):
              m = np.full(n, -np.inf); l = np.zeros(n); o = np.zeros((n, d))
              for start in range(0, n, Bk):         # stream over key/value blocks
                  Kb, Vb = K[start:start + Bk], V[start:start + Bk]
                  S = Q @ Kb.T / np.sqrt(d)         # only an (n, Bk) tile exists
                  m_new = np.maximum(m, S.max(1))
                  scale = np.exp(m - m_new)         # correct old sums to the new max
                  P = np.exp(S - m_new[:, None])
                  l = scale * l + P.sum(1)
                  o = scale[:, None] * o + P @ Vb
                  m = m_new
              return o / l[:, None]

          print("max |naive - flash| =", np.abs(naive(Q, K, V) - flash(Q, K, V)).max())
          print(f"largest score tile held at once: {n} x {Bk} instead of {n} x {n}")
        `}
      />
      <p>
        A real kernel also tiles the queries and runs all of this inside SRAM; the NumPy version only shows that the
        algebra is exact. The consequences:
      </p>
      <ul>
        <li>
          <strong>Memory</strong> for attention activations drops from <M>{'O(n^2)'}</M> to <M>{'O(n)'}</M>. For
          the backward pass, FlashAttention stores only <M>m</M> and <M>\ell</M> per row and <em>recomputes</em> the
          score tiles — more FLOPs, fewer bytes, and still faster.
        </li>
        <li>
          <strong>Speed</strong>: 2–4× faster than the naive version on long sequences in the original paper, because
          attention becomes compute-bound. FlashAttention-2 (2023) reorganised the parallelism to reach about 70% of an
          A100’s peak; FlashAttention-3 (2024) uses Hopper-specific asynchrony and FP8.
        </li>
        <li>
          <strong>Masking is free or better.</strong> Causal and sliding-window masks let the kernel skip whole tiles
          above the diagonal or outside the band, so a window layer really does only <M>{'O(nw)'}</M> work.
        </li>
      </ul>
      <Help title="FlashAttention at decode time: FlashDecoding and split-K">
        <p>
          During decoding there is only one query row per sequence, so “parallelise over query blocks” gives a GPU
          with 132 multiprocessors nothing to do. <strong>FlashDecoding</strong> instead splits the <em>keys</em> into
          chunks processed in parallel, each producing a partial <M>{'(m, \\ell, o)'}</M>; a final step merges them with
          the same rescaling rule as above. The online softmax is associative, which is what makes this possible.
        </p>
        <p>
          The same merge rule lets sparse-attention kernels (DSA, block-sparse) and paged KV caches (chapter 6) work on
          arbitrary subsets of key blocks in any order.
        </p>
      </Help>
      <Callout kind="tip" title="What FlashAttention does not change">
        It is still exact softmax attention: <M>{'O(n^2)'}</M> FLOPs for a prefill and an ever-growing KV cache at
        decode time. FlashAttention makes the quadratic algorithm run near the hardware’s limit; sparse attention and
        the linear attention of the next lesson change the algorithm.
      </Callout>

      <h2>Summary</h2>
      <ul>
        <li>
          <strong>Sliding windows</strong> cap both work and cache at <M>w</M> tokens per layer; reach grows as{' '}
          <M>{'L \\times w'}</M> through relaying, but precise long-range recall needs some global layers. Keep a few
          sink tokens if a full-attention model is run with a window.
        </li>
        <li>
          <strong>DSA</strong>: a cheap FP8 indexer (few heads, ReLU scores, one small key per position) scores every
          earlier position; real attention runs only over the top-<M>k</M> (2,048), shared by all heads. Compute drops;
          the full cache must stay.
        </li>
        <li>
          <strong>FlashAttention</strong>: exact attention computed tile by tile with an online softmax, never
          materialising the <M>{'n \\times n'}</M> matrix. Same FLOPs, far fewer bytes, linear memory.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A 40-layer model uses sliding-window attention with $w = 4096$ in every layer. Which statement is correct?',
    options: [
      'Token 20,000 can never be influenced by token 1',
      'The KV cache per layer never exceeds 4,096 tokens, and information can still flow up to about $40 \\times 4096$ positions through the layers',
      'Each token still attends to all earlier tokens, but with lower precision',
      'The cache grows linearly with context, but compute is constant',
    ],
    answer: 1,
    explain: 'Old tokens are evicted, so the cache is capped at $w$. Each layer relays information one window further, so the receptive field is about $L \\times w$ — though relayed information is much less precise than direct attention.',
  },
  {
    type: 'mcq',
    prompt: 'In DeepSeek Sparse Attention, why can the model not delete the keys and values of positions the indexer did not select?',
    options: [
      'They are needed for the backward pass only',
      'The next token’s indexer may select different positions',
      'The indexer needs the full keys and values to compute its scores',
      'Deleting would break the causal mask',
    ],
    answer: 1,
    explain: 'The selection is recomputed for every query. A position ignored now may be among the top 2,048 for a later token, so the whole cache stays. DSA saves compute and memory reads, not memory.',
  },
  {
    type: 'mcq',
    prompt: 'What does FlashAttention change compared with naive attention?',
    options: [
      'It approximates the softmax with a cheaper function',
      'It attends only to the most important keys',
      'It computes the same result tile by tile in on-chip memory, never storing the full score matrix in HBM',
      'It reduces the number of FLOPs from quadratic to linear',
    ],
    answer: 2,
    explain: 'FlashAttention is exact. It removes the $O(n^2)$ memory traffic (and memory use) with tiling and the online softmax; the FLOP count stays quadratic (it even recomputes some in the backward pass).',
  },
  {
    type: 'mcq',
    prompt: 'During an online softmax, the running maximum increases from $m = 2$ to $m\' = 5$. What must happen to the running sum $\\ell$ and output $o$?',
    options: ['Nothing', 'Both are multiplied by $e^{-3}$ before the new block is added', 'Both are reset to zero', 'Only $\\ell$ is multiplied by $e^{3}$'],
    answer: 1,
    explain: 'Everything accumulated so far was computed as $e^{s - 2}$; to express it relative to the new maximum it must be multiplied by $e^{2-5} = e^{-3}$. Then the new block’s terms $e^{s - 5}$ are added.',
  },
];
