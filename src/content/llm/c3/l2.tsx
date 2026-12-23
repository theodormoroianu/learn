import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { AttentionHeatmapWidget } from '../../../widgets/llm/Attention';
import { AttentionQkvLookupWidget } from '../../../widgets/llm/AttentionQkv';

export default function Lesson() {
  return (
    <>
      <p>
        The previous lesson described attention loosely: score every position against a query, softmax, take a weighted
        average. The Transformer makes this precise with three learned projections — <strong>queries</strong>,{' '}
        <strong>keys</strong> and <strong>values</strong> — and one formula, <em>scaled dot-product attention</em>, that
        sits at the heart of every LLM. This lesson builds it up piece by piece, computes it by hand on a tiny example,
        and explains the one detail everyone asks about: the <M>{'\\sqrt{d_k}'}</M>.
      </p>

      <h2>A dictionary, made soft</h2>
      <p>
        A Python <code>dict</code> stores (key, value) pairs. A lookup <code>d[query]</code> compares the query with the
        keys and returns the value of the one that matches exactly. Attention is the same thing with three changes:
      </p>
      <table>
        <thead>
          <tr>
            <th></th>
            <th>Python dict</th>
            <th>attention</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>keys, queries</td>
            <td>hashable objects</td>
            <td>vectors in <M>{'\\mathbb{R}^{d_k}'}</M></td>
          </tr>
          <tr>
            <td>match</td>
            <td>exact equality: 0 or 1</td>
            <td>similarity score <M>{'q \\cdot k'}</M>: any real number</td>
          </tr>
          <tr>
            <td>result</td>
            <td>the one matching value</td>
            <td>
              a weighted average of <em>all</em> values, weights = softmax of the scores
            </td>
          </tr>
          <tr>
            <td>no match?</td>
            <td>
              <code>KeyError</code>
            </td>
            <td>never fails: weights still sum to 1</td>
          </tr>
          <tr>
            <td>differentiable?</td>
            <td>no</td>
            <td>yes — gradients reach queries, keys and values</td>
          </tr>
        </tbody>
      </table>
      <p>
        Play with the widget: the query’s <em>direction</em> chooses which key matches, and its <em>length</em> decides
        how sharp the lookup is.
      </p>
      <AttentionQkvLookupWidget />

      <h2>Where do queries, keys and values come from?</h2>
      <p>
        In <strong>self-attention</strong> all three come from the same sequence. Stack the <M>n</M> input vectors (token
        embeddings, or the output of the previous layer) as rows of a matrix <M>{'X \\in \\mathbb{R}^{n \\times d}'}</M>.
        Three learned weight matrices project every row three ways:
      </p>
      <MB>{'Q = X W_Q, \\qquad K = X W_K, \\qquad V = X W_V, \\qquad W_Q, W_K \\in \\mathbb{R}^{d \\times d_k},\\ W_V \\in \\mathbb{R}^{d \\times d_v}'}</MB>
      <p>Each token therefore plays three roles at once:</p>
      <ul>
        <li>
          <strong>query</strong> <M>{'q_i'}</M> — “what am I looking for?” (the pronoun “it” looks for a recent singular
          noun);
        </li>
        <li>
          <strong>key</strong> <M>{'k_j'}</M> — “what do I contain, for the purpose of being found?” (“cat” advertises
          “I am a singular noun, an animal”);
        </li>
        <li>
          <strong>value</strong> <M>{'v_j'}</M> — “what do I hand over if someone reads me?” (the information about
          “cat” that should flow into the representation of “it”).
        </li>
      </ul>
      <Help title="Why three separate projections? Why not just use x·x?">
        <p>
          If we scored with the raw vectors, <M>{'x_i \\cdot x_j'}</M>, two problems appear. First, the score would be{' '}
          <strong>symmetric</strong>: “it” would attend to “cat” exactly as much as “cat” attends to “it”. Language is
          full of asymmetric relations (a verb looks for its subject; the subject doesn’t need the verb). With{' '}
          <M>{'q_i \\cdot k_j = x_i W_Q W_K^\\top x_j^\\top'}</M> the bilinear form <M>{'W_Q W_K^\\top'}</M> need not be
          symmetric. Second, every token would match <strong>itself</strong> best (<M>{'x \\cdot x = \\|x\\|^2'}</M> is
          large), which is rarely what we want.
        </p>
        <p>
          Separating the value from the key is just as important: <em>what makes a token relevant</em> and{' '}
          <em>what it should contribute</em> are different features. A head that finds “the subject of this sentence”
          might match on grammatical features but pass along semantic ones.
        </p>
        <p>
          Because <M>{'d_k'}</M> is usually much smaller than <M>d</M> (e.g. 128 vs 4,096), <M>{'W_Q W_K^\\top'}</M> is a
          low-rank <M>{'d \\times d'}</M> matrix: each head compares tokens only along a few learned directions.
        </p>
      </Help>

      <h2>Scaled dot-product attention</h2>
      <p>Put the steps together and you get the formula from the 2017 paper:</p>
      <MB>{'\\operatorname{Attention}(Q, K, V) = \\operatorname{softmax}\\!\\left(\\frac{Q K^\\top}{\\sqrt{d_k}}\\right) V'}</MB>
      <p>Read it right to left as three matrix operations, with shapes for a sequence of <M>n</M> tokens:</p>
      <table>
        <thead>
          <tr>
            <th>step</th>
            <th>operation</th>
            <th>shape</th>
            <th>meaning</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>1. scores</td>
            <td>
              <M>{'S = QK^\\top / \\sqrt{d_k}'}</M>
            </td>
            <td>
              <M>{'n \\times n'}</M>
            </td>
            <td>
              <M>{'S_{ij}'}</M> = how well token <M>i</M>’s query matches token <M>j</M>’s key
            </td>
          </tr>
          <tr>
            <td>2. weights</td>
            <td>
              <M>{'A = \\operatorname{softmax}(S)'}</M>, row-wise
            </td>
            <td>
              <M>{'n \\times n'}</M>
            </td>
            <td>each row is a probability distribution over the keys</td>
          </tr>
          <tr>
            <td>3. mix</td>
            <td>
              <M>{'O = A V'}</M>
            </td>
            <td>
              <M>{'n \\times d_v'}</M>
            </td>
            <td>
              row <M>i</M> = <M>{'\\sum_j A_{ij} v_j'}</M>, a blend of value vectors
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        All of it is dense matrix multiplication — exactly what GPUs are built for — and every one of the <M>n</M> output
        rows is computed at the same time. This is the parallelism the RNN lacked.
      </p>

      <h3>Worked example: three tokens by hand</h3>
      <p>
        Take <M>{'n = 3'}</M> tokens and <M>{'d_k = d_v = 2'}</M>. Skip the projections and start from the queries, keys
        and values directly (rows are tokens 1, 2, 3):
      </p>
      <MB>{'Q = \\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\\\ 2 & 1 \\end{pmatrix}, \\quad K = \\begin{pmatrix} 1 & 1 \\\\ 0 & 2 \\\\ 2 & 0 \\end{pmatrix}, \\quad V = \\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\\\ 3 & 3 \\end{pmatrix}'}</MB>
      <p>
        <strong>Step 1 — scores.</strong> Entry <M>{'(i,j)'}</M> of <M>{'QK^\\top'}</M> is <M>{'q_i \\cdot k_j'}</M>; for
        example <M>{'q_3 \\cdot k_1 = 2 \\cdot 1 + 1 \\cdot 1 = 3'}</M>. Then divide by <M>{'\\sqrt{2} \\approx 1.414'}</M>:
      </p>
      <MB>{'QK^\\top = \\begin{pmatrix} 1 & 0 & 2 \\\\ 1 & 2 & 0 \\\\ 3 & 2 & 4 \\end{pmatrix} \\;\\Rightarrow\\; S = \\begin{pmatrix} 0.71 & 0 & 1.41 \\\\ 0.71 & 1.41 & 0 \\\\ 2.12 & 1.41 & 2.83 \\end{pmatrix}'}</MB>
      <p>
        <strong>Step 2 — softmax each row.</strong> Row 1: <M>{'e^{0.71}, e^{0}, e^{1.41} = 2.03, 1, 4.11'}</M>, sum
        7.14, so the weights are <M>{'(0.284,\\ 0.140,\\ 0.576)'}</M>.
      </p>
      <MB>{'A = \\begin{pmatrix} 0.284 & 0.140 & 0.576 \\\\ 0.284 & 0.576 & 0.140 \\\\ 0.284 & 0.140 & 0.576 \\end{pmatrix}'}</MB>
      <p>
        <strong>Step 3 — mix the values.</strong> Row 1 of the output is{' '}
        <M>{'0.284\\,(1,0) + 0.140\\,(0,1) + 0.576\\,(3,3) = (2.01,\\ 1.87)'}</M>:
      </p>
      <MB>{'O = AV = \\begin{pmatrix} 2.01 & 1.87 \\\\ 0.70 & 1.00 \\\\ 2.01 & 1.87 \\end{pmatrix}'}</MB>
      <p>Three things to notice:</p>
      <ul>
        <li>
          Token 2’s query <M>{'(0,1)'}</M> points along <M>{'k_2 = (0,2)'}</M>, so it reads mostly <M>{'v_2'}</M> and its
          output is pulled towards <M>{'(0,1)'}</M>.
        </li>
        <li>
          Rows 1 and 3 have <strong>identical</strong> weights even though their scores differ: row 3’s raw scores{' '}
          <M>{'(3,2,4)'}</M> are row 1’s <M>{'(1,0,2)'}</M> plus 2. Softmax ignores a constant added to a whole row — only{' '}
          <em>differences</em> between scores matter.
        </li>
        <li>
          Every output lies inside the region spanned by the values (their convex hull): attention can select and blend,
          but on its own it can’t create a vector larger than the values it reads.
        </li>
      </ul>
      <Callout kind="tip" title="Mental model">
        Attention <strong>moves information between positions</strong>. It decides, for each position, which other
        positions to copy from and in what proportion. It does no per-token “thinking” on its own — that is the job of the
        feed-forward layers between attention layers (chapter 4).
      </Callout>

      <h2>Why divide by √d_k?</h2>
      <p>
        Suppose the components of a query and a key are independent with mean 0 and variance 1 — roughly what you get at
        initialisation and with normalised activations. Their dot product is a sum of <M>{'d_k'}</M> independent terms,
        each with variance 1, so
      </p>
      <MB>{'\\operatorname{Var}(q \\cdot k) = d_k, \\qquad \\operatorname{std}(q \\cdot k) = \\sqrt{d_k}.'}</MB>
      <p>
        With a typical head size of <M>{'d_k = 128'}</M>, raw scores have a standard deviation of about 11. Now look at
        what a softmax does when its inputs are spread that far apart:
      </p>
      <table>
        <thead>
          <tr>
            <th>scores</th>
            <th>softmax</th>
            <th>behaviour</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>(1, 2, 3)</td>
            <td>(0.090, 0.245, 0.665)</td>
            <td>soft: every key contributes and gets a gradient</td>
          </tr>
          <tr>
            <td>(4, 8, 12) — ×4</td>
            <td>(0.0003, 0.018, 0.982)</td>
            <td>nearly one-hot</td>
          </tr>
          <tr>
            <td>(11.3, 22.6, 33.9) — ×11.3</td>
            <td>(0.000, 0.000, 1.000)</td>
            <td>saturated: a hard argmax</td>
          </tr>
        </tbody>
      </table>
      <p>
        A saturated softmax is a problem for learning. Its derivative is{' '}
        <M>{'\\partial a_i / \\partial s_j = a_i(\\delta_{ij} - a_j)'}</M>, which is ≈ 0 whenever every <M>{'a_i'}</M> is
        0 or 1. The model gets almost no gradient telling it that another key would have been better, so training is
        slow and unstable. Dividing by <M>{'\\sqrt{d_k}'}</M> brings the score standard deviation back to ≈ 1 regardless of
        head size, keeping the softmax in its responsive range at the start of training. The model can still learn
        sharp patterns later by growing <M>{'W_Q'}</M> and <M>{'W_K'}</M> — but it starts somewhere sensible.
      </p>
      <AttentionHeatmapWidget />
      <Help title="Derivation: variance of a dot product">
        <p>
          Let <M>{'q_m, k_m'}</M> be independent with <M>{'\\mathbb{E}=0'}</M> and <M>{'\\operatorname{Var}=1'}</M>. Then{' '}
          <M>{'\\mathbb{E}[q_m k_m] = \\mathbb{E}[q_m]\\mathbb{E}[k_m] = 0'}</M> and{' '}
          <M>{'\\operatorname{Var}(q_m k_m) = \\mathbb{E}[q_m^2]\\,\\mathbb{E}[k_m^2] = 1'}</M>. The <M>{'d_k'}</M> products
          are independent, so their variances add: <M>{'\\operatorname{Var}(\\sum_m q_m k_m) = d_k'}</M>.
        </p>
        <p>
          Dividing by <M>{'\\sqrt{d_k}'}</M> divides the variance by <M>{'d_k'}</M>, giving 1. The same reasoning is behind
          the <M>{'1/\\sqrt{\\text{fan-in}}'}</M> weight initialisation of chapter 1. Some models go further and apply a
          normalisation to queries and keys (“QK-norm”) so their scale can’t drift during training either; you’ll meet it
          in 2025-era architectures.
        </p>
        <p>
          The scale is effectively an inverse <strong>temperature</strong>, exactly like the sampling temperature of
          chapter 6: dividing scores by a larger number flattens the distribution.
        </p>
      </Help>

      <h2>Attention treats its input as a set</h2>
      <p>
        Nothing in the formula refers to positions. If you shuffle the input rows, <M>Q</M>, <M>K</M> and <M>V</M> are
        shuffled the same way, each query still finds the same keys, and the outputs come out identically —{' '}
        just shuffled. Mathematically, for any permutation matrix <M>P</M>:
      </p>
      <MB>{'\\operatorname{Attention}(PXW_Q,\\ PXW_K,\\ PXW_V) = P \\cdot \\operatorname{Attention}(XW_Q,\\ XW_K,\\ XW_V)'}</MB>
      <p>
        This property (<strong>permutation equivariance</strong>) is why transformers need explicit positional
        information — rotary embeddings in modern LLMs, covered in chapter 4. It is also a feature: the same layer works
        on sets of image patches, audio frames or molecules, which is why transformers spread far beyond text.
      </p>

      <h2>In code</h2>
      <Code lang="python" title="Single-head self-attention in PyTorch">{`
        import math, torch
        import torch.nn as nn
        import torch.nn.functional as F

        class SingleHeadAttention(nn.Module):
            def __init__(self, d_model: int, d_k: int):
                super().__init__()
                self.W_Q = nn.Linear(d_model, d_k, bias=False)
                self.W_K = nn.Linear(d_model, d_k, bias=False)
                self.W_V = nn.Linear(d_model, d_k, bias=False)

            def forward(self, x):                     # x: (B, n, d_model)
                q, k, v = self.W_Q(x), self.W_K(x), self.W_V(x)        # each (B, n, d_k)
                scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))  # (B, n, n)
                weights = scores.softmax(dim=-1)      # normalise over the KEYS (last axis)
                return weights @ v                    # (B, n, d_k)

        # The fused built-in does the same, without storing the n×n matrix when it can:
        # out = F.scaled_dot_product_attention(q, k, v)
      `}</Code>
      <Callout kind="warn" title="The classic bug: softmax over the wrong axis">
        Each <em>query</em> distributes one unit of attention over the <em>keys</em>, so the softmax runs along the key
        axis — the last dimension of <M>{'QK^\\top'}</M>. Softmax over <code>dim=-2</code> runs without errors and trains
        to something, but columns sum to 1 instead of rows and the model is quietly worse. Asserting{' '}
        <code>weights.sum(-1) ≈ 1</code> in a test catches it.
      </Callout>

      <h2>What it costs</h2>
      <p>
        For one head with sequence length <M>n</M> and head size <M>{'d_k'}</M>, computing <M>{'QK^\\top'}</M> takes{' '}
        <M>{'n^2 d_k'}</M> multiply-adds (≈ <M>{'2n^2 d_k'}</M> FLOPs), and <M>{'AV'}</M> the same again. Some concrete
        numbers for <M>{'n = 8{,}192'}</M> and <M>{'d_k = 128'}</M>:
      </p>
      <table>
        <thead>
          <tr>
            <th>quantity</th>
            <th>per head, per layer</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>entries in the score matrix</td>
            <td>
              <M>{'8192^2 \\approx 67'}</M> million
            </td>
          </tr>
          <tr>
            <td>
              FLOPs for <M>{'QK^\\top'}</M> + <M>{'AV'}</M>
            </td>
            <td>
              <M>{'4 \\cdot 8192^2 \\cdot 128 \\approx 34'}</M> GFLOP
            </td>
          </tr>
          <tr>
            <td>score matrix in FP32, if materialised</td>
            <td>≈ 268 MB (× 32 heads ≈ 8.6 GB for one layer)</td>
          </tr>
        </tbody>
      </table>
      <p>
        For a whole layer with model width <M>d</M>, the four projections (<M>{'W_Q, W_K, W_V'}</M> and the output
        projection of the next lesson) cost about <M>{'8 n d^2'}</M> FLOPs and the attention core about{' '}
        <M>{'4 n^2 d'}</M>. They are equal when <M>{'n = 2d'}</M>: for a <M>{'d = 4{,}096'}</M> model that is at 8,192
        tokens. Below that the matrix multiplies with weights dominate; above it, the quadratic part takes over — fast.
        The memory line is why nobody materialises the full matrix in practice: <strong>FlashAttention</strong> (chapter 7)
        computes exactly the same result tile by tile, never storing more than a small block of scores.
      </p>

      <h2>Try it: attention from scratch in NumPy</h2>
      <p>
        The cell reproduces the hand-worked example, checks that every row of weights sums to 1, verifies permutation
        equivariance, and measures the score spread with and without the <M>{'\\sqrt{d_k}'}</M>.
      </p>
      <PyRunner
        code={`
          import numpy as np
          np.set_printoptions(precision=3, suppress=True)

          def softmax(s, axis=-1):
              s = s - s.max(axis=axis, keepdims=True)    # stability: softmax ignores row shifts
              e = np.exp(s)
              return e / e.sum(axis=axis, keepdims=True)

          def attention(Q, K, V):
              S = Q @ K.T / np.sqrt(K.shape[-1])          # (n, n) scores
              A = softmax(S, axis=-1)                     # rows = queries, sum to 1
              return A @ V, A

          Q = np.array([[1., 0], [0, 1], [2, 1]])
          K = np.array([[1., 1], [0, 2], [2, 0]])
          V = np.array([[1., 0], [0, 1], [3, 3]])
          O, A = attention(Q, K, V)
          print("weights A:\\n", A)
          print("row sums:", A.sum(axis=1))
          print("output O:\\n", O)

          # Permutation equivariance: shuffle the tokens, outputs shuffle the same way
          rng = np.random.default_rng(0)
          n, d, dk = 6, 16, 8
          X = rng.normal(size=(n, d))
          Wq, Wk, Wv = (rng.normal(size=(d, dk)) / np.sqrt(d) for _ in range(3))
          perm = rng.permutation(n)
          O1, _ = attention(X @ Wq, X @ Wk, X @ Wv)
          O2, _ = attention(X[perm] @ Wq, X[perm] @ Wk, X[perm] @ Wv)
          print("\\nequivariant:", np.allclose(O1[perm], O2))

          # Why sqrt(d_k): spread of raw scores grows like sqrt(d_k)
          for dk in [16, 64, 128, 256]:
              q = rng.normal(size=(2000, dk)); k = rng.normal(size=(2000, dk))
              raw = (q * k).sum(axis=1)
              print(f"d_k={dk:4d}: std raw {raw.std():6.2f}   std scaled {(raw / np.sqrt(dk)).std():.2f}")
        `}
      />
      <p>
        Try deleting <code>/ np.sqrt(K.shape[-1])</code> and changing <code>dk</code> to 128 in the permutation part, then
        print <code>A.max(axis=1)</code>: most rows become nearly one-hot.
      </p>

      <h2>Summary</h2>
      <ul>
        <li>
          Each token is projected into a query (what it looks for), a key (how it can be found) and a value (what it
          provides): <M>{'Q = XW_Q,\\ K = XW_K,\\ V = XW_V'}</M>.
        </li>
        <li>
          <M>{'\\operatorname{softmax}(QK^\\top/\\sqrt{d_k})\\,V'}</M>: an <M>{'n \\times n'}</M> score matrix, a row-wise
          softmax, and a weighted average of values — a soft, differentiable dictionary lookup.
        </li>
        <li>
          Dividing by <M>{'\\sqrt{d_k}'}</M> keeps score variance ≈ 1 so the softmax doesn’t saturate and kill gradients.
        </li>
        <li>Softmax ignores constant shifts per row; outputs are convex combinations of values.</li>
        <li>Without positional information attention is permutation-equivariant; cost is quadratic in length.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'In self-attention over $n$ tokens with head size $d_k$, what is the shape of $QK^\\top$?',
    options: ['$n \\times n$', '$d_k \\times d_k$', '$n \\times d_k$', '$n \\times 1$'],
    answer: 0,
    explain: '$Q$ is $n \\times d_k$, $K^\\top$ is $d_k \\times n$: one score for every (query, key) pair.',
  },
  {
    type: 'mcq',
    prompt: 'Query and key entries are independent with mean 0 and variance 1, and $d_k = 64$. What is the standard deviation of the *unscaled* score $q \\cdot k$?',
    options: ['8', '64', '1', '$1/8$'],
    answer: 0,
    explain: 'The variance is the sum of 64 unit variances, so 64; the standard deviation is $\\sqrt{64} = 8$. Dividing by $\\sqrt{d_k} = 8$ brings it back to 1.',
  },
  {
    type: 'mcq',
    prompt: 'A query’s scores are $(2, 5, 3)$. Another query’s scores are $(12, 15, 13)$. How do their attention weights compare?',
    options: ['They are identical', 'The second is sharper', 'The second is flatter', 'It depends on the values'],
    answer: 0,
    explain: 'The second row is the first plus 10. Softmax is invariant to adding a constant to all its inputs; only differences matter. (Multiplying would change the sharpness.)',
  },
  {
    type: 'mcq',
    prompt: 'Why are the key and value of a token produced by *different* projections?',
    options: [
      'What makes a token relevant to a query and what it should contribute are different features',
      'To make the score matrix symmetric',
      'Because values must have more dimensions than keys',
      'Keys are only used during training',
    ],
    answer: 0,
    explain:
      'The key decides *whether* a token gets read, the value decides *what* is read. Separate $W_Q$ and $W_K$ also make the score asymmetric, which is what we want.',
  },
  {
    type: 'mcq',
    prompt: 'Without the softmax scaling, a head’s attention rows become almost one-hot at initialisation. What is the main consequence?',
    options: [
      'Gradients through the softmax are close to zero, so the head learns slowly',
      'The outputs no longer sum to 1',
      'The model can no longer represent sharp attention',
      'The score matrix becomes non-square',
    ],
    answer: 0,
    explain: 'The softmax Jacobian $a_i(\\delta_{ij} - a_j)$ vanishes when weights are 0 or 1, so the model gets almost no signal about which other keys would have helped.',
  },
];
