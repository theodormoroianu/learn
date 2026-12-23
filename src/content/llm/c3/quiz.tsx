import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Which property of attention most directly fixes the vanishing long-range signal of RNNs?',
    options: [
      'Every position reads every earlier position directly, a path of length 1',
      'Attention uses a tanh non-linearity with a larger gain',
      'Attention has more parameters than an RNN',
      'Attention processes tokens from right to left',
    ],
    answer: 0,
    explain:
      'In an RNN, information from $d$ tokens back passes through $d$ multiplicative steps and decays exponentially. In attention it is one weighted read, whose strength depends on content, not distance.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** statements that are true of scaled dot-product attention $\\operatorname{softmax}(QK^\\top/\\sqrt{d_k})V$.',
    options: [
      'Each row of the weight matrix sums to 1',
      'Each output row is a weighted average (convex combination) of value vectors',
      'Without positional information, shuffling the input tokens just shuffles the outputs',
      'The weights matrix is always symmetric',
    ],
    answer: [0, 1, 2],
    explain:
      'Row-wise softmax gives rows summing to 1, so outputs are convex combinations of values; attention alone is permutation-equivariant. $QK^\\top$ is generally *not* symmetric because $W_Q \\ne W_K$.',
  },
  {
    type: 'mcq',
    prompt: 'Scores for one query are $(\\ln 3,\\ 0,\\ \\ln 4)$ before softmax. What weight does the third key get?',
    options: ['0.5', '0.4', '$\\ln 4$', '0.25'],
    answer: 0,
    explain: '$e^{\\ln 3} = 3$, $e^0 = 1$, $e^{\\ln 4} = 4$; total 8, so the third weight is $4/8 = 0.5$.',
  },
  {
    type: 'mcq',
    prompt: 'A query attends to two keys with weights $(0.25, 0.75)$. The values are $v_1 = (4, 0)$ and $v_2 = (0, 8)$. What is the output?',
    options: ['$(1, 6)$', '$(3, 2)$', '$(4, 8)$', '$(2, 4)$'],
    answer: 0,
    explain: '$0.25 \\cdot (4,0) + 0.75 \\cdot (0,8) = (1, 0) + (0, 6) = (1, 6)$.',
  },
  {
    type: 'mcq',
    prompt: 'A team doubles the head size $d_k$ from 64 to 128 but forgets to update the scaling, still dividing by $\\sqrt{64}$. What happens at initialisation?',
    options: [
      'Score spread grows by $\\sqrt{2}$, so the softmax is sharper than intended and gradients are smaller',
      'Nothing: the softmax is invariant to scaling',
      'The attention becomes uniform',
      'The outputs no longer sum to 1',
    ],
    answer: 0,
    explain:
      'Score standard deviation is $\\sqrt{d_k}$: $\\sqrt{128}/\\sqrt{64} = \\sqrt{2} \\approx 1.41$ instead of 1. Softmax is invariant to *adding* a constant, not to multiplying — larger scores mean lower temperature and a more saturated softmax.',
  },
  {
    type: 'mcq',
    prompt: 'In a causal mask, which entries of the $n \\times n$ score matrix are set to $-\\infty$ (rows = queries $i$, columns = keys $j$)?',
    options: ['$j > i$ (strictly above the diagonal)', '$j < i$ (below the diagonal)', '$j = i$ (the diagonal)', 'The first column'],
    answer: 0,
    explain: 'Query $i$ may see keys $j \\le i$. The diagonal stays: a token can always attend to itself, so the first row is never empty.',
  },
  {
    type: 'mcq',
    prompt: 'Why do real models use several attention heads instead of one big head of the same total width?',
    options: [
      'Each head forms its own attention pattern, so a position can gather several different kinds of information at once',
      'Several heads have many more parameters',
      'A single head cannot be masked causally',
      'Multiple heads remove the need for the output projection',
    ],
    answer: 0,
    explain:
      'One head yields one softmax distribution per query — one blended average. With $h$ heads, a token can simultaneously track the previous word, a referent, an earlier repeat, etc. Total parameters are the same.',
  },
  {
    type: 'mcq',
    prompt: 'What is the role of the output projection $W_O$ in multi-head attention?',
    options: [
      'Mixes the concatenated head outputs and maps them back into the model’s $d$-dimensional representation',
      'Applies the causal mask',
      'Computes the softmax normalisation',
      'Turns hidden states into vocabulary logits',
    ],
    answer: 0,
    explain: 'Concatenating heads gives $h \\cdot d_{\\text{head}} = d$ numbers in separate blocks; $W_O$ lets information from all heads combine before being added to the residual stream. Vocabulary logits come from the unembedding.',
  },
  {
    type: 'mcq',
    prompt: 'A model has 40 layers, 8 key/value heads, $d_{\\text{head}} = 128$, and stores its KV cache in BF16 (2 bytes). How much KV cache does one token take?',
    options: ['160 KiB', '80 KiB', '20 KiB', '1.25 MiB'],
    answer: 0,
    explain: '$2 \\text{ (K and V)} \\times 8 \\times 128 \\times 2 \\text{ bytes} \\times 40 = 163{,}840$ bytes = 160 KiB. A 32k-token context would need 5 GiB.',
  },
  {
    type: 'mcq',
    prompt: 'For a layer with model width $d = 4{,}096$, roughly at what sequence length does the $O(n^2 d)$ attention core start to cost more than the $O(n d^2)$ projections?',
    options: ['About 8,000 tokens ($n \\approx 2d$)', 'About 64 tokens', 'About 4 million tokens', 'Never — projections always dominate'],
    answer: 0,
    explain: 'Projections ≈ $8nd^2$ FLOPs, attention core ≈ $4n^2 d$. They are equal at $n = 2d = 8{,}192$; beyond that the quadratic term dominates.',
  },
  {
    type: 'code',
    prompt: 'Complete causal single-head attention: scaled scores, the mask, and the softmax along the right axis.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def causal_attention(Q, K, V):',
      '    n, dk = Q.shape',
      {
        options: ['    S = Q @ K.T / np.sqrt(dk)', '    S = Q.T @ K / np.sqrt(dk)', '    S = Q @ K.T / dk'],
        answer: 0,
        explain: '$QK^\\top$ is the $n \\times n$ score matrix; the scaling is $\\sqrt{d_k}$, not $d_k$. `Q.T @ K` gives a $d_k \\times d_k$ matrix.',
      },
      {
        options: [
          '    S = np.where(np.triu(np.ones((n, n), bool), 1), -np.inf, S)',
          '    S = np.where(np.tril(np.ones((n, n), bool), -1), -np.inf, S)',
          '    S = np.where(np.eye(n, dtype=bool), -np.inf, S)',
        ],
        answer: 0,
        explain: '`triu(…, 1)` is True strictly above the diagonal, i.e. for future keys $j > i$. The second option masks the past; the third would forbid attending to yourself and leave the first row empty.',
      },
      '    S = S - S.max(axis=1, keepdims=True)',
      '    E = np.exp(S)',
      {
        options: [
          '    A = E / E.sum(axis=1, keepdims=True)',
          '    A = E / E.sum(axis=0, keepdims=True)',
          '    A = E / E.sum()',
        ],
        answer: 0,
        explain: 'Each query (row) distributes its weight over the keys, so normalise along axis 1. Axis 0 would make columns sum to 1 — the classic bug.',
      },
      '    return A @ V, A',
    ],
    explain:
      'This is exactly what `F.scaled_dot_product_attention(q, k, v, is_causal=True)` computes for one head. The max subtraction keeps `exp` from overflowing and, as softmax ignores row shifts, doesn’t change the result.',
    harness: `rng = np.random.default_rng(1)
Q, K, V = rng.normal(size=(3, 5, 4))
O, A = causal_attention(Q, K, V)
assert np.allclose(A.sum(axis=1), 1), 'rows must sum to 1'
assert np.allclose(np.triu(A, 1), 0), 'future keys must get zero weight'
assert np.allclose(O[0], V[0]), 'the first token can only read itself'
K2, V2 = K.copy(), V.copy(); K2[-1] += 5; V2[-1] += 5
O2, _ = causal_attention(Q, K2, V2)
assert np.allclose(O2[:-1], O[:-1]), 'earlier outputs must not depend on the last token'
print('all tests passed')`,
  },
];

export default quiz;
