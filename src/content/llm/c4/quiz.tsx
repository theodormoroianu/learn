import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Which statement best describes the **residual stream**?',
    options: [
      'A $d$-vector per token that starts as the embedding; every sublayer reads a normalised copy and adds its output to it',
      'A separate memory that stores the keys and values of past tokens',
      'The sequence of tokens generated so far',
      'A vector that each layer overwrites with a new representation',
    ],
    answer: 0,
    explain:
      'The final representation is the embedding plus the sum of all sublayer outputs. Option 2 is the KV cache; option 4 describes a plain (non-residual) network.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** differences between RMSNorm and LayerNorm.',
    options: [
      'RMSNorm does not subtract the mean',
      'RMSNorm has no learned bias, only a gain',
      'RMSNorm normalises across the batch instead of across features',
      'RMSNorm keeps the direction of the input vector unchanged (before the gain)',
    ],
    answer: [0, 1, 3],
    explain:
      'RMSNorm divides each token by its root-mean-square — a pure rescaling, so direction is preserved — and applies a gain. Both norms work per token over the $d$ features, never across the batch.',
  },
  {
    type: 'mcq',
    prompt: 'Why did pre-norm replace the original post-norm placement?',
    options: [
      'With the norm inside the branch, the residual path is a clean identity, so deep models train stably without delicate warm-up',
      'Pre-norm has fewer parameters',
      'Post-norm cannot be used with a causal mask',
      'Pre-norm makes the FFN unnecessary',
    ],
    answer: 0,
    explain:
      'Post-norm puts a normalisation on the highway itself, so gradients to early layers pass through every norm; such models need long warm-ups and diverge easily when deep.',
  },
  {
    type: 'mcq',
    prompt: 'A SwiGLU FFN has $d = 4{,}096$ and $d_{ff} = 14{,}336$. How many parameters does it have (no biases)?',
    options: ['≈ 176 M', '≈ 117 M', '≈ 67 M', '≈ 59 M'],
    answer: 0,
    explain: 'Three matrices of $4096 \\times 14336 \\approx 58.7$ M each: ≈ 176 M. Two matrices (a non-gated MLP) would be ≈ 117 M.',
  },
  {
    type: 'mcq',
    prompt: 'Why can a model with learned absolute position embeddings (like GPT-2) not process 2,000 tokens if it was built with 1,024 positions?',
    options: [
      'There is no embedding vector for positions beyond 1,024',
      'The attention matrix would be too large to compute',
      'The vocabulary is too small',
      'The causal mask only supports 1,024 positions',
    ],
    answer: 0,
    explain: 'The position table has exactly 1,024 rows. Fixed formulas (sinusoids, RoPE) have no such hard limit — though quality still degrades beyond the trained length.',
  },
  {
    type: 'mcq',
    prompt: 'RoPE rotates a query at position $m$ by $m\\theta$ and a key at position $n$ by $n\\theta$ (per pair). Why does the attention score then depend only on $m - n$?',
    options: [
      'A dot product depends only on lengths and the angle between the vectors, and the rotations change that angle by $(m-n)\\theta$',
      'Because RoPE subtracts the positions before the dot product',
      'Because the values are rotated back afterwards',
      'Because $\\theta$ is learned to make it so',
    ],
    answer: 0,
    explain:
      '$R(m\\theta)^\\top R(n\\theta) = R((n-m)\\theta)$: the absolute angles cancel and only the relative one remains. RoPE has no learned parameters and values are not rotated.',
  },
  {
    type: 'mcq',
    prompt: 'With RoPE base 10,000 and $d_{\\text{head}} = 128$, what are the frequencies of the fastest (pair 0) and pair 16?',
    options: ['$1$ and $0.1$ rad/token', '$1$ and $0.5$ rad/token', '$0.1$ and $0.01$ rad/token', '$10^{4}$ and $10^{3}$ rad/token'],
    answer: 0,
    explain: '$\\theta_i = 10000^{-2i/128}$: $\\theta_0 = 1$; $\\theta_{16} = 10000^{-1/4} = 0.1$. Wavelengths ≈ 6.3 and 63 tokens.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** true statements about where RoPE is applied.',
    options: [
      'In every attention layer, after the Q and K projections',
      'To queries and keys, not values',
      'Once, to the token embeddings at the input',
      'Keys can be stored in the KV cache already rotated',
    ],
    answer: [0, 1, 3],
    explain:
      'RoPE acts on $q$ and $k$ inside each attention layer. Each key’s rotation depends only on its own position, so it is applied once and cached. Nothing is added at the input.',
  },
  {
    type: 'mcq',
    prompt: 'Llama 3 8B has 8,030,261,248 parameters. Roughly how much memory do the weights need in BF16, and in 4 bits?',
    options: ['≈ 16 GB and ≈ 4 GB', '≈ 8 GB and ≈ 2 GB', '≈ 32 GB and ≈ 8 GB', '≈ 16 GB and ≈ 8 GB'],
    answer: 0,
    explain: 'BF16 = 2 bytes per parameter → 16.1 GB. 4 bits = 0.5 bytes → ≈ 4 GB, plus a little for block scales (chapter 10).',
  },
  {
    type: 'mcq',
    prompt: 'Which box of the transformer does a mixture-of-experts layer replace, and why is that box the natural candidate?',
    options: [
      'The FFN: it acts on each token independently and holds most of the parameters',
      'Attention: it is the most expensive at long context',
      'The final norm: it has the fewest parameters',
      'The embedding: it is a lookup table already',
    ],
    answer: 0,
    explain:
      'Because the FFN is per-token, each token can be routed to a different subset of expert FFNs. It already holds ~70–80% of a dense model’s weights, so making it sparse saves the most compute per token.',
  },
  {
    type: 'code',
    prompt: 'Complete a pre-norm transformer block with RMSNorm (NumPy). `attn` and `ffn` are given functions mapping `(n, d)` to `(n, d)`.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def rmsnorm(x, g, eps=1e-6):',
      {
        options: [
          '    return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps) * g',
          '    return (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True) * g',
          '    return x / np.sqrt((x**2).sum() + eps) * g',
        ],
        answer: 0,
        explain:
          'RMSNorm divides each token (row) by its own root-mean-square over the last axis. Option 2 is LayerNorm; option 3 sums over the whole matrix, mixing tokens.',
      },
      '',
      'def block(x, attn, ffn, g1, g2):',
      {
        options: ['    x = x + attn(rmsnorm(x, g1))', '    x = rmsnorm(x + attn(x), g1)', '    x = attn(rmsnorm(x, g1))'],
        answer: 0,
        explain: 'Pre-norm: normalise the copy the sublayer reads, add its output to the un-normalised stream. Option 2 is post-norm; option 3 drops the residual.',
      },
      {
        options: ['    x = x + ffn(rmsnorm(x, g2))', '    x = x + ffn(x)', '    x = ffn(x + rmsnorm(x, g2))'],
        answer: 0,
        explain: 'The FFN sublayer follows the same pattern with its own norm gain.',
      },
      '    return x',
    ],
    harness: `x = np.array([[1., 2., 3., 6.], [3., 4., 0., 0.]])
g = np.ones(4)
assert np.allclose(rmsnorm(x, g)[1], [1.2, 1.6, 0, 0], atol=1e-4)
zero = lambda z: 0 * z
assert np.allclose(block(x, zero, zero, g, g), x), 'with zero sublayers the block must be the identity'
assert np.allclose(block(x, zero, lambda z: z, g, g), x + rmsnorm(x, g))
print('all tests passed')`,
  },
];

export default quiz;
