import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Llama 2 7B (MHA, 32 K/V heads) and Llama 3 8B (GQA, 8 K/V heads) both have 32 layers with 128-dim heads. How do their BF16 KV caches per token compare?',
    options: ['Equal', 'Llama 3 8B needs 4× less: 128 KiB vs 512 KiB', 'Llama 3 8B needs 8× less', 'Llama 3 8B needs 32× less'],
    answer: 1,
    explain: '$2 \\times 32 \\times n_{kv} \\times 128 \\times 2$ bytes: 512 KiB with 32 K/V heads, 128 KiB with 8. The ratio is the number of query heads per K/V head, 4.',
  },
  {
    type: 'mcq',
    prompt: 'DeepSeek-V3’s MLA caches 576 numbers per token per layer. What are they?',
    options: [
      '128 heads × 4.5 numbers',
      'A 512-dim compressed KV latent plus a 64-dim RoPE key shared by all heads',
      'A 576-dim key; values are recomputed',
      'Four 144-dim GQA heads',
    ],
    answer: 1,
    explain: 'All heads’ keys and values are reconstructed from the 512-dim latent (or, with absorption, scored against it directly). Position is carried by a separate, decoupled 64-dim rotated key, because RoPE on the reconstructed key would break absorption.',
  },
  {
    type: 'mcq',
    prompt: 'Why does sharing keys and values between query heads (GQA/MQA) speed up decoding, not just save memory?',
    options: [
      'It reduces the number of attention heads',
      'Each cached K/V row loaded from memory is reused by several query heads, so fewer bytes are read per FLOP',
      'It removes the softmax',
      'It allows larger batch sizes only',
    ],
    answer: 1,
    explain: 'Decode attention is memory-bound. With a group of $G$ query heads per K/V head, the same loaded keys and values serve $G$ heads, raising arithmetic intensity by about $G$.',
  },
  {
    type: 'mcq',
    prompt: 'A model replaces full attention by a 1,024-token sliding window in 5 of every 6 layers. At 128k context, the KV cache is roughly what fraction of the all-global model’s?',
    options: ['83%', '50%', '17%', '1%'],
    answer: 2,
    explain: '$\\tfrac16 \\cdot 1 + \\tfrac56 \\cdot \\tfrac{1024}{131072} \\approx 0.167 + 0.007$. The rare global layers dominate.',
  },
  {
    type: 'mcq',
    prompt: 'In the Mistral 5 notes, each sparse-MQA layer’s indexer “selects up to 2,048 token positions, which are also shared across all query heads”. Which statement is correct?',
    options: [
      'All query heads use the same attention weights over the 2,048 positions',
      'The same 2,048 keys and values are gathered once and each head computes its own softmax over them',
      'Each head chooses its own 2,048 positions',
      'The unselected keys are evicted from the cache',
    ],
    answer: 1,
    explain: 'One shared selection (one K/V head in MQA) makes the memory access dense and cheap; the per-head queries still produce per-head weights. The cache must keep everything because later tokens may select other positions.',
  },
  {
    type: 'mcq',
    prompt: 'Which statement about FlashAttention is true?',
    options: [
      'It reduces attention to $O(n)$ FLOPs',
      'It is an approximation that drops small attention weights',
      'It computes exact attention tile by tile, using an online softmax that rescales running sums when a new maximum appears',
      'It only works at inference time',
    ],
    answer: 2,
    explain: 'FlashAttention is exact and is used in training and inference. It avoids writing the $n \\times n$ matrix to HBM; FLOPs stay quadratic.',
  },
  {
    type: 'mcq',
    prompt: 'Fill in the template $S_t = S_{t-1}A_t + B_t$ for Gated DeltaNet.',
    options: [
      '$A_t = I$, $B_t = v_t k_t^\\top$',
      '$A_t = \\alpha_t I$, $B_t = v_t k_t^\\top$',
      '$A_t = \\alpha_t (I - \\beta_t k_t k_t^\\top)$, $B_t = \\beta_t v_t k_t^\\top$',
      '$A_t = \\prod_j (I - \\beta_j k_j k_j^\\top)$, $B_t = 0$',
    ],
    answer: 2,
    explain: 'Decay the state, erase it along $k_t$ by $\\beta_t$, write $\\beta_t v_t k_t^\\top$. The first option is plain linear attention, the second Mamba-2 / gated linear attention.',
  },
  {
    type: 'mcq',
    prompt: 'What does the “Product” in Gated DeltaProduct refer to?',
    options: [
      'The outer product $v k^\\top$',
      'The product of the decay gates over time',
      'Several delta-rule updates per token, so the per-token transition is a product of several $(I - \\beta k k^\\top)$ matrices',
      'The product of query and key',
    ],
    answer: 2,
    explain: 'With $n_h$ updates per token (3 in Mistral 5), each with its own key, value and strength, the transition becomes a product of $n_h$ generalised Householder matrices. This lets the state rotate/permute within a subspace — better state tracking — at the same state size.',
  },
  {
    type: 'mcq',
    prompt: 'Why can a delta-rule transition with $\\beta \\in (0, 2)$ track parity or swaps that $\\beta \\in (0, 1)$ cannot?',
    options: [
      'It uses more memory',
      'Eigenvalues of $I - \\beta k k^\\top$ can become negative (down to $-1$, a reflection), so the state can flip or permute instead of only shrinking',
      'It makes the state grow with context',
      'It turns linear attention into softmax attention',
    ],
    answer: 1,
    explain: 'Along $k$ the eigenvalue is $1 - \\beta$. In $(0,1)$ it only shrinks; with $\\beta = 2$ it is $-1$, a Householder reflection that can swap coordinates. Products of reflections give permutations.',
  },
  {
    type: 'mcq',
    prompt: 'Select every technique that reduces the per-token KV-cache memory of a softmax-attention layer. (select all that apply)',
    options: ['GQA', 'MLA', 'FlashAttention', 'DSA top-k selection', 'Storing K/V in FP8'],
    answer: [0, 1, 4],
    explain: 'GQA shares K/V heads, MLA compresses them, FP8 halves the bytes. FlashAttention changes how attention is computed, not what is cached; DSA reduces compute but must keep (and slightly enlarges) the cache.',
  },
  {
    type: 'mcq',
    prompt: 'YaRN extends a RoPE model from 4k to 128k tokens. What does it do?',
    options: [
      'Divides all positions by 32',
      'Leaves high-frequency pairs alone, interpolates low-frequency pairs by 32, blends in between, and slightly sharpens the attention logits',
      'Removes RoPE from all layers',
      'Trains a new embedding for every position up to 128k',
    ],
    answer: 1,
    explain: 'Plain interpolation (the first option) blurs local order. YaRN is per-frequency, with a temperature factor $0.1 \\ln s + 1$ on $q$ and $k$, and is followed by a short long-context fine-tune.',
  },
  {
    type: 'code',
    prompt: 'Complete the online softmax at the heart of FlashAttention: one query attends to keys/values streamed in blocks, keeping only a running max `m`, denominator `l` and unnormalised output `o`.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def online_attention(q, K, V, block=4):',
      '    m, l, o = -np.inf, 0.0, np.zeros(V.shape[1])',
      '    for j in range(0, len(K), block):',
      '        s = K[j:j + block] @ q                 # scores for this block only',
      '        m_new = max(m, s.max())',
      {
        options: ['        scale = np.exp(m - m_new)', '        scale = np.exp(m_new - m)', '        scale = m / m_new'],
        answer: 0,
        explain: 'Everything accumulated so far was computed relative to the old maximum; multiplying by $e^{m - m_{new}} \\le 1$ re-expresses it relative to the new one (and is 0 on the first block, where $m = -\\infty$).',
      },
      '        p = np.exp(s - m_new)',
      {
        options: ['        l = l * scale + p.sum()', '        l = l + p.sum()', '        l = (l + p.sum()) * scale'],
        answer: 0,
        explain: 'Only the old sum needs rescaling; the new block’s terms are already relative to `m_new`.',
      },
      {
        options: ['        o = o * scale + p @ V[j:j + block]', '        o = o + p @ V[j:j + block]', '        o = (o + p @ V[j:j + block]) / l'],
        answer: 0,
        explain: 'The output accumulator is rescaled exactly like the denominator, and division by `l` is deferred to the very end.',
      },
      '        m = m_new',
      '    return o / l',
    ],
    explain: 'This is why FlashAttention is exact: the final `o / l` equals softmax-weighted values over all keys, yet no full row of scores ever had to be stored.',
    harness: `rng = np.random.default_rng(0)
q, K, V = rng.normal(size=8), rng.normal(size=(19, 8)) * 3, rng.normal(size=(19, 5))
s = K @ q; a = np.exp(s - s.max()); a /= a.sum()
assert np.allclose(online_attention(q, K, V), a @ V)
assert np.allclose(online_attention(q, K, V, block=1), a @ V)
print('all tests passed')`,
  },
];

export default quiz;
