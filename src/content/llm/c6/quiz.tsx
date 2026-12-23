import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Logits $(2, 1, 0)$ are sampled at temperature $T$. Which statement is correct?',
    options: [
      'Lowering $T$ makes the top token more likely without ever changing the ranking; $T \\to 0$ is greedy decoding',
      'Raising $T$ moves probability towards the top token',
      'Temperature reorders tokens whose logits are close',
      'At $T = 1$ every token is equally likely',
    ],
    answer: 0,
    explain: 'Dividing by $T$ turns a logit gap $\\Delta$ into a probability ratio $e^{\\Delta / T}$. Small $T$ exaggerates gaps (towards argmax), large $T$ shrinks them (towards uniform), and $T = 1$ is the model’s own distribution. The order never changes.',
  },
  {
    type: 'mcq',
    prompt: 'In a context where one token has probability 0.95 and five others have 0.01 each, which filter lets junk tokens through?',
    options: ['Top-k with $k = 3$', 'Top-p with $p = 0.9$', 'Min-p with $p_{\\min} = 0.1$', 'None of them'],
    answer: 0,
    explain: 'Top-k always keeps $k$ tokens, so two 1% tokens survive. Top-p stops after the first token (0.95 ≥ 0.9), and min-p’s threshold $0.1 \\times 0.95 = 0.095$ removes all the 1% tokens. Adaptive filters follow the model’s confidence.',
  },
  {
    type: 'mcq',
    prompt: 'Why does a KV cache store keys and values but not queries?',
    options: [
      'A past token’s query was only needed to compute that token’s own (finished) output; future tokens only read past keys and values',
      'Queries are recomputed from the keys',
      'Queries are too large to store',
      'Queries are identical for every position after RoPE',
    ],
    answer: 0,
    explain: 'Attention is the only place where positions exchange information, and a new token uses its own query against the keys and values of the past. Thanks to the causal mask those keys and values never change, so they can be computed once and cached.',
  },
  {
    type: 'mcq',
    prompt: 'A model has 32 layers, 8 KV heads of dimension 128 and stores its cache in BF16. How much KV cache does one token of context need?',
    options: ['128 KiB', '64 KiB', '8 KiB', '1 MiB'],
    answer: 0,
    explain: '$2 \\times L \\times n_{kv} \\times d_{\\text{head}} \\times 2$ bytes $= 2 \\times 32 \\times 8 \\times 128 \\times 2 = 131{,}072$ bytes $= 128$ KiB (Llama 3 8B). A 128k-token context therefore needs about 17 GB — more than the 16 GB of weights.',
  },
  {
    type: 'mcq',
    prompt: 'Why is single-sequence decoding memory-bandwidth bound while prefill is compute bound?',
    options: [
      'Each weight read serves one token in decode but thousands of prompt tokens in prefill, so decode’s arithmetic intensity is far below the GPU’s ridge point',
      'Decode uses more FLOPs per token than prefill',
      'Prefill does not read the weights',
      'Decode cannot use tensor cores at all',
    ],
    answer: 0,
    explain: 'A matmul’s arithmetic intensity is roughly the number of tokens sharing one read of the weights. An H100’s ridge point is ~295 FLOP/byte; a 2,000-token prefill is far above it, a batch-1 decode step sits near 1, so the cores mostly wait for memory.',
  },
  {
    type: 'mcq',
    prompt: 'A MoE model decodes at ~22 tok/s at batch 1 on a machine with 273 GB/s of memory bandwidth. What does that imply?',
    options: [
      'At most about 12 GB of weights (plus KV cache) can be read per token, so only a small, quantised fraction of the parameters is active per token',
      'All parameters must be read for every token',
      'The model must be compute bound',
      'The KV cache is not used',
    ],
    answer: 0,
    explain: 'Decode speed ≲ bandwidth ÷ bytes read per token: $273 / 22 \\approx 12.4$ GB per token. MoE reads only the routed experts chosen for the token (plus shared expert and backbone), and 4-bit experts shrink those bytes further.',
  },
  {
    type: 'mcq',
    prompt: 'Serving many users, why does batching raise total throughput almost for free at first, and what eventually limits it?',
    options: [
      'One read of the weights serves every sequence in the batch; but each sequence has its own KV cache to read and store, so KV memory and bandwidth cap the batch',
      'Batching reduces the FLOPs per token',
      'Batching shares one KV cache among all users',
      'Batching only helps prefill',
    ],
    answer: 0,
    explain: 'Weights are amortised across the batch, so a step with 64 sequences costs little more than one with 1 — until KV-cache reads grow and the GPU approaches compute-bound. KV memory also limits how many sequences fit, which is why KV-shrinking architectures (chapter 7) and paged memory matter.',
  },
  {
    type: 'mcq',
    prompt: 'In speculative sampling the target has $p = (0.6, 0.3, 0.1)$ and the drafter $q = (0.3, 0.6, 0.1)$. What is the acceptance rate of a draft?',
    options: ['0.7', '0.3', '1.0', '0.5'],
    answer: 0,
    explain: '$\\alpha = \\sum_x \\min(p(x), q(x)) = 0.3 + 0.3 + 0.1 = 0.7$. Accepting with $\\min(1, p/q)$ and resampling rejections from $\\max(0, p - q)$ makes the output exactly $p$.',
  },
  {
    type: 'mcq',
    prompt: 'With acceptance rate $\\alpha = 0.8$ and $\\gamma = 4$ drafts per round, how many tokens does each target pass yield on average?',
    options: ['≈ 3.36', '4', '5', '≈ 2.0'],
    answer: 0,
    explain: '$(1 - \\alpha^{\\gamma + 1})/(1 - \\alpha) = (1 - 0.8^5)/0.2 = (1 - 0.328)/0.2 \\approx 3.36$. The real speedup is lower once the cost of drafting is included.',
  },
  {
    type: 'mcq',
    prompt: 'What is the inference-time role of a DeepSeek-V3-style MTP module (like the MTP head in the Mistral 5 notes)?',
    options: [
      'It drafts the token after next from the main model’s hidden state, and the next pass verifies it — a built-in speculative drafter',
      'It replaces the output head and predicts two tokens that are always accepted',
      'It compresses the KV cache',
      'It only exists during training and can never be used at inference',
    ],
    answer: 0,
    explain: 'The MTP module is one extra block reading the final hidden state plus the next token’s embedding. Trained with the model, it drafts very accurately (DeepSeek reported 85–90% acceptance, ~1.8× decode speed); verification keeps the output identical in distribution to the main model.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** techniques that mainly increase *throughput* (tokens/s across all users) rather than single-user latency.',
    options: ['Continuous batching', 'PagedAttention block tables', 'Speculative decoding at batch 1', 'Prefix caching of a shared system prompt'],
    answer: [0, 1, 3],
    explain: 'Continuous batching keeps batch slots full, paged KV memory lets more sequences fit, and prefix caching avoids recomputing shared prefixes. Speculative decoding at batch 1 spends idle FLOPs to cut per-user latency — and is often reduced at high load.',
  },
  {
    type: 'code',
    prompt: 'Complete a top-p (nucleus) filter: keep the smallest set of most-likely tokens whose probabilities sum to at least `p`, then renormalise.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def top_p_filter(probs, p):',
      '    order = np.argsort(-probs)            # most likely first',
      '    cum = np.cumsum(probs[order])',
      {
        options: [
          '    n = int(np.searchsorted(cum, p - 1e-12)) + 1',
          '    n = int(np.searchsorted(cum, p))',
          '    n = int((cum < p).sum()) - 1',
        ],
        answer: 0,
        explain: '`searchsorted` finds the first index where the running sum reaches `p`; that token must be included, hence `+ 1` (the epsilon guards against float round-off at exact boundaries).',
      },
      '    keep = np.zeros_like(probs)',
      '    keep[order[:n]] = probs[order[:n]]',
      {
        options: ['    return keep / keep.sum()', '    return keep', '    return keep / probs.sum()'],
        answer: 0,
        explain: 'After truncation the kept probabilities sum to less than 1, so they are divided by their own sum.',
      },
    ],
    explain: 'Top-p adapts the number of kept tokens to the model’s confidence: one token when it is sure, many when it is not.',
    harness: `q = top_p_filter(np.array([0.50, 0.20, 0.15, 0.08, 0.04, 0.03]), 0.9)
assert np.count_nonzero(q) == 4 and np.isclose(q.sum(), 1.0)
assert np.isclose(q[0], 0.50 / 0.93)
print('all tests passed')`,
  },
];

export default quiz;
