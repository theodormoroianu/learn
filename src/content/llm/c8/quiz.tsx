import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Which part of a transformer block does a mixture-of-experts layer replace?',
    options: ['The feed-forward network (FFN)', 'The attention sublayer', 'The embedding table', 'The final RMSNorm'],
    answer: 0,
    explain: 'MoE replaces the FFN sublayer with many expert FFNs plus a router. Attention, norms and embeddings stay as in a dense model.',
  },
  {
    type: 'mcq',
    prompt: 'Mistral 5 Nano is described as “95B-A7B”. What do the two numbers decide?',
    options: [
      '95 B: memory footprint and capacity; 7 B: compute (FLOPs) per token',
      '95 B: compute per token; 7 B: memory footprint',
      '95 B: training tokens; 7 B: parameters',
      '95 B: parameters of the vision encoder; 7 B: of the language model',
    ],
    answer: 0,
    explain: 'All experts must be stored, because any token may pick any expert, so total parameters set memory. Each token only multiplies through the backbone and its chosen experts: the active parameters set FLOPs (≈ $2N_{\\text{active}}$ per token at inference).',
  },
  {
    type: 'mcq',
    prompt: 'Router scores for the top-2 experts of a token are $s = (2.0, 1.0)$. With “top-k, then softmax” gating, what are the gate weights?',
    options: ['≈ (0.73, 0.27)', '(0.5, 0.5)', '(0.67, 0.33)', '(2.0, 1.0)'],
    answer: 0,
    explain: '$e^{2}/(e^{2}+e^{1}) = 1/(1+e^{-1}) \\approx 0.731$. (0.67, 0.33) would be a plain normalisation of the raw scores, not a softmax.',
  },
  {
    type: 'mcq',
    prompt: 'Why does an MoE router tend to collapse onto a few experts if nothing is done about it?',
    options: [
      'Experts that receive tokens improve, which makes the router prefer them more; unused experts get no gradient',
      'The softmax always assigns all probability to expert 0',
      'Top-k selection is random and therefore unbalanced',
      'Experts share weights, so they become identical',
    ],
    answer: 0,
    explain: 'It is a rich-get-richer loop: more tokens → more updates → better expert → higher scores. An expert that is never selected receives no gradient and never catches up.',
  },
  {
    type: 'mcq',
    prompt: 'For the Switch auxiliary loss $\\alpha E \\sum_i f_i P_i$, what is its value (before $\\alpha$) at perfect balance, for any number of experts $E$?',
    options: ['1', '0', '$1/E$', '$E$'],
    answer: 0,
    explain: 'With $f_i = P_i = 1/E$: $E \\cdot E \\cdot (1/E)^2 = 1$. The factor $E$ makes this minimum independent of the number of experts.',
  },
  {
    type: 'mcq',
    prompt: 'What distinguishes DeepSeek-V3-style auxiliary-loss-free balancing (Mistral 5’s `use_load_balancing_bias`) from an auxiliary loss?',
    options: [
      'A per-expert bias, added only for top-k selection and adjusted by a fixed step from measured loads, so no balancing gradient competes with the LM loss',
      'It drops all tokens above capacity',
      'It trains the bias with backpropagation through the gate weights',
      'It routes each sequence to a single expert',
    ],
    answer: 0,
    explain: '$b_i \\mathrel{+}= \\gamma\\,\\operatorname{sign}(\\bar L - L_i)$ after each step. The bias changes which experts are chosen but not their gate weights, and it adds no term to the loss.',
  },
  {
    type: 'mcq',
    prompt: 'With expert parallelism, a GPU finishes its experts in 2 ms but one overloaded GPU needs 6 ms. How long does the MoE layer take?',
    options: ['About 6 ms (plus communication)', 'About 2 ms', 'The average of all GPUs', 'About 8 ms'],
    answer: 0,
    explain: 'The combine all-to-all needs every GPU’s results, so the layer runs at the speed of the straggler. This is why balance matters for wall-clock time, not only for quality.',
  },
  {
    type: 'mcq',
    prompt: 'Which statements about fine-grained and shared experts are true?',
    options: [
      'Splitting experts into smaller ones and raising top-k keeps FLOPs the same but multiplies the possible expert combinations',
      'A shared expert runs for every token and has no gate weight',
      'Shared experts need an all-to-all exchange like routed experts',
      'Every 2025 MoE model uses a shared expert',
    ],
    answer: [0, 1],
    explain: 'Fine-graining is free in FLOPs and buys combinatorial flexibility. Shared experts run locally on every GPU (no all-to-all), and some models — Qwen3, gpt-oss — have none.',
  },
  {
    type: 'mcq',
    prompt: 'Mistral 5 Flash: $d = 5632$, routed experts work in a latent space of 1,536 dimensions, expert hidden size 7,168, 2 weight matrices per expert. How many parameters does one routed expert have?',
    options: ['≈ 22 M', '≈ 81 M', '≈ 11 M', '≈ 8.7 M'],
    answer: 0,
    explain: '$2 \\times 1536 \\times 7168 \\approx 22.0$ M. Full-width experts would be $2 \\times 5632 \\times 7168 \\approx 80.7$ M — 3.7× more. Times 512 experts and 36 MoE layers, the latent experts are ≈ 406 B of Flash’s 422 B.',
  },
  {
    type: 'mcq',
    prompt: 'What does the “Shortcut” in Mistral 5’s Shortcut Latent MoE achieve?',
    options: [
      'Router and routed experts read the block input from before attention, so 10 of the 11 active experts run in parallel with attention',
      'Tokens skip the MoE layer entirely when the router is unsure',
      'The shared expert is skipped for short prompts',
      'The model skips every other layer at inference',
    ],
    answer: 0,
    explain: 'Only the shared expert waits for the attention output. Routing, the all-to-all dispatch, the routed experts and the combine can all overlap with attention, hiding much of the MoE latency and communication.',
  },
  {
    type: 'mcq',
    prompt: 'Why do the Mistral 5 GGUF files store the experts in 4-bit MXFP4 but keep the backbone in BF16?',
    options: [
      'Routed experts hold ~96% of the weights but each token uses only ~2% of them; the small backbone is used by every token',
      'MXFP4 only works for attention weights',
      'BF16 is faster than 4-bit on every GPU',
      'The experts are never used at inference',
    ],
    answer: 0,
    explain: 'Quantizing the experts shrinks the memory footprint almost 4× where it matters, while the always-used backbone (attention, shared expert, router, embeddings) keeps full precision.',
  },
  {
    type: 'code',
    prompt: 'Complete a DeepSeek-V3 / Mistral-5-style router step: select with the balancing bias, gate with normalised sigmoids of the unbiased scores, then update the bias.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def route(scores, bias, k):',
      '    # scores: (tokens, E) router logits; bias: (E,) balancing bias',
      {
        options: [
          '    top = np.argsort(-(scores + bias), axis=1)[:, :k]',
          '    top = np.argsort(-scores, axis=1)[:, :k]',
          '    top = np.argsort(scores + bias, axis=1)[:, :k]',
        ],
        answer: 0,
        explain: 'The bias is added for selection only; argsort of the negated values gives the k largest. Without the bias there is no balancing; without the minus sign you pick the k worst experts.',
      },
      '    s = 1 / (1 + np.exp(-np.take_along_axis(scores, top, axis=1)))',
      {
        options: ['    gates = s / s.sum(axis=1, keepdims=True)', '    gates = s / s.sum()', '    gates = s + bias[top]'],
        answer: 0,
        explain: 'NORMALIZED_SIGMOID: divide each token’s selected sigmoids by their own sum (per row). The bias must not enter the gates.',
      },
      '    return top, gates',
      '',
      'def update_bias(bias, top, E, gamma=0.01):',
      '    load = np.bincount(top.ravel(), minlength=E)',
      {
        options: [
          '    return bias + gamma * np.sign(load.mean() - load)',
          '    return bias + gamma * np.sign(load - load.mean())',
          '    return bias - gamma * load',
        ],
        answer: 0,
        explain: 'Underloaded experts (load below the mean) get a higher bias, overloaded ones a lower bias. The reversed sign would make imbalance worse.',
      },
    ],
    harness: `rng = np.random.default_rng(0)
E, k, N = 16, 2, 4096
X = rng.normal(size=(N, 8)); W = rng.normal(0, 0.5, (8, E))
scores = X @ W + np.linspace(1.5, -1.5, E)
bias = np.zeros(E)
top0, g0 = route(scores, bias, k)
assert np.allclose(g0.sum(axis=1), 1.0), "gates must sum to 1 per token"
for _ in range(300):
    top, _ = route(scores, bias, k)
    bias = update_bias(bias, top, E)
before = np.bincount(top0.ravel(), minlength=E).max() / (N * k / E)
after = np.bincount(route(scores, bias, k)[0].ravel(), minlength=E).max() / (N * k / E)
print(f"busiest expert vs balanced load: {before:.2f}x before, {after:.2f}x after")
assert after < 1.3 < before
print('all tests passed')`,
  },
];

export default quiz;
