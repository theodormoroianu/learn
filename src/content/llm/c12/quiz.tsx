import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt:
      'Random unit vectors in $\\mathbb{R}^d$ have pairwise dot products of typical size $1/\\sqrt d$. For a residual stream of width $d = 1024$, roughly how big is the interference between two random feature directions?',
    options: ['≈ 0.031', '≈ 0.001', '≈ 0.25', '≈ 0.5'],
    answer: 0,
    explain:
      '$1/\\sqrt{1024} = 1/32 \\approx 0.031$. That small overlap is why a stream can hold far more nearly-orthogonal feature directions than it has dimensions (superposition). The interference only becomes a problem when many features are active at once: it grows like $\\sqrt{k/d}$ for $k$ active features, so sparsity is what pays for superposition.',
  },
  {
    type: 'mcq',
    prompt:
      'You train a TopK sparse autoencoder on a $d = 4096$ residual stream with a 16× dictionary ($m = 65{,}536$ latents) and $k = 64$. Ignoring biases, about how many parameters do the encoder and decoder have together, and what fraction of latents fire on each token?',
    options: [
      '≈ 0.54B parameters; ≈ 0.1% of latents active',
      '≈ 0.27B parameters; ≈ 1.6% of latents active',
      '≈ 34M parameters; ≈ 0.1% of latents active',
      '≈ 4.4B parameters; ≈ 64% of latents active',
    ],
    answer: 0,
    explain:
      '$W_{\\text{enc}}$ is $65{,}536 \\times 4096$ and $W_{\\text{dec}}$ is $4096 \\times 65{,}536$: $2 \\times 268$M $\\approx 537$M parameters, for just one layer’s SAE. TopK keeps $64 / 65{,}536 \\approx 0.098\\%$ of latents per token. The huge, overcomplete dictionary plus extreme sparsity is exactly what lets it un-mix features stored in superposition.',
  },
  {
    type: 'mcq',
    prompt: 'What does the **logit lens** do?',
    options: [
      'Applies the model’s final norm and unembedding $W_U$ to an intermediate residual stream, to read off what the model “would predict now” — no training needed',
      'Trains a small classifier on each layer to detect a chosen property such as truthfulness',
      'Replaces one activation with its value from another prompt and measures the change in output',
      'Learns an overcomplete sparse dictionary of residual-stream directions',
    ],
    answer: 0,
    explain:
      'Option 2 is a linear probe, option 3 activation patching, option 4 a sparse autoencoder. The logit lens shows the prediction being refined layer by layer, consistent with the residual stream as a running guess. It is noisy in early layers because they don’t share the final layer’s basis; the tuned lens fixes that by training one affine map per layer.',
  },
  {
    type: 'mcq',
    prompt:
      'Activation patching: the logit difference $\\text{logit(Paris)} - \\text{logit(Rome)}$ is $4.0$ on the clean prompt and $-2.0$ on the corrupted one. Patching one attention head’s clean output into the corrupted run gives $1.0$. What is the normalised patching score?',
    options: ['0.5', '0.25', '0.33', '1.0'],
    answer: 0,
    explain:
      'Score $= (1.0 - (-2.0)) / (4.0 - (-2.0)) = 3/6 = 0.5$: that one head restores half of the clean behaviour. Unlike a probe, which only shows information is *present*, patching is an intervention, so it gives evidence that the component is *causally used*.',
  },
  {
    type: 'mcq',
    prompt:
      'A Qwen2-VL-style model reads an $896 \\times 896$ image with $14 \\times 14$ patches, then merges each $2 \\times 2$ block of patch features into one LLM token. How many image tokens does the LLM see?',
    options: ['1,024', '4,096', '256', '3,136'],
    answer: 0,
    explain:
      '$896 / 14 = 64$, so the encoder sees a $64 \\times 64 = 4{,}096$-patch grid. The $2 \\times 2$ merge divides that by 4: $1{,}024$ LLM tokens — still about two pages of text in KV cache and attention cost. Without merging it would be 4,096; 3,136 would be the count at 16 px patches without merging.',
  },
  {
    type: 'mcq',
    prompt:
      'A Moshi-style voice model outputs speech with the Mimi codec: 12.5 frames per second, 8 RVQ codebooks per frame. How many audio codes make up a 2-minute spoken answer?',
    options: ['12,000 (1,500 frames × 8)', '1,500', '96,000', '6,000 (3,000 frames × 2)'],
    answer: 0,
    explain:
      '$120\\,\\text{s} \\times 12.5 = 1{,}500$ frames, $\\times 8$ codebooks $= 12{,}000$ codes (100 per second, ≈ 1.1 kbit/s). The LM usually predicts the first, coarse codebook per step and a small depth model fills in the finer residual codebooks, so the main transformer still takes only 1,500 steps.',
  },
  {
    type: 'mcq',
    prompt:
      'A video model samples a 10-minute clip at 1 frame per second and spends 256 tokens per frame. Compared with naively encoding every frame at 24 fps and 196 tokens per frame, how many tokens is that?',
    options: [
      '153,600 vs ≈ 2.8 million',
      '15,360 vs ≈ 282,000',
      '153,600 vs ≈ 282,000',
      '2,560 vs ≈ 47,000',
    ],
    answer: 0,
    explain:
      'Sparse sampling: $600 \\times 256 = 153{,}600$. Naive: $600 \\times 24 \\times 196 \\approx 2.82$M — the lesson’s ≈ 282k *per minute*, times ten. Sparse frame sampling, spatial pooling and temporal merging (tubelets) are what make long video fit even in million-token contexts.',
  },
  {
    type: 'mcq',
    prompt:
      'A teacher assigns $p = 0.2$ to some next token in a given context. If you only had one-hot samples of that context, about how many would you need to estimate $p$ to within ±0.02 (one standard error)?',
    options: ['≈ 400', '≈ 1,600', '≈ 20', '≈ 10'],
    answer: 0,
    explain:
      'Standard error is $\\sqrt{p(1-p)/n}$, so $n = p(1-p)/0.02^2 = 0.16 / 0.0004 = 400$ (for ±0.01 it would be 1,600). A single soft target hands the student that number — and every other token’s probability — at once, while most real contexts appear only once in a corpus. That is the core reason distillation is so data-efficient.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** true statements about distillation losses and recipes.',
    options: [
      'With a soft target, minimising $\\mathrm{KL}(p_T \\| q_S)$ gives the same gradients as minimising cross-entropy $H(p_T, q_S)$',
      'Hinton’s loss multiplies the soft term by $T^2$ because dividing logits by $T$ shrinks its gradients by about $1/T^2$',
      'On-policy distillation trains on the student’s own samples, which addresses exposure bias',
      'Raising the temperature very high makes soft targets more informative without limit',
      'Minitron-style pruning + distillation needed far fewer training tokens than training the smaller model from scratch',
    ],
    answer: [0, 1, 2, 4],
    explain:
      'KL = cross-entropy − teacher entropy, and the teacher entropy doesn’t depend on the student. The $T^2$ factor keeps the soft and hard terms balanced as $T$ changes. On-policy distillation (GKD, MiniLLM) lets the teacher grade the states the student actually reaches. Very high $T$ pushes everything towards uniform and erases the ranking again. Minitron reported up to 40× fewer tokens.',
  },
  {
    type: 'code',
    prompt:
      'Complete a temperature softmax and the forward KL used in logit distillation, $\\mathrm{KL}(p \\| q) = \\sum_i p_i \\log(p_i / q_i)$.',
    lang: 'python',
    lines: [
      'import math',
      'def softmax_T(z, T=1.0):',
      '    m = max(z)',
      {
        options: [
          '    e = [math.exp((v - m) / T) for v in z]',
          '    e = [math.exp((v - m) * T) for v in z]',
          '    e = [math.exp(v - m) / T for v in z]',
        ],
        answer: 0,
        explain:
          'Logits are *divided* by $T$ before the exponential, so $T > 1$ flattens the distribution. Dividing after exp only rescales everything, which normalisation then cancels.',
      },
      '    s = sum(e)',
      '    return [v / s for v in e]',
      'def kl(p, q):',
      {
        options: [
          '    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0)',
          '    return sum(qi * math.log(qi / pi) for pi, qi in zip(p, q) if qi > 0)',
          '    return sum(math.log(pi / qi) for pi, qi in zip(p, q))',
        ],
        answer: 0,
        explain:
          'Forward KL weights each log-ratio by the teacher probability $p_i$. Option 2 is the reverse KL $\\mathrm{KL}(q \\| p)$ (mode-seeking, used in on-policy distillation); option 3 forgets the weighting entirely.',
      },
    ],
    explain:
      'With the lesson’s teacher logits $(6, 4.5, 4, 3.5, 0)$, $T=1$ gives $p(\\text{mat}) \\approx 0.693$, $T=4$ gives $\\approx 0.328$, and the student $(0.5, 0.2, 0.15, 0.1, 0.05)$ is ≈ 0.104 nats away in KL.',
    harness: `import math
z = [6.0, 4.5, 4.0, 3.5, 0.0]
p = softmax_T(z)
assert math.isclose(sum(p), 1.0)
assert abs(p[0] - 0.693) < 1e-3
assert abs(softmax_T(z, 4)[0] - 0.328) < 1e-3
q = [0.5, 0.2, 0.15, 0.1, 0.05]
assert abs(kl(p, q) - 0.104) < 1e-3
assert abs(kl(p, p)) < 1e-12
print('all tests passed')`,
  },
];

export default quiz;
