import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Why do LLMs use sub-word tokens rather than whole words or single bytes?',
    options: [
      'Sub-words keep sequences short like words while never hitting an unknown input, like bytes',
      'Sub-words make the vocabulary smaller than the byte alphabet',
      'Whole words cannot be embedded as vectors',
      'Bytes cannot represent non-English text',
    ],
    answer: 0,
    explain:
      'Bytes give long sequences (slow, short effective context); words give huge vocabularies and `<unk>` tokens. Byte-level BPE gets ~4 characters per token and can still spell anything from bytes.',
  },
  {
    type: 'mcq',
    prompt: 'In a BPE training corpus the current symbol pair counts are `e s`: 9, `l o`: 7, `w e`: 8. Which merge is recorded next?',
    options: ['`e` + `s` → `es`', '`w` + `e` → `we`', '`l` + `o` → `lo`', 'All three at once'],
    answer: 0,
    explain: 'BPE merges exactly one pair per step: the most frequent one (9). Counts are then recomputed, because the merge changes the neighbouring pairs.',
  },
  {
    type: 'mcq',
    prompt: 'When *encoding* new text with a trained BPE tokenizer, in what order are merges applied?',
    options: [
      'By priority: the merge learned earliest among the pairs present is applied first, repeatedly',
      'By frequency of the pair in the new text',
      'Longest possible token first, scanning left to right',
      'In random order; the result is the same',
    ],
    answer: 0,
    explain:
      'Encoding replays the training procedure: merges have ranks, and the lowest-rank pair present is always merged next. Different orders could produce different segmentations.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** statements that are true for a modern byte-level tokenizer with a ~128k vocabulary.',
    options: [
      '`" the"` (with a leading space) and `"the"` are usually different tokens',
      'An emoji may be split into several byte-level tokens',
      'The same Hindi sentence typically costs more tokens than its English translation',
      'Numbers are always a single token, however long',
    ],
    answer: [0, 1, 2],
    explain:
      'Words carry their leading space, rare multi-byte characters fall back to bytes, and English-heavy training data gives English the most merges. Modern pre-tokenizers deliberately cap digit runs (e.g. at 3 digits).',
  },
  {
    type: 'mcq',
    prompt: 'What is the embedding of token id $i$, written as a matrix operation?',
    options: [
      '$e_i^\\top E$ — a one-hot vector times the $V \\times d$ embedding matrix, i.e. row $i$',
      '$E e_i$ with $E$ of shape $d \\times d$',
      '$\\text{softmax}(E)_i$',
      '$i \\cdot E$, scaling the matrix by the id',
    ],
    answer: 0,
    explain: 'One-hot times matrix selects a row; implementations do the lookup directly. It is a normal trainable linear layer.',
  },
  {
    type: 'mcq',
    prompt: 'A model has $V = 256{,}000$ and $d = 2{,}304$ with tied embeddings. How many parameters are in its vocabulary matrices?',
    options: ['≈ 590 M', '≈ 1.18 B', '≈ 59 M', '≈ 2.3 B'],
    answer: 0,
    explain: '$256{,}000 \\times 2{,}304 \\approx 5.9 \\times 10^8$. Tied means input and output share it, so it is counted once (untied would be ≈ 1.18 B).',
  },
  {
    type: 'mcq',
    prompt: 'Doubling the length of the final hidden state $h$ (same direction) before the unembedding does what to the next-token distribution?',
    options: [
      'Makes it sharper (like lowering the temperature) without changing the ranking',
      'Makes it flatter',
      'Changes which token is most likely',
      'Nothing — softmax is scale-invariant',
    ],
    answer: 0,
    explain: 'All logits $h \\cdot u_j$ double, which equals softmax at temperature ½. Softmax is invariant to *adding* a constant, not to multiplying.',
  },
  {
    type: 'mcq',
    prompt: 'A freshly initialised model with Llama 3’s 128,256-token vocabulary predicts nearly uniform distributions. What loss should the first training steps show?',
    options: ['≈ 11.8 nats', '≈ 0.69 nats', '≈ 1.0 nats', '≈ 128,256'],
    answer: 0,
    explain: '$-\\ln(1/V) = \\ln 128{,}256 \\approx 11.76$ nats, i.e. a perplexity equal to the vocabulary size. A loss far above this at step 0 signals a bug (e.g. badly scaled logits).',
  },
  {
    type: 'mcq',
    prompt: 'Over four tokens a model gives the correct tokens probabilities 0.5, 0.5, 0.25 and 0.125. What is the perplexity?',
    options: ['$2^{7/4} \\approx 3.4$', '$2.5$', '$4$', '$\\approx 0.34$'],
    answer: 0,
    explain:
      'In bits the losses are 1, 1, 2, 3 → mean 7/4 bits, so perplexity $= 2^{7/4} \\approx 3.36$ (same as $e^{\\text{mean loss in nats}}$). Perplexity is the inverse geometric mean of the probabilities.',
  },
  {
    type: 'mcq',
    prompt: 'Why is the *same* sequence used for both input and target during pretraining, without leaking the answer?',
    options: [
      'Targets are shifted by one and the causal mask stops each position from seeing later tokens',
      'The targets are randomly masked like in BERT',
      'The model only predicts the last token of each sequence',
      'Gradients are not computed for positions that could see the target',
    ],
    answer: 0,
    explain: 'Position $t$ predicts token $t+1$ and attention may only look at positions $\\le t$, so every position is an honest prediction — all trained in parallel.',
  },
  {
    type: 'mcq',
    prompt: 'For softmax + cross-entropy, the gradient with respect to the logits is $p - \\text{onehot}(y)$. If the model gave the correct token $p_y = 0.9$, what is the gradient on the correct logit?',
    options: ['$-0.1$', '$-0.9$', '$0.9$', '$0$'],
    answer: 0,
    explain: '$p_y - 1 = -0.1$: a small push upward (gradient descent subtracts it). Confident correct predictions produce little gradient; confident mistakes produce a lot.',
  },
  {
    type: 'code',
    prompt: 'Complete the next-token loss: shift the targets and compute mean cross-entropy and perplexity from raw logits.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def lm_loss(logits, tokens):',
      '    """logits: (T, V) produced from tokens[:-1]; tokens: (T+1,) ids."""',
      {
        options: ['    targets = tokens[1:]', '    targets = tokens[:-1]', '    targets = tokens'],
        answer: 0,
        explain: 'Position $t$ predicts the token after it, so targets are the sequence shifted left by one.',
      },
      '    z = logits - logits.max(axis=1, keepdims=True)',
      {
        options: [
          '    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))',
          '    logp = np.log(z / z.sum(axis=1, keepdims=True))',
          '    logp = np.exp(z) / np.exp(z).sum()',
        ],
        answer: 0,
        explain: 'Stable log-softmax: subtract the log of the normaliser. The second option is not a softmax at all; the third is a probability (not log) normalised over the whole matrix.',
      },
      {
        options: [
          '    loss = -logp[np.arange(len(targets)), targets].mean()',
          '    loss = -logp.mean()',
          '    loss = logp[np.arange(len(targets)), targets].sum()',
        ],
        answer: 0,
        explain: 'Pick the log-probability of the correct token at every position, negate, and average.',
      },
      '    return loss, np.exp(loss)',
    ],
    explain:
      'This is exactly what `F.cross_entropy` does for a language model: shift targets by one, stable log-softmax, gather the correct entries, average. A uniform model scores $\\ln V$ and perplexity $V$.',
    harness: `V = 5
tokens = np.array([0, 3, 1, 4])
uniform = np.zeros((3, V))
loss, ppl = lm_loss(uniform, tokens)
assert np.isclose(loss, np.log(V)) and np.isclose(ppl, V), (loss, ppl)
sharp = np.full((3, V), -20.0); sharp[[0, 1, 2], [3, 1, 4]] = 20.0
loss2, ppl2 = lm_loss(sharp, tokens)
assert loss2 < 1e-6 and np.isclose(ppl2, 1.0)
print('all tests passed: uniform loss = ln V =', round(loss, 4))`,
  },
];

export default quiz;
