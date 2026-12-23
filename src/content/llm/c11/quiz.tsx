import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A RAG system gives a wrong answer. The retrieved chunks do not contain the relevant document. Which metric tells you this is a retrieval problem?',
    options: ['recall@k of the retriever', 'perplexity of the generator', 'faithfulness of the answer', 'the model’s context length'],
    answer: 0,
    explain: 'Recall@k measures whether the gold chunk is among the top $k$ retrieved. If it is not, no generator can answer from it; faithfulness only checks that the answer matches what was retrieved.',
  },
  {
    type: 'mcq',
    prompt: 'Why should stable content (system prompt, tool definitions) come first and varying content last in a prompt?',
    options: [
      'Prefix caching can reuse the KV cache of an identical prefix; any change invalidates everything after it',
      'Models ignore the end of the prompt',
      'Tokenizers merge the first tokens more efficiently',
      'It reduces the number of output tokens',
    ],
    answer: 0,
    explain: 'With causal attention, the keys and values of each token depend on all earlier tokens. An identical prefix gives identical KV entries that a server can share; a change at position $i$ forces recomputation from $i$ on.',
  },
  {
    type: 'mcq',
    prompt: 'A text-embedding model is trained with a contrastive loss over a batch of passages. What is that loss, in terms you met earlier in the course?',
    options: [
      'Cross-entropy over “which passage in the batch matches this query”, with cosine similarities as logits divided by a temperature',
      'Mean squared error between query and passage vectors',
      'Next-token cross-entropy on the passages',
      'A reward model loss from RLHF',
    ],
    answer: 0,
    explain: 'InfoNCE is a softmax over similarity scores followed by cross-entropy against the correct passage — the same loss as next-token prediction, over passages instead of tokens.',
  },
  {
    type: 'mcq',
    prompt: 'How does a chat model “call a tool”?',
    options: [
      'It generates a special tool-call token followed by JSON arguments and stops; the runtime executes the function and appends the result as a tool message',
      'It executes Python inside its forward pass',
      'The server inspects attention weights to decide which tool to run',
      'Tools are separate neural network layers activated by the router',
    ],
    answer: 0,
    explain: 'The model only proposes calls as text (often constrained to the JSON Schema). Execution, permissions and sandboxing live in the harness code around it.',
  },
  {
    type: 'mcq',
    prompt: 'Each step of an agent succeeds with probability 0.98 and any failure ruins the run. Roughly what fraction of 50-step runs succeed?',
    options: ['About 36%', 'About 98%', 'About 90%', 'About 2%'],
    answer: 0,
    explain: '$0.98^{50} \\approx 0.364$. Small per-step error rates compound over long runs, which is why error recovery (feeding errors back, retrying) matters so much in agents.',
  },
  {
    type: 'mcq',
    prompt: 'An agent benchmark is run in a harness without context compaction, and one model runs out of context in 41% of its attempts, each counted as a failure. What is the correct conclusion?',
    options: [
      'Its score is a lower bound for what it might achieve with a compacting harness; how many of those tasks it would solve is unknown',
      'The model would have failed those tasks anyway',
      'The model has a bug in its attention layers',
      'The benchmark score is unaffected by the harness',
    ],
    answer: 0,
    explain: 'Running out of context is a property of model + harness + task. The score measures this combination; it says nothing about how many of those runs would have succeeded with compaction.',
  },
  {
    type: 'mcq',
    prompt: 'A model scores 42% on a 200-question benchmark. What is the approximate 95% interval from question sampling alone?',
    options: ['±7 points', '±0.5 points', '±2 points', '±20 points'],
    answer: 0,
    explain: '$\\mathrm{SE} = \\sqrt{0.42 \\cdot 0.58 / 200} \\approx 3.5$ points, and $1.96 \\times 3.5 \\approx 6.8$. Run-to-run sampling noise comes on top.',
  },
  {
    type: 'mcq',
    prompt: 'A model solves 2 of 10 samples on a problem. What is the unbiased pass@5 estimate?',
    options: ['$1 - \\binom{8}{5}/\\binom{10}{5} \\approx 0.78$', '$0.2$', '$5 \\times 0.2 = 1.0$', '$1 - 0.8^5 \\approx 0.67$'],
    answer: 0,
    explain: '$\\binom{8}{5} = 56$, $\\binom{10}{5} = 252$, so pass@5 $= 1 - 56/252 \\approx 0.778$: the probability that a random subset of 5 of the 10 samples contains at least one passing one. $1 - 0.8^5$ is the with-replacement approximation.',
  },
  {
    type: 'mcq',
    prompt: 'Between two comparisons of the same pair of models, both the harness and the set of benchmarks changed, and the gap grew from 0.3 to 6 points. What can you attribute the larger gap to?',
    options: [
      'Neither factor alone — the two changes are confounded',
      'Entirely to the harnesses',
      'Entirely to the new benchmarks',
      'To contamination',
    ],
    answer: 0,
    explain: 'To attribute a difference to one variable you must hold the others fixed. This is exactly the caveat in Raschka’s notes about AA’s Coding Agent Index.',
  },
  {
    type: 'mcq',
    prompt: 'Mistral 5 Nano’s attention layers: 8 sparse-MQA layers, one K and one V head of 256 dims and one 128-dim indexer key per position and layer, FP16. How large is this cache at 1,048,576 tokens?',
    options: ['10 GiB', '160 GiB', '1.25 GiB', '80 GiB'],
    answer: 0,
    explain: '$8 \\times (256 + 256 + 128) \\times 2$ bytes $= 10{,}240$ bytes per token, times $2^{20}$ tokens $= 10$ GiB. The 32 Gated DeltaProduct layers add only a fixed ~24 MiB state.',
  },
  {
    type: 'mcq',
    prompt: 'Which statements about the Mistral 5 architecture are correct? (select all that apply)',
    options: [
      'Flash counts 52 + 36 + 4 = 92 sublayers: 52 token mixers, 36 MoE FFNs and 4 dense FFNs',
      'Gated DeltaProduct applies three delta-rule updates per token to a fixed-size state and reads it once',
      'In Shortcut Latent MoE, the routed experts read the stream before attention, so only the shared expert waits for attention',
      'Sparse attention lets the model discard the keys and values of unselected positions',
    ],
    answer: [0, 1, 2],
    explain: 'Unselected keys and values must stay in the cache because the next token’s indexer may pick them. The other three statements summarise the notes.',
  },
  {
    type: 'mcq',
    prompt: 'Nano (≈ 6.7 B active, BF16 backbone + MXFP4 experts) decodes at ~22 tok/s on a DGX Spark; 4-bit Qwen4-35B-A3B decodes at ~55 tok/s on the same machine. What best explains the difference?',
    options: [
      'Decoding is memory-bandwidth bound, and Qwen4 reads far fewer bytes per token',
      'Qwen4 has a longer context window',
      'Nano uses speculative decoding and Qwen4 does not',
      'Nano’s indexer must sort 1M positions per token',
    ],
    answer: 0,
    explain: 'Tokens/s ≈ bandwidth ÷ bytes read per token. Nano reads about 11 GB per token (mostly its BF16 backbone); Qwen4’s ~3 B active 4-bit parameters are a few GB. Both runs used no speculative decoding and an 8k window.',
  },
  {
    type: 'code',
    prompt: 'Complete a tiny dense retriever: embeddings are unit-normalised, so cosine similarity is a dot product. Return the ids of the top-$k$ chunks.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def retrieve(E, q, ids, k=2):',
      '    # E: (n_chunks, dim) with unit rows; q: (dim,) query vector',
      '    q = q / np.linalg.norm(q)',
      {
        options: ['    scores = E @ q', '    scores = E.T @ q', '    scores = np.linalg.norm(E - q)'],
        answer: 0,
        explain: 'Each row of $E$ is a chunk vector; one matrix–vector product gives all cosine similarities at once. `E.T @ q` has the wrong shape, and a single norm is not a per-chunk score.',
      },
      {
        options: ['    order = np.argsort(-scores)[:k]', '    order = np.argsort(scores)[:k]', '    order = np.argmax(scores)'],
        answer: 0,
        explain: 'Sorting the negated scores puts the most similar chunks first. Ascending order would return the least relevant chunks; `argmax` returns only one.',
      },
      '    return [ids[i] for i in order]',
    ],
    harness: `E = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
assert retrieve(E, np.array([1.0, 0.2]), ["a", "b", "c"]) == ["a", "c"]
assert retrieve(E, np.array([0.0, 3.0]), ["a", "b", "c"], k=1) == ["b"]
print('all tests passed')`,
  },
];

export default quiz;
