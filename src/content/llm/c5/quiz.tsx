import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Which ordering of a pretraining data pipeline is the most sensible?',
    options: [
      'URL filter → text extraction → language ID → heuristic rules → deduplication → classifier quality filter → decontamination',
      'Classifier quality filter → text extraction → URL filter → deduplication',
      'Deduplication of raw HTML → language ID → URL filter → extraction',
      'Decontamination → classifier quality filter → URL filter → language ID',
    ],
    answer: 0,
    explain:
      'Cheap filters run first so that expensive steps (MinHash over billions of documents, neural quality classifiers) only see text that survived them. Decontamination happens at the end, on the final corpus.',
  },
  {
    type: 'mcq',
    prompt: 'Two documents share 30 shingles and have 120 distinct shingles in total. A 128-hash MinHash signature is computed for each. About how many signature slots do you expect to match?',
    options: ['32', '30', '64', '120'],
    answer: 0,
    explain: 'Jaccard $= 30/120 = 0.25$, and each slot matches with probability $J$: $0.25 \\times 128 = 32$.',
  },
  {
    type: 'mcq',
    prompt: 'FineWeb-Edu kept only ~10% of FineWeb, yet small models trained on it scored better on knowledge and reasoning benchmarks. What does this illustrate?',
    options: [
      'Data quality can matter more than data quantity: a learned quality filter removed text that wasted capacity',
      'Smaller datasets always train better models',
      'Deduplication is unnecessary once a classifier is used',
      'Benchmarks are contaminated by educational text',
    ],
    answer: 0,
    explain: 'At a fixed training budget, tokens from clear, educational pages teach more per FLOP than average web text. It does not mean less data is always better — quality and quantity trade off.',
  },
  {
    type: 'mcq',
    prompt: 'A mixture-of-experts model has 300 B total and 20 B active parameters and is trained on 20 T tokens. Approximately how much training compute does it use?',
    options: ['$2.4 \\times 10^{24}$ FLOPs', '$3.6 \\times 10^{25}$ FLOPs', '$8 \\times 10^{23}$ FLOPs', '$1.2 \\times 10^{25}$ FLOPs'],
    answer: 0,
    explain: 'Compute follows the active parameters: $6 \\times 20\\times10^9 \\times 20\\times10^{12} = 2.4\\times10^{24}$. Using all 300 B would give the (wrong) $3.6\\times10^{25}$.',
  },
  {
    type: 'mcq',
    prompt: 'According to the Chinchilla analysis, roughly how many training tokens does a compute-optimal 10 B-parameter model need?',
    options: ['≈ 200 B', '≈ 20 B', '≈ 2 T', '≈ 15 T'],
    answer: 0,
    explain: 'About 20 tokens per parameter: $20 \\times 10$ B = 200 B tokens. Training on 2 T or 15 T tokens would be deliberate overtraining for cheaper inference.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** true statements about scaling laws.',
    options: [
      'Loss falls approximately as a power law in model size, data and compute, towards an irreducible floor',
      'They are fitted on many small runs and extrapolated to the large run',
      'They precisely predict when a specific benchmark skill will appear',
      'Their constants depend on the dataset and tokenizer',
    ],
    answer: [0, 1, 3],
    explain: 'Loss is predictable; individual downstream capabilities much less so (“emergence” partly reflects all-or-nothing metrics). Better data shifts the whole curve, so constants do not transfer between corpora.',
  },
  {
    type: 'mcq',
    prompt: 'Which format would you choose for **gradients** in an FP8 training recipe, and why?',
    options: [
      'E5M2, because gradients span a wide range of magnitudes and need exponent bits more than mantissa bits',
      'E4M3, because gradients need maximum precision',
      'FP4 E2M1, because gradients are small',
      'No format: gradients cannot be stored in 8 bits',
    ],
    answer: 0,
    explain: 'The classic FP8 recipe uses E4M3 (more precision, max 448) for forward activations and weights and E5M2 (more range, max 57,344) for gradients, each with scale factors.',
  },
  {
    type: 'mcq',
    prompt: 'Why does mixed-precision Adam training need about 16 bytes per parameter even though the matmuls run in BF16?',
    options: [
      'BF16 weights (2) + BF16 gradients (2) + FP32 master weights (4) + FP32 Adam $m$ and $v$ (4 + 4)',
      'Every parameter is stored in FP64',
      'Activations take exactly 12 bytes per parameter',
      'Each GPU stores four copies of the BF16 weights',
    ],
    answer: 0,
    explain: 'The optimizer state is kept in FP32 for accurate updates; mixed precision saves compute time and activation memory, not model-state memory.',
  },
  {
    type: 'mcq',
    prompt: 'Why is tensor parallelism usually confined to the 8 GPUs of a single server, while data parallelism spans the whole cluster?',
    options: [
      'Tensor parallelism all-reduces activations at every layer on the critical path and needs NVLink bandwidth; data parallelism communicates once per step and can overlap with the backward pass',
      'Tensor parallelism only works with exactly 8 GPUs',
      'Data parallelism needs no communication at all',
      'Inter-node networks cannot carry floating-point data',
    ],
    answer: 0,
    explain: 'NVLink gives ~900 GB/s per GPU inside a node versus ~50 GB/s across the network. Frequent, blocking TP traffic would stall on the slower links.',
  },
  {
    type: 'mcq',
    prompt: 'A run uses TP = 8, PP = 8 and DP = 64. How many GPUs does it need, and how many full copies of the model’s weights are spread across them (without ZeRO-3)?',
    options: ['4,096 GPUs, 64 copies', '4,096 GPUs, 8 copies', '80 GPUs, 64 copies', '512 GPUs, 1 copy'],
    answer: 0,
    explain:
      'Degrees multiply: $8 \\times 8 \\times 64 = 4{,}096$. Each data-parallel replica is one complete model split over $8 \\times 8 = 64$ GPUs, and there are 64 such replicas.',
  },
  {
    type: 'code',
    prompt: 'Complete three back-of-the-envelope helpers used to plan a training run.',
    lang: 'python',
    lines: [
      'def train_flops(n_params, n_tokens):',
      {
        options: ['    return 6 * n_params * n_tokens', '    return 2 * n_params * n_tokens', '    return 6 * n_params + n_tokens'],
        answer: 0,
        explain: 'Forward ≈ 2 FLOPs per parameter per token, backward ≈ 4: $C \\approx 6ND$. $2ND$ is forward only.',
      },
      '',
      'def train_days(flops, n_gpus, peak_flops, mfu):',
      {
        options: [
          '    seconds = flops / (n_gpus * peak_flops * mfu)',
          '    seconds = flops * mfu / (n_gpus * peak_flops)',
          '    seconds = flops / (peak_flops * mfu)',
        ],
        answer: 0,
        explain: 'The cluster sustains $n \\times \\text{peak} \\times \\text{MFU}$ FLOP/s. Multiplying by MFU (option 2) would make a less efficient run faster.',
      },
      '    return seconds / 86_400',
      '',
      'def bubble(stages, micro_batches):',
      {
        options: [
          '    return (stages - 1) / (micro_batches + stages - 1)',
          '    return stages / micro_batches',
          '    return (stages - 1) / micro_batches',
        ],
        answer: 0,
        explain: 'The pipeline is fully busy only after it fills ($p-1$ slots) and before it drains; idle fraction $(p-1)/(m+p-1)$.',
      },
    ],
    harness: `C = train_flops(70e9, 1.4e12)
assert abs(C - 5.88e23) / 5.88e23 < 1e-9
assert abs(train_days(1e24, 2048, 1e15, 0.4) - 14.13) < 0.01
assert abs(bubble(4, 4) - 3 / 7) < 1e-12 and bubble(1, 8) == 0
print(f"Chinchilla: {C:.2e} FLOPs = {train_days(C, 1024, 989e12, 0.4):.1f} days on 1,024 H100s")
print('all tests passed')`,
  },
];

export default quiz;
