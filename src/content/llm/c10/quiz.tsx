import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt:
      'MXFP4 stores blocks of 32 FP4 (E2M1) elements that share one 8-bit E8M0 scale. How many bits per weight is that, including the scale?',
    options: ['4.25', '4.0', '4.5', '5.0'],
    answer: 0,
    explain:
      '$(32 \\cdot 4 + 8) / 32 = 136/32 = 4.25$. NVFP4 uses blocks of 16 with an 8-bit E4M3 scale: $(16 \\cdot 4 + 8)/16 = 4.5$. Smaller blocks fit outliers better (each outlier only spoils its own block) but cost more metadata per weight.',
  },
  {
    type: 'mcq',
    prompt:
      'A 70B dense model is quantized to `Q4_K_M` at about 4.8 bits per weight on average. Roughly how much memory do the **weights** take?',
    options: ['≈ 42 GB', '≈ 35 GB', '≈ 70 GB', '≈ 140 GB'],
    answer: 0,
    explain:
      '$70 \\times 10^9 \\times 4.8 / 8 \\approx 42 \\times 10^9$ bytes. 35 GB would be a pure 4.0 bits with no scales; 70 GB is 8-bit and 140 GB is BF16. Budget KV cache and runtime overhead on top.',
  },
  {
    type: 'mcq',
    prompt:
      'A Llama-3-8B-shaped model has 32 layers, 8 KV heads of size 128, and an FP16 KV cache. How much memory does the cache need for **one** sequence of 32,768 tokens?',
    options: ['4 GiB', '512 MiB', '16 GiB', '128 MiB'],
    answer: 0,
    explain:
      'Per token: $2\\,(K,V) \\times 32 \\times 8 \\times 128 \\times 2$ bytes $= 131{,}072$ bytes $= 128$ KiB. Times 32,768 tokens $= 4$ GiB — almost as much as the 4-bit weights themselves. Long context is a memory cost; an 8-bit cache halves it.',
  },
  {
    type: 'mcq',
    prompt:
      'A 14B dense model at 4.5 bits/weight runs on a machine with 400 GB/s of memory bandwidth. What is the rough **upper bound** on decode speed at batch size 1 (ignoring the KV cache)?',
    options: ['≈ 50 tok/s', '≈ 14 tok/s', '≈ 200 tok/s', '≈ 400 tok/s'],
    answer: 0,
    explain:
      'Each generated token must stream every active weight once: $14 \\times 10^9 \\times 4.5/8 \\approx 7.9$ GB. $400 / 7.9 \\approx 51$ tok/s. Real runtimes reach maybe 60–80% of that, and a long KV cache adds more bytes per token.',
  },
  {
    type: 'mcq',
    prompt:
      'A MoE layer has 512 routed experts and routes each token to the top 10, plus one always-on shared expert. If the routed experts hold 155B parameters in total, about how many **routed-expert** parameters are active per token?',
    options: ['≈ 3B', '≈ 15.5B', '≈ 0.3B', '≈ 155B'],
    answer: 0,
    explain:
      '$155\\text{B} \\times 10/512 \\approx 3.0$B. Add the backbone (attention, shared expert, norms, head) to get the full active count. That small active set is why a 160B MoE can decode at ~20 tok/s on a 273 GB/s box where a dense 160B model would manage ~3.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** true statements about running a large sparse MoE model locally.',
    options: [
      'You must hold **all** experts in memory, so footprint is set by total parameters',
      'Decode speed is set mostly by the bytes read per token, i.e. the **active** parameters',
      'A MoE needs less memory than a dense model with the same number of active parameters',
      'In a 4-bit-experts + BF16-backbone recipe, the small BF16 backbone can dominate the bytes read per token',
    ],
    answer: [0, 1, 3],
    explain:
      'Any token may pick any expert, so all of them must be resident — a MoE needs *more* memory than a dense model of equal active size, not less. But per token only the chosen experts are read. In the chapter’s 160B example the BF16 backbone is ~3% of parameters yet ~80% of bytes per token (8 GB vs 1.6 GB of MXFP4 experts).',
  },
  {
    type: 'mcq',
    prompt:
      'On a unified-memory desktop, a model generates at a decent 25 tok/s but takes a long time before the first token when you paste a 30,000-token document. Why?',
    options: [
      'Prefill processes many tokens per weight read, so it is **compute**-bound, and these boxes have modest FLOPS',
      'Prefill is bandwidth-bound and reads the weights once per prompt token',
      'The KV cache is recomputed for every generated token',
      'Quantized weights cannot be used during prefill',
    ],
    answer: 0,
    explain:
      'Prefill costs ≈ $2 N_{\\text{active}}$ FLOPs per prompt token but reuses each loaded weight across the whole batch of prompt tokens, so FLOPS are the limit. Decode reads all active weights for one token, so bandwidth is the limit. Hence: good tok/s, slow time-to-first-token.',
  },
  {
    type: 'mcq',
    prompt:
      'A LoRA adapter of rank $r = 8$ is added to a `gate_proj` matrix mapping $4096 \\to 14{,}336$. How many trainable parameters does it add?',
    options: ['147,456', '58,720,256', '114,688', '32,768'],
    answer: 0,
    explain:
      '$A$ is $8 \\times 4096$ and $B$ is $14{,}336 \\times 8$, so $r(d_{in} + d_{out}) = 8 \\times 18{,}432 = 147{,}456$ — about 0.25% of the $4096 \\times 14{,}336 = 58.7$M weights of the full matrix. $B$ starts at zero, so training begins exactly at the base model.',
  },
  {
    type: 'mcq',
    prompt: 'Which description of QLoRA is correct?',
    options: [
      'The frozen base is stored in 4-bit NF4 and dequantized on the fly; only the BF16 LoRA adapters get gradients and optimizer state',
      'Both the base weights and the adapters are trained in 4 bits',
      'The adapters are stored in 4 bits while the base stays in BF16',
      'The base is quantized after fine-tuning to make inference faster',
    ],
    answer: 0,
    explain:
      'Gradients flow *through* the dequantized base to the adapters, but the base itself never updates. Double quantization shrinks scale overhead from 0.5 to ≈ 0.127 bits/weight. The cost is speed: dequantizing every matmul makes training slower than 16-bit LoRA.',
  },
  {
    type: 'code',
    prompt:
      'Complete a back-of-the-envelope decode-speed ceiling: given active parameters (in billions), bits per weight and memory bandwidth (GB/s), return the maximum tokens per second.',
    lang: 'python',
    lines: [
      'def decode_ceiling(active_b, bits_per_weight, bw_gbs):',
      {
        options: [
          '    gb_per_token = active_b * bits_per_weight / 8',
          '    gb_per_token = active_b * bits_per_weight',
          '    gb_per_token = active_b / bits_per_weight / 8',
        ],
        answer: 0,
        explain:
          'Billions of params × bits ÷ 8 gives billions of bytes, i.e. GB. Forgetting the ÷8 confuses bits with bytes and makes everything 8× slower.',
      },
      {
        options: [
          '    return bw_gbs / gb_per_token',
          '    return gb_per_token / bw_gbs',
          '    return bw_gbs * gb_per_token',
        ],
        answer: 0,
        explain:
          'Each token needs one full pass over the active weights, so tokens/s = (GB/s) ÷ (GB per token). Option 2 is seconds per token.',
      },
    ],
    explain:
      'Decode at batch 1 is memory-bandwidth-bound: tok/s ≲ bandwidth / bytes read per token. Real systems hit roughly 60–80% of this ceiling.',
    harness: `import math
assert math.isclose(decode_ceiling(8, 16, 1000), 62.5)
assert math.isclose(decode_ceiling(14, 4.5, 400), 400 / 7.875)
assert 25 < decode_ceiling(4.8, 16, 273) < 30
print('all tests passed')`,
  },
];

export default quiz;
