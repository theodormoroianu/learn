import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';

export default function Lesson() {
  return (
    <>
      <p>
        A model is mostly a big pile of numbers. A 70-billion-parameter network stored the way it was trained, in
        BF16, is 140 GB — more than any single consumer GPU holds. Yet people run models like that on a gaming PC or a
        small desktop box. The trick is <strong>quantization</strong>: storing each weight in far fewer bits (8, 5, 4,
        sometimes less), with a small number of shared <strong>scales</strong> that recover the original magnitudes.
        This lesson builds it from scratch — the number formats, the arithmetic of a scale, why outliers are the enemy,
        and the formats you will see in model cards: GGUF <code>Q4_K_M</code>, GPTQ, AWQ and the
        <strong> MXFP4</strong> experts of the Mistral 5 notes.
      </p>

      <h2>Why quantize: memory and bandwidth</h2>
      <p>
        There are two separate wins, and the second one matters more than people expect.
      </p>
      <p>
        <strong>1. Fitting in memory.</strong> Weight memory is simply parameters × bytes per parameter:
      </p>
      <table>
        <thead>
          <tr>
            <th>format</th>
            <th>bits / weight</th>
            <th>8B model</th>
            <th>70B model</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>FP32</td>
            <td>32</td>
            <td>32 GB</td>
            <td>280 GB</td>
          </tr>
          <tr>
            <td>BF16 / FP16</td>
            <td>16</td>
            <td>16 GB</td>
            <td>140 GB</td>
          </tr>
          <tr>
            <td>INT8 / FP8 (Q8_0 ≈ 8.5)</td>
            <td>8–8.5</td>
            <td>8–8.5 GB</td>
            <td>70–74 GB</td>
          </tr>
          <tr>
            <td>4-bit with block scales (Q4_K_M, MXFP4)</td>
            <td>≈ 4.25–4.9</td>
            <td>≈ 4.3–4.9 GB</td>
            <td>≈ 37–43 GB</td>
          </tr>
        </tbody>
      </table>
      <p>
        <strong>2. Speed.</strong> Generating one token at batch size 1 means multiplying a single activation vector by
        every weight matrix — roughly 2 FLOPs per weight that is read. A GPU can do hundreds of FLOPs in the time it
        takes to fetch one byte from memory, so decoding is <em>memory-bandwidth bound</em> (chapter 6): the cores sit
        idle waiting for weights. Halving the bytes per weight roughly doubles tokens per second. A rough rule:
      </p>
      <MB>{'\\text{tokens/s} \\;\\lesssim\\; \\frac{\\text{memory bandwidth}}{\\text{bytes of weights read per token}}'}</MB>
      <p>
        An 8B model in BF16 on a 1 TB/s GPU: <M>{'1000 / 16 \\approx 62'}</M> tokens/s at best. In 4-bit (~4.6 GB):
        about 215 tokens/s. The weights are <em>dequantized on the fly</em> inside the matmul kernel — read 4-bit
        values, multiply by the scale in registers, accumulate in FP16/FP32 — so the extra arithmetic is nearly free
        and the bandwidth saving is real. Lesson 2 turns this into a full memory-and-speed calculator.
      </p>
      <Callout kind="info" title="Weights, activations, KV cache">
        “Quantizing a model” usually means <strong>weight-only</strong> quantization: weights stored in 4–8 bits,
        activations kept in BF16/FP16. Quantizing activations too (W8A8, FP8 training/inference) speeds up the{' '}
        <em>compute</em>-bound prefill phase on hardware with fast low-precision tensor cores. The KV cache can be
        quantized separately (often to FP8 or Q8) to fit longer contexts. They are three different knobs.
      </Callout>

      <h2>Number formats: a quick recap</h2>
      <p>
        A floating-point number is <M>{'(-1)^s \\times 1.m \\times 2^{e - \\text{bias}}'}</M>. Exponent bits buy{' '}
        <em>range</em> (how large and how small), mantissa bits buy <em>precision</em> (how many distinct values between
        two powers of two).
      </p>
      <table>
        <thead>
          <tr>
            <th>format</th>
            <th>sign / exp / mantissa</th>
            <th>max value</th>
            <th>relative step</th>
            <th>typical use</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>FP32</td>
            <td>1 / 8 / 23</td>
            <td>≈ 3.4 × 10³⁸</td>
            <td>≈ 10⁻⁷</td>
            <td>optimizer state, master weights</td>
          </tr>
          <tr>
            <td>BF16</td>
            <td>1 / 8 / 7</td>
            <td>≈ 3.4 × 10³⁸</td>
            <td>≈ 0.8%</td>
            <td>training & release format of most LLMs</td>
          </tr>
          <tr>
            <td>FP16</td>
            <td>1 / 5 / 10</td>
            <td>65,504</td>
            <td>≈ 0.1%</td>
            <td>older inference, needs loss scaling to train</td>
          </tr>
          <tr>
            <td>FP8 E4M3</td>
            <td>1 / 4 / 3</td>
            <td>448</td>
            <td>≈ 6%</td>
            <td>FP8 weights/activations (DeepSeek-V3 training)</td>
          </tr>
          <tr>
            <td>FP8 E5M2</td>
            <td>1 / 5 / 2</td>
            <td>57,344</td>
            <td>≈ 12%</td>
            <td>gradients</td>
          </tr>
          <tr>
            <td>FP4 E2M1</td>
            <td>1 / 2 / 1</td>
            <td>6</td>
            <td>huge — only 15 values</td>
            <td>MXFP4 / NVFP4 elements</td>
          </tr>
          <tr>
            <td>INT8 / INT4</td>
            <td>two’s complement</td>
            <td>127 / 7</td>
            <td>uniform grid</td>
            <td>integer quantization with a scale</td>
          </tr>
        </tbody>
      </table>
      <p>
        BF16 is FP32 with the mantissa chopped off: same range, so training rarely overflows, but only about 2–3
        significant decimal digits. That is the starting point of this lesson — every quantized model is an
        approximation of its BF16 checkpoint.
        <Help title="Why weights tolerate so few bits">
          <p>
            A weight never acts alone. Each output of a linear layer is a dot product of thousands of weights with an
            activation vector. Independent rounding errors of size <M>{'\\varepsilon'}</M> on <M>n</M> terms add up
            like a random walk, to about <M>{'\\varepsilon\\sqrt{n}'}</M>, while the signal grows like <M>n</M>. With
            <M>{'n = 4096'}</M>, the relative noise shrinks by a factor of ~64.
          </p>
          <p>
            Networks trained with SGD are also robust to small perturbations by construction — dropout, noise in the
            gradients and weight decay all push towards flat minima where nudging a weight changes little. The
            failure mode is not noise in general but <em>systematic</em> error on a few important values, which is
            where outliers come in.
          </p>
        </Help>
      </p>

      <h2>Integer quantization: a scale and a grid</h2>
      <p>
        The simplest scheme maps a group of real numbers onto the integers <M>{'-127 \\ldots 127'}</M> (INT8) or{' '}
        <M>{'-7 \\ldots 7'}</M> (INT4) with one shared <strong>scale</strong> <M>s</M>. Using the absolute maximum of the
        group so that nothing overflows gives <strong>absmax</strong> (symmetric) quantization:
      </p>
      <MB>{'s = \\frac{\\max_i |w_i|}{q_{\\max}}, \\qquad q_i = \\operatorname{round}\\!\\left(\\frac{w_i}{s}\\right), \\qquad \\hat w_i = s \\cdot q_i'}</MB>
      <p>
        Only the integers <M>{'q_i'}</M> and the single scale <M>s</M> are stored. Every value is reconstructed with an
        error of at most <M>{'s/2'}</M>.
      </p>
      <h3>Worked example: eight weights</h3>
      <p>
        Take <M>{'w = [0.423,\\ -1.261,\\ 0.087,\\ 0.904,\\ -0.337,\\ 2.54,\\ -0.052,\\ 0.661]'}</M>. The absmax is
        2.54.
      </p>
      <table>
        <thead>
          <tr>
            <th>w</th>
            <th>INT8: q (s = 0.02)</th>
            <th>ŵ</th>
            <th>INT4: q (s = 0.363)</th>
            <th>ŵ</th>
            <th>INT4 error</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>0.423</td><td>21</td><td>0.42</td><td>1</td><td>0.363</td><td>0.060</td></tr>
          <tr><td>−1.261</td><td>−63</td><td>−1.26</td><td>−3</td><td>−1.089</td><td>0.172</td></tr>
          <tr><td>0.087</td><td>4</td><td>0.08</td><td>0</td><td>0</td><td>0.087</td></tr>
          <tr><td>0.904</td><td>45</td><td>0.90</td><td>2</td><td>0.726</td><td>0.178</td></tr>
          <tr><td>−0.337</td><td>−17</td><td>−0.34</td><td>−1</td><td>−0.363</td><td>0.026</td></tr>
          <tr><td>2.54</td><td>127</td><td>2.54</td><td>7</td><td>2.54</td><td>0</td></tr>
          <tr><td>−0.052</td><td>−3</td><td>−0.06</td><td>0</td><td>0</td><td>0.052</td></tr>
          <tr><td>0.661</td><td>33</td><td>0.66</td><td>2</td><td>0.726</td><td>0.065</td></tr>
        </tbody>
      </table>
      <p>
        INT8: <M>{'s = 2.54/127 = 0.02'}</M>, mean absolute error ≈ 0.0034 — essentially lossless. INT4:{' '}
        <M>{'s = 2.54/7 \\approx 0.363'}</M>, mean error ≈ 0.080, and the two small weights collapse to exactly zero.
        Now notice who set the scale: the single value 2.54. Drop it and the remaining seven have absmax 1.261, so{' '}
        <M>{'s = 0.180'}</M> and the mean INT4 error falls to ≈ 0.041 — <strong>half</strong>. One large value
        stretches the grid for everybody in its group. That observation drives everything that follows.
      </p>

      <h3>Zero-point (asymmetric) quantization</h3>
      <p>
        Absmax wastes codes when the data is lopsided. If values lie in <M>{'[-0.3,\\ 2.25]'}</M>, symmetric INT8 spends
        the codes −127…−18 on numbers that never occur. Asymmetric quantization maps <M>{'[\\min, \\max]'}</M> onto the
        full unsigned range <M>{'0 \\ldots 255'}</M> with a scale <em>and</em> an integer <strong>zero-point</strong>{' '}
        <M>z</M>:
      </p>
      <MB>{'s = \\frac{\\max - \\min}{255}, \\quad z = \\operatorname{round}\\!\\left(\\frac{-\\min}{s}\\right), \\quad q = \\operatorname{round}\\!\\left(\\frac{x}{s}\\right) + z, \\quad \\hat x = s\\,(q - z)'}</MB>
      <p>
        Here <M>{'s = 2.55/255 = 0.01'}</M> and <M>{'z = 30'}</M>. Then <M>{'-0.3 \\mapsto 0'}</M>,{' '}
        <M>{'0 \\mapsto 30'}</M>, <M>{'1.0 \\mapsto 130'}</M>, <M>{'2.25 \\mapsto 255'}</M>. The step is 0.01 instead
        of absmax’s <M>{'2.25/127 \\approx 0.0177'}</M>. Note that real zero maps to an exact integer — important
        because padding and ReLU-style activations produce many exact zeros. Weights are usually roughly symmetric
        around zero, so weight quantizers mostly use absmax; activations (and GGUF’s <code>_1</code> / K-quant
        “min” variants) use an offset.
      </p>

      <h2>Granularity: who shares a scale?</h2>
      <p>
        A weight matrix <M>{'W \\in \\mathbb{R}^{d_{out} \\times d_{in}}'}</M> can be split into scale groups in three
        common ways:
      </p>
      <ul>
        <li>
          <strong>Per-tensor</strong> — one scale for the whole matrix. Cheapest, but the single largest weight among
          millions sets the step for all of them. Fine for FP8, poor for INT4.
        </li>
        <li>
          <strong>Per-channel</strong> — one scale per output row. Free at runtime because the scale factors out of
          the dot product: <M>{'y_i = s_i \\sum_j q_{ij} x_j'}</M>. The standard for INT8 weights.
        </li>
        <li>
          <strong>Per-block (group-wise)</strong> — one scale for every <M>g</M> consecutive weights along the input
          dimension, typically <M>{'g = 32, 64, 128'}</M>. Each outlier only spoils its own block. This is what makes
          4-bit work, and it is what GGUF, GPTQ/AWQ (“group size 128”) and MXFP4 all do.
        </li>
      </ul>
      <p>
        Scales are not free. An FP16 scale per block of <M>g</M> weights adds <M>{'16/g'}</M> bits per weight: 0.125
        for <M>{'g=128'}</M>, 0.5 for <M>{'g=32'}</M>. Smaller blocks fit the data better but cost more metadata — the
        central trade-off of every format below.
      </p>
      <PyRunner
        title="INT4 error: per-tensor vs per-channel vs per-block"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)

          # A 256 x 1024 "weight matrix" with heavy tails (Student-t), like real LLM weights.
          W = rng.standard_t(df=4, size=(256, 1024)).astype(np.float32) * 0.02

          def quant(w, qmax=7):
              s = np.abs(w).max(axis=-1, keepdims=True) / qmax
              s[s == 0] = 1.0
              return np.clip(np.round(w / s), -qmax, qmax) * s

          def rel_err(w_hat):
              return np.linalg.norm(W - w_hat) / np.linalg.norm(W)

          per_tensor  = quant(W.reshape(1, -1)).reshape(W.shape)
          per_channel = quant(W)                                    # one scale per row
          print(f"per-tensor   rel. error {rel_err(per_tensor):.3f}   (+0.00 bits/weight)")
          print(f"per-channel  rel. error {rel_err(per_channel):.3f}   (+{16/1024:.3f} bits/weight)")
          for g in (128, 64, 32, 16):
              blk = quant(W.reshape(256, -1, g)).reshape(W.shape)
              print(f"block g={g:<4} rel. error {rel_err(blk):.3f}   (+{16/g:.3f} bits/weight)")
        `}
      />

      <h2>Outliers: the real enemy</h2>
      <p>
        If LLM weights were neatly Gaussian, 4-bit block quantization would be the end of the story. They are not.
        Weight distributions are heavy-tailed, and a few individual weights matter enormously — removing a single
        so-called “super weight” in an early MLP layer has been shown to wreck a model entirely. Activations are worse:
        Dettmers et al. (LLM.int8(), 2022) found that beyond roughly 6.7B parameters, a handful of hidden dimensions
        carry values 20–100× larger than the rest, in almost every token. Quantize those with one per-tensor scale and
        every other dimension rounds to zero.
      </p>
      <p>The toolbox for outliers, roughly in order of history:</p>
      <ul>
        <li>
          <strong>Keep them in high precision.</strong> LLM.int8() does the outlier columns in FP16 and the rest in
          INT8; llama.cpp’s mixes keep sensitive tensors at more bits.
        </li>
        <li>
          <strong>Smaller blocks</strong> so an outlier ruins 32 neighbours instead of a million.
        </li>
        <li>
          <strong>Move the difficulty.</strong> SmoothQuant and AWQ scale channels so that activations and weights
          are both easier to quantize (the product <M>{'(x/\\alpha)(\\alpha w)'}</M> is unchanged).
        </li>
        <li>
          <strong>Rotate it away.</strong> QuaRot/SpinQuant multiply by a random orthogonal (Hadamard) matrix, which
          spreads one huge coordinate across all of them; the rotation is folded into neighbouring weights.
        </li>
      </ul>

      <h2>GGUF and llama.cpp: k-quants</h2>
      <p>
        <strong>llama.cpp</strong> is the C/C++ inference engine behind most local LLM use (Ollama and LM Studio build on
        it). It runs on CPUs, Apple Metal, CUDA and Vulkan, and stores models in <strong>GGUF</strong>: a single file
        holding every tensor (each with its own quantization type), the tokenizer and the chat template. When a model
        card offers <code>model-Q4_K_M.gguf</code>, the name tells you the recipe.
      </p>
      <table>
        <thead>
          <tr>
            <th>type</th>
            <th>layout</th>
            <th>bits / weight</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code>Q8_0</code></td>
            <td>blocks of 32 × INT8 + one FP16 scale (34 bytes)</td>
            <td>8.5</td>
          </tr>
          <tr>
            <td><code>Q4_0</code></td>
            <td>blocks of 32 × 4-bit + one FP16 scale (18 bytes); <code>Q4_1</code> adds an FP16 min</td>
            <td>4.5 / 5.0</td>
          </tr>
          <tr>
            <td><code>Q4_K</code></td>
            <td>super-block of 256 = 8 blocks of 32; each block a 6-bit scale and 6-bit min, plus FP16 super-scales</td>
            <td>4.5</td>
          </tr>
          <tr>
            <td><code>Q5_K</code></td>
            <td>same structure, 5-bit values</td>
            <td>5.5</td>
          </tr>
          <tr>
            <td><code>Q6_K</code></td>
            <td>16 blocks of 16, 8-bit scales</td>
            <td>≈ 6.56</td>
          </tr>
        </tbody>
      </table>
      <p>
        The “K” trick is <strong>two-level scaling</strong>: the per-block scales are themselves quantized to 6 bits
        relative to one FP16 scale per 256 weights. Count the bits for <code>Q4_K</code>:{' '}
        <M>{'256 \\cdot 4 + 8 \\cdot (6 + 6) + 2 \\cdot 16 = 1152'}</M> bits for 256 weights = 4.5 bits/weight — the
        same as <code>Q4_0</code>, but with a scale <em>and</em> an offset per block of 32.
      </p>
      <p>
        The suffix <code>_S</code> / <code>_M</code> / <code>_L</code> is a <strong>mix</strong>: different tensors get
        different types. <code>Q4_K_M</code> stores most matrices in <code>Q4_K</code> but bumps the most sensitive ones
        — such as the attention value projection and part of the MLP down projections — to <code>Q6_K</code>, for an
        average of ≈ 4.8–4.9 bits/weight. <code>Q5_K_M</code> does the same around <code>Q5_K</code> (≈ 5.7). Embeddings
        and the output head are often kept at higher precision too.
      </p>
      <Code lang="text" title="Typical llama.cpp workflow">{`
        # convert a Hugging Face BF16 checkpoint to GGUF
        python convert_hf_to_gguf.py ./My-Model --outtype bf16 --outfile my-model-bf16.gguf

        # optional: collect an importance matrix from calibration text
        llama-imatrix -m my-model-bf16.gguf -f calibration.txt -o imatrix.dat

        # quantize, then measure perplexity against the original
        llama-quantize --imatrix imatrix.dat my-model-bf16.gguf my-model-Q4_K_M.gguf Q4_K_M
        llama-perplexity -m my-model-Q4_K_M.gguf -f wiki.test.raw
      `}</Code>
      <Help title="What the importance matrix does">
        <p>
          Plain rounding treats every weight as equally important. But the error a weight causes in the output is{' '}
          <M>{'(w - \\hat w)\\, x'}</M>: weights that meet large activations matter more. <code>llama-imatrix</code> runs
          the model on some text and records, for each input channel, the mean of <M>{'x_j^2'}</M>. The quantizer then
          picks block scales that minimise the <em>importance-weighted</em> squared error rather than the plain one. It
          is a light-weight cousin of GPTQ and AWQ below, and matters most at 4 bits and lower.
        </p>
      </Help>

      <h2>MXFP4: 4-bit floats with a shared exponent</h2>
      <p>
        <strong>Microscaling</strong> (MX) formats are an Open Compute Project standard (2023) backed by AMD, Arm, Intel,
        Meta, Microsoft, NVIDIA and Qualcomm. MXFP4 groups weights into <strong>blocks of 32</strong>; each element is an
        FP4 <strong>E2M1</strong> number, and the block shares one <strong>E8M0</strong> scale — 8 exponent bits, no
        mantissa, i.e. a pure power of two <M>{'2^{k}'}</M>.
      </p>
      <MB>{'\\text{bits/weight} = \\frac{32 \\cdot 4 + 8}{32} = 4.25'}</MB>
      <p>
        E2M1 can only represent <M>{'\\pm\\{0,\\ 0.5,\\ 1,\\ 1.5,\\ 2,\\ 3,\\ 4,\\ 6\\}'}</M>: 15 distinct values,
        dense near zero and sparse at the top — a reasonable match for bell-shaped weights. The shared scale is
        chosen from the block’s largest magnitude: <M>{'X = 2^{\\lfloor \\log_2 \\max|w| \\rfloor - 2}'}</M> (the 2 is
        the largest exponent of E2M1, since <M>{'6 = 1.5 \\cdot 2^2'}</M>).
      </p>
      <h3>Worked example: the same eight weights in MXFP4</h3>
      <p>
        The absmax 2.54 has <M>{'\\lfloor \\log_2 2.54 \\rfloor = 1'}</M>, so <M>{'X = 2^{-1} = 0.5'}</M>. Divide by
        0.5 and round to the nearest E2M1 value:
      </p>
      <table>
        <thead>
          <tr>
            <th>w</th>
            <th>w / X</th>
            <th>E2M1</th>
            <th>ŵ</th>
            <th>error</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>0.423</td><td>0.846</td><td>1</td><td>0.5</td><td>0.077</td></tr>
          <tr><td>−1.261</td><td>−2.522</td><td>−3</td><td>−1.5</td><td>0.239</td></tr>
          <tr><td>0.087</td><td>0.174</td><td>0</td><td>0</td><td>0.087</td></tr>
          <tr><td>0.904</td><td>1.808</td><td>2</td><td>1.0</td><td>0.096</td></tr>
          <tr><td>−0.337</td><td>−0.674</td><td>−0.5</td><td>−0.25</td><td>0.087</td></tr>
          <tr><td>2.54</td><td>5.08</td><td>6</td><td>3.0</td><td>0.460</td></tr>
          <tr><td>−0.052</td><td>−0.104</td><td>0</td><td>0</td><td>0.052</td></tr>
          <tr><td>0.661</td><td>1.322</td><td>1.5</td><td>0.75</td><td>0.089</td></tr>
        </tbody>
      </table>
      <p>
        Mean error ≈ 0.148 — worse than INT4 with an exact FP16 scale (0.080) on this toy. The reason is visible in the
        2.54 row: a power-of-two scale cannot land the maximum on a grid point, and between 4 and 6 the grid has nothing.
        That is the honest trade: MXFP4 gives up scale precision to save bits (4.25 vs 4.5) and, above all, to be{' '}
        <strong>native hardware</strong>. NVIDIA Blackwell tensor cores — including the GB10 chip in a DGX Spark —
        multiply FP4 blocks directly, applying the power-of-two scale as a cheap exponent shift. NVIDIA’s own{' '}
        <strong>NVFP4</strong> variant uses blocks of 16 with an FP8 E4M3 scale (≈ 4.5 bits/weight) to win back
        accuracy.
      </p>
      <Callout kind="tip" title="Trained for 4 bits">
        The quality gap of MXFP4 mostly disappears when the model is <em>trained</em> to live in it
        (quantization-aware training or post-training in MXFP4). OpenAI’s gpt-oss (2025) shipped its MoE expert
        weights natively in MXFP4 with everything else in BF16 — which is how the 120B model fits on one 80 GB GPU.
        Mistral 5’s 4-bit experts follow the same pattern.
      </Callout>

      <h2>GPTQ and AWQ: smarter rounding</h2>
      <p>
        Round-to-nearest (RTN) treats each weight in isolation. The two most widely used post-training methods instead
        look at what the layer actually computes on a little <strong>calibration data</strong> (a few hundred
        sequences), and minimise the error of the layer’s <em>output</em>, <M>{'\\lVert WX - \\hat W X \\rVert^2'}</M>.
      </p>
      <ul>
        <li>
          <strong>GPTQ</strong> (Frantar et al., 2022) quantizes a matrix one column at a time. After rounding a
          column it adjusts the not-yet-quantized columns to compensate for the error just made, using the inverse of
          the Hessian <M>{'H = 2XX^\\top'}</M> to know which direction hurts least. It quantized 175B-parameter models to
          3–4 bits in a few GPU-hours.
        </li>
        <li>
          <strong>AWQ</strong> (Lin et al., 2023, activation-aware weight quantization) observes that ~1% of input
          channels — those that see large activations — dominate the error. It multiplies those weight channels by a
          factor <M>{'s > 1'}</M> before quantizing (so they get relatively finer steps) and divides the activations
          by <M>s</M>, which leaves the product unchanged. The factors come from a small grid search; no
          backpropagation, no Hessian.
        </li>
      </ul>
      <p>
        Both usually produce INT4 weights with group size 128 (≈ 4.1–4.25 bits/weight) and are served by GPU engines
        such as vLLM with fast mixed-precision kernels. At 4 bits they recover most of the gap between RTN and BF16;
        below 4 bits they are the difference between usable and broken.
      </p>

      <PyRunner
        title="MXFP4 vs INT4 on real-sized blocks of 32"
        code={`
          import numpy as np
          rng = np.random.default_rng(1)
          W = rng.standard_t(df=5, size=(4096, 32)).astype(np.float64) * 0.02   # 4096 blocks of 32

          E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
          def mxfp4(b):
              amax = np.abs(b).max(axis=1, keepdims=True)
              X = 2.0 ** (np.floor(np.log2(amax)) - 2)          # E8M0 shared scale
              v = np.clip(np.abs(b) / X, 0, 6)
              idx = np.abs(v[..., None] - E2M1).argmin(-1)      # nearest FP4 value
              return np.sign(b) * E2M1[idx] * X

          def int4(b):                                         # absmax, FP16 scale (like Q4_0)
              s = np.abs(b).max(axis=1, keepdims=True) / 7
              return np.clip(np.round(b / s), -7, 7) * s

          for name, f, bits in [("INT4 + FP16 scale", int4, 4.5), ("MXFP4 (E2M1+E8M0)", mxfp4, 4.25)]:
              err = np.linalg.norm(W - f(W)) / np.linalg.norm(W)
              print(f"{name:20s} {bits:.2f} bits/weight   relative error {err:.3f}")
        `}
      />

      <h2>Mixed recipes: 4-bit experts, BF16 backbone</h2>
      <p>
        Nothing forces one format for the whole model, and for mixture-of-experts models (chapter 8) the natural split
        is obvious. The routed experts hold the overwhelming majority of the parameters, but each token only visits a
        few of them. Attention, the shared expert, the router, the norms and the embeddings are a small fraction of
        the parameters but are used by <em>every</em> token. So: squeeze the experts to 4 bits, leave the backbone in
        BF16. That is exactly the deployment in the Mistral 5 notes — MXFP4 routed experts, BF16 attention and backbone,
        on a DGX Spark (128 GB of unified memory, ~273 GB/s of bandwidth).
      </p>
      <p>A worked example with a <em>hypothetical</em> MoE of 120B parameters:</p>
      <table>
        <thead>
          <tr>
            <th>part</th>
            <th>params</th>
            <th>format</th>
            <th>stored</th>
            <th>read per token</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>routed experts</td>
            <td>114B (≈ 3B active)</td>
            <td>MXFP4, 4.25 bits</td>
            <td>≈ 60.6 GB</td>
            <td>≈ 1.6 GB</td>
          </tr>
          <tr>
            <td>attention, shared expert, router, head, embeddings</td>
            <td>6B (≈ 5B read)</td>
            <td>BF16</td>
            <td>12 GB</td>
            <td>≈ 10 GB</td>
          </tr>
          <tr>
            <td><strong>total</strong></td>
            <td>120B</td>
            <td></td>
            <td><strong>≈ 73 GB</strong> (vs 240 GB all-BF16)</td>
            <td><strong>≈ 11.6 GB</strong></td>
          </tr>
        </tbody>
      </table>
      <p>
        It fits in 128 GB with room for the KV cache, and the bandwidth bound is{' '}
        <M>{'273 / 11.6 \\approx 23'}</M> tokens/s — the same ballpark as the ~22 tok/s reported in the notes. Note
        the surprise: per token, the small BF16 backbone costs six times more bandwidth than the 4-bit experts.
        Quantizing the backbone would speed things up further, but it is the part where errors hurt most: every token
        passes through it, attention errors distort which context the model looks at, and routers are notoriously
        sensitive (a small logit change sends a token to a different expert).
      </p>

      <h2>What it costs: measuring quality</h2>
      <p>
        The standard quick check is <strong>perplexity</strong> on held-out text (chapter 5): how much more surprised is
        the quantized model than the original? Better still is the <strong>KL divergence</strong> between the two
        models’ next-token distributions, averaged over many tokens, because it measures change from the original
        rather than absolute quality. Typical shapes of the curve for a 7–8B dense model with llama.cpp:
      </p>
      <table>
        <thead>
          <tr>
            <th>type</th>
            <th>≈ bits</th>
            <th>perplexity increase vs BF16 (rough)</th>
            <th>verdict</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Q8_0</td><td>8.5</td><td>&lt; 0.1%</td><td>indistinguishable</td></tr>
          <tr><td>Q6_K</td><td>6.6</td><td>≈ 0.1–0.3%</td><td>effectively lossless</td></tr>
          <tr><td>Q5_K_M</td><td>5.7</td><td>≈ 0.3–1%</td><td>very safe default</td></tr>
          <tr><td>Q4_K_M</td><td>4.8</td><td>≈ 1–3%</td><td>the popular sweet spot</td></tr>
          <tr><td>Q3_K_M</td><td>3.9</td><td>≈ 4–10%</td><td>noticeable</td></tr>
          <tr><td>Q2_K</td><td>≈ 3</td><td>large</td><td>often broken on small models</td></tr>
        </tbody>
      </table>
      <p>When does 4-bit actually hurt?</p>
      <ul>
        <li>
          <strong>Small models.</strong> A 1–3B model has less redundancy per weight and degrades much faster than a
          70B one. Rule of thumb: for a fixed memory budget, a larger model at ~4 bits beats a smaller model at 8 bits;
          below ~3 bits that stops being true.
        </li>
        <li>
          <strong>Long chains of reasoning, maths and code.</strong> A 1% chance of a worse token per step compounds
          over thousands of steps; a single wrong digit ruins a proof. Average perplexity hides this.
        </li>
        <li>
          <strong>Heavily trained models.</strong> Models trained on many more tokens per parameter pack more
          information into each weight and have been reported to be more sensitive to quantization than older,
          less-trained ones.
        </li>
        <li>
          <strong>Rare skills</strong> — less common languages, long contexts, niche knowledge — which carry little
          weight in a perplexity average.
        </li>
      </ul>
      <Callout kind="warn" title="Trust task evals, not one number">
        A 1% perplexity increase can hide a much larger drop on a hard benchmark. Before relying on a quantized model,
        run the evals you care about (chapter 11) on both versions. And prefer quants made by people who used an
        importance matrix or a method like GPTQ/AWQ — or, best, an official checkpoint trained for its format.
      </Callout>

      <h2>Summary</h2>
      <ul>
        <li>Quantization saves memory and — because decoding is bandwidth-bound — buys speed almost one-for-one.</li>
        <li>Integer quantization stores integers plus a scale (and maybe a zero-point); the max error is half a step.</li>
        <li>Outliers stretch the grid; per-block scales (32–256 weights) confine the damage at a cost of 16/g bits.</li>
        <li>GGUF k-quants use two-level block scales and per-tensor mixes; <code>Q4_K_M</code> ≈ 4.8 bits/weight.</li>
        <li>MXFP4 = 32 × E2M1 + one power-of-two E8M0 scale = 4.25 bits/weight, native on Blackwell.</li>
        <li>GPTQ and AWQ use calibration data to round smarter; mixed recipes keep sensitive parts in BF16.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A block of weights has absmax $3.81$. With absmax INT8 quantization, what is the scale, and what does the weight $1.0$ dequantize to?',
    options: ['$s = 0.03$, $\\hat w = 0.99$', '$s = 0.03$, $\\hat w = 1.0$ exactly', '$s \\approx 0.0149$, $\\hat w = 1.0$', '$s = 3.81$, $\\hat w = 0$'],
    answer: 0,
    explain: '$s = 3.81 / 127 = 0.03$. Then $1.0 / 0.03 = 33.3$, which rounds to 33, and $33 \\times 0.03 = 0.99$. The error, 0.01, is within the guaranteed bound of $s/2 = 0.015$.',
  },
  {
    type: 'mcq',
    prompt: 'Why is MXFP4 described as **4.25** bits per weight?',
    options: [
      'Each block of 32 FP4 (E2M1) values shares one 8-bit E8M0 scale: $(32 \\cdot 4 + 8)/32 = 4.25$',
      'Each weight has 4 bits plus a quarter-bit sign',
      'One FP16 scale per 64 weights adds 0.25 bits',
      'The E2M1 format itself uses 4.25 bits on average after compression',
    ],
    answer: 0,
    explain: 'The elements are 4 bits each; the only overhead is the shared power-of-two scale, 8 bits spread over 32 weights = 0.25 bits/weight. (An FP16 scale per 64 weights would also be 0.25, but that is not MXFP4.)',
  },
  {
    type: 'mcq',
    prompt: 'Why does 4-bit quantization with **per-block** scales (e.g. 32 weights) work so much better than with one per-tensor scale?',
    options: [
      'A few large outliers set the scale; with small blocks each outlier only coarsens the grid for its own block',
      'Per-block scales let the kernel skip dequantization',
      'Blocks of 32 match the GPU warp size, which reduces rounding error',
      'Per-tensor scales cannot represent negative numbers',
    ],
    answer: 0,
    explain: 'With absmax, the step is $\\max|w| / 7$. One huge weight in a million-element tensor makes the step huge for everybody and small weights round to zero. Blocks confine that damage, at a metadata cost of $16/g$ bits for an FP16 scale.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** good reasons for the “4-bit routed experts + BF16 attention/backbone” recipe used for MoE models like Mistral 5.',
    options: [
      'The routed experts hold most of the parameters, so they dominate memory',
      'Every token passes through attention and the router, so errors there affect everything',
      'Routers are sensitive: small logit errors send tokens to different experts',
      'BF16 attention reads fewer bytes per token than 4-bit experts',
    ],
    answer: [0, 1, 2],
    explain: 'Quantizing the experts gives most of the memory saving, while the small, always-used, error-sensitive parts stay precise. The last option is false: per byte, BF16 is 4× more expensive — in a big MoE the BF16 backbone often ends up dominating bandwidth per token, which is the price paid for quality.',
  },
];
