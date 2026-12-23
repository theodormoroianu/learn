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
        Before you download 60 GB of weights, two questions are worth answering on the back of an envelope:{' '}
        <strong>will it fit?</strong> and <strong>how fast will it be?</strong> Both have surprisingly simple answers.
        Memory is weights plus KV cache plus a bit of slack. Speed, while generating, is almost entirely set by how
        many bytes the hardware must read per token and how fast it can read them. By the end of this lesson you will
        be able to look at a line like “4-bit MXFP4 experts + BF16 backbone on a DGX Spark at ~22 tok/s” and check
        that it is plausible in your head.
      </p>

      <h2>Where the memory goes</h2>
      <p>Running a model for inference needs three things resident in fast memory:</p>
      <MB>{'\\text{memory} \\;\\approx\\; \\underbrace{N_{\\text{params}} \\times \\text{bytes/param}}_{\\text{weights}} \\;+\\; \\underbrace{\\text{KV cache}}_{\\text{grows with context}} \\;+\\; \\underbrace{\\text{activations, buffers}}_{\\text{small, roughly fixed}}'}</MB>
      <ul>
        <li>
          <strong>Weights</strong> are fixed once you choose a format. This is usually the big term.
        </li>
        <li>
          <strong>The KV cache</strong> stores the keys and values of every past token in every attention layer, so it
          grows linearly with context length <em>and</em> with the number of concurrent sequences.
        </li>
        <li>
          <strong>Activations and buffers</strong>: the hidden states of the tokens currently being processed, scratch
          space for matmuls, the logits vector, the runtime’s own allocations. For single-user decoding this is
          typically a few hundred MB to a couple of GB.
        </li>
      </ul>

      <h3>Weights: params × bytes per param</h3>
      <p>
        From the previous lesson, the effective bytes per parameter of common formats (including block-scale
        overhead) are:
      </p>
      <table>
        <thead>
          <tr>
            <th>format</th>
            <th>bits / weight</th>
            <th>bytes / param</th>
            <th>GB per billion params</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>FP32</td>
            <td>32</td>
            <td>4</td>
            <td>4</td>
          </tr>
          <tr>
            <td>BF16 / FP16</td>
            <td>16</td>
            <td>2</td>
            <td>2</td>
          </tr>
          <tr>
            <td>FP8 / Q8_0</td>
            <td>8–8.5</td>
            <td>1–1.06</td>
            <td>≈ 1</td>
          </tr>
          <tr>
            <td>MXFP4</td>
            <td>4.25</td>
            <td>0.53</td>
            <td>≈ 0.53</td>
          </tr>
          <tr>
            <td>GGUF Q4_K_M (mixed)</td>
            <td>≈ 4.8–4.9</td>
            <td>≈ 0.6</td>
            <td>≈ 0.6</td>
          </tr>
        </tbody>
      </table>
      <p>
        The handy mental shortcut: <strong>a billion parameters is 2 GB in BF16, 1 GB in 8-bit, a bit over half a GB
        in 4-bit.</strong> (GB here means 10⁹ bytes; tools that report GiB, 2³⁰ bytes, will show numbers about 7%
        smaller.)
      </p>

      <h3>The KV cache</h3>
      <p>
        Each attention layer stores, for every past token, one key vector and one value vector per{' '}
        <em>KV head</em>. That gives the formula you should memorise:
      </p>
      <MB>{'\\text{KV bytes} = 2 \\times n_{\\text{layers}} \\times n_{\\text{kv heads}} \\times d_{\\text{head}} \\times n_{\\text{ctx}} \\times \\text{bytes/elem} \\;\\;(\\times\\, \\text{batch})'}</MB>
      <p>
        The leading 2 is “K and V”. Plug in Llama 3.1 8B — 32 layers, 8 KV heads (GQA with 32 query heads),
        head dimension 128, cache in BF16:
      </p>
      <MB>{'2 \\times 32 \\times 8 \\times 128 \\times 2\\ \\text{bytes} = 131{,}072\\ \\text{bytes} = 128\\ \\text{KiB per token}'}</MB>
      <p>
        So 8K tokens of context cost 1 GiB, and the full 128K context costs 16 GiB — <em>as much as the BF16 weights
        themselves</em>. Without GQA (32 KV heads, plain multi-head attention) it would be 4× that: 64 GiB at 128K.
        That is exactly why every modern architecture attacks this term:
      </p>
      <table>
        <thead>
          <tr>
            <th>trick</th>
            <th>what it shrinks</th>
            <th>typical saving</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>GQA / MQA</td>
            <td>
              <M>{'n_{\\text{kv heads}}'}</M>: query heads share K/V heads
            </td>
            <td>4–8× (GQA), up to n_heads× (MQA, 1 KV head)</td>
          </tr>
          <tr>
            <td>MLA (DeepSeek)</td>
            <td>caches one compressed latent per token per layer instead of per-head K and V</td>
            <td>DeepSeek-V3: 576 values/token/layer vs 32,768 for full MHA (≈ 57×)</td>
          </tr>
          <tr>
            <td>linear-attention / hybrid layers</td>
            <td>
              linear layers (DeltaNet, Mamba…) keep a <em>fixed-size</em> state, so only the full-attention layers
              grow with <M>{'n_{\\text{ctx}}'}</M>
            </td>
            <td>3 linear : 1 full → KV ÷ 4 (plus a small constant state)</td>
          </tr>
          <tr>
            <td>sliding-window layers</td>
            <td>those layers keep only the last W tokens</td>
            <td>depends on the ratio and W</td>
          </tr>
          <tr>
            <td>KV quantization</td>
            <td>bytes/elem: 8-bit or 4-bit cache</td>
            <td>2–4×</td>
          </tr>
        </tbody>
      </table>
      <Help title="Does sparse attention (DSA-style top-k) shrink the cache?">
        <p>
          Not by itself. A DeepSeek-Sparse-Attention-style indexer picks, say, 2,048 past positions for each query
          to attend to — but <em>which</em> 2,048 changes from token to token, so every past key and value must still
          be stored (plus the indexer’s own small keys). What sparse attention saves is <strong>reading and
          compute</strong>: each decode step touches 2,048 positions instead of all 100K. In the memory formula it
          does nothing; in the bandwidth formula below it helps a lot at long context. Combining it with MQA (one KV
          head) is what keeps the stored part small.
        </p>
      </Help>
      <h3>Activations and buffers</h3>
      <p>
        During decoding only one new token per sequence moves through the network, so activations are tiny: a hidden
        state of <M>{'d_{\\text{model}}'}</M> numbers, an MLP intermediate a few times bigger, and the logits (vocab
        size × 4 bytes, e.g. 128K × 4 = 0.5 MB). During <em>prefill</em> of a long prompt the runtime processes
        thousands of tokens at once, so it reserves a larger scratch buffer (llama.cpp’s “compute buffer”, often
        0.5–3 GB depending on batch size and context). Add the CUDA/Metal context and fragmentation, and a good rule
        is <strong>budget 1–2 GB plus ~10% on top of weights + KV</strong>. On a unified-memory machine also leave room
        for the operating system: macOS by default lets the GPU wire only roughly two-thirds to three-quarters of RAM.
      </p>

      <h2>Worked example 1: an 8B dense model</h2>
      <p>Llama 3.1 8B has 8.03B parameters. With a 32K-token context in a BF16 cache:</p>
      <table>
        <thead>
          <tr>
            <th></th>
            <th>BF16 weights</th>
            <th>Q4_K_M weights</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>weights</td>
            <td>8.03 × 2 ≈ 16.1 GB</td>
            <td>≈ 4.9 GB</td>
          </tr>
          <tr>
            <td>KV cache, 32K × 128 KiB</td>
            <td>4.3 GB (4 GiB)</td>
            <td>4.3 GB (or 2.1 GB with an 8-bit cache)</td>
          </tr>
          <tr>
            <td>buffers + slack</td>
            <td>≈ 1.5 GB</td>
            <td>≈ 1 GB</td>
          </tr>
          <tr>
            <td>
              <strong>total</strong>
            </td>
            <td>
              <strong>≈ 22 GB</strong>
            </td>
            <td>
              <strong>≈ 8–10 GB</strong>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        So BF16 at 32K context just about fits a 24 GB RTX 4090; the Q4 version fits a 12 GB card, or a 16 GB laptop.
        Notice how, once the weights are quantized, the KV cache becomes a sizeable fraction of the bill — at 128K
        context it would be 17 GB, far more than the 4.9 GB of Q4 weights. <strong>Long context is a memory
        problem.</strong>
      </p>

      <h2>Worked example 2: a big MoE on a 128 GB box</h2>
      <p>
        Now the interesting case. Take an illustrative sparse MoE in the style of the Mistral 5 notes (the numbers
        below are round figures chosen for the exercise, not an official spec):
      </p>
      <ul>
        <li>
          <strong>160B total parameters</strong>, of which ~155B sit in 512 routed experts per layer and ~5B in the
          “backbone”: embeddings, attention, routers, the shared expert, norms, the LM head.
        </li>
        <li>
          Top-10 routing, so per token only 10/512 of the routed-expert weights are used: 155 × 10/512 ≈{' '}
          <strong>3B active expert params</strong>.
        </li>
        <li>
          Routed experts stored in <strong>MXFP4</strong> (0.53 bytes/param), the backbone kept in{' '}
          <strong>BF16</strong> (2 bytes/param).
        </li>
        <li>Hybrid attention: mostly linear-attention layers, a minority of MQA layers with a small cache.</li>
      </ul>
      <p>The hardware: a DGX Spark-class desktop, 128 GB of LPDDR5X unified memory shared by CPU and GPU, ~273 GB/s.</p>
      <table>
        <thead>
          <tr>
            <th>component</th>
            <th>calculation</th>
            <th>memory</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>routed experts (MXFP4)</td>
            <td>155B × 0.53</td>
            <td>≈ 82 GB</td>
          </tr>
          <tr>
            <td>backbone (BF16)</td>
            <td>5B × 2</td>
            <td>≈ 10 GB</td>
          </tr>
          <tr>
            <td>KV cache + linear-attention state</td>
            <td>few MQA layers, 1 KV head each</td>
            <td>≈ 1–3 GB at 128K</td>
          </tr>
          <tr>
            <td>buffers, OS, runtime</td>
            <td>—</td>
            <td>≈ 8–12 GB</td>
          </tr>
          <tr>
            <td>
              <strong>total</strong>
            </td>
            <td></td>
            <td>
              <strong>≈ 100–105 GB of 128 GB</strong>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        It fits — but only because of the mixed recipe. In BF16 throughout it would be 320 GB; even uniformly at 8 bits,
        160 GB. The split is sensible precisely because the experts are 97% of the parameters but each one is only
        used by a small fraction of tokens, while the backbone is small and touched by <em>every</em> token. We will
        come back to this model for its speed.
      </p>
      <Callout kind="tip" title="Memory is set by TOTAL parameters">
        An MoE must keep every expert resident (you do not know which ones the next token will pick), so it pays for
        all 160B parameters in memory. What MoE saves is <em>compute and bandwidth per token</em>, which depend on the
        <strong> active</strong> parameters. Keep these two numbers separate in your head: total → “does it fit?”,
        active → “how fast?”.
      </Callout>
      <h2>Decode speed: you are waiting on memory, not maths</h2>
      <p>
        Generating one token for one user means pushing a single vector through every layer. Each weight matrix is
        read from memory, used for one matrix-<em>vector</em> product, and thrown away until the next token. A BF16
        weight costs 2 bytes to read and contributes 2 FLOPs (one multiply, one add) — an arithmetic intensity of
        about 1 FLOP per byte. A modern GPU can do 100–300 FLOPs in the time it reads one byte. So the compute units
        sit idle almost all the time and the step time is simply:
      </p>
      <MB>{'t_{\\text{token}} \\;\\gtrsim\\; \\frac{\\text{bytes read per token}}{\\text{memory bandwidth}}, \\qquad \\text{tok/s} \\;\\lesssim\\; \\frac{\\text{bandwidth}}{\\text{active weight bytes} + \\text{KV bytes read}}'}</MB>
      <p>
        That is an upper bound; well-tuned kernels reach roughly <strong>60–85%</strong> of peak bandwidth. For the 8B
        model at short context:
      </p>
      <table>
        <thead>
          <tr>
            <th>8B model</th>
            <th>bytes/token</th>
            <th>RTX 4090 (~1,000 GB/s)</th>
            <th>DGX Spark (~273 GB/s)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>BF16</td>
            <td>16 GB</td>
            <td>≤ 63 tok/s</td>
            <td>≤ 17 tok/s</td>
          </tr>
          <tr>
            <td>Q4_K_M</td>
            <td>4.9 GB</td>
            <td>≤ 205 tok/s</td>
            <td>≤ 56 tok/s</td>
          </tr>
          <tr>
            <td>Q4_K_M + 32K tokens of BF16 KV</td>
            <td>4.9 + 4.3 GB</td>
            <td>≤ 110 tok/s</td>
            <td>≤ 30 tok/s</td>
          </tr>
        </tbody>
      </table>
      <p>
        Two lessons hide in this table. First, <strong>quantization speeds up decoding almost in proportion to the
        bytes saved</strong> — 4-bit is roughly 3× faster than BF16, not just smaller. Second, at long context every
        decode step also reads the whole KV cache of that sequence, which can cost more than the weights. Generation
        visibly slows down as a conversation grows; GQA, MLA, hybrid layers and sparse attention all fight this.
      </p>

      <h3>MoE: only the active parameters are read</h3>
      <p>
        This is where MoE shines locally. Back to our 160B model on the Spark. Per token it reads:
      </p>
      <ul>
        <li>
          the backbone, minus the input-embedding table (only one row of it is looked up): about 4B params × 2 bytes ={' '}
          <strong>8 GB</strong>;
        </li>
        <li>
          the 10 chosen routed experts in every layer: 3B × 0.53 = <strong>1.6 GB</strong>;
        </li>
        <li>KV and linear-attention state for 2,048 selected positions in a few MQA layers: tens of MB.</li>
      </ul>
      <MB>{'\\text{tok/s} \\lesssim \\frac{273\\ \\text{GB/s}}{8 + 1.6\\ \\text{GB}} \\approx 28, \\qquad \\times\\,0.75\\ \\text{efficiency} \\approx 21\\ \\text{tok/s}'}</MB>
      <p>
        Right in the neighbourhood of the ~22 tok/s quoted in the Mistral 5 notes. A dense 160B model at 4 bits would
        need 85 GB per token: about 3 tok/s on the same box. And notice the surprise: the BF16 backbone is 3% of the
        parameters but <strong>over 80% of the bytes read per token</strong>. Quantizing it to 4 bits as well
        would lift the ceiling about 2.5× (to ~74 tok/s) — at a quality cost, which is why it is usually not done.
      </p>
      <Help title="Multi-token prediction and speculative decoding beat the bound (sort of)">
        <p>
          The bound is “one weight read per forward pass”. Speculative decoding drafts k tokens cheaply (with an MTP
          head, or a small draft model) and verifies them all in <em>one</em> forward pass of the big model. Verifying
          k tokens costs nearly the same bytes as generating one, because reading the weights dominates. If on
          average 2 drafted tokens are accepted, you get ~2–3 tokens per weight read. Published tok/s figures may or
          may not include this; always check before comparing.
        </p>
      </Help>

      <h2>Prefill: here compute does matter</h2>
      <p>
        Processing the prompt is different: all <M>{'T'}</M> prompt tokens go through each layer together, so every
        weight read is reused <M>{'T'}</M> times. The matmuls become matrix-<em>matrix</em> products, arithmetic
        intensity is high, and the GPU’s FLOPs become the limit. The forward pass costs about 2 FLOPs per active
        parameter per token:
      </p>
      <MB>{'\\text{FLOPs}_{\\text{prefill}} \\approx 2 \\times N_{\\text{active}} \\times T \\quad (+\\ \\text{an attention term that grows like } T^2)'}</MB>
      <p>
        For the 8B model and an 8,192-token prompt: <M>{'2 \\times 8\\cdot10^9 \\times 8192 \\approx 1.3\\cdot10^{14}'}</M>{' '}
        FLOPs = 131 TFLOP. An RTX 4090 offers roughly 165 dense FP16 tensor TFLOPS; at ~50% utilisation that is about
        1.6 s before the first output token. On a machine with a tenth of the compute, it is 15+ seconds — even if its
        bandwidth (and so its decode speed) is respectable. This is the classic complaint about running big models on
        Macs and small unified-memory boxes: <strong>decent tok/s, slow time-to-first-token on long prompts</strong>.
      </p>
      <Callout kind="info" title="Prefill vs decode in one sentence">
        Prefill: many tokens per weight read → compute-bound → scales with FLOPs and{' '}
        <M>{'N_{\\text{active}}'}</M>. Decode: one token per weight read → bandwidth-bound → scales with GB/s and{' '}
        <em>bytes</em> of active weights. Quantization helps decode a lot; it only helps prefill if the hardware has
        faster low-precision math (FP8/FP4 tensor cores).
      </Callout>

      <PyRunner
        title="A back-of-the-envelope estimator"
        code={`
          def estimate(name, total_b, active_read_b, bytes_per_param, layers, kv_heads, head_dim,
                       ctx, bw_gbs, tflops, kv_bytes=2, prompt=8192, eff_bw=0.75, eff_fl=0.5):
              weights = total_b * bytes_per_param                    # GB
              kv_tok  = 2 * layers * kv_heads * head_dim * kv_bytes  # bytes per token of context
              kv      = kv_tok * ctx / 1e9                           # GB
              mem     = (weights + kv) * 1.1 + 1.5                   # + slack and buffers
              read    = active_read_b * bytes_per_param + kv         # GB read per decode step
              tps     = bw_gbs / read * eff_bw
              ttft    = 2 * active_read_b * 1e9 * prompt / (tflops * 1e12 * eff_fl)
              print(f"{name:28s} mem ~{mem:6.1f} GB   decode ~{tps:6.1f} tok/s   prefill {prompt} tok ~{ttft:5.1f} s")

          # name, total B, active B read, bytes/param, layers, kv_heads, head_dim, ctx, GB/s, TFLOPS
          estimate("8B BF16 on RTX 4090",     8, 8, 2.0,  32, 8, 128, 8192, 1008, 165)
          estimate("8B Q4 on RTX 4090",       8, 8, 0.6,  32, 8, 128, 8192, 1008, 165)
          estimate("8B Q4, 128K ctx, 4090",   8, 8, 0.6,  32, 8, 128, 131072, 1008, 165)
          estimate("70B Q4 on M4 Max",       70, 70, 0.6, 80, 8, 128, 8192, 546, 30)
          estimate("8B Q4 on DGX Spark",      8, 8, 0.6,  32, 8, 128, 8192, 273, 100)
        `}
      />
      <p>
        Change the numbers and see which term dominates. (The 128K case reports more memory than a 4090 has: you
        would need an 8-bit cache or a shorter context.) The estimator treats the model as dense with one precision;
        for the mixed MoE, do the two terms by hand as above.
      </p>
      <h2>The hardware landscape</h2>
      <p>
        Armed with the two formulas, hardware comparison is mostly two columns: <strong>how much fast memory</strong>{' '}
        (what fits) and <strong>how many GB/s</strong> (how fast it decodes). The figures below are approximate,
        rounded vendor peaks; real sustained bandwidth is lower.
      </p>
      <table>
        <thead>
          <tr>
            <th>hardware (approx.)</th>
            <th>fast memory</th>
            <th>bandwidth</th>
            <th>8B Q4 ceiling</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Desktop CPU, dual-channel DDR5</td>
            <td>64–192 GB RAM</td>
            <td>≈ 80–100 GB/s</td>
            <td>≈ 18 tok/s</td>
          </tr>
          <tr>
            <td>Server CPU, 12-channel DDR5</td>
            <td>up to TBs</td>
            <td>≈ 400–600 GB/s</td>
            <td>≈ 100 tok/s</td>
          </tr>
          <tr>
            <td>Apple M4 Pro</td>
            <td>up to 64 GB unified</td>
            <td>≈ 273 GB/s</td>
            <td>≈ 56 tok/s</td>
          </tr>
          <tr>
            <td>Apple M4 Max</td>
            <td>up to 128 GB unified</td>
            <td>≈ 546 GB/s</td>
            <td>≈ 110 tok/s</td>
          </tr>
          <tr>
            <td>Apple M3 Ultra</td>
            <td>up to 512 GB unified</td>
            <td>≈ 820 GB/s</td>
            <td>≈ 165 tok/s</td>
          </tr>
          <tr>
            <td>DGX Spark (GB10)</td>
            <td>128 GB unified LPDDR5X</td>
            <td>≈ 273 GB/s</td>
            <td>≈ 56 tok/s</td>
          </tr>
          <tr>
            <td>AMD Ryzen AI Max+ 395 (“Strix Halo”)</td>
            <td>up to 128 GB unified</td>
            <td>≈ 256 GB/s</td>
            <td>≈ 52 tok/s</td>
          </tr>
          <tr>
            <td>RTX 3090 / 4090</td>
            <td>24 GB GDDR6X</td>
            <td>≈ 940 / 1,000 GB/s</td>
            <td>≈ 200 tok/s</td>
          </tr>
          <tr>
            <td>RTX 5090</td>
            <td>32 GB GDDR7</td>
            <td>≈ 1,800 GB/s</td>
            <td>≈ 370 tok/s</td>
          </tr>
          <tr>
            <td>H100 SXM</td>
            <td>80 GB HBM3</td>
            <td>≈ 3,350 GB/s</td>
            <td>≈ 680 tok/s</td>
          </tr>
          <tr>
            <td>H200 / MI300X</td>
            <td>141 / 192 GB HBM3e/HBM3</td>
            <td>≈ 4,800 / 5,300 GB/s</td>
            <td>≈ 1,000 tok/s</td>
          </tr>
          <tr>
            <td>B200</td>
            <td>≈ 180 GB HBM3e</td>
            <td>≈ 8,000 GB/s</td>
            <td>≈ 1,600 tok/s</td>
          </tr>
        </tbody>
      </table>
      <p>
        (The last column is bandwidth ÷ 4.9 GB: a ceiling for a single stream, not a benchmark. Small models on fast
        GPUs hit other limits — kernel launch overhead, sampling — long before it.)
      </p>
      <p>The table sorts into three families with very different trade-offs:</p>
      <ul>
        <li>
          <strong>Discrete GPUs</strong>: very high bandwidth and compute, but small memory. Excellent if the model
          fits; a cliff if it does not. Several cards can split the layers (pipeline) or the matrices (tensor
          parallel).
        </li>
        <li>
          <strong>Unified memory</strong> (Apple Silicon, DGX Spark, Strix Halo): CPU and GPU share one large pool of
          LPDDR at 250–800 GB/s. Big models fit, decode speed is moderate, prefill compute is the weak point. This is
          the sweet spot for large MoEs — lots of capacity, few active bytes.
        </li>
        <li>
          <strong>CPU RAM</strong>: cheap capacity, low bandwidth on desktops, little compute for prefill. Server
          platforms with many memory channels are a serious option for huge MoEs.
        </li>
      </ul>
      <h2>When it does not fit: offloading</h2>
      <p>
        Runtimes like llama.cpp let you put some layers on the GPU and the rest in system RAM (<code>-ngl</code>,
        “number of GPU layers”). Each layer is computed where its weights live, so the per-token time is a sum:
      </p>
      <MB>{'t_{\\text{token}} \\approx \\frac{\\text{bytes on GPU}}{\\text{GPU bandwidth}} + \\frac{\\text{bytes in RAM}}{\\text{RAM bandwidth}}'}</MB>
      <p>
        Example: a 70B dense model at Q4 (~42 GB) on a 24 GB card plus dual-channel DDR5. Put 20 GB on the GPU and 22
        GB in RAM: <M>{'20/1000 + 22/90 \\approx 0.02 + 0.24'}</M> s → about 4 tok/s. The slow part completely
        dominates; the GPU barely helps. Streaming the missing weights <em>over PCIe</em> on every token is worse
        still: PCIe 4.0 x16 moves roughly 25–32 GB/s (PCIe 5.0 about twice that), so 22 GB per token would be ~1
        tok/s.
      </p>
      <p>
        MoE changes the picture again. Keep the backbone (attention, shared expert, router — read by every token) on
        the GPU and push only the routed experts to RAM (llama.cpp’s <code>--n-cpu-moe</code> or{' '}
        <code>-ot "exps=CPU"</code>). For our 160B model: 8 GB backbone read at 1,000 GB/s = 8 ms, plus 1.6 GB of
        active experts at 90 GB/s = 18 ms → ~38 tok/s ceiling, perhaps 25 in practice, on a gaming PC with 128 GB of
        RAM. Dense models cannot play this trick because they have no small, hot subset.
      </p>
      <Code lang="text" title="llama.cpp: big MoE on one consumer GPU">{`
        # all layers "on GPU", but expert tensors overridden to stay in system RAM
        llama-server -m big-moe-Q4.gguf -ngl 99 -ot "exps=CPU" -c 32768
        # newer builds: keep the experts of the first N layers on the CPU
        llama-server -m big-moe-Q4.gguf -ngl 99 --n-cpu-moe 40 -c 32768
      `}</Code>

      <h2>Batching changes the picture</h2>
      <p>
        Everything above assumed one user. A server decoding <M>{'B'}</M> sequences at once reads each weight{' '}
        <em>once per step</em> and uses it <M>{'B'}</M> times. The step time barely grows, so total throughput
        grows almost linearly with <M>{'B'}</M>:
      </p>
      <MB>{'t_{\\text{step}} \\approx \\max\\!\\left(\\frac{W + B \\cdot KV_{\\text{seq}}}{\\text{bandwidth}},\\; \\frac{2\\,N_{\\text{active}}\\,B}{\\text{FLOP/s}}\\right)'}</MB>
      <p>
        With BF16 weights the intensity is about <M>{'B'}</M> FLOPs per byte. An H100 does ~990 dense BF16 TFLOPS
        against 3.35 TB/s — a ratio of ~300 — so it stays bandwidth-bound up to a batch of a few hundred. That is why
        API providers can sell tokens cheaply: per-token cost falls with batch size until compute or KV-cache
        memory runs out. Note two catches:
      </p>
      <ul>
        <li>
          <strong>KV cache is per sequence.</strong> It is not shared across the batch, so at long context the{' '}
          <M>{'B \\cdot KV_{\\text{seq}}'}</M> term (memory and bandwidth) becomes the real limit — again the reason
          for GQA, MLA and hybrid attention. Paged attention (vLLM) exists to pack these caches tightly.
        </li>
        <li>
          <strong>MoE loses some of its edge.</strong> Different tokens choose different experts. With 64 tokens each
          picking 10 of 512 experts, a layer touches on average <M>{'512\\,(1-(1-10/512)^{64}) \\approx 367'}</M>{' '}
          distinct experts — 72% of them — so a batched step reads most of the model. MoE still saves FLOPs, but
          the “only active bytes” rule is a single-user rule.
        </li>
      </ul>

      <h2>The checklist</h2>
      <ol>
        <li>
          <strong>Fits?</strong> total params × bytes/param + KV (2·layers·kv_heads·head_dim·ctx·bytes) + ~10% + 1–2
          GB.
        </li>
        <li>
          <strong>Decode tok/s?</strong> bandwidth ÷ (active bytes + KV bytes read), times ~0.7.
        </li>
        <li>
          <strong>Time to first token?</strong> 2 × active params × prompt tokens ÷ (FLOP/s × ~0.5).
        </li>
        <li>
          <strong>Split across devices?</strong> Add the times; the slowest memory dominates. For MoE, put the
          always-used part on the fastest memory.
        </li>
      </ol>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt:
      'A model has 48 layers, 8 KV heads, head dimension 128 and an FP16 KV cache. How much cache does one sequence of **32,768 tokens** need?',
    options: ['≈ 6 GiB', '≈ 3 GiB', '≈ 48 GiB', '≈ 768 MiB'],
    answer: 0,
    explain:
      'Per token: $2 \\times 48 \\times 8 \\times 128 \\times 2 = 196{,}608$ bytes = 192 KiB (the 2 in front is K and V, the last 2 is bytes per FP16). Times 32,768 tokens = 6 GiB. Forgetting the K/V factor gives 3 GiB; using 64 query heads instead of 8 KV heads gives 48 GiB.',
  },
  {
    type: 'mcq',
    prompt:
      'A dense 70B model quantized to ~4.5 bits/weight (≈ 40 GB) runs on an M4 Max with ≈ 546 GB/s. What single-user decode speed should you expect at short context?',
    options: ['Roughly 10–14 tok/s', 'Roughly 40 tok/s', 'Roughly 1–2 tok/s', 'Roughly 140 tok/s'],
    answer: 0,
    explain:
      'Decode reads every weight once per token: $546 / 40 \\approx 13.7$ tok/s is the ceiling, and real kernels reach 60–85% of peak bandwidth, so about 9–12 tok/s. 140 would be the answer if only 4 GB were read per token.',
  },
  {
    type: 'mcq',
    prompt:
      'An MoE has **100B total** and **10B active** parameters, all stored at 4.25 bits/weight. On a 128 GB, 273 GB/s box, what are the weight memory and the decode ceiling (ignoring KV)?',
    options: [
      '≈ 53 GB of weights, ≈ 51 tok/s ceiling',
      '≈ 53 GB of weights, ≈ 5 tok/s ceiling',
      '≈ 5.3 GB of weights, ≈ 51 tok/s ceiling',
      '≈ 200 GB of weights — does not fit',
    ],
    answer: 0,
    explain:
      'Memory uses TOTAL params: $100 \\times 10^9 \\times 4.25/8 \\approx 53$ GB. Speed uses ACTIVE params: $10 \\times 10^9 \\times 0.53 \\approx 5.3$ GB read per token, so $273 / 5.3 \\approx 51$ tok/s before efficiency losses. 5 tok/s is what a dense 100B model would get.',
  },
  {
    type: 'mcq',
    prompt:
      'A dense 8B model must prefill a **10,000-token** prompt on hardware that sustains 100 TFLOPS. Roughly how long until the first output token?',
    options: ['≈ 1.6 s', '≈ 0.16 s', '≈ 16 s', '≈ 0.06 s (it is bandwidth-bound: 16 GB at 273 GB/s)'],
    answer: 0,
    explain:
      'Prefill is compute-bound: $2 \\times 8 \\cdot 10^9 \\times 10^4 = 1.6 \\cdot 10^{14}$ FLOPs, divided by $10^{14}$ FLOP/s = 1.6 s (plus a bit for attention). The weights are read once for all 10,000 tokens, so bandwidth is not the limit here.',
  },
];
