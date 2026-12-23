import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { FloatFormatWidget } from '../../../widgets/llm/PretrainingFloat';
import { TrainingMemoryWidget } from '../../../widgets/llm/PretrainingMemory';

export default function Lesson() {
  return (
    <>
      <p>
        Lesson 2 priced Llama 3 405B at <M>{'3.8\\times10^{25}'}</M> FLOPs. A single H100 at a realistic 40% of its
        peak would need <M>{'3.8\\times10^{25} / (9.89\\times10^{14}\\times0.4) \\approx 9.6\\times10^{10}'}</M> seconds —
        about 3,000 years. And it could not even start: the weights, gradients and optimizer state need about 6.5 TB,
        while the GPU has 80 GB. Training at scale means solving three problems at once:
      </p>
      <ul>
        <li>
          <strong>Make each operation cheaper</strong> — use fewer bits per number (mixed precision);
        </li>
        <li>
          <strong>Use thousands of GPUs at once</strong> — split the work (data parallelism);
        </li>
        <li>
          <strong>Make the model fit</strong> — split the model’s state and computation (ZeRO/FSDP, tensor, pipeline,
          context and expert parallelism).
        </li>
      </ul>

      <h2>Floating-point formats: range versus precision</h2>
      <p>
        A floating-point number stores a sign, an exponent and a mantissa (fraction):{' '}
        <M>{'(-1)^s \\times 1.m_2 \\times 2^{e - \\text{bias}}'}</M>. Exponent bits buy <strong>range</strong> (how large
        and how small a number can be); mantissa bits buy <strong>precision</strong> (how close neighbouring numbers
        are). With <M>m</M> mantissa bits, the relative gap between neighbours is <M>{'2^{-m}'}</M>.
      </p>
      <table>
        <thead>
          <tr>
            <th>format</th>
            <th>bits (s/e/m)</th>
            <th>max</th>
            <th>smallest normal</th>
            <th>
              relative step <M>{'2^{-m}'}</M>
            </th>
            <th>used for</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>FP32</td>
            <td>1/8/23</td>
            <td>
              <M>{'3.4\\times10^{38}'}</M>
            </td>
            <td>
              <M>{'1.2\\times10^{-38}'}</M>
            </td>
            <td>
              <M>{'1.2\\times10^{-7}'}</M>
            </td>
            <td>master weights, optimizer state, accumulation</td>
          </tr>
          <tr>
            <td>FP16</td>
            <td>1/5/10</td>
            <td>65,504</td>
            <td>
              <M>{'6.1\\times10^{-5}'}</M>
            </td>
            <td>
              <M>{'9.8\\times10^{-4}'}</M>
            </td>
            <td>older mixed-precision training (with loss scaling)</td>
          </tr>
          <tr>
            <td>BF16</td>
            <td>1/8/7</td>
            <td>
              <M>{'3.4\\times10^{38}'}</M>
            </td>
            <td>
              <M>{'1.2\\times10^{-38}'}</M>
            </td>
            <td>
              <M>{'7.8\\times10^{-3}'}</M>
            </td>
            <td>today’s default for weights and activations</td>
          </tr>
          <tr>
            <td>FP8 E4M3</td>
            <td>1/4/3</td>
            <td>448</td>
            <td>
              <M>{'1.6\\times10^{-2}'}</M>
            </td>
            <td>0.125</td>
            <td>forward-pass matmul inputs</td>
          </tr>
          <tr>
            <td>FP8 E5M2</td>
            <td>1/5/2</td>
            <td>57,344</td>
            <td>
              <M>{'6.1\\times10^{-5}'}</M>
            </td>
            <td>0.25</td>
            <td>gradients (need range more than precision)</td>
          </tr>
          <tr>
            <td>FP4 E2M1</td>
            <td>1/2/1</td>
            <td>6</td>
            <td>1</td>
            <td>0.5</td>
            <td>block-scaled weights (MXFP4/NVFP4)</td>
          </tr>
        </tbody>
      </table>
      <p>
        BF16 (“brain float”, from Google) is simply FP32 with the bottom 16 mantissa bits cut off: the same 8 exponent
        bits, hence the same enormous range, but only about 2–3 significant decimal digits. FP16 spends its bits the other
        way — more precision, tiny range — and that range is what made FP16 training fragile. Explore the formats:
      </p>
      <FloatFormatWidget />
      <p>
        Try 257: BF16 stores 256, because with 8 significant bits the gap between neighbours at 256 is 2. Try 70000: FP16
        overflows to infinity while BF16 is fine. Try 1e-8: FP16 underflows to zero — the classic fate of small
        gradients.
      </p>
      <h2>Mixed-precision training</h2>
      <p>
        Tensor cores multiply BF16 matrices several times faster than FP32 ones (an H100 does ~989 TFLOP/s in dense BF16
        versus ~67 TFLOP/s in plain FP32), and 16-bit numbers halve memory traffic. But simply doing <em>everything</em>{' '}
        in BF16 fails. The standard recipe (Micikevicius et al., 2018, adapted to BF16) keeps precision exactly where it
        matters:
      </p>
      <ol>
        <li>
          Keep an <strong>FP32 master copy</strong> of the weights, and Adam’s moments in FP32.
        </li>
        <li>
          Each step, cast the weights to BF16 and run forward and backward with BF16 matmuls — whose products are{' '}
          <strong>accumulated in FP32</strong> inside the tensor cores.
        </li>
        <li>
          Keep numerically sensitive operations in FP32: softmax, normalisation statistics, the loss, and the reductions
          of gradients across GPUs where possible.
        </li>
        <li>Apply the optimizer update to the FP32 master weights.</li>
      </ol>
      <p>
        Why the FP32 master weights? Because updates are tiny relative to weights. With a learning rate of{' '}
        <M>{'3\\times10^{-4}'}</M>, an Adam step changes a weight of size ~1 by about <M>{'10^{-4}'}</M>. Near 1.0 the
        gap between neighbouring BF16 numbers is <M>{'2^{-7} \\approx 0.0078'}</M> (or <M>{'2^{-8}'}</M> just below 1),
        so <M>{'1 + 10^{-4}'}</M> rounds straight back to 1. The update vanishes — every step, for every weight. This is
        called <strong>stagnation</strong>. And why FP32 accumulation? A dot product of length 4,096 adds thousands of
        terms; once the running sum is large, each new small term is below half a BF16 step and is rounded away.
      </p>
      <PyRunner
        title="Why BF16 needs FP32 master weights and accumulators"
        code={`
          import numpy as np

          def bf16(x):
              """Round float32 -> bfloat16 (round-to-nearest-even), returned as float32."""
              b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
              b = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
              return b.astype(np.uint32).view(np.float32)

          # 1) Stagnation: 1,000 updates of +1e-4 to a weight of 1.0
          w_bf16, w_master = bf16(1.0), np.float32(1.0)
          for _ in range(1000):
              w_bf16 = bf16(w_bf16 + np.float32(1e-4))      # pure BF16 weights
              w_master = w_master + np.float32(1e-4)         # FP32 master copy
          print("pure BF16 weight :", float(w_bf16))
          print("FP32 master      :", float(w_master), "-> BF16 copy for compute:", float(bf16(w_master)))

          # 2) Accumulation: sum 10,000 copies of 0.01 (true answer 100)
          acc16, acc32 = bf16(0.0), np.float32(0.0)
          for _ in range(10_000):
              acc16 = bf16(acc16 + bf16(0.01))
              acc32 = acc32 + bf16(0.01)
          print("\\nBF16 accumulator:", float(acc16), "  FP32 accumulator:", round(float(acc32), 3))

          # 3) FP16 gradient underflow and loss scaling
          grads = np.array([3e-5, 2e-7, 1e-8, 5e-9], np.float32)
          print("\\ngrads in FP16          :", grads.astype(np.float16))
          S = np.float32(2**16)                               # loss scale
          scaled = (grads * S).astype(np.float16)             # backward pass on a scaled loss
          print("scaled, unscaled in FP32:", scaled.astype(np.float32) / S)
          print("same grads in BF16      :", bf16(grads))
        `}
      />
      <p>
        The pure-BF16 weight never moves; the accumulator gets stuck at 4 (where the BF16 gap is 0.03, so adding 0.01
        rounds to nothing), while the FP32 one reaches ≈ 100.1 (0.01 itself rounds to 0.010010 in BF16); FP16 flushes
        small gradients to zero. Multiplying the loss by a large{' '}
        <strong>loss scale</strong> before backpropagation shifts all gradients up into FP16’s range, and dividing by it
        afterwards (in FP32) restores them. FP16 training needed this scale, adjusted dynamically to avoid overflow.
        BF16’s FP32-sized exponent made the whole problem disappear, which is why BF16 became the default once hardware
        supported it (TPUs, then NVIDIA A100 onwards).
      </p>
      <Callout kind="info" title="Mixed precision does not save optimizer memory">
        Notice the recipe keeps <em>more</em> state than pure FP32 training: BF16 weights and gradients (2 + 2 bytes)
        plus FP32 master weights and two Adam moments (4 + 4 + 4 bytes) = <strong>16 bytes per parameter</strong>. The
        gains are speed and activation memory. Saving state memory is the job of sharding (ZeRO, below).
      </Callout>
      <h3>FP8 and block scaling</h3>
      <p>
        H100-class GPUs run FP8 matmuls at twice the BF16 rate. With only 3 mantissa bits and (for E4M3) a maximum of
        448, a raw tensor of activations would overflow or lose its small values, so every FP8 tensor carries a{' '}
        <strong>scale factor</strong>: store <M>{'x / s'}</M> in FP8 and remember <M>s</M> in higher precision, chosen
        so the tensor’s largest value lands near the top of the FP8 range. The finer the granularity of the scales, the
        less one outlier ruins the precision of its neighbours:
      </p>
      <ul>
        <li>
          <strong>Per-tensor scaling</strong> (the first FP8 recipes): one scale per matrix; E4M3 for the forward pass,
          E5M2 for gradients.
        </li>
        <li>
          <strong>Fine-grained scaling</strong>: DeepSeek-V3 (2024) trained a 671 B MoE largely in FP8 with one scale per
          1×128 tile of activations and per 128×128 block of weights, accumulating partial sums in higher precision —
          the first widely documented FP8 pretraining run at that scale.
        </li>
        <li>
          <strong>Microscaling (MX) formats</strong>: an industry standard (OCP) where every block of 32 values shares
          one 8-bit power-of-two scale. MXFP8 and <strong>MXFP4</strong> are supported natively by NVIDIA Blackwell
          GPUs. An MXFP4 element is E2M1 — it can only be 0, 0.5, 1, 1.5, 2, 3, 4 or 6 (times the sign and the block
          scale) — which is mostly used for storing weights for inference. The “4-bit MXFP4 experts + BF16 backbone” of
          the Mistral 5 notes is exactly this: the expert weights (the bulk of the parameters) in MXFP4 blocks, the
          precision-sensitive attention, norms and embeddings in BF16 (chapter 10).
        </li>
      </ul>
      <Code lang="python" title="Block-scaled 4-bit quantisation (MXFP4-style), in a few lines">{`
        FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])           # E2M1 magnitudes

        def mxfp4(block):                                       # block: 32 values
            # shared power-of-two scale so the largest |value| fits under 6
            s = 2.0 ** np.ceil(np.log2(np.abs(block).max() / 6))
            q = block / s
            idx = np.abs(np.abs(q)[:, None] - FP4).argmin(1)   # nearest representable magnitude
            return np.sign(q) * FP4[idx] * s                    # 32 × 4 bits + one 8-bit scale
      `}</Code>

      <h2>Where the memory goes</h2>
      <p>
        Per GPU, training memory has two parts. <strong>Model state</strong> is the 16 bytes per parameter from above:
        8 B → 128 GB, 70 B → 1.1 TB, 405 B → 6.5 TB. <strong>Activations</strong> are the intermediate tensors the
        backward pass needs, which grow with sequence length × micro-batch × width × layers — roughly{' '}
        <M>{'34\\, s\\, b\\, h'}</M> bytes per layer in BF16 with FlashAttention. For an 8 B model (<M>{'h=4096'}</M>, 32
        layers) and one 8k-token sequence: <M>{'34 \\times 8192 \\times 4096 \\times 32 \\approx 37'}</M> GB.
      </p>
      <p>
        <strong>Activation checkpointing</strong> (rematerialisation) trades compute for memory: store only each layer’s
        input, and during the backward pass recompute the layer’s forward to get its internals back. Memory drops to
        about <M>{'2\\,s\\,b\\,h'}</M> bytes per layer plus one layer’s worth, at the price of one extra forward pass
        (≈ +33% compute). Selective checkpointing recomputes only cheap-but-big tensors (like attention internals).
      </p>
      <TrainingMemoryWidget />
      <p>
        Start with the 8 B model on one 80 GB GPU: model state alone is 128 GB. No amount of activation trickery fixes
        that — the state itself must be split across GPUs. That is what the rest of this lesson does.
      </p>
      <h2>Data parallelism</h2>
      <p>
        The simplest way to use many GPUs: give every GPU a full copy of the model and a different slice of the batch.
        Each computes gradients on its slice; then the GPUs <strong>average their gradients</strong> with an{' '}
        <strong>all-reduce</strong> and all apply the identical update, so the copies stay in sync. Mathematically this is
        exactly one large batch: the gradient of a mean loss is the mean of the per-slice gradients.
      </p>
      <p>
        The standard all-reduce is the <strong>ring</strong> algorithm: GPUs form a ring, the gradient is cut into{' '}
        <M>n</M> chunks, and in <M>{'2(n-1)'}</M> steps each chunk is summed around the ring and then passed around again.
        Each GPU sends and receives
      </p>
      <MB>{'2\\,\\frac{n-1}{n}\\, S \\;\\approx\\; 2S \\text{ bytes}'}</MB>
      <p>
        for a gradient of <M>S</M> bytes — independent of the number of GPUs, which is why data parallelism scales so
        well. Worked example: an 8 B model has 16 GB of BF16 gradients, so each GPU moves ~32 GB per step. Over a 400
        Gbit/s (50 GB/s) network link that takes ~0.64 s. Frameworks hide most of it by starting the all-reduce of the
        last layers’ gradients (in “buckets”) while the backward pass is still working on earlier layers.
        <Help title="Batch size: how far can data parallelism go?">
          <p>
            Each data-parallel GPU needs at least one sequence, so more GPUs means a larger global batch. Beyond a{' '}
            <strong>critical batch size</strong>, doubling the batch no longer halves the number of steps needed —
            you just waste compute. The critical batch size grows as the loss falls, which is why runs often ramp the
            batch up.
          </p>
          <p>
            Llama 3 405B started with batches of 4 M tokens (sequences of 4,096), moved to 8 M tokens (8,192-token
            sequences) after 252 M tokens, and to 16 M tokens after 2.87 T tokens. At 16 M tokens per step, 15.6 T
            tokens is still about a million optimizer steps.
          </p>
        </Help>
      </p>

      <h3>ZeRO and FSDP: stop storing copies</h3>
      <p>
        Plain data parallelism stores the full 16 bytes per parameter on every GPU — 64 copies of the same optimizer
        state on 64 GPUs. <strong>ZeRO</strong> (Rajbhandari et al., 2020, DeepSpeed) removes the redundancy by
        sharding it: GPU <M>i</M> owns 1/<M>n</M> of everything.
      </p>
      <table>
        <thead>
          <tr>
            <th>stage</th>
            <th>sharded</th>
            <th>bytes / param per GPU</th>
            <th>70 B model on 64 GPUs</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>plain DP</td>
            <td>nothing</td>
            <td>16</td>
            <td>1,120 GB</td>
          </tr>
          <tr>
            <td>ZeRO-1</td>
            <td>optimizer state (master + m + v)</td>
            <td>
              <M>{'4 + 12/n'}</M>
            </td>
            <td>293 GB</td>
          </tr>
          <tr>
            <td>ZeRO-2</td>
            <td>+ gradients</td>
            <td>
              <M>{'2 + 14/n'}</M>
            </td>
            <td>155 GB</td>
          </tr>
          <tr>
            <td>ZeRO-3 / FSDP</td>
            <td>+ weights</td>
            <td>
              <M>{'16/n'}</M>
            </td>
            <td>17.5 GB</td>
          </tr>
        </tbody>
      </table>
      <p>
        With ZeRO-3 (PyTorch’s <strong>FSDP</strong> is the same idea), no GPU holds the full model. Before computing a
        layer, the GPUs <strong>all-gather</strong> its weights, use them, and throw them away; after the backward pass
        they <strong>reduce-scatter</strong> the gradients so each GPU ends up with the summed gradient for just its own
        shard, which it uses to update its shard of the weights and optimizer state. Communication rises to about 1.5×
        that of plain data parallelism, but memory per GPU falls by <M>n</M>.
      </p>
      <Code lang="python" title="FSDP in PyTorch (sketch)">{`
        import torch
        from torch.distributed.fsdp import fully_shard   # FSDP2 API (PyTorch 2.4+)

        model = Transformer(cfg)
        for block in model.layers:          # shard each block separately, so only one
            fully_shard(block)              # block's full weights exist at a time
        fully_shard(model)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        for batch in loader:                # each rank gets a different slice of the data
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(batch.inputs, batch.targets)
            loss.backward()                 # reduce-scatter of gradients happens here
            opt.step(); opt.zero_grad()     # each rank updates only its own shard
      `}</Code>
      <h2>Tensor parallelism: split every matrix</h2>
      <p>
        ZeRO-3 still makes each GPU compute whole layers, with whole activations. When a single layer is too big or too
        slow, <strong>tensor parallelism</strong> (Megatron-LM, Shoeybi et al., 2019) splits the matrix multiplications
        themselves across <M>t</M> GPUs. The trick for the FFN <M>{'y = \\phi(xW_1)\\,W_2'}</M>:
      </p>
      <ul>
        <li>
          Split <M>{'W_1'}</M> by <strong>columns</strong>: GPU <M>i</M> computes <M>{'\\phi(x W_1^{(i)})'}</M>, its own
          slice of the hidden units. The nonlinearity acts elementwise, so no communication is needed.
        </li>
        <li>
          Split <M>{'W_2'}</M> by <strong>rows</strong> to match: GPU <M>i</M> multiplies its hidden slice by its rows,
          producing a full-size but <em>partial</em> output.
        </li>
        <li>
          One <strong>all-reduce</strong> sums the partial outputs: <M>{'y = \\sum_i \\phi(xW_1^{(i)})\\,W_2^{(i)}'}</M>.
        </li>
      </ul>
      <p>
        Attention splits the same way along heads: each GPU owns some heads’ <M>{'W_Q, W_K, W_V'}</M> columns and the
        matching rows of <M>{'W_O'}</M>. So each transformer block needs just two all-reduces in the forward pass (and two
        in the backward), and every GPU stores only <M>{'1/t'}</M> of the weights.
      </p>
      <PyRunner
        title="Megatron-style tensor parallelism, checked in NumPy"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)
          n, d, d_ff, t = 4, 8, 32, 4                 # tokens, width, hidden, TP degree
          x  = rng.normal(size=(n, d))
          W1 = rng.normal(size=(d, d_ff)) / np.sqrt(d)
          W2 = rng.normal(size=(d_ff, d)) / np.sqrt(d_ff)
          gelu = lambda z: 0.5 * z * (1 + np.tanh(0.79788456 * (z + 0.044715 * z**3)))

          y_ref = gelu(x @ W1) @ W2                   # one GPU

          W1_shards = np.split(W1, t, axis=1)         # column-parallel
          W2_shards = np.split(W2, t, axis=0)         # row-parallel
          partials = [gelu(x @ a) @ b for a, b in zip(W1_shards, W2_shards)]   # on GPU i, no comms
          y_tp = sum(partials)                        # the all-reduce

          print("max |difference|:", np.abs(y_tp - y_ref).max())
          print("weights per GPU:", W1_shards[0].size + W2_shards[0].size, "of", W1.size + W2.size)

          # The wrong split: cutting W1 by rows needs a sum BEFORE the nonlinearity
          rows = np.split(W1, t, axis=0); xs = np.split(x, t, axis=1)
          wrong = sum(gelu(xi @ wi) for xi, wi in zip(xs, rows)) @ W2
          print("row-split W1 (sum after gelu) error:", np.abs(wrong - y_ref).max().round(3))
        `}
      />
      <p>
        The catch is communication volume: an all-reduce of the full activation tensor twice per layer, on the critical
        path, every micro-batch. That only works over very fast links — NVLink inside one server (~900 GB/s per H100)
        rather than the network between servers (~50 GB/s per GPU). So tensor parallelism is almost always limited to{' '}
        <M>{'t \\le 8'}</M>, the GPUs of one node. <strong>Sequence parallelism</strong> extends it to the norms and
        dropout between the matmuls, splitting those activations along the sequence so they are not replicated.
      </p>

      <h2>Pipeline parallelism: split the layers</h2>
      <p>
        To cross node boundaries with little communication, cut the model by depth: with <M>p</M> pipeline stages, stage 1
        holds layers 1–8, stage 2 layers 9–16, and so on. Only the activations at the cut points travel between GPUs —
        small compared with gradients or weights. The problem is idle time: stage 4 waits for stages 1–3 before it can
        start. The fix is to split each batch into <M>m</M> <strong>micro-batches</strong> that flow through the pipeline
        one after another, so stages work on different micro-batches at the same time. The idle fraction (the{' '}
        <strong>bubble</strong>) of the classic schedules is
      </p>
      <MB>{'\\text{bubble} = \\frac{p - 1}{m + p - 1}'}</MB>
      <p>
        With <M>{'p = 16'}</M> stages and <M>{'m = 64'}</M> micro-batches, <M>{'15/79 \\approx 19\\%'}</M> of GPU time is
        idle; with <M>{'m = 128'}</M>, about 10.5%. More micro-batches shrink the bubble but need a larger global batch.
        The “1F1B” schedule (alternate one forward and one backward micro-batch) caps how many micro-batches’ activations
        each stage must hold, and <em>interleaved</em> schedules give each GPU several non-adjacent chunks of layers to
        shrink the bubble further. DeepSeek’s DualPipe overlaps forward and backward micro-batches so that communication
        hides behind computation.
      </p>
      <Code lang="text" title="GPipe-style schedule, p = 4 stages, m = 4 micro-batches (F = forward, B = backward, . = idle)">{`
        stage 1: F1 F2 F3 F4 .  .  .  .  .  .  B4 B3 B2 B1
        stage 2: .  F1 F2 F3 F4 .  .  .  .  B4 B3 B2 B1 .
        stage 3: .  .  F1 F2 F3 F4 .  .  B4 B3 B2 B1 .  .
        stage 4: .  .  .  F1 F2 F3 F4 B4 B3 B2 B1 .  .  .
      `}</Code>
      <h2>Context and expert parallelism</h2>
      <p>Two more axes appear in modern runs:</p>
      <ul>
        <li>
          <strong>Context parallelism</strong> splits one long sequence across GPUs. Each GPU holds a chunk of the
          queries; keys and values are passed around a ring (“ring attention”) or all-gathered so every query still sees
          every earlier key. It matters for the long-context stage, when a single 128k-token sequence’s activations no
          longer fit on one GPU.
        </li>
        <li>
          <strong>Expert parallelism</strong> places different experts of a mixture-of-experts layer on different GPUs.
          Tokens are sent to the GPUs holding their chosen experts and the results sent back — two{' '}
          <strong>all-to-all</strong> exchanges per MoE layer. With 512 routed experts, as in the Mistral 5 notes, this is
          the only practical way to store them; chapter 8 covers the load-balancing problems it creates.
        </li>
      </ul>

      <h2>Putting it together: 4D parallelism</h2>
      <p>
        Real runs combine all of these, nesting the bandwidth-hungry ones inside a node and the communication-light ones
        across the cluster:
      </p>
      <table>
        <thead>
          <tr>
            <th>axis</th>
            <th>splits</th>
            <th>communication</th>
            <th>where it lives</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>tensor (TP)</td>
            <td>each matrix</td>
            <td>all-reduce of activations, every layer</td>
            <td>inside a node (NVLink)</td>
          </tr>
          <tr>
            <td>context (CP)</td>
            <td>the sequence</td>
            <td>K/V exchange in attention</td>
            <td>inside or across nearby nodes</td>
          </tr>
          <tr>
            <td>expert (EP)</td>
            <td>the experts of MoE layers</td>
            <td>all-to-all of tokens</td>
            <td>across nodes, carefully placed</td>
          </tr>
          <tr>
            <td>pipeline (PP)</td>
            <td>the layers</td>
            <td>point-to-point activations at stage boundaries</td>
            <td>across nodes</td>
          </tr>
          <tr>
            <td>data (DP / FSDP)</td>
            <td>the batch (+ sharded state)</td>
            <td>gradient all-reduce or reduce-scatter, once per step</td>
            <td>outermost, across the whole cluster</td>
          </tr>
        </tbody>
      </table>
      <p>
        Llama 3 405B, for example, used TP = 8, PP = 16 and DP = 128 (with FSDP-style sharding), so{' '}
        <M>{'8 \\times 16 \\times 128 = 16{,}384'}</M> H100s, adding CP = 16 for the long-context stage. Choosing these
        degrees is an optimisation problem of its own: maximise MFU subject to memory, with the constraint that every
        axis multiplies the others.
        <Help title="Why MFU is only ~40%">
          <p>Even in a well-tuned run, a GPU spends a large share of its time not doing matmuls at peak speed:</p>
          <ul>
            <li>communication that cannot be overlapped (TP all-reduces sit on the critical path);</li>
            <li>pipeline bubbles;</li>
            <li>memory-bound operations — norms, activation functions, softmax, optimizer steps — that move data rather than compute;</li>
            <li>recomputation from activation checkpointing (real work that MFU does not count);</li>
            <li>stragglers: in a synchronous step, everyone waits for the slowest GPU.</li>
          </ul>
          <p>
            Fused kernels (FlashAttention, fused norms), better overlap and FP8 all push MFU up; at 16,000 GPUs, every
            percentage point is worth hundreds of GPUs.
          </p>
        </Help>
      </p>

      <h2>Things break</h2>
      <p>
        At this scale failures are routine. During a 54-day period of Llama 3 405B pretraining, Meta counted 466 job
        interruptions — about eight a day — most of them hardware: failing GPUs, memory errors, network links. Every
        synchronous step depends on all 16,384 GPUs, so one failure stops everything. Defences:
      </p>
      <ul>
        <li>
          <strong>Frequent checkpoints</strong> of the sharded model and optimizer state, written asynchronously so
          training does not wait, plus automatic restart on spare nodes.
        </li>
        <li>
          <strong>Determinism of the data order</strong>, so a restarted run sees exactly the batches it would have seen.
        </li>
        <li>
          <strong>Loss-spike handling</strong>: monitor loss and gradient norms; if the loss explodes, roll back to an
          earlier checkpoint and skip or reorder the offending batches. Architecture choices such as QK-norm, z-loss on
          logits and careful initialisation reduce how often this happens.
        </li>
        <li>
          <strong>Silent data corruption</strong>: occasionally a faulty GPU computes wrong numbers without crashing;
          large runs add checks to detect and evict such machines.
        </li>
      </ul>
      <Callout kind="tip" title="The same ideas at inference time">
        Everything here reappears when serving: BF16 / FP8 / FP4 formats with block scales (chapter 10), tensor
        parallelism to split a big model across the GPUs of one server, expert parallelism for MoE, and memory
        accounting — except that at inference there are no gradients or optimizer states, and the activation memory is
        replaced by the KV cache (chapter 6).
      </Callout>

      <h2>Summary</h2>
      <ul>
        <li>
          Exponent bits give range, mantissa bits give precision (<M>{'2^{-m}'}</M>). BF16 = FP32’s range with 7 mantissa
          bits; FP16 has more precision but overflows above 65,504 and underflows small gradients.
        </li>
        <li>
          Mixed precision: BF16 matmuls with FP32 accumulation, FP32 master weights and Adam state (16 bytes/param),
          sensitive ops in FP32. FP8 and MX formats need per-block scale factors.
        </li>
        <li>
          Data parallelism replicates the model and all-reduces gradients (~2S bytes per GPU per step); ZeRO/FSDP shards
          optimizer state, gradients and weights, cutting state memory by the DP degree.
        </li>
        <li>
          Tensor parallelism splits matrices (column- then row-parallel, one all-reduce per sublayer) inside a node;
          pipeline parallelism splits layers across nodes at the cost of a <M>{'(p-1)/(m+p-1)'}</M> bubble.
        </li>
        <li>
          Context and expert parallelism complete the picture; big runs combine them all and still reach only ~40% MFU,
          while surviving several hardware failures a day.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Why did BF16 largely replace FP16 for training?',
    options: [
      'It has the same 8 exponent bits as FP32, so gradients and activations rarely overflow or underflow and no loss scaling is needed',
      'It has more mantissa bits than FP16, so it is more precise',
      'It uses fewer bits than FP16',
      'It does not need tensor cores',
    ],
    answer: 0,
    explain: 'BF16 trades precision (7 mantissa bits vs FP16’s 10) for range (max ≈ $3.4\\times10^{38}$ vs 65,504). Range was the problem in practice.',
  },
  {
    type: 'mcq',
    prompt: 'A weight equals 1.0 and the optimizer adds $5\\times10^{-4}$ to it every step. What happens if the weight is stored only in BF16?',
    options: [
      'Nothing: the update is below half the BF16 spacing near 1, so it rounds away every step',
      'It grows by exactly $5\\times10^{-4}$ per step',
      'It overflows',
      'It becomes NaN',
    ],
    answer: 0,
    explain: 'Above 1.0 BF16 neighbours are $2^{-7} \\approx 0.0078$ apart; $1 + 0.0005$ rounds back to 1. An FP32 master copy accumulates the small updates instead.',
  },
  {
    type: 'mcq',
    prompt: 'With ZeRO-3 / FSDP on 32 GPUs, roughly how much model-state memory does each GPU need for a 13 B-parameter model trained with mixed-precision Adam?',
    options: ['6.5 GB', '208 GB', '26 GB', '52 GB'],
    answer: 0,
    explain: '16 bytes × 13 B = 208 GB in total; ZeRO-3 shards weights, gradients and optimizer state, so each of 32 GPUs holds 208 / 32 = 6.5 GB (plus activations).',
  },
  {
    type: 'mcq',
    prompt: 'In Megatron tensor parallelism for an FFN, why is the first matrix split by **columns** and the second by **rows**?',
    options: [
      'Each GPU then gets complete hidden units, applies the elementwise nonlinearity locally, and only one all-reduce is needed at the end',
      'Column splits use less memory than row splits',
      'It makes the FFN equivalent to attention',
      'Row splits of the first matrix would need no communication at all',
    ],
    answer: 0,
    explain: 'Splitting $W_1$ by rows would give partial sums that must be added before the nonlinearity — an extra all-reduce. Column-then-row needs a single all-reduce per sublayer.',
  },
  {
    type: 'mcq',
    prompt: 'A pipeline has 8 stages and processes 24 micro-batches per step. What fraction of time is lost to the bubble?',
    options: ['≈ 23%', '≈ 33%', '≈ 8%', '≈ 50%'],
    answer: 0,
    explain: '$(p-1)/(m+p-1) = 7/31 \\approx 0.226$.',
  },
];
