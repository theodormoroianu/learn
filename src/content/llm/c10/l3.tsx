import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';

export default function Lesson() {
  return (
    <>
      <p>
        You have a good open-weights model running locally. Now you want it to speak your company’s JSON dialect,
        follow your house style, or get much better at one narrow task. Pretraining is out of the question, and even
        <em> full</em> fine-tuning (updating every weight) of an 8B model needs more memory than most people have.
        <strong> LoRA</strong> gets around this by freezing the original weights and training a tiny low-rank
        “patch” next to them. <strong>QLoRA</strong> goes further and stores the frozen weights in 4 bits. Together
        they let you fine-tune a 70B model on one 48 GB card, or an 8B model on a gaming GPU.
      </p>

      <h2>Why full fine-tuning is so expensive</h2>
      <p>
        Recall the training-memory bookkeeping from the mixed-precision lesson. With mixed-precision Adam, every
        trainable parameter costs about <strong>16 bytes</strong> of model state:
      </p>
      <table>
        <thead>
          <tr>
            <th>item</th>
            <th>format</th>
            <th>bytes / param</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>weights used in the forward/backward pass</td>
            <td>BF16</td>
            <td>2</td>
          </tr>
          <tr>
            <td>gradients</td>
            <td>BF16</td>
            <td>2</td>
          </tr>
          <tr>
            <td>FP32 master copy of the weights</td>
            <td>FP32</td>
            <td>4</td>
          </tr>
          <tr>
            <td>Adam first moment <M>{'m'}</M></td>
            <td>FP32</td>
            <td>4</td>
          </tr>
          <tr>
            <td>Adam second moment <M>{'v'}</M></td>
            <td>FP32</td>
            <td>4</td>
          </tr>
          <tr>
            <td>
              <strong>total</strong>
            </td>
            <td />
            <td>
              <strong>16</strong>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        For an 8B model that is <M>{'8\\times10^9 \\times 16 = 128'}</M> GB before a single activation is stored.
        For 70B it is 1.12 TB: a multi-node job. Only 2 of those 16 bytes are actually needed to <em>run</em> the
        model; the other 14 exist because the weights are being trained. So the obvious lever is: train far fewer
        parameters.
      </p>
      <Callout kind="info" title="The key observation">
        Optimizer state, gradients and master weights scale with the number of <em>trainable</em> parameters, not
        with the size of the model. If only 0.5% of the parameters are trainable, those 14 bytes/param shrink to
        almost nothing, and what remains is the frozen weights (2 bytes/param in BF16, ~0.5 in 4-bit) plus
        activations.
      </Callout>
      <p>
        Activations still have to be stored for the backward pass (gradients must flow <em>through</em> the frozen
        layers to reach the adapters in earlier layers), so they do not disappear. But with short sequences, small
        micro-batches and activation checkpointing they are usually a few GB.
      </p>

      <h2>The LoRA idea: the update is low-rank</h2>
      <p>
        Fine-tuning changes a pretrained weight matrix <M>{'W_0 \\in \\mathbb{R}^{d_{out}\\times d_{in}}'}</M> to{' '}
        <M>{'W_0 + \\Delta W'}</M>. Empirically, for adapting an already-capable model to a new task, the useful{' '}
        <M>{'\\Delta W'}</M> has a low “intrinsic rank”: most of its energy lives in a handful of directions. LoRA
        (Hu et al., 2021, “Low-Rank Adaptation”) bakes that in by <em>forcing</em> the update to have rank at most{' '}
        <M>{'r'}</M>:
      </p>
      <MB>{'W \\;=\\; W_0 \\;+\\; \\frac{\\alpha}{r}\\, B A, \\qquad B \\in \\mathbb{R}^{d_{out}\\times r},\\; A \\in \\mathbb{R}^{r\\times d_{in}},\\; r \\ll d'}</MB>
      <p>
        <M>{'W_0'}</M> is frozen. Only <M>{'A'}</M> and <M>{'B'}</M> are trained. In the forward pass you never build{' '}
        <M>{'BA'}</M>; you compute two thin matmuls on the side:
      </p>
      <MB>{'h \\;=\\; W_0 x \\;+\\; \\frac{\\alpha}{r}\\, B\\,(A x)'}</MB>
      <p>
        <M>{'Ax'}</M> squeezes the <M>{'d_{in}'}</M>-dimensional input down to <M>{'r'}</M> numbers (“which of my{' '}
        <M>{'r'}</M> directions is this input pointing along?”), and <M>{'B'}</M> expands those <M>{'r'}</M> numbers
        back into a correction to the output.
      </p>

      <h3>Initialisation: B = 0, so training starts at the base model</h3>
      <p>
        <M>{'A'}</M> is initialised randomly (Kaiming-uniform in the reference code, like a normal linear layer) and{' '}
        <M>{'B'}</M> is initialised to <strong>zero</strong>. So at step 0, <M>{'BA = 0'}</M> and the model is
        exactly the pretrained model: no damage on the first step, and fine-tuning is a smooth departure from a known
        good point.
      </p>
      <Help title="Why not initialise both to zero?">
        If both were zero, the gradients would be zero too: <M>{'\\partial L/\\partial B = g\\,(Ax)^T = 0'}</M> since{' '}
        <M>{'Ax = 0'}</M>, and <M>{'\\partial L/\\partial A = B^T g\\, x^T = 0'}</M> since <M>{'B = 0'}</M>. Nothing
        would ever move. With random <M>{'A'}</M> and zero <M>{'B'}</M>, <M>{'B'}</M> gets a nonzero gradient right
        away (because <M>{'Ax \\neq 0'}</M>), and once <M>{'B'}</M> is nonzero, <M>{'A'}</M> starts learning too. (The
        reverse — zero <M>{'A'}</M>, random <M>{'B'}</M> — also works; the convention just has to break the symmetry.)
      </Help>

      <h3>What α/r is for</h3>
      <p>
        The factor <M>{'\\alpha/r'}</M> is a fixed scale, not trained. Its job is to keep the effective learning rate
        of the update roughly stable when you change <M>{'r'}</M>: with more rank, each direction contributes less, so
        you can try <M>{'r=8'}</M> and <M>{'r=32'}</M> without re-tuning the learning rate from scratch. In practice
        people pick <M>{'\\alpha'}</M> as a small multiple of <M>{'r'}</M> — <M>{'\\alpha = r'}</M> (scale 1) or{' '}
        <M>{'\\alpha = 2r'}</M> (scale 2) are the common defaults.
      </p>
      <Help title="rsLoRA: dividing by √r instead of r">
        For large ranks, <M>{'\\alpha/r'}</M> shrinks the update so much that high-rank adapters learn slowly and end
        up no better than low-rank ones. “Rank-stabilized LoRA” (Kalajdzievski, 2023) argues the right scale is{' '}
        <M>{'\\alpha/\\sqrt{r}'}</M>, which keeps the output magnitude stable as <M>{'r'}</M> grows. PEFT exposes it
        as <code>use_rslora=True</code>. It matters mostly when you go to <M>{'r \\ge 64'}</M>.
      </Help>

      <h2>Worked example: how many parameters?</h2>
      <p>
        Take one square projection with <M>{'d_{in} = d_{out} = d = 4096'}</M> (a query projection in an 8B-class
        model) and rank <M>{'r = 16'}</M>:
      </p>
      <table>
        <thead>
          <tr>
            <th />
            <th>shape</th>
            <th>parameters</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>full <M>{'\\Delta W'}</M></td>
            <td>4096 × 4096</td>
            <td>16,777,216</td>
          </tr>
          <tr>
            <td>
              <M>{'A'}</M>
            </td>
            <td>16 × 4096</td>
            <td>65,536</td>
          </tr>
          <tr>
            <td>
              <M>{'B'}</M>
            </td>
            <td>4096 × 16</td>
            <td>65,536</td>
          </tr>
          <tr>
            <td>
              <strong>LoRA total</strong>
            </td>
            <td>
              <M>{'r(d_{in}+d_{out})'}</M>
            </td>
            <td>
              <strong>131,072 (0.78%)</strong>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        A factor of 128 fewer trainable numbers for this matrix. In general the ratio is{' '}
        <M>{'r(d_{in}+d_{out}) / (d_{in}d_{out})'}</M>, which for square matrices is <M>{'2r/d'}</M>.
      </p>
      <p>
        Now the whole model. A Llama-3-8B-shaped model has 32 layers, <M>{'d = 4096'}</M>, grouped-query attention
        with 8 KV heads of size 128 (so K and V project to 1024), and a SwiGLU MLP with hidden size 14,336. Putting a
        rank-16 adapter on <em>every</em> linear layer in a block:
      </p>
      <table>
        <thead>
          <tr>
            <th>matrix</th>
            <th>
              <M>{'d_{in} \\to d_{out}'}</M>
            </th>
            <th>
              LoRA params <M>{'16(d_{in}+d_{out})'}</M>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>q_proj, o_proj</td>
            <td>4096 → 4096</td>
            <td>131,072 each</td>
          </tr>
          <tr>
            <td>k_proj, v_proj</td>
            <td>4096 → 1024</td>
            <td>81,920 each</td>
          </tr>
          <tr>
            <td>gate_proj, up_proj</td>
            <td>4096 → 14336</td>
            <td>294,912 each</td>
          </tr>
          <tr>
            <td>down_proj</td>
            <td>14336 → 4096</td>
            <td>294,912</td>
          </tr>
          <tr>
            <td>
              <strong>per layer</strong>
            </td>
            <td />
            <td>
              <strong>1,310,720</strong>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        Times 32 layers: <strong>≈ 41.9M trainable parameters</strong>, about 0.52% of 8B. Their training state
        costs <M>{'41.9\\text{M} \\times 16 \\approx 0.67'}</M> GB instead of 128 GB. The saved adapter (BF16{' '}
        <M>{'A'}</M> and <M>{'B'}</M> only) is ~84 MB — small enough to email, version in git-lfs, or keep dozens of
        on one server.
      </p>

      <h2>Which matrices to adapt</h2>
      <p>
        The original LoRA paper adapted only the attention <M>{'W_q'}</M> and <M>{'W_v'}</M> and found that enough
        for GPT-3 on its benchmarks. Later work (notably the QLoRA paper) found that adapting{' '}
        <strong>all linear layers</strong> — attention and MLP — is what it takes to match full fine-tuning
        quality, and it is now the default recommendation. The MLP holds most of the parameters and much of the
        “knowledge”, so leaving it frozen limits how much behaviour can change.
      </p>
      <ul>
        <li>
          <strong>Usually adapted:</strong> q, k, v, o, gate, up, down projections.
        </li>
        <li>
          <strong>Usually left alone:</strong> embeddings and the LM head (huge: vocab × d), and norms. Exception: if
          you add new special tokens, their embedding rows must be trained (PEFT’s <code>modules_to_save</code> or
          <code> trainable_token_indices</code>).
        </li>
        <li>
          <strong>MoE models:</strong> adapting every routed expert multiplies adapter count by the number of
          experts. Common choices are adapting attention plus the shared expert only, or the router-independent
          dense parts; it is a quality/memory trade-off worth testing.
        </li>
      </ul>

      <h2>Choosing rank and alpha</h2>
      <table>
        <thead>
          <tr>
            <th>
              rank <M>{'r'}</M>
            </th>
            <th>typical use</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>4–8</td>
            <td>style, format, persona; small datasets (hundreds of examples)</td>
          </tr>
          <tr>
            <td>16–32</td>
            <td>the sensible default for most instruction / task tuning</td>
          </tr>
          <tr>
            <td>64–256</td>
            <td>large datasets, new domains or languages, closing the gap to full fine-tuning</td>
          </tr>
        </tbody>
      </table>
      <p>
        Rank caps <em>capacity</em>: how many independent directions the update can use. Too low and the adapter
        underfits complex tasks; too high mostly costs memory and invites overfitting on small data. Learning rate
        matters more than rank: LoRA typically wants a <strong>higher</strong> LR than full fine-tuning — around{' '}
        <M>{'1\\text{–}2\\times10^{-4}'}</M> with AdamW is a common starting point, versus ~<M>{'10^{-5}'}</M> for
        full fine-tuning — because the adapter starts at zero and has to grow.
      </p>
      <Callout kind="tip" title="A safe default">
        <M>{'r = 16'}</M>, <M>{'\\alpha = 32'}</M>, all linear layers, LR <M>{'2\\times10^{-4}'}</M> with warmup and
        cosine decay, dropout 0–0.05. Change one thing at a time, and look at the eval set, not the training loss.
      </Callout>

      <h2>Merging: zero extra cost at inference</h2>
      <p>
        Because the update is just a matrix added to <M>{'W_0'}</M>, after training you can fold it in once:
      </p>
      <MB>{'W_{\\text{merged}} = W_0 + \\frac{\\alpha}{r} BA'}</MB>
      <p>
        The merged model has exactly the original shapes and the original speed — no extra matmuls, no extra
        latency. This is a real advantage over older adapter methods that inserted extra layers in series. You can
        then quantize the merged model to GGUF or MXFP4 like any other checkpoint.
      </p>
      <p>
        Or you can <em>not</em> merge, and keep one frozen base with many small adapters. Servers like vLLM support{' '}
        <strong>multi-LoRA</strong> serving: each request names its adapter, and batched kernels apply the right{' '}
        <M>{'B(Ax)'}</M> per sequence. One 16 GB base plus fifty 84 MB adapters beats fifty separate fine-tuned
        copies.
      </p>
      <Help title="Merging into a quantized base">
        If you trained against a 4-bit base (QLoRA, below), <M>{'BA'}</M> is a BF16 matrix that does not fit the
        4-bit grid. The usual route is: dequantize the base to BF16, add <M>{'(\\alpha/r)BA'}</M>, and then either
        ship BF16 or re-quantize. Re-quantizing adds its own small rounding error on top of the one the adapter
        learned to compensate for, so evaluate the merged, re-quantized model — not just the adapter in training.
      </Help>

      <h2>QLoRA: freeze the base in 4 bits</h2>
      <p>
        With LoRA, the dominant memory term is now the frozen base itself: 2 bytes/param in BF16, so 16 GB for 8B and
        140 GB for 70B. <strong>QLoRA</strong> (Dettmers et al., 2023) stores that frozen base in 4 bits while
        keeping the adapters and all computation in BF16. Gradients still flow <em>through</em> the quantized layers
        to reach the adapters; they just never update the 4-bit weights. Three ideas make it work:
      </p>

      <h3>1. NF4: a 4-bit format shaped like the weights</h3>
      <p>
        Pretrained weights in a block are roughly normally distributed around zero. Plain INT4 spaces its 16 levels
        evenly, wasting levels in the tails where few weights live. <strong>NF4 (4-bit NormalFloat)</strong> places
        its 16 levels at quantiles of a standard normal, so each level is used about equally often — the
        information-theoretically sensible choice for Gaussian data. Weights are quantized in blocks of 64 with one
        absmax scale per block (exactly the block-scale idea from the quantization lesson). In the forward pass each
        layer’s weights are dequantized to BF16 on the fly, the matmul runs in BF16, and the BF16 copy is thrown away.
      </p>

      <h3>2. Double quantization: quantize the scales too</h3>
      <p>
        One FP32 scale per 64 weights costs <M>{'32/64 = 0.5'}</M> extra bits per weight — 12.5% on top of 4 bits.
        QLoRA quantizes those scales to 8 bits in blocks of 256 (with one FP32 scale-of-scales per block):
      </p>
      <MB>{'\\underbrace{\\tfrac{32}{64}}_{\\text{plain}} = 0.5 \\text{ bits} \\quad\\longrightarrow\\quad \\underbrace{\\tfrac{8}{64} + \\tfrac{32}{64\\cdot 256}}_{\\text{double-quantized}} \\approx 0.127 \\text{ bits}'}</MB>
      <p>
        Saving ~0.37 bits per parameter sounds tiny, but on a 65B model it is about 3 GB — the difference between
        fitting on a 48 GB card or not.
      </p>

      <h3>3. Paged optimizers: survive memory spikes</h3>
      <p>
        Long sequences with activation checkpointing cause occasional memory spikes that would OOM an otherwise-fitting
        run. QLoRA allocates the optimizer state in NVIDIA <strong>unified memory</strong>, which the driver can page
        out to CPU RAM when the GPU runs short and page back in when the optimizer step needs it. Normally nothing is
        paged; it is insurance for the worst batch.
      </p>

      <table>
        <thead>
          <tr>
            <th>approx. memory to fine-tune</th>
            <th>8B</th>
            <th>70B</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>full fine-tune (16 B/param + activations)</td>
            <td>~130 GB+</td>
            <td>~1.1 TB+</td>
          </tr>
          <tr>
            <td>LoRA, BF16 base</td>
            <td>~18–24 GB</td>
            <td>~150 GB</td>
          </tr>
          <tr>
            <td>QLoRA, NF4 base</td>
            <td>~6–10 GB</td>
            <td>~40–48 GB</td>
          </tr>
        </tbody>
      </table>
      <p>
        The QLoRA paper’s headline result: a 65B model fine-tuned on a single 48 GB GPU, matching 16-bit LoRA and
        full fine-tuning quality on their benchmarks. The ranges above depend on sequence length, batch size and
        checkpointing; use them as orders of magnitude.
      </p>
      <Callout kind="warn" title="QLoRA trades speed for memory">
        Dequantizing every weight on every forward and backward pass costs time: QLoRA steps are typically slower
        than BF16 LoRA. If the BF16 base fits, plain LoRA is faster. Use QLoRA when it is the difference between
        fitting and not fitting.
      </Callout>

      <h2>A LoRA layer in PyTorch</h2>
      <p>The whole idea fits in a few lines. This wraps an existing <code>nn.Linear</code>:</p>
      <Code lang="python" title="lora.py">{`
import math, torch, torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():        # freeze W0 (and bias)
            p.requires_grad_(False)
        d_in, d_out = base.in_features, base.out_features
        self.A = nn.Parameter(torch.empty(r, d_in))
        self.B = nn.Parameter(torch.zeros(d_out, r))   # B = 0  ->  BA = 0 at start
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.merged = False

    def forward(self, x):
        y = self.base(x)                         # W0 x  (frozen)
        if not self.merged:
            y = y + self.scale * (self.drop(x) @ self.A.T @ self.B.T)
        return y

    @torch.no_grad()
    def merge(self):                             # fold into W0: zero inference cost
        self.base.weight += self.scale * (self.B @ self.A).to(self.base.weight.dtype)
        self.merged = True

def add_lora(model, targets=("q_proj","k_proj","v_proj","o_proj",
                             "gate_proj","up_proj","down_proj"), **kw):
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(mod, child_name, LoRALinear(child, **kw))
    return model

# Only A and B reach the optimizer -> Adam state for ~0.5% of params.
# opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
`}</Code>
      <p>
        Note the order of operations in <code>forward</code>: <code>x @ A.T</code> first produces an{' '}
        <M>{'r'}</M>-wide tensor, then <code>@ B.T</code> expands it. Computing <code>B @ A</code> first would
        materialise a full <M>{'d_{out}\\times d_{in}'}</M> matrix every step, throwing away the savings.
      </p>
      <Help title="What the libraries do for you">
        In practice you use Hugging Face <strong>PEFT</strong> (<code>LoraConfig(r=16, lora_alpha=32,
        target_modules="all-linear")</code>) on top of a model loaded with <strong>bitsandbytes</strong>{' '}
        (<code>BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16)</code>) for QLoRA, and an optimizer like{' '}
        <code>paged_adamw_8bit</code>. Trainers such as TRL’s <code>SFTTrainer</code>, Axolotl and Unsloth wrap all
        of this, plus gradient checkpointing and sequence packing. The mechanics are exactly the snippet above.
      </Help>

      <h2>A practical recipe</h2>
      <ol>
        <li>
          <strong>Start from an instruct model</strong> of the right size, using its own chat template for every
          example. Train on the assistant turns only (mask the prompt tokens out of the loss), as in the SFT lesson.
        </li>
        <li>
          <strong>Data beats everything.</strong> A few hundred to a few thousand clean, consistent, representative
          examples are enough for format and style; domain or skill changes want 10k+. Ten bad examples teach the
          model ten bad habits. Deduplicate and hold out an eval set <em>before</em> you start.
        </li>
        <li>
          <strong>Epochs: 1–3.</strong> Small datasets overfit fast. The signature is training loss still falling
          while eval loss turns upward, and outputs that parrot training examples verbatim.
        </li>
        <li>
          <strong>Evaluate on the task, not the loss.</strong> Run held-out prompts through the model and score them
          (exact match, JSON validity, a rubric, or an LLM judge). Also re-run a few general prompts to check you
          have not broken broad abilities — the base is frozen, but the adapter can still override it
          (“catastrophic forgetting” is milder with LoRA than full fine-tuning, but not zero).
        </li>
        <li>
          <strong>Compare against the baseline</strong>: the same base model with a good prompt and few-shot
          examples. If the fine-tune does not clearly beat that, you have learned something cheap.
        </li>
      </ol>
      <p>
        A worked budget: 2,000 examples × ~600 tokens = 1.2M tokens per epoch. Training FLOPs are roughly{' '}
        <M>{'6 \\times N \\times \\text{tokens}'}</M> for the full model, but with frozen weights you skip the
        weight-gradient matmuls of the base, so it is closer to <M>{'4N'}</M> per token:{' '}
        <M>{'4 \\times 8\\cdot10^9 \\times 1.2\\cdot10^6 \\approx 3.8\\cdot10^{16}'}</M> FLOPs per epoch. At a
        realistic 50 TFLOPS sustained that is under 15 minutes per epoch on a single consumer GPU.
      </p>
      <Help title="Why ~4N instead of 6N per token?">
        Training costs ~2N FLOPs per token for the forward pass and ~4N for the backward pass: half of that computes
        gradients with respect to the <em>activations</em> (needed to keep back-propagating) and half with respect to
        the <em>weights</em>. Frozen weights need no weight gradients, so you save that ~2N. The adapters add back a
        tiny amount. QLoRA’s dequantization overhead eats some of the saving in wall-clock time.
      </Help>

      <h2>Fine-tune, prompt, or retrieve?</h2>
      <table>
        <thead>
          <tr>
            <th>you want…</th>
            <th>best first tool</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>the model to know facts that change, or your private documents</td>
            <td>RAG (retrieval into the context)</td>
          </tr>
          <tr>
            <td>a behaviour you can describe in a paragraph</td>
            <td>prompting + few-shot examples</td>
          </tr>
          <tr>
            <td>a consistent output format, tone or persona across millions of calls</td>
            <td>LoRA fine-tune (shorter prompts, more reliable)</td>
          </tr>
          <tr>
            <td>a small model to match a big one on one narrow task (cost, latency, offline)</td>
            <td>LoRA fine-tune, often on outputs distilled from the big model</td>
          </tr>
          <tr>
            <td>a new skill or language the base barely has</td>
            <td>large-rank LoRA or full fine-tuning, with lots of data</td>
          </tr>
        </tbody>
      </table>
      <Callout kind="tip" title="Rule of thumb">
        Fine-tuning changes <em>how</em> the model behaves much more reliably than <em>what</em> it knows. For
        knowledge, put it in the context; for behaviour, put it in the weights. They combine well: a fine-tuned model
        that is good at using retrieved documents is a common production setup.
      </Callout>

      <h2>Summary</h2>
      <ul>
        <li>Full fine-tuning costs ~16 bytes per parameter of model state; most of it is for training, not running.</li>
        <li>
          LoRA freezes <M>{'W_0'}</M> and trains <M>{'W_0 + (\\alpha/r)BA'}</M> with <M>{'B = 0'}</M> at start: ~0.5%
          trainable parameters for <M>{'r=16'}</M> on all linear layers of an 8B model.
        </li>
        <li>Adapters can be merged for zero inference overhead, or swapped per request on a shared base.</li>
        <li>
          QLoRA stores the frozen base in NF4 with double-quantized scales and pages optimizer state, putting 70B
          fine-tuning on one 48 GB GPU.
        </li>
        <li>Good data, 1–3 epochs, and a real eval set matter more than the exact rank.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt:
      'A LoRA adapter with rank **r = 16** is attached to a 4096 × 4096 projection. How many trainable parameters does it add?',
    options: ['131,072', '65,536', '16,777,216', '262,144'],
    answer: 0,
    explain:
      '$A$ is $16 \\times 4096$ and $B$ is $4096 \\times 16$, so $16 \\times (4096 + 4096) = 131{,}072$ — about 0.78% of the $4096^2 \\approx 16.8$M parameters of the full matrix. 65,536 counts only one of the two factors.',
  },
  {
    type: 'mcq',
    prompt: 'Why is $B$ initialised to zero (and $A$ randomly) in LoRA?',
    options: [
      'So that $BA = 0$ and training starts exactly at the pretrained model, while gradients are still nonzero',
      'So that the adapter uses less memory during the first steps',
      'Because zero-initialised matrices make the update full-rank',
      'So both $A$ and $B$ receive zero gradients until warmup ends',
    ],
    answer: 0,
    explain:
      'With $B = 0$ the model output is unchanged at step 0. Because $A$ is random, $Ax \\neq 0$, so $B$ gets a nonzero gradient immediately and learning can start. If both were zero, both gradients would be zero forever.',
  },
  {
    type: 'mcq',
    prompt: 'Which statement about QLoRA is correct?',
    options: [
      'The frozen base is stored in 4-bit NF4 and dequantized to BF16 on the fly; the LoRA adapters are trained in BF16',
      'Both the base weights and the adapters are trained in 4 bits',
      'The base is quantized to 4 bits after training, which is why inference is cheap',
      'Double quantization means each weight is stored twice for error correction',
    ],
    answer: 0,
    explain:
      'QLoRA keeps the base frozen in NF4 (blocks of 64, with the scales themselves quantized to 8 bits — "double quantization") and computes in BF16. Gradients flow through the dequantized weights to the BF16 adapters; the 4-bit weights never change.',
  },
  {
    type: 'mcq',
    prompt:
      'You want a support bot that answers from your product docs, which change weekly. What is the best first approach?',
    options: [
      'Retrieval (RAG) with a good prompt; fine-tune later only if format or tone needs it',
      'QLoRA fine-tune on the docs every week',
      'Full fine-tuning, because LoRA cannot learn new facts',
      'Increase the LoRA rank until the model memorises the docs',
    ],
    answer: 0,
    explain:
      'Fine-tuning is good at changing behaviour and unreliable at injecting changing facts; retraining weekly is also slow and error-prone. Put knowledge in the context with retrieval, and reserve LoRA for format, style or task skill.',
  },
];
