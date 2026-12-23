import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { MoeBalanceWidget } from '../../../widgets/llm/MoeRouter';

export default function Lesson() {
  return (
    <>
      <p>
        Lesson 1 left out the hard part. A router is free to send every token to the same two experts, and left alone it
        tends to do exactly that. An unbalanced MoE wastes most of its parameters and, on a cluster where each GPU holds
        different experts, makes every GPU wait for the busiest one. This lesson covers why imbalance happens, the three
        generations of fixes (capacity limits, auxiliary losses and DeepSeek-V3’s loss-free bias), and how experts are
        actually spread across devices — the machinery behind a phrase like “512 routed experts”.
      </p>

      <h2>Why routers collapse</h2>
      <p>
        Routing is a rich-get-richer process. At initialisation some expert happens to score slightly higher for many
        tokens. It receives more tokens, so it gets more gradient updates and becomes better at them. A better expert
        lowers the loss more when chosen, so the gradient through its gate weight pushes the router to choose it even
        more. Meanwhile an expert that receives no tokens gets no gradient at all and never improves. Left alone, the
        system drifts to a few overworked experts and many idle ones: <strong>routing collapse</strong>. In the extreme,
        an MoE with 64 experts trains like a dense model with 2 — paying the memory for 64.
      </p>
      <p>
        There is a second, purely engineering problem. With <M>N</M> tokens in a batch and top-<M>k</M> routing, the
        balanced load per expert is
      </p>
      <MB>{'\\bar{L} = \\frac{N k}{E}.'}</MB>
      <p>
        For a batch of 8,192 tokens, <M>{'k = 8'}</M> and <M>{'E = 256'}</M> (DeepSeek-V3’s shape) that is 256 token slots
        per expert. If the experts live on different GPUs, the layer is only finished when the <em>busiest</em> expert is
        finished. A single expert receiving 4× its share makes the whole layer take as long as if <em>every</em> expert
        had 4× its share. Imbalance is wasted wall-clock time even when the model quality is fine.
      </p>

      <h2>Fix 1: capacity factor and token dropping</h2>
      <p>
        GShard and Switch Transformer gave each expert a fixed buffer, its <strong>capacity</strong>:
      </p>
      <MB>{'C = \\left\\lceil \\text{capacity factor} \\times \\frac{N k}{E} \\right\\rceil'}</MB>
      <p>
        Fixed-size buffers make the computation static (good for TPUs and compiled kernels): every expert multiplies a{' '}
        <M>{'C \\times d'}</M> matrix. Tokens arriving after the buffer is full are <strong>dropped</strong> for that
        expert — they skip it and continue via the residual connection, as if the FFN had output zero for them. A capacity
        factor of 1.0 means zero slack; Switch used 1.0–1.25 in training and up to 2.0 in evaluation. The trade-off is
        direct: a higher factor wastes compute on padding, a lower one drops more tokens. Dropping a few percent is
        tolerable in training; at inference it makes outputs depend on what else is in the batch, which is why
        modern inference engines run <strong>dropless</strong> MoE with variable-sized groups (see the grouped GEMM below).
      </p>
      <p>
        Explore it below: with no balancing, the synthetic router overloads the low-numbered experts, and many slots
        spill over the red capacity line. Then raise the bias-update steps (Fix 3) and watch the loads flatten.
      </p>

      <MoeBalanceWidget />

      <h2>Fix 2: an auxiliary load-balancing loss</h2>
      <p>
        The classic remedy adds a small extra term to the training loss that is minimal when experts are evenly used.
        Switch Transformer’s version, still the most common one, is computed per MoE layer over a batch of <M>N</M>{' '}
        tokens:
      </p>
      <MB>{'\\mathcal{L}_{\\text{aux}} = \\alpha \\, E \\sum_{i=1}^{E} f_i \\, P_i, \\qquad f_i = \\frac{\\#\\{\\text{tokens routed to } i\\}}{N k}, \\qquad P_i = \\frac{1}{N} \\sum_{t=1}^{N} p_{t,i}'}</MB>
      <p>
        <M>{'f_i'}</M> is the fraction of routing slots expert <M>i</M> actually received (a hard count, no gradient) and{' '}
        <M>{'P_i'}</M> is the average router probability for expert <M>i</M> (softmax over all experts, differentiable).
        The gradient therefore flows through <M>{'P_i'}</M>, weighted by <M>{'f_i'}</M>: experts that are already
        overloaded get their probabilities pushed down hardest. With perfect balance <M>{'f_i = P_i = 1/E'}</M> and the sum
        is <M>{'E \\cdot E \\cdot (1/E^2) = 1'}</M> — the factor <M>E</M> makes the loss’s minimum 1 regardless of the
        number of experts, so the same <M>\alpha</M> (typically 0.01, later models 0.001) works at any scale.
      </p>
      <p>Worked example, 4 experts, top-1:</p>
      <table>
        <thead>
          <tr>
            <th>expert</th>
            <th>
              <M>{'f_i'}</M> (share of tokens)
            </th>
            <th>
              <M>{'P_i'}</M> (mean prob.)
            </th>
            <th>
              <M>{'f_i P_i'}</M>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>0</td>
            <td>0.55</td>
            <td>0.45</td>
            <td>0.2475</td>
          </tr>
          <tr>
            <td>1</td>
            <td>0.25</td>
            <td>0.25</td>
            <td>0.0625</td>
          </tr>
          <tr>
            <td>2</td>
            <td>0.15</td>
            <td>0.18</td>
            <td>0.0270</td>
          </tr>
          <tr>
            <td>3</td>
            <td>0.05</td>
            <td>0.12</td>
            <td>0.0060</td>
          </tr>
        </tbody>
      </table>
      <p>
        Sum = 0.343, times <M>{'E = 4'}</M> gives 1.372 instead of the ideal 1.0. The derivative with respect to{' '}
        <M>{'P_0'}</M> is <M>{'\\alpha \\cdot 4 \\cdot 0.55'}</M>, eleven times the one for <M>{'P_3'}</M>: the loss mostly
        tells the router “trust expert 0 less”.
      </p>
      <Callout kind="warn" title="The catch: the balancing loss fights the language-modelling loss">
        Every gradient step now has two goals: predict the next token well, and spread tokens evenly. Too small an{' '}
        <M>\alpha</M> and the router collapses anyway; too large and the router is forced to send tokens to experts that
        are worse for them, which measurably raises the language-modelling loss. DeepSeek found this trade-off hard to
        tune at scale — which motivated Fix 3.
      </Callout>
      <Help title="Router z-loss and other stabilisers">
        <p>
          Router logits tend to grow during training; large logits make the softmax saturate and, in low precision,
          cause round-off errors and loss spikes. ST-MoE (Zoph et al., 2022) added a <strong>router z-loss</strong>,{' '}
          <M>{'\\beta \\frac{1}{N}\\sum_t \\big(\\log \\sum_i e^{s_{t,i}}\\big)^2'}</M> with <M>{'\\beta \\approx 10^{-3}'}</M>,
          which keeps the log-partition function near zero and therefore the logits small. It is now a standard ingredient
          next to the balancing loss.
        </p>
        <p>
          Other common practice: compute the router in FP32 even when everything else is BF16; initialise router weights
          small; and, for balancing, measure loads over the global batch (all data-parallel ranks) rather than per
          micro-batch, which allows more domain specialisation (Qwen reported this for Qwen3).
        </p>
      </Help>
      <Help title="Expert choice: let experts pick tokens instead">
        <p>
          Zhou et al. (2022) inverted the problem: instead of each token picking <M>k</M> experts, each expert picks its
          top-<M>C</M> tokens from the batch. Balance is then perfect by construction, and important tokens can receive
          more experts than others. The catch is causality: an expert’s choice depends on the whole batch — including
          future tokens of the same sequence — so it does not fit autoregressive generation cleanly. Expert choice is
          therefore rare in decoder LLMs; token choice with balancing won.
        </p>
      </Help>

      <h2>Fix 3: auxiliary-loss-free balancing with a bias</h2>
      <p>
        DeepSeek-V3 (December 2024) balanced its 256 experts <em>without</em> a meaningful auxiliary loss. Each expert{' '}
        <M>i</M> gets a bias <M>{'b_i'}</M> that is added to its score <strong>only for the top-k selection</strong>:
      </p>
      <MB>{'\\mathcal{T} = \\operatorname{TopK}(s_i + b_i,\\; k), \\qquad g_i = \\frac{\\sigma(s_i)}{\\sum_{j \\in \\mathcal{T}} \\sigma(s_j)} \\quad (\\text{no } b_i \\text{ here})'}</MB>
      <p>
        The bias is not learned by gradient descent. After each training step the trainer counts each expert’s load
        and nudges the biases by a fixed step <M>\gamma</M>:
      </p>
      <MB>{'b_i \\leftarrow b_i + \\gamma \\cdot \\operatorname{sign}(\\bar{L} - L_i)'}</MB>
      <p>
        An overloaded expert’s bias goes down, so it is chosen a little less often; an idle expert’s goes up. It is a
        feedback controller (like a thermostat), not an optimisation objective, so it never adds a competing gradient
        to the language-modelling loss. And because the bias only changes <em>which</em> experts are chosen, not how
        much their outputs are weighted, a token that ends up at its 9th-favourite expert still weighs that output by its
        true affinity. DeepSeek used <M>{'\\gamma = 0.001'}</M> for most of training (then 0), plus a tiny
        sequence-wise auxiliary loss (<M>{'\\alpha = 10^{-4}'}</M>) only to stop extreme imbalance within a single
        sequence. Their ablations showed lower loss than the auxiliary-loss baseline at equal balance.
      </p>
      <Code lang="python" title="Aux-loss-free balancing: the whole algorithm">{`
        # router state: bias b (E,), not a parameter — no gradient
        sel_scores = scores + b                      # (tokens, E), only used for choosing
        top_i = sel_scores.topk(k, dim=-1).indices
        s = torch.sigmoid(scores).gather(-1, top_i)  # gates from the *unbiased* scores
        gates = s / s.sum(-1, keepdim=True)

        # after the optimizer step:
        load = torch.bincount(top_i.flatten(), minlength=E)   # summed over the global batch
        b += gamma * torch.sign(load.float().mean() - load)
      `}</Code>
      <p>
        The idea spread quickly. The Mistral 5 configs contain exactly these switches:{' '}
        <code>"use_load_balancing_bias": true</code> next to <code>"renorm_strategy": "NORMALIZED_SIGMOID"</code> — sigmoid
        gates normalised over the selected experts, DeepSeek-V3 style, with 512 routed experts balanced by biases.
      </p>

      <h2>Expert parallelism: experts on different GPUs</h2>
      <p>
        DeepSeek-V3’s routed experts alone are about 650 B parameters — 1.3 TB in BF16 — far more than one GPU holds.
        Chapter 5 introduced <strong>expert parallelism</strong> (EP): with <M>G</M> GPUs in the EP group, each holds{' '}
        <M>{'E/G'}</M> of the experts of every MoE layer, while the attention and other dense weights are replicated (or
        split with the other kinds of parallelism). With 256 experts on 64 GPUs, each GPU owns 4 experts per layer.
      </p>
      <p>A token’s journey through one MoE layer then has four steps:</p>
      <ol>
        <li>
          <strong>Route</strong> locally: every GPU runs the router on its own tokens and decides which expert (and hence
          which GPU) each token’s <M>k</M> copies go to.
        </li>
        <li>
          <strong>Dispatch</strong>: an <em>all-to-all</em> exchange. Every GPU sends each token’s hidden vector to the
          GPUs holding its chosen experts and receives the tokens addressed to its own experts.
        </li>
        <li>
          <strong>Compute</strong>: each GPU runs its experts on the tokens it received.
        </li>
        <li>
          <strong>Combine</strong>: a second all-to-all returns the expert outputs to the tokens’ home GPUs, where they are
          multiplied by the gate weights and summed.
        </li>
      </ol>
      <Code lang="text" title="One MoE layer with expert parallelism over 4 GPUs (tokens t1…t8, top-2)">{`
        GPU0 tokens t1 t2 ──┐                  ┌── GPU0: experts 0-1  ──┐                  ┌──> GPU0: y(t1), y(t2)
        GPU1 tokens t3 t4 ──┤   all-to-all     ├── GPU1: experts 2-3  ──┤   all-to-all     ├──> GPU1: y(t3), y(t4)
        GPU2 tokens t5 t6 ──┤   (dispatch)     ├── GPU2: experts 4-5  ──┤   (combine)      ├──> GPU2: y(t5), y(t6)
        GPU3 tokens t7 t8 ──┘                  └── GPU3: experts 6-7  ──┘                  └──> GPU3: y(t7), y(t8)
      `}</Code>
      <p>
        This is where balance turns into wall-clock time: the compute step is only as fast as the GPU with the most
        tokens. It is also where communication becomes the bottleneck. Worked example for DeepSeek-V3
        (<M>{'d = 7168'}</M>, <M>{'k = 8'}</M>): each token sends 8 copies of a 7,168-dimensional vector. In FP8 (DeepSeek
        dispatches in FP8 and combines in BF16) that is 8 × 7,168 × 1 B ≈ 57 KB out and 8 × 7,168 × 2 B ≈ 115 KB back,{' '}
        <em>per token per MoE layer</em>. For a micro-batch of 4,096 tokens and 58 MoE layers, a forward pass moves about
        4,096 × 172 KB × 58 ≈ 41 GB through the network, and the backward pass the same again.
      </p>
      <p>Two tricks keep this manageable:</p>
      <ul>
        <li>
          <strong>Node-limited routing.</strong> Inside a server, GPUs talk over NVLink (~900 GB/s on H100-class
          hardware); between servers over InfiniBand (~50 GB/s per GPU). DeepSeek-V3 restricts each token to experts on at
          most 4 nodes: it first picks the 4 nodes with the highest sum of their best expert scores, then the top-8
          experts within them. A token then crosses the slow links at most 4 times and is forwarded to the right GPUs over
          NVLink inside each node.
        </li>
        <li>
          <strong>Overlap.</strong> While one micro-batch is in its all-to-all, the GPU computes attention or experts for
          another (DeepSeek’s DualPipe schedule, or simpler two-micro-batch overlap in inference engines). Ideally the
          communication becomes free — if there is enough independent compute to hide it behind. Lesson 3 shows how
          Mistral 5’s Shortcut Latent MoE creates such independent compute inside a <em>single</em> layer.
        </li>
      </ul>
      <Help title="Grouped GEMM: how experts are computed fast">
        <p>
          The loop over experts in lesson 1 launches one small matrix multiplication per expert — slow on a GPU. Real
          implementations <strong>permute</strong> the tokens so that all tokens for expert 0 come first, then expert 1,
          and so on, and run one <strong>grouped GEMM</strong> kernel that multiplies each contiguous group by its own
          expert’s weights in a single launch. Groups can have any size, so nothing is padded and nothing is dropped
          (“dropless MoE”, MegaBlocks 2022). Afterwards an <strong>un-permute</strong> scatters the outputs back into
          token order and applies the gates.
        </p>
        <p>
          With fine-grained experts (lesson 3), each group is small — at batch 4,096, <M>{'k = 10'}</M> and{' '}
          <M>{'E = 512'}</M>, an expert sees 80 tokens on average — so the efficiency of this kernel matters a lot.
        </p>
      </Help>

      <h2>Inference: which experts does a batch touch?</h2>
      <p>
        At batch size 1, decoding one token reads just <M>k</M> experts per layer: the reason MoE models generate fast on
        a single machine. But serving systems batch many users together, and different tokens want different experts.
        If routing were uniformly random, the expected fraction of experts touched by a batch of <M>B</M> tokens would be
      </p>
      <MB>{'1 - \\left(1 - \\frac{k}{E}\\right)^{B}.'}</MB>
      <p>
        With <M>{'k/E = 10/512'}</M>: batch 1 touches 2% of the experts, batch 32 about 47%, batch 128 about 92%. So in a
        large deployment nearly every expert’s weights are read every step anyway, and the advantage of MoE shifts from
        “fewer bytes read” to “fewer FLOPs per token”. This is why big MoE deployments use wide expert parallelism
        across many GPUs — each GPU then streams only its own experts’ weights and processes a decent number of tokens
        per expert — and why balancing matters at inference too: an expert that is hot for a particular workload makes
        its GPU the straggler. Inference engines counter that by <strong>replicating</strong> hot experts on extra GPUs
        (DeepSeek serves V3 with redundant copies of the most-loaded experts, re-chosen periodically from live
        statistics).
      </p>
      <PyRunner
        title="Collapse, aux loss and bias balancing in a tiny simulation"
        code={`
          import numpy as np
          rng = np.random.default_rng(1)
          E, k, N, steps = 16, 2, 2048, 300

          # fixed "tokens" and a router whose logits are skewed toward low-numbered experts
          X = rng.normal(size=(N, 8))
          W = rng.normal(0, 0.5, (8, E))
          skew = np.linspace(1.5, -1.5, E)

          def route(bias):
              s = X @ W + skew
              return np.argsort(-(s + bias), axis=1)[:, :k]

          def load(top):
              return np.bincount(top.ravel(), minlength=E)

          ideal = N * k / E
          L0 = load(route(np.zeros(E)))
          print("no balancing   max/ideal = %.2f, idle experts = %d" % (L0.max() / ideal, (L0 == 0).sum()))

          b, gamma = np.zeros(E), 0.02
          for _ in range(steps):                     # aux-loss-free bias updates
              L = load(route(b))
              b += gamma * np.sign(ideal - L)
          L1 = load(route(b))
          print("bias balancing max/ideal = %.2f, idle experts = %d" % (L1.max() / ideal, (L1 == 0).sum()))
          print("learned biases:", np.round(b, 2))

          # what fraction of experts does a decode batch touch? (uniform-routing estimate)
          for B in [1, 8, 32, 128, 512]:
              print(f"batch {B:4d}: {1 - (1 - 10/512)**B:6.1%} of 512 experts touched (k=10)")
        `}
      />
      <p>
        Notice that the learned biases roughly mirror the built-in skew: the controller simply subtracts the router’s
        unwanted preference. In a real model the biases stay small, and the router’s genuine token-to-expert affinities
        remain intact.
      </p>

      <h2>Summary</h2>
      <ul>
        <li>
          Routers collapse by themselves (rich get richer); and with experts on different GPUs, the busiest expert sets
          the speed of the whole layer. Balanced load: <M>{'N k / E'}</M> slots per expert.
        </li>
        <li>
          <strong>Capacity factor</strong>: a fixed buffer per expert; overflow tokens are dropped and ride the residual.
          Modern systems are mostly dropless (grouped GEMM).
        </li>
        <li>
          <strong>Auxiliary loss</strong> <M>{'\\alpha E \\sum f_i P_i'}</M> (Switch): minimum 1 at perfect balance, but it
          competes with the language-modelling loss. Router z-loss keeps logits small.
        </li>
        <li>
          <strong>Aux-loss-free balancing</strong> (DeepSeek-V3, Mistral 5’s <code>use_load_balancing_bias</code>): a
          per-expert bias used only for top-k selection, nudged by <M>{'\\pm\\gamma'}</M> after each step from the
          measured loads. No competing gradient; gate weights stay unbiased.
        </li>
        <li>
          <strong>Expert parallelism</strong>: experts split across GPUs; two all-to-alls (dispatch, combine) per MoE
          layer; node-limited routing and compute/communication overlap keep it affordable.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A batch of 4,096 tokens is routed top-8 over 128 experts with capacity factor 1.25. What is each expert’s capacity?',
    options: ['320 slots', '256 slots', '40 slots', '32 slots'],
    answer: 0,
    explain: 'Balanced load $= Nk/E = 4096 \\cdot 8 / 128 = 256$; times 1.25 gives 320. 40 would forget the $k = 8$ copies per token.',
  },
  {
    type: 'mcq',
    prompt: 'In the Switch auxiliary loss $\\alpha E \\sum_i f_i P_i$, why does the gradient flow through $P_i$ but not $f_i$?',
    options: [
      '$f_i$ is a count of discrete top-k choices and has no useful gradient; $P_i$ is a mean of softmax probabilities',
      '$f_i$ is a constant set before training',
      'Only $P_i$ depends on the router weights',
      'Because $f_i$ is always $1/E$',
    ],
    answer: 0,
    explain: 'Both depend on the router, but $f_i$ counts hard selections (piecewise constant). The product with $P_i$ lets the gradient push down the probabilities of experts that the counts show to be overloaded.',
  },
  {
    type: 'mcq',
    prompt: 'In DeepSeek-V3-style auxiliary-loss-free balancing, which statements are true?',
    options: [
      'The bias $b_i$ changes which experts are selected',
      'The bias $b_i$ is not added when computing the gate weights',
      'The bias is updated by a fixed step from the measured load, not by backpropagation',
      'The bias is a regular parameter trained with AdamW',
    ],
    answer: [0, 1, 2],
    explain: 'The bias only affects selection, so outputs stay weighted by the real affinities, and it is updated by a sign rule $b_i \\mathrel{+}= \\gamma\\,\\operatorname{sign}(\\bar L - L_i)$ — a controller, not a learned parameter. That is why it adds no gradient competing with the LM loss.',
  },
  {
    type: 'mcq',
    prompt: 'With expert parallelism, which communication pattern does each MoE layer need?',
    options: [
      'Two all-to-all exchanges: dispatch tokens to experts, combine outputs back',
      'One all-reduce of the expert weights',
      'None — every GPU holds every expert',
      'A pipeline send from one stage to the next',
    ],
    answer: 0,
    explain: 'Each GPU holds a subset of experts, so tokens must be sent to where their experts live (all-to-all) and the results returned (another all-to-all).',
  },
  {
    type: 'mcq',
    prompt: 'Why does MoE’s “only read the active experts” advantage shrink in large-batch serving?',
    options: [
      'Different tokens choose different experts, so a big batch touches nearly all experts each step',
      'The router becomes dense at inference time',
      'Inference engines disable routing above batch size 8',
      'The KV cache stores the experts',
    ],
    answer: 0,
    explain: 'With uniform routing a batch touches a fraction $1 - (1 - k/E)^B$ of the experts: for $k/E = 10/512$ already ~92% at $B = 128$. The FLOP savings per token remain, but the bytes-read savings disappear.',
  },
];
