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
        Mixtral (2023) had 8 big experts and picked 2. Mistral 5 (2026) has 512 small experts per layer, picks 10, adds a
        shared expert that always runs, squeezes the routed experts into a lower-dimensional space and feeds them from
        before the attention sublayer. Each of those changes has a clear reason, and together they explain the line in
        the Mistral 5 architecture notes that sounds most like jargon: <em>“Shortcut Latent MoE with 512 routed experts,
        top-10 + 1 shared expert, routed experts fed from before attention so they run in parallel”</em>. This lesson
        builds that design one idea at a time.
      </p>

      <h2>Fine-grained experts: more, smaller, more of them per token</h2>
      <p>
        DeepSeekMoE (January 2024) asked a simple question. Take an MoE with <M>E</M> experts of hidden size <M>h</M>{' '}
        and top-<M>k</M> routing. Now split every expert into <M>m</M> experts of hidden size <M>{'h/m'}</M> and route
        each token to <M>{'mk'}</M> of them. Parameters and FLOPs per token are exactly unchanged — but the router has
        far more ways to combine experts:
      </p>
      <table>
        <thead>
          <tr>
            <th>design</th>
            <th>experts × hidden size</th>
            <th>top-k</th>
            <th>possible expert sets per token</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Mixtral-like</td>
            <td>8 × 14,336</td>
            <td>2</td>
            <td>
              <M>{'\\binom{8}{2} = 28'}</M>
            </td>
          </tr>
          <tr>
            <td>split 4×</td>
            <td>32 × 3,584</td>
            <td>8</td>
            <td>
              <M>{'\\binom{32}{8} \\approx 1.05 \\times 10^{7}'}</M>
            </td>
          </tr>
          <tr>
            <td>DeepSeek-V3</td>
            <td>256 × 2,048</td>
            <td>8</td>
            <td>
              <M>{'\\binom{256}{8} \\approx 4.1 \\times 10^{14}'}</M>
            </td>
          </tr>
          <tr>
            <td>Mistral 5</td>
            <td>512 × 7,168 (latent)</td>
            <td>10</td>
            <td>
              <M>{'\\binom{512}{10} \\approx 3.1 \\times 10^{20}'}</M>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        Why should combinations matter? An expert’s output is a sum of contributions of its hidden neurons. A big expert
        has to bundle many unrelated neurons — the ones for Python indentation and the ones for French verb endings both
        live in expert 3 because they happened to land there. A token that needs only the indentation neurons pays for
        all of them, and two big experts can only be mixed in 28 ways. With small experts, each one can specialise
        narrowly (one is about closing brackets, one about indentation, one about variable names), and a token assembles
        exactly the mix it needs. DeepSeekMoE showed clearly better loss at equal parameters and compute, and every
        major MoE since has been fine-grained.
      </p>
      <Callout kind="info" title="Granularity has limits">
        Smaller experts mean smaller matrix multiplications per expert and more routing decisions. At some point the GPU
        efficiency of a grouped GEMM with tiny groups, the router’s cost (<M>{'d \\times E'}</M> per layer) and the
        all-to-all overhead (each token is sent to more experts) eat the quality gain. Scaling-law studies of
        granularity (Krajewski et al., 2024) found the optimum moves toward finer experts as models grow — consistent
        with the jump from 8 experts (2023) to 256–512 (2025–2026).
      </Callout>

      <h2>Shared experts: the knowledge every token needs</h2>
      <p>
        The second DeepSeekMoE idea: some knowledge is useful for almost every token — basic syntax, common function
        words, generic transformations. In a routed-only MoE every expert ends up learning a copy of it, because every
        expert must serve every kind of token that reaches it. That redundancy wastes capacity. A{' '}
        <strong>shared expert</strong> is an ordinary FFN that processes every token, next to the routed ones:
      </p>
      <MB>{'y = \\underbrace{\\sum_{j=1}^{S} \\operatorname{FFN}^{\\text{shared}}_j(u)}_{\\text{always run}} \\; + \\; \\underbrace{\\sum_{i \\in \\mathcal{T}} g_i\\, \\operatorname{FFN}^{\\text{routed}}_i(u)}_{\\text{top-}k \\text{ of } E}'}</MB>
      <p>
        The shared expert has no gate weight; it is simply added. It takes the common part of the work, so routed
        experts are free to specialise. It also stabilises training: even a token whose routing is still poor gets a
        sensible FFN output. DeepSeek-V2 used 2 shared experts next to 160 routed (top-6); DeepSeek-V3 and Kimi K2 use 1
        shared expert; Llama 4 uses one shared expert next to top-1 routing.
      </p>
      <Help title="Not everyone uses shared experts">
        <p>
          Qwen3’s MoE models (e.g. Qwen3-235B-A22B: 128 experts, top-8) and OpenAI’s gpt-oss (128 experts, top-4 in the
          120 B model) have no shared expert. The Qwen team reported no significant benefit at their scale once
          balancing was done over the global batch. The evidence is mixed: a shared expert costs a fixed amount of
          compute per token that could otherwise buy more routed experts.
        </p>
        <p>
          Shared experts have a systems advantage, though: they need no all-to-all — every GPU runs them locally — so
          their compute can overlap with the communication of the routed experts. Mistral 5 takes this idea further, as
          you will see below.
        </p>
      </Help>

      <h2>Latent MoE: experts in a smaller space</h2>
      <p>
        Fine-grained experts left one cost untouched: every routed expert still reads and writes a full{' '}
        <M>d</M>-dimensional vector. Its weights are <M>{'d \\times h'}</M> matrices, and with expert parallelism each
        token copy sent through the all-to-all is a full <M>d</M>-vector. NVIDIA’s Nemotron 3 models introduced{' '}
        <strong>Latent MoE</strong>: project the token down once, run all routed experts in a smaller latent space of
        width <M>{'\\ell < d'}</M>, and project the combined result back up once:
      </p>
      <MB>{'z = W_{\\downarrow}\\, u \\in \\mathbb{R}^{\\ell}, \\qquad y_{\\text{routed}} = W_{\\uparrow} \\sum_{i \\in \\mathcal{T}} g_i \\operatorname{FFN}_i(z), \\qquad W_{\\downarrow} \\in \\mathbb{R}^{\\ell \\times d},\\; W_{\\uparrow} \\in \\mathbb{R}^{d \\times \\ell}'}</MB>
      <p>
        The two projections are shared by all experts and run once per token, so they are cheap. Everything that scales
        with the number of experts now scales with <M>\ell</M> instead of <M>d</M>:
      </p>
      <ul>
        <li>
          <strong>Expert weights</strong>: each expert is <M>{'\\ell \\times h'}</M> instead of <M>{'d \\times h'}</M>, so
          for the same parameter budget you can afford <M>{'d/\\ell'}</M> times more experts (or a larger top-k).
        </li>
        <li>
          <strong>All-to-all traffic</strong>: tokens are dispatched as <M>\ell</M>-vectors, cutting expert-parallel
          communication by <M>{'d/\\ell'}</M>.
        </li>
        <li>
          <strong>Bytes read per token</strong> at small batch, the quantity that limits decoding speed, shrinks the same
          way.
        </li>
      </ul>
      <p>
        Why does this not destroy quality? Each expert sees a token only through a narrow window anyway: a SwiGLU or MLP
        expert first multiplies by a <M>{'h \\times d'}</M> matrix, and in practice the useful input directions of
        all experts overlap heavily. Sharing one learned down-projection removes that redundancy; the experts then
        differ in what they do inside the latent space. It is the same low-rank intuition as LoRA (chapter 10) and as
        DeepSeek’s latent attention (MLA, chapter 6). The Mistral 5 configs also set{' '}
        <code>"expert_latent_rms_norm": true</code> — a normalisation of the latent vector so that the experts see inputs
        of a stable scale.
      </p>
      <p>Worked numbers for Mistral 5 Flash (from its <code>params.json</code>: <M>{'d = 5632'}</M>, latent 1,536, expert hidden 7,168, squared-ReLU experts with 2 matrices, 36 MoE layers):</p>
      <table>
        <thead>
          <tr>
            <th>quantity</th>
            <th>latent (ℓ = 1,536)</th>
            <th>if experts were full-width (5,632)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>one routed expert</td>
            <td>2 × 1,536 × 7,168 = 22.0 M</td>
            <td>2 × 5,632 × 7,168 = 80.7 M</td>
          </tr>
          <tr>
            <td>all routed experts (512 × 36)</td>
            <td>406 B</td>
            <td>1.49 T</td>
          </tr>
          <tr>
            <td>active routed experts (10 × 36)</td>
            <td>7.9 B</td>
            <td>29 B</td>
          </tr>
          <tr>
            <td>down + up projections (36 layers)</td>
            <td>2 × 5,632 × 1,536 × 36 = 0.62 B</td>
            <td>—</td>
          </tr>
          <tr>
            <td>dispatch per token copy (BF16)</td>
            <td>3.1 KB</td>
            <td>11.3 KB</td>
          </tr>
        </tbody>
      </table>
      <p>
        So the routed experts are about 406 of Flash’s 422 B parameters, while the latent trick makes them 3.7× smaller
        than full-width experts of the same hidden size would be. Without it, a 512-expert design of this width would be
        a 1.5 T model. Nano has the same structure at half the width: <M>{'d = 3072'}</M>, latent 768 (4× smaller),
        expert hidden 4,096, 28 MoE layers — about 90 B of its 95 B parameters are routed experts. You can reproduce all
        these numbers in the parameter calculator of lesson 1 by moving its latent-width slider.
      </p>

      <h2>Shortcut Latent MoE: Mistral 5’s twist</h2>
      <p>
        In a standard pre-norm block the MoE layer must wait for attention: its input is{' '}
        <M>{'h = x + \\operatorname{Attn}(\\operatorname{Norm}(x))'}</M>. Attention, the router, the all-to-all dispatch,
        the experts and the combine all happen one after another. Mistral 5 (and its <code>params.json</code> switch{' '}
        <code>"shortcut_moe_pos1": true</code>) adds a <strong>shortcut</strong>: the router and the routed experts take
        their input from the stream <em>before</em> attention, <M>x</M>, while the shared expert still takes the
        post-attention stream <M>h</M>:
      </p>
      <MB>{'\\begin{aligned} h &= x + \\operatorname{Attn}(\\operatorname{Norm}(x)) \\\\ x\' &= h \\; + \\; \\underbrace{\\operatorname{FFN}^{\\text{shared}}(\\operatorname{Norm}(h))}_{\\text{waits for attention}} \\; + \\; \\underbrace{W_{\\uparrow} \\textstyle\\sum_{i \\in \\mathcal{T}(x)} g_i(x) \\operatorname{FFN}_i\\big(W_{\\downarrow} \\operatorname{Norm}(x)\\big)}_{\\text{depends only on } x \\text{: runs in parallel with attention}} \\end{aligned}'}</MB>
      <p>
        (Treat the exact placement of norms and the routed scale as implementation details; the structure is what
        matters.) Now 10 of the 11 active experts — all the routed ones — depend only on <M>x</M>. As soon as a block’s
        input is known, the GPU can route, dispatch, compute the experts and combine, <em>at the same time</em> as it
        computes attention. Only the shared expert must wait for the attention output. In the Raschka notes this is the
        orange arrow in the Shortcut Latent MoE figure.
      </p>
      <Code lang="text" title="Critical path of one block: standard MoE vs shortcut MoE">{`
        standard:  [attention]──>[route]──>[dispatch]──>[10 routed experts]──>[combine]──>(+ shared)
        shortcut:  [attention]──────────────────────────>[shared expert]──>(+)
                   [route]──>[dispatch]──>[10 routed experts]──>[combine]──^
                   └──────── runs concurrently with attention ─────────┘
      `}</Code>
      <p>Why is this a good trade?</p>
      <ul>
        <li>
          <strong>It hides communication.</strong> Lesson 2 showed that the all-to-alls are the bottleneck of
          expert-parallel MoE and that they are cheap only if there is independent work to overlap them with. The shortcut
          creates that independent work <em>inside one layer</em>: attention and the shared expert run while the routed
          tokens travel. Combined with the latent dispatch (3.7× fewer bytes in Flash), the MoE communication can largely
          disappear behind attention.
        </li>
        <li>
          <strong>It costs little quality.</strong> This is the same bet as the parallel blocks of GPT-J and PaLM
          (chapter 4): sublayers in an additive residual stream mostly read information written many layers earlier, so
          letting the routed FFN see the stream one sublayer “late” barely matters. And the shared expert — the part that
          handles what every token needs — still sees the fresh attention output.
        </li>
        <li>
          <strong>It suits hybrid models.</strong> Most of Mistral 5’s blocks use linear attention (Gated DeltaProduct)
          and only a few softmax attention; either way there is a substantial computation that the experts can run
          alongside.
        </li>
      </ul>
      <Code lang="python" title="A Shortcut Latent MoE block (simplified PyTorch sketch)">{`
        class ShortcutLatentMoEBlock(nn.Module):
            def __init__(self, d, latent, h, E, k, routed_scale):
                super().__init__()
                self.norm_attn, self.norm_moe, self.norm_shared = RMSNorm(d), RMSNorm(d), RMSNorm(d)
                self.attn = Attention(d)                     # sparse MQA or Gated DeltaProduct
                self.router = nn.Linear(d, E, bias=False)
                self.bias = torch.zeros(E)                   # aux-loss-free balancing (lesson 2)
                self.down = nn.Linear(d, latent, bias=False) # W_down, shared by all experts
                self.latent_norm = RMSNorm(latent)
                self.experts = ExpertBank(E, latent, h)      # E squared-ReLU MLPs of size latent -> h -> latent
                self.up = nn.Linear(latent, d, bias=False)   # W_up
                self.shared = MLP(d, h)                      # the 1 shared expert, full width
                self.k, self.scale = k, routed_scale

            def routed(self, x):                             # depends only on the block input x
                u = self.norm_moe(x)
                s = self.router(u)
                idx = (s + self.bias).topk(self.k, dim=-1).indices
                g = torch.sigmoid(s).gather(-1, idx)
                g = g / g.sum(-1, keepdim=True)              # NORMALIZED_SIGMOID
                z = self.latent_norm(self.down(u))
                return self.scale * self.up(self.experts(z, idx, g))

            def forward(self, x):
                r = self.routed(x)                           # can be launched on a side stream ...
                h = x + self.attn(self.norm_attn(x))         # ... while attention runs
                return h + self.shared(self.norm_shared(h)) + r
      `}</Code>

      <h2>The 2025–2026 design space at a glance</h2>
      <table>
        <thead>
          <tr>
            <th>model</th>
            <th>total / active</th>
            <th>routed experts, top-k</th>
            <th>shared</th>
            <th>notes</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Mixtral 8x7B (2023)</td>
            <td>47 B / 13 B</td>
            <td>8, top-2</td>
            <td>0</td>
            <td>coarse experts, softmax over the top-2</td>
          </tr>
          <tr>
            <td>DeepSeek-V3 (2024)</td>
            <td>671 B / 37 B</td>
            <td>256, top-8</td>
            <td>1</td>
            <td>sigmoid gates, aux-loss-free bias, node-limited routing, first 3 layers dense</td>
          </tr>
          <tr>
            <td>Qwen3-235B-A22B (2025)</td>
            <td>235 B / 22 B</td>
            <td>128, top-8</td>
            <td>0</td>
            <td>global-batch balancing loss</td>
          </tr>
          <tr>
            <td>Llama 4 Maverick (2025)</td>
            <td>400 B / 17 B</td>
            <td>128, top-1</td>
            <td>1</td>
            <td>MoE in every other layer</td>
          </tr>
          <tr>
            <td>Kimi K2 (2025)</td>
            <td>1 T / 32 B</td>
            <td>384, top-8</td>
            <td>1</td>
            <td>DeepSeek-V3 layout, more experts</td>
          </tr>
          <tr>
            <td>gpt-oss-120b (2025)</td>
            <td>117 B / 5.1 B</td>
            <td>128, top-4</td>
            <td>0</td>
            <td>experts shipped in MXFP4</td>
          </tr>
          <tr>
            <td>Nemotron 3 Super</td>
            <td>—</td>
            <td>512, top-22</td>
            <td>—</td>
            <td>Latent MoE</td>
          </tr>
          <tr>
            <td>Mistral 5 Flash / Nano (2026)</td>
            <td>422 B / 24 B · 95 B / 7 B</td>
            <td>512, top-10</td>
            <td>1</td>
            <td>Shortcut Latent MoE (latent 1,536 of 5,632 · 768 of 3,072), normalised sigmoid, bias balancing, MXFP4 experts</td>
          </tr>
        </tbody>
      </table>
      <p>
        The trends are clear: experts became more numerous and smaller; the active fraction fell from about 28%
        (Mixtral) to about 4–6% (DeepSeek-V3, Kimi K2, Mistral 5); sigmoid gating with bias-based balancing became the
        default in the DeepSeek lineage; and the newest designs attack the systems costs directly — latent experts for
        bytes and communication, the shortcut for latency.
      </p>
      <Help title="Why the experts get quantized to 4 bits first">
        <p>
          In Mistral 5 Flash the routed experts are ~96% of all weights but each token touches only ~2% of them. Their
          precision therefore dominates the memory footprint while mattering relatively little per token, and each
          expert sees comparatively few tokens, so its errors average out. The backbone — attention, embeddings, the
          shared expert, router and projections — is small and used by every token, so it stays in BF16.
        </p>
        <p>
          That is the recipe of the GGUF in the Mistral 5 notes: 4-bit MXFP4 experts and a BF16 backbone (the config
          even trains with <code>"experts_fake_quant": "mxfp4"</code>, i.e. simulating MXFP4 during training so the model
          learns to tolerate it). For Nano at 4.25 bits per weight, the ~90 B routed-expert weights take about 48 GB (45 GiB) —
          most of the 55.9 GiB it occupied on the DGX Spark. Chapter 10 turns this into a tokens-per-second estimate.
        </p>
      </Help>

      <h2>Try it: the cost of each design choice</h2>
      <p>
        The script computes, per MoE layer, the parameters, the active parameters and the expert-parallel traffic per
        token for three variants of a Mistral-5-Flash-sized layer — from classic coarse experts to the full Shortcut
        Latent MoE — and how much of the routed path the shortcut can hide behind attention.
      </p>
      <PyRunner
        title="From coarse MoE to Shortcut Latent MoE, one layer"
        code={`
          from math import comb
          d, mats = 5632, 2                 # model width; squared-ReLU expert = 2 matrices

          h_coarse = 512 * 1536 * 7168 // (16 * 5632)   # 16 full-width experts, same routed params
          designs = {   # name: (E, k, expert hidden h, latent width, shared experts)
              "coarse, 16 big, top-1":     (16,  1, h_coarse, 5632, 1),
              "fine-grained, full width":  (512, 10, 7168, 5632, 1),
              "fine-grained, latent":      (512, 10, 7168, 1536, 1),
          }
          for name, (E, k, h, lat, S) in designs.items():
              expert = mats * lat * h
              proj = 2 * d * lat if lat < d else 0
              total = E * expert + S * mats * d * 7168 + proj + d * E
              active = k * expert + S * mats * d * 7168 + proj + d * E
              traffic = k * lat * 2 * 2      # BF16 out and back, bytes
              print(f"{name:26s} total {total/1e9:5.2f} B  active {active/1e6:6.0f} M  "
                    f"sets {comb(E, k):.1e}  a2a {traffic/1e3:5.1f} KB/token")

          # shortcut: what part of the routed path overlaps with attention?
          t_attn, t_route, t_a2a, t_experts = 1.0, 0.1, 0.8, 0.9   # illustrative relative times
          serial = t_attn + t_route + 2 * t_a2a + t_experts
          shortcut = max(t_attn, t_route + 2 * t_a2a + t_experts)
          print(f"\\nblock latency: serial {serial:.1f}, shortcut {shortcut:.1f} "
                f"({serial/shortcut:.2f}x faster; shared expert omitted in both)")
        `}
      />
      <p>
        The “coarse” row holds the same routed parameters as the latent design, but in 16 huge full-width experts with
        top-1: about 2.4× the active parameters and only 16 possible choices per token. The full-width fine-grained
        row shows what the latent projection buys: 3.7× fewer parameters and bytes of traffic for the same experts. Change{' '}
        <code>t_a2a</code> to see when the shortcut helps most — when communication is slow relative to attention, the
        saving approaches the full routed path.
      </p>

      <h2>Reading the Mistral 5 MoE line, word by word</h2>
      <table>
        <thead>
          <tr>
            <th>phrase</th>
            <th>meaning</th>
            <th>lesson</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>512 routed experts</td>
            <td>512 small expert FFNs per MoE layer, chosen per token by the router</td>
            <td>1, 3</td>
          </tr>
          <tr>
            <td>top-10</td>
            <td>each token runs 10 of them, weighted by normalised sigmoid gates</td>
            <td>1</td>
          </tr>
          <tr>
            <td>+ 1 shared expert</td>
            <td>one full-width FFN that every token runs, ungated</td>
            <td>3</td>
          </tr>
          <tr>
            <td>(bias balancing)</td>
            <td>
              <code>use_load_balancing_bias</code>: aux-loss-free load balancing
            </td>
            <td>2</td>
          </tr>
          <tr>
            <td>Latent</td>
            <td>routed experts work in 1,536 (Flash) / 768 (Nano) dimensions instead of 5,632 / 3,072</td>
            <td>3</td>
          </tr>
          <tr>
            <td>Shortcut</td>
            <td>router and routed experts read the block input before attention, so they run in parallel with it</td>
            <td>3</td>
          </tr>
          <tr>
            <td>422B-A24B</td>
            <td>total vs active parameters</td>
            <td>1</td>
          </tr>
        </tbody>
      </table>

      <h2>Summary</h2>
      <ul>
        <li>
          <strong>Fine-grained experts</strong> (DeepSeekMoE): split experts into many small ones and raise top-k; same
          compute, vastly more expert combinations, sharper specialisation.
        </li>
        <li>
          <strong>Shared experts</strong>: FFNs every token runs, ungated, absorbing common knowledge so routed experts
          can specialise. Used by DeepSeek, Kimi, Llama 4 and Mistral 5; not by Qwen3 or gpt-oss.
        </li>
        <li>
          <strong>Latent MoE</strong> (Nemotron): one shared down-projection to <M>\ell</M> dimensions, experts operate
          there, one up-projection back. Expert weights, all-to-all traffic and bytes read shrink by <M>{'d/\\ell'}</M>{' '}
          (3.7× in Mistral 5 Flash).
        </li>
        <li>
          <strong>Shortcut Latent MoE</strong> (Mistral 5): router and routed experts read the block input before
          attention, so 10 of the 11 active experts run in parallel with attention; only the shared expert waits.
        </li>
        <li>
          Balancing in these models is aux-loss-free (lesson 2) with normalised sigmoid gates; experts are the natural
          target for 4-bit quantization.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'You split each of 16 experts (top-2) into 4 smaller experts of a quarter the hidden size and route top-8. What happens to the FLOPs per token and the number of possible expert sets?',
    options: [
      'FLOPs unchanged; possible sets grow from 120 to about $4 \\times 10^{9}$',
      'FLOPs grow 4×; possible sets unchanged',
      'FLOPs drop 4×; possible sets grow',
      'Both unchanged',
    ],
    answer: 0,
    explain: '8 experts of size $h/4$ cost the same as 2 of size $h$. But $\\binom{16}{2} = 120$ while $\\binom{64}{8} \\approx 4.4 \\times 10^{9}$: that combinatorial flexibility is the point of fine-grained experts.',
  },
  {
    type: 'mcq',
    prompt: 'What is the main motivation for a shared expert?',
    options: [
      'Common knowledge is learned once instead of being duplicated in many routed experts',
      'It replaces the router at inference time',
      'It stores the KV cache',
      'It guarantees perfect load balance among routed experts',
    ],
    answer: 0,
    explain: 'Without it, every routed expert must also learn what all tokens need. The shared expert absorbs that, leaving routed experts free to specialise; it is added without a gate.',
  },
  {
    type: 'mcq',
    prompt: 'In Mistral 5 Flash the routed experts work in 1,536 dimensions instead of 5,632. Which costs shrink by about 3.7×?',
    options: [
      'The weights of each routed expert (for a fixed hidden size)',
      'The bytes sent per token copy in the expert-parallel all-to-all',
      'The size of the shared expert',
      'The attention KV cache',
    ],
    answer: [0, 1],
    explain: 'Each expert is $\\ell \\times h$ instead of $d \\times h$, and tokens are dispatched as $\\ell$-vectors. The shared expert stays full width, and attention is unaffected.',
  },
  {
    type: 'mcq',
    prompt: 'In the Shortcut Latent MoE, which computation has to wait for the attention output?',
    options: ['Only the shared expert', 'Only the router', 'All 11 active experts', 'None of the experts'],
    answer: 0,
    explain: 'The router and the 10 routed experts read the block input from before attention, so they run concurrently with it. The shared expert reads the post-attention stream.',
  },
];
