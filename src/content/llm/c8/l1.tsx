import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { MoeTopKWidget } from '../../../widgets/llm/MoeRouter';
import { MoeParamsWidget } from '../../../widgets/llm/MoeParams';

export default function Lesson() {
  return (
    <>
      <p>
        In chapter 4 you counted a Llama block and found that the feed-forward network (FFN) holds about 80% of its
        parameters. Those parameters are where much of a model’s factual knowledge lives, so a bigger FFN means a smarter
        model — but in a dense transformer <em>every</em> token multiplies through <em>every</em> FFN weight, so a 10×
        bigger FFN costs 10× more compute per token. A <strong>mixture of experts</strong> (MoE) breaks that link: it
        replaces the one big FFN by many smaller FFNs, the <strong>experts</strong>, and lets a tiny network, the{' '}
        <strong>router</strong>, send each token to only a handful of them. The model can then store the knowledge of a
        huge network while each token pays for a small one. Almost every frontier open-weight model of 2025–2026 —
        DeepSeek-V3, Qwen3, Kimi K2, gpt-oss, Llama 4 and Mistral 5 — is built this way.
      </p>

      <h2>The idea: many FFNs, a router picks a few</h2>
      <p>
        Recall the pre-norm block: <M>{'h = x + \\operatorname{Attn}(\\operatorname{Norm}(x))'}</M>, then{' '}
        <M>{'x\' = h + \\operatorname{FFN}(\\operatorname{Norm}(h))'}</M>. An MoE layer changes only the second line. With{' '}
        <M>E</M> experts <M>{'\\operatorname{FFN}_1, \\dots, \\operatorname{FFN}_E'}</M> (each an ordinary SwiGLU or
        MLP with its own weights) and a router matrix <M>{'W_r \\in \\mathbb{R}^{E \\times d}'}</M>, for one token with
        normalised hidden vector <M>u</M>:
      </p>
      <MB>{'\\begin{aligned} s &= W_r\\, u \\in \\mathbb{R}^{E} &&\\text{(one score per expert)} \\\\ \\mathcal{T} &= \\operatorname{TopK}(s, k) &&\\text{(indices of the } k \\text{ best scores)} \\\\ y &= \\sum_{i \\in \\mathcal{T}} g_i \\, \\operatorname{FFN}_i(u) &&\\text{(gate-weighted sum of } k \\text{ experts)} \\end{aligned}'}</MB>
      <p>
        and the block adds <M>y</M> to the residual stream exactly like a dense FFN output. The gate weights{' '}
        <M>{'g_i'}</M> are computed from the scores, for instance a softmax over the selected ones. The other{' '}
        <M>{'E-k'}</M> experts are <em>not computed at all</em> for this token: that is the whole point. Because the FFN
        treats every token independently (no mixing between positions), different tokens in the same sequence can — and
        do — visit completely different experts.
        <Help title="A short history of mixtures of experts">
          <p>
            The name comes from Jacobs, Jordan, Nowlan &amp; Hinton (1991), “Adaptive mixtures of local experts”: several
            small networks plus a gating network that softly weighted their outputs. That version was <em>dense</em> —
            every expert ran — so it saved nothing.
          </p>
          <p>
            The modern, <strong>sparse</strong> version is Shazeer et al. (2017), “Outrageously large neural networks”:
            a top-k gate with added noise selected a few of up to thousands of experts between LSTM layers, reaching
            137 B parameters in 2017. <strong>GShard</strong> (2020) put top-2 MoE layers into a transformer and sharded
            the experts across 2,048 TPU cores; <strong>Switch Transformer</strong> (2021) simplified it to top-1 routing
            and scaled to 1.6 T parameters.
          </p>
          <p>
            Open models made MoE mainstream: <strong>Mixtral 8x7B</strong> (Mistral, December 2023) with 8 experts and
            top-2; <strong>DeepSeekMoE</strong> and DeepSeek-V2/V3 (2024) with fine-grained and shared experts (lesson
            3); then Qwen3, Llama 4, gpt-oss, Kimi K2 and the hybrid MoE models of 2026.
          </p>
        </Help>
      </p>
      <Callout kind="info" title="Vocabulary you will see everywhere">
        <strong>Routed experts</strong> are the ones chosen per token; <strong>top-k</strong> (or “experts per token”,{' '}
        <code>num_experts_per_tok</code> in a config) is how many are chosen; <strong>shared experts</strong> run for every
        token regardless of the router (lesson 3). “512 routed experts, top-10 + 1 shared” therefore means: 512 expert
        FFNs per MoE layer, each token runs 10 of them chosen by its router plus one that always runs.
      </Callout>

      <h2>The router</h2>
      <p>
        The router is almost embarrassingly small: one linear map from the <M>d</M>-dimensional hidden state to{' '}
        <M>E</M> scores, no hidden layer. For Mixtral (<M>{'d = 4096, E = 8'}</M>) that is 32,768 weights per layer next to
        1.4 billion weights of experts. Each row of <M>W_r</M> acts like a learned “centroid” for its expert: the score{' '}
        <M>{'s_i = w_i \\cdot u'}</M> is high when the token’s representation points in the direction expert <M>i</M>{' '}
        has claimed. Since training updates both the router and the experts, the two co-evolve: an expert gets better at
        the tokens it receives, so the router sends it more of those tokens.
      </p>
      <p>Try a few tokens below. Watch how much of the decision is made by a handful of scores, and how the three gating rules distribute weight:</p>

      <MoeTopKWidget />

      <table>
        <thead>
          <tr>
            <th>gating rule</th>
            <th>weights</th>
            <th>used by</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>top-k, then softmax</td>
            <td>
              <M>{'g_i = \\dfrac{e^{s_i}}{\\sum_{j\\in\\mathcal{T}} e^{s_j}}'}</M> — sum to 1
            </td>
            <td>Mixtral, Qwen3, gpt-oss</td>
          </tr>
          <tr>
            <td>softmax, then top-k</td>
            <td>
              <M>{'g_i = \\dfrac{e^{s_i}}{\\sum_{j=1}^{E} e^{s_j}}'}</M> — sum to less than 1
            </td>
            <td>GShard, Switch, DeepSeek-V2</td>
          </tr>
          <tr>
            <td>sigmoid, normalised over the selected</td>
            <td>
              <M>{'g_i = \\dfrac{\\sigma(s_i)}{\\sum_{j\\in\\mathcal{T}} \\sigma(s_j)}'}</M>
            </td>
            <td>DeepSeek-V3, Mistral 5 (<code>NORMALIZED_SIGMOID</code>)</td>
          </tr>
        </tbody>
      </table>
      <p>
        Why the variety? A softmax over all <M>E</M> experts makes the experts <em>compete</em>: raising one score lowers
        every other probability, which becomes awkward with hundreds of experts. A sigmoid scores each expert
        independently (“how well does this expert fit?”), which DeepSeek found to work better at large <M>E</M>; the
        normalisation afterwards just keeps the output scale fixed. Some models also multiply the routed output by a
        constant (DeepSeek-V3 uses 2.5; the Mistral 5 config has <code>routed_scale: 3.16</code>) to keep it on the same
        scale as a dense FFN’s output.
      </p>
      <Help title="How can a hard top-k choice be trained with gradients?">
        <p>
          <M>{'\\operatorname{TopK}'}</M> is a step function: nudging a score slightly usually does not change which
          experts are selected, and the selection itself has no useful gradient. The trick is that the router still
          learns through the <strong>gate weights</strong>: <M>{'y = \\sum g_i \\operatorname{FFN}_i(u)'}</M>, and{' '}
          <M>{'g_i'}</M> is a smooth function of the scores. If expert 3’s output reduced the loss,{' '}
          <M>{'\\partial L / \\partial g_3 < 0'}</M>, the gradient raises <M>{'s_3'}</M>, and expert 3 becomes more likely
          to be selected for similar tokens in future.
        </p>
        <p>
          The experts that were <em>not</em> selected get no gradient from this token — the router never learns what
          they would have done. That is why <M>{'k \\geq 2'}</M> was long considered necessary (so the router can compare
          at least two experts), why Shazeer added noise to the scores (exploration), and why load balancing (lesson 2)
          matters: an expert that never gets tokens never improves. Switch Transformer showed that <M>{'k = 1'}</M> can
          work too if balancing is handled well.
        </p>
      </Help>

      <h2>Total versus active parameters</h2>
      <p>
        An MoE model has two sizes, and you need both. <strong>Total parameters</strong> count every weight, all experts
        included: they decide how much memory the model needs and, roughly, how much it can know.{' '}
        <strong>Active parameters</strong> count the weights one token actually multiplies through — the backbone
        (attention, embeddings, norms, router, shared experts) plus <M>k</M> routed experts per MoE layer. They decide the
        compute per token: about <M>{'2 N_{\\text{active}}'}</M> FLOPs per token for inference and{' '}
        <M>{'6 N_{\\text{active}}'}</M> for training (chapter 5). Model names often encode both: “422B-A24B” is 422 B total,
        24 B active.
      </p>
      <p>Worked example, Mixtral 8x7B (<M>{'d = 4096'}</M>, 32 layers, 8 SwiGLU experts of hidden size 14,336, top-2):</p>
      <table>
        <thead>
          <tr>
            <th>piece</th>
            <th>calculation</th>
            <th>parameters</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>one expert</td>
            <td>3 × 4096 × 14,336 (gate, up, down)</td>
            <td>176 M</td>
          </tr>
          <tr>
            <td>all experts</td>
            <td>176 M × 8 experts × 32 layers</td>
            <td>45.1 B</td>
          </tr>
          <tr>
            <td>active experts</td>
            <td>176 M × 2 × 32</td>
            <td>11.3 B</td>
          </tr>
          <tr>
            <td>attention (GQA, 8 KV heads)</td>
            <td>32 × (2 × 4096² + 2 × 4096 × 1024)</td>
            <td>1.34 B</td>
          </tr>
          <tr>
            <td>embedding + unembedding</td>
            <td>2 × 32,000 × 4096</td>
            <td>0.26 B</td>
          </tr>
          <tr>
            <td>
              <strong>total / active</strong>
            </td>
            <td>45.1 + 1.34 + 0.26 / 11.3 + 1.34 + 0.26</td>
            <td>
              <strong>46.7 B / 12.9 B</strong>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        So “8x7B” is not 56 B: only the FFNs are replicated, attention and embeddings are shared. Mixtral needs the
        memory of a 47 B model but computes like a 13 B one — and in 2023 it matched or beat the dense Llama 2 70B on most
        benchmarks. The router itself (32 × 4096 × 8 ≈ 1 M weights) is a rounding error.
      </p>
      <p>
        Now play with the calculator. Start from the Mistral 5 Flash preset (its values are taken from the published{' '}
        <code>params.json</code>): 512 routed experts, 10 active, in 36 MoE layers.
      </p>

      <MoeParamsWidget />

      <p>
        The Flash preset shows the extreme of the 2026 design space: the routed experts are about 99% of the MoE weights,
        but a token touches only 10 / 512 ≈ 2% of them. That is how the model can be 422 B parameters in total and only
        about 24 B active. Drag the latent width up to 5,632 (the full model width) and watch the total explode to over a
        trillion: lesson 3 explains that trick.
      </p>
      <Callout kind="warn" title="Active parameters are not the whole cost">
        Active parameters fix the FLOPs, but not the memory: all 422 B weights must sit in (some) memory, because the
        next token may pick any expert. And at batch size 1 the speed of generation is set by how many <em>bytes</em> of
        weights each token reads, not by FLOPs (chapter 6). An MoE model is therefore cheap to <em>run</em> per token but
        expensive to <em>host</em> — the reason the experts are the first thing people quantize to 4 bits.
      </Callout>

      <h2>Why it works: capacity without compute</h2>
      <p>
        Scaling laws (chapter 5) say loss falls smoothly with parameter count. MoE exploits the fact that not every
        parameter has to be used for every token. Experiments since Switch Transformer show the same picture: at a fixed
        compute per token, adding experts keeps lowering the loss, with diminishing returns. Switch-Base with 128 experts
        reached the quality of the dense T5-Base about 7× faster in training steps at the same FLOPs per token. In 2024–2026
        terms: a well-made MoE with <M>{'N_{\\text{active}}'}</M> active parameters behaves roughly like a dense model
        several times larger, for the training and inference compute of one with <M>{'N_{\\text{active}}'}</M>.
      </p>
      <p>
        What do experts specialise in? Less than the name suggests. The Mixtral paper looked for experts per topic
        (biology, philosophy, maths…) and found almost none; instead routing follows <em>syntax and token type</em> —
        one expert gets indentation tokens in code, another punctuation, another numbers — and consecutive tokens often
        share experts. With hundreds of small experts (lesson 3), specialisation becomes sharper and more interpretable,
        but it is always learned, never assigned. An “expert” is a slice of FFN capacity, not a domain specialist.
      </p>
      <Help title="Where does MoE sit in a block, and in which blocks?">
        <p>
          The MoE layer replaces the FFN sublayer; attention is untouched. Not every block has to be MoE: Switch and
          GShard used MoE in every other block; DeepSeek-V3 keeps its first 3 of 61 blocks dense (early layers process
          low-level features that every token needs, and routing there is unstable early in training); Llama 4 Maverick
          alternates dense and MoE blocks.
        </p>
        <p>
          Mistral 5 Flash has 52 blocks: 36 with an MoE layer, 4 with a dense FFN and 12 with no FFN at all — its
          linear-attention layers sometimes stand on their own. The model card counts these as 92 “sublayers”: 52 + 36 + 4.
        </p>
      </Help>

      <h2>An MoE layer in code</h2>
      <p>
        The naive implementation loops over experts and processes, for each one, the tokens that chose it. Real kernels
        do the same thing with a sort and a “grouped GEMM” (lesson 2), but the logic is exactly this:
      </p>
      <Code lang="python" title="A top-k MoE layer in PyTorch (readable, not fast)">{`
        import torch, torch.nn as nn, torch.nn.functional as F

        class Expert(nn.Module):                      # an ordinary SwiGLU FFN
            def __init__(self, d, h):
                super().__init__()
                self.gate = nn.Linear(d, h, bias=False)
                self.up   = nn.Linear(d, h, bias=False)
                self.down = nn.Linear(h, d, bias=False)
            def forward(self, x):
                return self.down(F.silu(self.gate(x)) * self.up(x))

        class MoE(nn.Module):
            def __init__(self, d, h, n_experts, k):
                super().__init__()
                self.router = nn.Linear(d, n_experts, bias=False)
                self.experts = nn.ModuleList(Expert(d, h) for _ in range(n_experts))
                self.k = k

            def forward(self, x):                     # x: (tokens, d) — batch and sequence flattened
                scores = self.router(x)               # (tokens, E)
                top_s, top_i = scores.topk(self.k, dim=-1)
                gates = top_s.softmax(dim=-1)         # top-k, then softmax (Mixtral style)
                y = torch.zeros_like(x)
                for e, expert in enumerate(self.experts):
                    tok, slot = (top_i == e).nonzero(as_tuple=True)   # which tokens picked e, in which slot
                    if len(tok):
                        y[tok] += gates[tok, slot, None] * expert(x[tok])
                return y
      `}</Code>
      <p>
        Note the flattening: an MoE layer does not care which sequence a token came from. A batch of 8 sequences × 512
        tokens is just 4,096 independent rows to be routed. Below is the same computation in NumPy, small enough to run
        in your browser. It checks that the sparse layer gives exactly the result of running all experts and zeroing the
        unselected gates — and counts the FLOPs saved.
      </p>
      <PyRunner
        title="Sparse MoE = dense mixture with zeroed gates"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)
          d, h, E, k, T = 16, 32, 8, 2, 6           # width, expert hidden, experts, top-k, tokens

          W1 = rng.normal(0, d**-0.5, (E, d, h))     # each expert: a 2-layer ReLU MLP
          W2 = rng.normal(0, h**-0.5, (E, h, d))
          Wr = rng.normal(0, d**-0.5, (d, E))        # router
          x = rng.normal(size=(T, d))

          def expert(e, u):
              return np.maximum(u @ W1[e], 0) @ W2[e]

          scores = x @ Wr                            # (T, E)
          top = np.argsort(-scores, axis=1)[:, :k]   # indices of the k best experts per token
          sel = np.take_along_axis(scores, top, 1)
          g = np.exp(sel - sel.max(1, keepdims=True)); g /= g.sum(1, keepdims=True)

          # sparse: run only the selected experts
          y = np.zeros_like(x)
          for t in range(T):
              for j in range(k):
                  y[t] += g[t, j] * expert(top[t, j], x[t])

          # dense reference: run every expert, weight unselected ones by 0
          G = np.zeros((T, E)); np.put_along_axis(G, top, g, 1)
          y_dense = sum(G[:, [e]] * expert(e, x) for e in range(E))

          print("experts per token:", top.tolist())
          print("max |sparse - dense| =", np.abs(y - y_dense).max())
          flops_expert = 2 * (d * h + h * d)
          print(f"FFN FLOPs/token: sparse {k * flops_expert}, all experts {E * flops_expert} "
                f"({E // k}x saved)")
        `}
      />

      <h2>Summary</h2>
      <ul>
        <li>
          An MoE layer replaces the FFN by <M>E</M> expert FFNs and a linear router; each token runs only its top-
          <M>k</M> experts and adds their gate-weighted outputs to the residual stream.
        </li>
        <li>
          Gate weights come from the router scores (softmax over the selected, softmax over all, or normalised
          sigmoids); the router learns through them even though the top-k choice itself has no gradient.
        </li>
        <li>
          <strong>Total</strong> parameters set the memory and the capacity; <strong>active</strong> parameters set the
          FLOPs per token. Mixtral 8x7B: 46.7 B total, 12.9 B active. Mistral 5 Flash: 422 B / ~24 B.
        </li>
        <li>Routing is per token, not per sequence, and experts specialise on token types more than on topics.</li>
        <li>
          Open problems this creates — unbalanced experts, scattering experts across GPUs — are the subject of lesson 2.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'An MoE layer has 64 experts and routes each token to its top-4. Ignoring the router, how much FFN compute does a token use compared with running all 64 experts?',
    options: ['1/16', '1/4', '4/64 of the memory but the same compute', 'The same: all experts are evaluated and then masked'],
    answer: 0,
    explain: 'Only the 4 selected experts are evaluated: 4/64 = 1/16 of the FFN FLOPs. The memory, however, still holds all 64 experts.',
  },
  {
    type: 'mcq',
    prompt: 'Why is Mixtral “8x7B” about 47 B parameters in total rather than 56 B?',
    options: [
      'Only the FFNs are replicated 8×; attention and embeddings exist once',
      'Each expert is pruned to 5.8 B parameters after training',
      'Two experts share weights',
      'The router replaces the attention layers',
    ],
    answer: 0,
    explain: 'A “7B” Mistral model is ~5.6 B of FFN plus ~1.6 B of attention and embeddings. Mixtral copies only the FFN: 8 × 5.6 B + 1.6 B ≈ 46.7 B.',
  },
  {
    type: 'mcq',
    prompt: 'The top-k selection is not differentiable. How does the router still learn?',
    options: [
      'Through the gate weights $g_i$, which are smooth functions of the scores of the selected experts',
      'It is trained separately with a supervised label for each token',
      'It does not learn; router weights are fixed at initialisation',
      'Through the gradients of all experts, including the ones not selected',
    ],
    answer: 0,
    explain: 'The output is $\\sum g_i \\operatorname{FFN}_i(u)$, so $\\partial L/\\partial s_i$ flows through $g_i$ for the selected experts. Unselected experts get no gradient from that token.',
  },
  {
    type: 'mcq',
    prompt: 'A model is described as “95B-A7B”. Which statements are correct?',
    options: [
      'Its weights need roughly the memory of a 95 B-parameter model',
      'Each token costs roughly the FLOPs of a 7 B-parameter dense model',
      'It can be run with only 7 B parameters in memory, because the other experts are never used',
      'Each sequence is assigned to one 7 B expert',
    ],
    answer: [0, 1],
    explain: 'Total parameters set memory, active ones set compute. Every expert is used by some token, so all 95 B must be available; routing is per token and per layer, not per sequence.',
  },
];
