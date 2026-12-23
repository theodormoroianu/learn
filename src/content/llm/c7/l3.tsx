import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { EfficientAttentionMemoryWidget } from '../../../widgets/llm/EfficientAttentionMemory';

export default function Lesson() {
  return (
    <>
      <p>
        Everything so far kept the essential property of softmax attention: every token’s key and value is stored,
        and every new query can look at any of them exactly. That is what makes transformers so good at copying and
        retrieval — and it is also why the cache grows without bound. This lesson gives that property up. A{' '}
        <strong>linear-attention</strong> layer compresses the entire past into a <strong>fixed-size state
        matrix</strong>, updated once per token like an RNN, so memory and per-token cost no longer depend on context
        length at all.
      </p>
      <p>
        The idea is old (2020), but the version that works is recent. We build it in steps — linear attention,
        decay gates and state-space models (Mamba), the delta rule (DeltaNet), gating plus delta (Gated DeltaNet, used
        in Qwen3-Next), and finally several delta steps per token (<strong>Gated DeltaProduct</strong>, the linear
        layer of Mistral 5). Each step fixes a specific weakness of the one before, and they all share one equation
        shape:
      </p>
      <MB>{'S_t = S_{t-1} A_t + B_t, \\qquad o_t = S_t\\, q_t'}</MB>
      <p>
        A <strong>state</strong> <M>{'S_t \\in \\mathbb{R}^{d_v \\times d_k}'}</M>, a <strong>transition</strong>{' '}
        <M>{'A_t'}</M> that decides what to keep, a <strong>write</strong> <M>{'B_t'}</M> that adds the new token, and a
        read-out with the query. Keep this template in mind; each section just fills in <M>{'A_t'}</M> and{' '}
        <M>{'B_t'}</M>.
      </p>

      <h2>Linear attention: dropping the softmax</h2>
      <p>
        Causal attention for one head is <M>{'o_t = \\sum_{s \\le t} a_{ts} v_s'}</M> with{' '}
        <M>{'a_{ts} \\propto \\exp(q_t \\cdot k_s)'}</M>. The exponential is what forces us to keep every{' '}
        <M>{'k_s'}</M>: <M>{'\\exp(q_t \\cdot k_s)'}</M> cannot be split into a part depending on <M>t</M> and a part
        depending on <M>s</M>. Katharopoulos et al. (2020, “Transformers are RNNs”) asked what happens if the similarity
        is a plain dot product of (possibly feature-mapped) vectors. Drop the normalisation for a moment:
      </p>
      <MB>{'o_t = \\sum_{s \\le t} (q_t^\\top k_s)\\, v_s = \\sum_{s \\le t} v_s\\, (k_s^\\top q_t) = \\Big(\\underbrace{\\sum_{s \\le t} v_s k_s^\\top}_{S_t}\\Big)\\, q_t'}</MB>
      <p>
        Matrix multiplication is associative, so we can sum the outer products <M>{'v_s k_s^\\top'}</M> <em>first</em>.
        That sum is a <M>{'d_v \\times d_k'}</M> matrix that can be updated token by token:
      </p>
      <MB>{'S_t = S_{t-1} + v_t k_t^\\top, \\qquad o_t = S_t\\, q_t'}</MB>
      <p>
        In the template, <M>{'A_t = I'}</M> and <M>{'B_t = v_t k_t^\\top'}</M>. Per token, the cost is one outer-product
        update and one matrix–vector product: <M>{'O(d_k d_v)'}</M>, <strong>independent of <M>t</M></strong>. The
        state replaces the KV cache entirely.
      </p>
      <p>
        Worked size comparison. A linear-attention layer with 32 heads, each with a <M>{'128 \\times 128'}</M> state,
        holds <M>{'32 \\times 128^2 = 524{,}288'}</M> numbers — about 1 MiB in FP16, forever. A GQA layer with 8 K/V
        heads of 128 dims caches <M>{'2 \\times 8 \\times 128 = 2048'}</M> numbers <em>per token</em>. The two are
        equal at 256 tokens; at 128k tokens the GQA layer needs 512× more.
      </p>
      <Help title="What about the softmax normalisation and the feature map φ?">
        <p>
          The original linear attention replaced <M>{'\\exp(q\\cdot k)'}</M> by <M>{'\\phi(q)\\cdot\\phi(k)'}</M> with a
          positive feature map such as <M>{'\\phi(x) = \\operatorname{elu}(x) + 1'}</M>, and normalised by{' '}
          <M>{'\\phi(q_t)^\\top \\sum_s \\phi(k_s)'}</M>, which is also a running sum. Performer used random features
          to approximate the exponential kernel itself.
        </p>
        <p>
          Modern variants mostly do neither. They L2-normalise <M>q</M> and <M>k</M>, drop the denominator (it was
          numerically troublesome), and put a normalisation layer on the output instead. The short causal convolution
          and output gate you will see below also come from this line of work.
        </p>
      </Help>

      <h3>Two ways to compute the same thing</h3>
      <p>
        The recurrent form is ideal for decoding. For training, a recurrence over 8k tokens would be painfully
        sequential — but the same layer also has a <strong>parallel form</strong>: attention without softmax,{' '}
        <M>{'O = (QK^\\top \\odot \\text{causal mask})\\, V'}</M>, which is one big matrix multiplication. In practice
        training uses a <strong>chunkwise</strong> mix: split the sequence into chunks of, say, 64 tokens, use the
        parallel form inside each chunk, and pass the state from chunk to chunk. The cell checks that all three agree.
      </p>
      <PyRunner
        title="Linear attention: recurrent, parallel and chunkwise forms"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)
          T, dk, dv, C = 256, 16, 16, 64              # tokens, key dim, value dim, chunk size
          Q, K = rng.normal(size=(T, dk)), rng.normal(size=(T, dk))
          V = rng.normal(size=(T, dv))

          # 1) recurrent: a fixed-size state, one update per token (decoding)
          S = np.zeros((dv, dk)); rec = []
          for t in range(T):
              S += np.outer(V[t], K[t])
              rec.append(S @ Q[t])
          rec = np.array(rec)

          # 2) parallel: masked (Q K^T) V, like attention without softmax (training)
          par = np.tril(Q @ K.T) @ V

          # 3) chunkwise: parallel inside a chunk, carry the state between chunks
          S = np.zeros((dv, dk)); chk = []
          for c in range(0, T, C):
              q, k, v = Q[c:c + C], K[c:c + C], V[c:c + C]
              chk.append(q @ S.T + np.tril(q @ k.T) @ v)   # past chunks via S, this chunk via the mask
              S += v.T @ k
          chk = np.vstack(chk)

          print("recurrent vs parallel :", np.abs(rec - par).max())
          print("chunkwise vs parallel :", np.abs(chk - par).max())
          print("state size:", dv * dk, "numbers, whatever T is")
        `}
      />

      <h2>The catch: a memory that never forgets</h2>
      <p>
        Think of <M>S</M> as an <strong>associative memory</strong>. Writing <M>{'v k^\\top'}</M> stores the pair{' '}
        <M>{'k \\mapsto v'}</M>; reading with <M>k</M> returns <M>{'S k = v (k^\\top k) = v'}</M> if <M>k</M> is a unit
        vector and nothing else is stored. With many pairs, reading key <M>{'k_i'}</M> returns
      </p>
      <MB>{'S k_i = v_i + \\sum_{j \\ne i} v_j\\, (k_j^\\top k_i)'}</MB>
      <p>
        — the right value plus <strong>interference</strong> from every other key that is not orthogonal to it. A{' '}
        <M>{'d_k'}</M>-dimensional space holds at most <M>{'d_k'}</M> orthogonal keys, so a 128-dim head can store
        about 128 pairs cleanly; after that, every write adds noise to every read, forever, because plain linear
        attention has no way to remove anything. This is the root of its well-known weakness: early linear-attention
        transformers were clearly worse than softmax ones, especially at recall (“what was the phone number?”).
      </p>
      <p>The rest of the lesson is about two remedies: <strong>forget</strong> selectively, and <strong>overwrite</strong> instead of adding.</p>

      <h2>Remedy 1: decay gates and state-space models</h2>
      <p>
        Let the state fade. Multiply it by a <strong>decay</strong> <M>{'\\alpha_t \\in (0, 1)'}</M> before each
        write:
      </p>
      <MB>{'S_t = \\alpha_t\\, S_{t-1} + v_t k_t^\\top'}</MB>
      <p>
        A pair written <M>m</M> tokens ago is now scaled by the product of the <M>m</M> decays — with a constant 0.99,
        by <M>{'0.99^{100} = 0.37'}</M> after 100 tokens and <M>{'0.99^{1000} \\approx 4 \\times 10^{-5}'}</M> after
        1,000. Old interference fades. The crucial modern twist is that <M>{'\\alpha_t'}</M> is{' '}
        <strong>data-dependent</strong>: computed from the current token, so the model can decide to keep its memory
        through a boring stretch and wipe it at a section break. RetNet (fixed decay), GLA (per-channel gates), and
        Mamba-2 (one scalar per head per token) are all this equation.
      </p>
      <h3>Mamba and the SSM view</h3>
      <p>
        The same structure arrived from a different direction. <strong>State-space models</strong> (S4, 2021) come from
        control theory: a continuous linear system <M>{"h'(\\tau) = A h(\\tau) + B x(\\tau)"}</M>,{' '}
        <M>{'y = C h'}</M>, discretised with a step size <M>{'\\Delta'}</M> into the recurrence
      </p>
      <MB>{'h_t = \\bar A\\, h_{t-1} + \\bar B\\, x_t, \\qquad y_t = C\\, h_t, \\qquad \\bar A = e^{\\Delta A}'}</MB>
      <p>
        Early SSMs had fixed <M>{'A, B, C'}</M>, so they could not decide what to remember based on content.{' '}
        <strong>Mamba</strong> (Gu &amp; Dao, 2023) made <M>{'\\Delta_t'}</M>, <M>{'B_t'}</M> and <M>{'C_t'}</M>{' '}
        functions of the current input — a “selective” SSM. A large <M>{'\\Delta_t'}</M> means “reset and focus on this
        token”, a small one “ignore this token, keep the state”. <strong>Mamba-2</strong> (2024) then restricted{' '}
        <M>A</M> to a scalar times identity and showed the result is exactly gated linear attention, with{' '}
        <M>{'C_t \\leftrightarrow q_t'}</M>, <M>{'B_t \\leftrightarrow k_t'}</M>, <M>{'x_t \\leftrightarrow v_t'}</M>{' '}
        and <M>{'e^{\\Delta_t A} \\leftrightarrow \\alpha_t'}</M>.
      </p>
      <table>
        <thead>
          <tr>
            <th>SSM name (Mamba-2)</th>
            <th>linear-attention name</th>
            <th>role</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <M>{'x_t'}</M> (input)
            </td>
            <td>
              <M>{'v_t'}</M> (value)
            </td>
            <td>what is written</td>
          </tr>
          <tr>
            <td>
              <M>{'B_t'}</M>
            </td>
            <td>
              <M>{'k_t'}</M> (key)
            </td>
            <td>where it is written</td>
          </tr>
          <tr>
            <td>
              <M>{'C_t'}</M>
            </td>
            <td>
              <M>{'q_t'}</M> (query)
            </td>
            <td>what is read</td>
          </tr>
          <tr>
            <td>
              <M>{'\\bar A_t = e^{\\Delta_t A}'}</M>
            </td>
            <td>
              <M>{'\\alpha_t'}</M> (decay gate)
            </td>
            <td>how much of the past survives</td>
          </tr>
          <tr>
            <td>state size <M>N</M> (e.g. 128)</td>
            <td>
              key dim <M>{'d_k'}</M>
            </td>
            <td>memory capacity per channel</td>
          </tr>
        </tbody>
      </table>
      <Callout kind="info" title="One family, many names">
        This “state space duality” is why the field now talks about one family. Mamba-2 layers (Nemotron-H, the
        Nemotron 3 hybrids, IBM Granite 4), gated linear attention, RetNet and DeltaNet are all linear recurrences with
        a matrix-valued state; they differ only in the transition <M>{'A_t'}</M> and the write <M>{'B_t'}</M>. When the
        Mistral 5 notes compare Nemotron’s Mamba-2 layers with Mistral’s Gated DeltaProduct layers, they are comparing
        two choices of transition.
      </Callout>
      <h2>Remedy 2: the delta rule</h2>
      <p>
        Decay forgets by age, but uniformly: to make room for a new fact it fades <em>everything</em>, including an
        important fact from 500 tokens ago. What we want is to <strong>overwrite</strong> just the slot the new key
        points to. <strong>DeltaNet</strong> (Schlag et al., 2021; made fast and scaled by Yang et al., 2024) does this
        with the classic delta rule from 1960s learning theory. Before writing, ask the memory what it currently
        returns for <M>{'k_t'}</M>, and write only the <em>difference</em>:
      </p>
      <MB>{'S_t = S_{t-1} + \\beta_t\\,\\big(v_t - S_{t-1} k_t\\big)\\, k_t^\\top'}</MB>
      <p>
        With unit-norm <M>{'k_t'}</M> and write strength <M>{'\\beta_t = 1'}</M>, afterwards{' '}
        <M>{'S_t k_t = S_{t-1}k_t + (v_t - S_{t-1}k_t) = v_t'}</M> exactly: the new pair is stored perfectly, the old
        content along direction <M>{'k_t'}</M> is replaced, and every direction orthogonal to <M>{'k_t'}</M> is
        untouched. With <M>{'\\beta_t < 1'}</M> it moves partway. It is one step of gradient descent on the loss{' '}
        <M>{'\\tfrac12 \\lVert S k_t - v_t \\rVert^2'}</M> with learning rate <M>{'\\beta_t'}</M> — the layer literally
        trains a little linear model on the context as it reads.
      </p>
      <p>Rearranging puts it into the template:</p>
      <MB>{'S_t = S_{t-1}\\,\\underbrace{\\big(I - \\beta_t k_t k_t^\\top\\big)}_{A_t} + \\underbrace{\\beta_t\\, v_t k_t^\\top}_{B_t}'}</MB>
      <p>
        The transition is no longer the identity or a scalar but a <strong>matrix</strong>: the identity minus a rank-1
        projection onto <M>{'k_t'}</M>. It erases (fully when <M>{'\\beta_t = 1'}</M>) the component of the memory
        along <M>{'k_t'}</M>, then <M>{'B_t'}</M> writes the new value there. A tiny example with{' '}
        <M>{'d_k = d_v = 2'}</M>: the memory holds <M>{'e_1 \\mapsto (5, 0)'}</M>, i.e.{' '}
        <M>{'S = \\begin{pmatrix} 5 & 0 \\\\ 0 & 0 \\end{pmatrix}'}</M>, and token <M>t</M> brings{' '}
        <M>{'k = e_1'}</M>, <M>{'v = (0, 7)'}</M>, <M>{'\\beta = 1'}</M>.
      </p>
      <table>
        <thead>
          <tr>
            <th>rule</th>
            <th>new state</th>
            <th>read with <M>{'e_1'}</M></th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>additive <M>{'S + v k^\\top'}</M></td>
            <td>
              <M>{'\\begin{pmatrix} 5 & 0 \\\\ 7 & 0 \\end{pmatrix}'}</M>
            </td>
            <td>(5, 7) — old and new value mixed</td>
          </tr>
          <tr>
            <td>delta <M>{'S + (v - Sk)k^\\top'}</M></td>
            <td>
              <M>{'\\begin{pmatrix} 0 & 0 \\\\ 7 & 0 \\end{pmatrix}'}</M>
            </td>
            <td>(0, 7) — cleanly overwritten</td>
          </tr>
        </tbody>
      </table>

      <EfficientAttentionMemoryWidget />

      <h2>Gated DeltaNet: decay and delta together</h2>
      <p>
        The two remedies are complementary: decay clears out stale memory in bulk (useful at topic changes), the delta
        rule makes precise edits. <strong>Gated DeltaNet</strong> (Yang, Kautz &amp; Hatamizadeh, ICLR 2025) uses both:
      </p>
      <MB>{'S_t = \\alpha_t\\, S_{t-1}\\big(I - \\beta_t k_t k_t^\\top\\big) + \\beta_t\\, v_t k_t^\\top, \\qquad o_t = S_t\\, q_t'}</MB>
      <p>
        with <M>{'\\alpha_t \\in (0,1)'}</M> and <M>{'\\beta_t \\in (0,1)'}</M> both computed from the current token
        (a sigmoid for <M>\beta</M>, a softplus-parameterised exponential for <M>\alpha</M>, as in Mamba-2). It is the
        linear layer of Qwen3-Next (three Gated DeltaNet layers for every gated softmax-attention layer),
        and Kimi Linear’s “KDA” is a refinement with per-channel decay. Around the core recurrence, a production layer
        adds a few cheap but important pieces:
      </p>
      <Code lang="python" title="One Gated DeltaNet head at decode time (PyTorch style, no batching)">{`
        def gated_deltanet_step(x, state, conv_buf, p):
            # 1. projections from the current token's residual vector x (d,)
            q, k, v = p.Wq @ x, p.Wk @ x, p.Wv @ x
            # 2. short causal convolution over the last 4 tokens: cheap local context
            conv_buf = torch.cat([conv_buf[1:], torch.cat([q, k, v])[None]])   # rolling (4, 3*dh)
            q, k, v = F.silu((p.conv_w * conv_buf).sum(0)).split(dh)
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)               # unit-norm keys keep I - b k k^T stable
            # 3. data-dependent gates
            beta  = torch.sigmoid(p.Wb @ x)                                     # write strength in (0, 1)
            alpha = torch.exp(-p.A * F.softplus(p.Wa @ x + p.dt_bias))          # decay in (0, 1)
            # 4. the recurrence: decay, erase along k, write v
            state = alpha * state
            state = state + beta * torch.outer(v - state @ k, k)
            o = state @ q
            # 5. output gate + norm, then the head's slice of the output projection
            o = rms_norm(o) * F.silu(p.Wg @ x)
            return o, state, conv_buf          # state: (dv, dk), conv_buf: (4, 3*dh) -- both fixed size
      `}</Code>
      <Help title="How is a matrix-transition recurrence trained in parallel?">
        <p>
          For decay-only models the chunkwise trick is easy: products of scalars. For the delta rule the transitions
          are matrices, and multiplying <M>{'d_k \\times d_k'}</M> matrices per token would be far too expensive.
          Yang et al. (2024) showed that a product of <M>C</M> terms <M>{'(I - \\beta_i k_i k_i^\\top)'}</M> can be
          written compactly as <M>{'I - W^\\top K'}</M> (the “WY representation” from numerical linear algebra), where{' '}
          <M>W</M> is computed for a whole chunk by solving a small triangular system.
        </p>
        <p>
          Inside a chunk of 64 tokens everything then becomes matrix multiplications, which run on tensor cores, and
          only the state is passed from chunk to chunk. Training cost is linear in sequence length, and throughput is
          comparable to FlashAttention at moderate lengths and much better at long ones. This kernel work (in the
          open-source <code>flash-linear-attention</code> library) is what made DeltaNet practical.
        </p>
      </Help>
      <h2>Gated DeltaProduct: several delta steps per token</h2>
      <p>
        One delta step changes the memory along one direction per token. Can a linear RNN track a situation that
        changes in a more complex way each step — say, the order of three cups after a shuffle? This is{' '}
        <strong>state tracking</strong>, and it is a known weak spot: Grazzi et al. (2025) proved that if every
        transition has only eigenvalues in <M>{'[0, 1]'}</M>, as in Mamba or DeltaNet with{' '}
        <M>{'\\beta \\in (0,1)'}</M>, the model cannot even track the parity of a bit string. The matrix{' '}
        <M>{'I - \\beta k k^\\top'}</M> has eigenvalue <M>{'1 - \\beta'}</M> along <M>k</M> and 1 elsewhere, so allowing{' '}
        <M>{'\\beta \\in (0, 2)'}</M> gives eigenvalues down to <M>-1</M>: at <M>{'\\beta = 2'}</M> it is a{' '}
        <strong>Householder reflection</strong>, which can swap two coordinates.
      </p>
      <p>
        <strong>DeltaProduct</strong> (Siems et al., 2025) goes further: take <M>{'n_h'}</M> delta steps per token,
        each with its own key, value and strength from separate projections of the same token, and read once at the
        end. With the decay applied once per token (<strong>Gated DeltaProduct</strong>):
      </p>
      <MB>{'S_t = \\alpha_t S_{t-1} \\underbrace{\\prod_{j=1}^{n_h} \\big(I - \\beta_{t,j} k_{t,j} k_{t,j}^\\top\\big)}_{A_t:\\ \\text{a product of } n_h \\text{ transitions}} + B_t, \\qquad o_t = S_t\\, q_t'}</MB>
      <p>
        where <M>{'B_t'}</M> collects the <M>{'n_h'}</M> writes (each later step also transforms the earlier writes).
        The name says it: the transition is a <em>product</em> of generalised Householder matrices. A product of{' '}
        <M>{'n_h'}</M> of them can act in an <M>{'n_h'}</M>-dimensional subspace — rotate, reflect, permute — instead of
        along one line. Any permutation of 3 items is a product of at most 2 swaps, so <M>{'n_h = 2'}</M> already
        handles any 3-cup shuffle per token; <M>{'n_h = 1'}</M> cannot do a 3-cycle in one step.
      </p>
      <PyRunner
        title="Tracking a shuffle with products of Householder reflections"
        code={`
          import numpy as np
          I = np.eye(3)
          def swap(i, j):                       # Householder reflection with beta = 2: swaps coordinates i and j
              k = np.zeros(3); k[i], k[j] = 1, -1; k /= np.linalg.norm(k)
              return I - 2 * np.outer(k, k)

          cycle = swap(0, 1) @ swap(1, 2)       # product of 2 transitions = a 3-cycle permutation
          print("two reflections multiplied:\\n", cycle.round(3))
          print("eigenvalues of one factor:", np.linalg.eigvalsh(swap(0, 1)).round(3), "(a -1 appears)")

          # track a ball through 8 random shuffles, two ways
          rng = np.random.default_rng(0)
          moves = {"swap01": swap(0, 1), "swap12": swap(1, 2), "cycle": cycle}
          state, cups = np.array([1.0, 0, 0]), 0      # ball starts under cup 0
          for _ in range(8):
              name = ["swap01", "swap12", "cycle"][rng.integers(3)]
              state = state @ moves[name]             # linear state times this token's transition
              for i, j in {"swap01": [(0, 1)], "swap12": [(1, 2)], "cycle": [(0, 1), (1, 2)]}[name]:
                  cups = j if cups == i else i if cups == j else cups   # ground truth, plain Python
          print("state:", state.round(3), "-> ball under cup", int(np.argmax(state)), "| truth:", cups)

          # with beta in (0, 1) the factor only shrinks along k: information leaks away instead of moving
          k = np.array([1, -1, 0]) / np.sqrt(2)
          print("beta = 0.9 factor eigenvalues:", np.linalg.eigvalsh(I - 0.9 * np.outer(k, k)).round(2))
        `}
      />
      <p>
        Mistral 5 uses this as its linear layer with <code>num_householder: 3</code>: three keys, values and strengths
        per token, three sequential updates, one decay, one read. In the paper, the update is implemented by feeding
        a DeltaNet kernel an interleaved sequence that is <M>{'n_h'}</M> times longer and keeping every{' '}
        <M>{'n_h'}</M>-th output, so the training cost of the recurrence grows about <M>{'n_h'}</M>-fold; the state
        size does not change at all. The DeltaProduct paper reports clearly better state tracking and language
        modelling than Gated DeltaNet at equal state size, improving as <M>{'n_h'}</M> grows.
      </p>

      <h2>What linear attention still cannot do</h2>
      <p>
        A fixed state is a fixed budget. A 128 × 128 head stores at most a few hundred clean associations, however
        clever the update; a 100k-token document has far more facts than that. On tasks that need{' '}
        <strong>exact recall of arbitrary earlier content</strong> — copying a long passage, needle-in-a-haystack
        lookups, multi-hop questions over a long document — pure linear-attention models of equal size still trail
        softmax attention, sometimes badly. Softmax attention’s growing cache is not just a cost; it is a perfect,
        lossless memory.
      </p>
      <table>
        <thead>
          <tr>
            <th>layer</th>
            <th>transition <M>{'A_t'}</M></th>
            <th>write <M>{'B_t'}</M></th>
            <th>used in</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>linear attention</td>
            <td>
              <M>I</M>
            </td>
            <td>
              <M>{'v_t k_t^\\top'}</M>
            </td>
            <td>2020 research models</td>
          </tr>
          <tr>
            <td>Mamba-2 / gated linear attention</td>
            <td>
              <M>{'\\alpha_t I'}</M>
            </td>
            <td>
              <M>{'v_t k_t^\\top'}</M>
            </td>
            <td>Nemotron-H, Nemotron 3, Granite 4</td>
          </tr>
          <tr>
            <td>DeltaNet</td>
            <td>
              <M>{'I - \\beta_t k_t k_t^\\top'}</M>
            </td>
            <td>
              <M>{'\\beta_t v_t k_t^\\top'}</M>
            </td>
            <td>research</td>
          </tr>
          <tr>
            <td>Gated DeltaNet</td>
            <td>
              <M>{'\\alpha_t (I - \\beta_t k_t k_t^\\top)'}</M>
            </td>
            <td>
              <M>{'\\beta_t v_t k_t^\\top'}</M>
            </td>
            <td>Qwen3-Next, Kimi Linear (a variant)</td>
          </tr>
          <tr>
            <td>Gated DeltaProduct</td>
            <td>
              <M>{'\\alpha_t \\prod_{j=1}^{n_h}(I - \\beta_{t,j} k_{t,j} k_{t,j}^\\top)'}</M>
            </td>
            <td>
              <M>{'n_h'}</M> writes
            </td>
            <td>Mistral 5 (<M>{'n_h = 3'}</M>)</td>
          </tr>
        </tbody>
      </table>
      <p>
        The obvious move is not to choose: use mostly cheap linear layers and keep a few softmax layers for exact
        recall. That is the hybrid architecture of the next lesson.
      </p>

      <h2>Summary</h2>
      <ul>
        <li>
          Without the softmax, attention becomes <M>{'(\\sum_s v_s k_s^\\top) q_t'}</M>: a fixed-size state updated per
          token. Constant memory and per-token cost; parallel and chunkwise forms for training.
        </li>
        <li>
          The state is an associative memory with limited capacity; pure additive writes cause ever-growing
          interference.
        </li>
        <li>
          <strong>Decay</strong> (Mamba-2, gated linear attention) forgets by age with a data-dependent{' '}
          <M>{'\\alpha_t'}</M>. <strong>Delta rule</strong> (DeltaNet) overwrites: read <M>{'S k'}</M>, write the
          correction. <strong>Gated DeltaNet</strong> combines both.
        </li>
        <li>
          <strong>Gated DeltaProduct</strong> applies <M>{'n_h'}</M> delta steps per token, so the transition is a
          product of <M>{'n_h'}</M> Householder-like matrices — better state tracking at the same state size.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Why can linear attention be computed with a fixed-size state while softmax attention cannot?',
    options: [
      'Because linear attention uses smaller heads',
      'Because without the exponential, $\\sum_s (q_t^\\top k_s) v_s = (\\sum_s v_s k_s^\\top) q_t$ — the past can be summed before the query is known',
      'Because linear attention only looks at the last token',
      'Because the softmax requires FP32',
    ],
    answer: 1,
    explain: 'Associativity: the dot-product similarity factorises, so the outer products can be accumulated into one $d_v \\times d_k$ matrix. $\\exp(q \\cdot k)$ does not factorise this way, so softmax attention must keep every key.',
  },
  {
    type: 'mcq',
    prompt: 'A unit-norm key $k$ is written with the delta rule and $\\beta = 1$. What does the memory return when read with $k$ afterwards?',
    options: ['Exactly the new value $v$', 'The old value plus $v$', 'The old value, decayed', 'Zero'],
    answer: 0,
    explain: '$S_t k = S_{t-1}k + (v - S_{t-1}k)(k^\\top k) = v$. The delta rule replaces what was stored along $k$ instead of adding to it.',
  },
  {
    type: 'mcq',
    prompt: 'How does Gated DeltaProduct with $n_h = 3$ differ from Gated DeltaNet?',
    options: [
      'It has a state three times larger',
      'It reads from the state three times per token',
      'It applies three delta-rule updates per token, each with its own key, value and strength, so the transition is a product of three matrices; the state size is unchanged',
      'It uses three separate state matrices and averages them',
    ],
    answer: 2,
    explain: 'Three sequential updates, one decay, one read. The transition $\\prod_j (I - \\beta_j k_j k_j^\\top)$ can act in a 3-dimensional subspace, which improves state tracking.',
  },
  {
    type: 'mcq',
    prompt: 'In the Mamba-2 / linear-attention correspondence, which SSM quantity plays the role of the query?',
    options: ['$x_t$', '$B_t$', '$C_t$', '$\\Delta_t$'],
    answer: 2,
    explain: 'The output is $y_t = C_t h_t$, a read-out of the state — like $o_t = S_t q_t$. $B_t$ plays the key, $x_t$ the value and $e^{\\Delta_t A}$ the decay gate.',
  },
  {
    type: 'mcq',
    prompt: 'Select every true statement about pure linear-attention models. (select all that apply)',
    options: [
      'Their memory per sequence does not grow with context length',
      'They match softmax attention on exact recall of arbitrary long-ago content',
      'They can be trained in parallel with chunkwise algorithms',
      'Their per-token decode cost is constant',
    ],
    answer: [0, 2, 3],
    explain: 'Fixed state, chunkwise parallel training, constant decode cost — but a fixed-size state is lossy, so exact long-range recall remains their weakness.',
  },
];
