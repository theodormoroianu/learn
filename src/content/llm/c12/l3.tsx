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
        In 2023 a 7B model that could hold a decent conversation was a small miracle. By 2025 models of 1–4B parameters
        were solving competition maths and running on phones. Better data and longer training explain part of that; the
        rest is <strong>distillation</strong> — training a small <em>student</em> to imitate a big <em>teacher</em>. Almost
        every small open model you meet (Gemma, Llama 3.2 1B/3B, the Minitron family, the DeepSeek-R1 “Distill” models,
        Qwen3’s small sizes) was made this way. This lesson explains what the student actually learns, the loss
        functions involved, the three flavours of LLM distillation, how pruning fits in, and when distillation is the
        right tool compared with quantization or LoRA.
      </p>

      <h2>The idea: learn from the whole distribution</h2>
      <p>
        Hinton, Vinyals and Dean (“Distilling the Knowledge in a Neural Network”, 2015) started from a simple
        observation. When you train on labelled data, each example says only “the answer is <em>this</em>”. But a trained
        model knows much more than its top answer: an MNIST classifier looking at a sloppy 2 might say “2: 0.90,
        3: 0.07, 7: 0.03, everything else ≈ 0”. That the 2 looks a bit like a 3 and hardly at all like a 4 is real
        knowledge about the data — Hinton called it <strong>dark knowledge</strong> — and it is thrown away if you only
        keep the argmax.
      </p>
      <p>
        So instead of training the student on the one-hot label, train it to match the teacher’s full output
        distribution. For a language model the “label” is the next token, and the teacher’s output is a probability
        for every one of the ~100–250k vocabulary entries, at <em>every</em> position. That is a vastly richer training
        signal than the single token that actually came next in the text.
      </p>
      <table>
        <thead>
          <tr>
            <th></th>
            <th>ordinary pretraining (chapter 2)</th>
            <th>distillation</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>target at each position</td>
            <td>one-hot: the token that occurred</td>
            <td>teacher’s distribution <M>{'p_T(\\cdot \\mid x_{<t})'}</M></td>
          </tr>
          <tr>
            <td>what the student learns</td>
            <td>the empirical data distribution, one sample at a time</td>
            <td>the teacher’s beliefs, including the near-misses</td>
          </tr>
          <tr>
            <td>noise in the target</td>
            <td>high — the text is one random draw</td>
            <td>low — an averaged, smoothed estimate</td>
          </tr>
          <tr>
            <td>extra cost</td>
            <td>none</td>
            <td>a teacher forward pass per training token (or stored logits)</td>
          </tr>
        </tbody>
      </table>

      <h2>Soft targets and temperature</h2>
      <p>
        Take the context “The cat sat on the” and a toy five-token vocabulary. The teacher produces logits, and
        softmax (chapter 1) with a <strong>temperature</strong> <M>T</M> turns them into probabilities:
      </p>
      <MB>{'p_i^{(T)} = \\frac{\\exp(z_i / T)}{\\sum_j \\exp(z_j / T)}'}</MB>
      <table>
        <thead>
          <tr>
            <th>token</th>
            <th>logit</th>
            <th>one-hot label</th>
            <th>
              <M>{'T = 1'}</M>
            </th>
            <th>
              <M>{'T = 2'}</M>
            </th>
            <th>
              <M>{'T = 4'}</M>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>mat</td>
            <td>6.0</td>
            <td>1</td>
            <td>0.693</td>
            <td>0.459</td>
            <td>0.328</td>
          </tr>
          <tr>
            <td>sofa</td>
            <td>4.5</td>
            <td>0</td>
            <td>0.155</td>
            <td>0.217</td>
            <td>0.225</td>
          </tr>
          <tr>
            <td>floor</td>
            <td>4.0</td>
            <td>0</td>
            <td>0.094</td>
            <td>0.169</td>
            <td>0.199</td>
          </tr>
          <tr>
            <td>rug</td>
            <td>3.5</td>
            <td>0</td>
            <td>0.057</td>
            <td>0.132</td>
            <td>0.175</td>
          </tr>
          <tr>
            <td>moon</td>
            <td>0.0</td>
            <td>0</td>
            <td>0.002</td>
            <td>0.023</td>
            <td>0.073</td>
          </tr>
          <tr>
            <td>
              <em>entropy</em>
            </td>
            <td></td>
            <td>0 bits</td>
            <td>1.35 bits</td>
            <td>1.94 bits</td>
            <td>2.19 bits</td>
          </tr>
        </tbody>
      </table>
      <p>
        The one-hot label has zero entropy: it says “mat”, full stop, and treats “sofa” and “moon” as equally wrong. The
        soft target ranks every alternative: sofa is plausible, rug less so, moon is absurd. Raising <M>T</M> flattens
        the distribution and <em>amplifies the small probabilities</em> — at <M>{'T=1'}</M> the difference between
        “rug” (0.057) and “moon” (0.002) is a rounding error in the loss, at <M>{'T=4'}</M> it is 0.175 vs 0.073 and
        the student is pushed hard to learn it. Too high a temperature and everything converges to uniform, erasing the
        ranking again; Hinton used values between about 2 and 20, LLM recipes usually stick to <M>{'T \\in [1, 2]'}</M>.
      </p>
      <h3>How much more does a soft target tell you?</h3>
      <p>
        A neat way to quantify it: how many ordinary one-hot examples of this same context would you need to recover
        the teacher’s numbers? If you see the context <M>n</M> times and count how often “rug” follows, your estimate
        of <M>{'p = 0.057'}</M> has standard error <M>{'\\sqrt{p(1-p)/n}'}</M>. To pin it down to ±0.01:
      </p>
      <MB>{'n = \\frac{p(1-p)}{0.01^2} = \\frac{0.057 \\times 0.943}{0.0001} \\approx 540'}</MB>
      <p>
        and for “sofa” (<M>{'p = 0.155'}</M>) about 1,300. <strong>One soft target is worth hundreds to thousands of
        hard labels</strong> for that context — and in real text most contexts appear exactly once, so the hard-label
        student never gets to see the alternatives at all. The gradient tells the same story. For softmax +
        cross-entropy the gradient with respect to the student logits is <M>{'q - y'}</M> (chapter 2): with a one-hot{' '}
        <M>y</M> it says only “raise mat, lower everything else in proportion to how much you currently believe it”;
        with a soft <M>y = p_T</M> it gives an individual, correctly signed nudge to every token.
      </p>
      <PyRunner
        title="Soft targets: temperature, entropy and the 'equivalent number of labels'"
        code={`
          import math

          tokens = ["mat", "sofa", "floor", "rug", "moon"]
          z = [6.0, 4.5, 4.0, 3.5, 0.0]          # teacher logits

          def softmax(z, T=1.0):
              e = [math.exp(v / T) for v in z]
              s = sum(e)
              return [v / s for v in e]

          for T in (1, 2, 4):
              p = softmax(z, T)
              H = -sum(pi * math.log2(pi) for pi in p)
              print(f"T={T}: " + "  ".join(f"{t}={pi:.3f}" for t, pi in zip(tokens, p)) + f"   H={H:.2f} bits")

          p = softmax(z)
          print()
          for t, pi in zip(tokens, p):
              n = pi * (1 - pi) / 0.01**2    # hard samples needed for +/-0.01 precision
              print(f"{t:>5}: p={pi:.3f}  ~{n:5.0f} one-hot samples to estimate it")
        `}
      />

      <h2>The loss: KL divergence</h2>
      <p>
        “Make the student distribution <M>q_S</M> match the teacher distribution <M>p_T</M>” is measured with the{' '}
        <strong>Kullback–Leibler divergence</strong>:
      </p>
      <MB>{'\\mathrm{KL}(p_T \\,\\|\\, q_S) = \\sum_i p_{T,i} \\log \\frac{p_{T,i}}{q_{S,i}} = \\underbrace{-\\sum_i p_{T,i} \\log q_{S,i}}_{\\text{cross-entropy } H(p_T, q_S)} \\; - \\; \\underbrace{\\left(-\\sum_i p_{T,i} \\log p_{T,i}\\right)}_{\\text{teacher entropy } H(p_T)}'}</MB>
      <p>
        This is the same cross-entropy you met in chapter 2, just with a soft target in place of the one-hot. The
        teacher’s entropy does not depend on the student, so minimising KL and minimising soft cross-entropy give
        identical gradients; KL is preferred because it is zero exactly when the student matches, which makes it easy
        to read. Ordinary next-token training is the special case where <M>p_T</M> is one-hot (its entropy is 0, so KL
        and cross-entropy coincide).
      </p>
      <p>
        Worked example, at <M>{'T=1'}</M>: suppose the student currently predicts{' '}
        <M>{'q_S = (0.50, 0.20, 0.15, 0.10, 0.05)'}</M>. Against the one-hot label its loss is{' '}
        <M>{'-\\ln 0.5 = 0.693'}</M> nats. Against the teacher: cross-entropy 1.043, teacher entropy 0.939, so{' '}
        <M>{'\\mathrm{KL} = 0.104'}</M> nats. The one-hot loss can only fall by making “mat” more likely — pushing
        toward the over-confident <M>{'q = (1,0,0,0,0)'}</M>. The KL wants mat to <em>rise</em> to 0.69 but moon to{' '}
        <em>fall</em> from 0.05 to 0.002, and sofa to drop a little to 0.155.
      </p>
      <p>
        Hinton’s full recipe mixes both, with the temperature applied to teacher and student alike:
      </p>
      <MB>{'\\mathcal{L} = \\alpha \\, T^2 \\, \\mathrm{KL}\\!\\left(p_T^{(T)} \\,\\|\\, q_S^{(T)}\\right) + (1 - \\alpha)\\, \\mathrm{CE}(y, q_S^{(1)})'}</MB>
      <p>
        The <M>{'T^2'}</M> factor is there because dividing logits by <M>T</M> shrinks the soft-target gradients by
        about <M>{'1/T^2'}</M>; multiplying back keeps the two terms on a comparable scale when you change{' '}
        <M>T</M>. In LLM pretraining-scale distillation (Gemma 2/3, Llama 3.2) the soft term usually dominates or is
        used alone.
      </p>
      <Code lang="python" title="Logit distillation loss in PyTorch">{`
        import torch.nn.functional as F

        def distill_loss(student_logits, teacher_logits, labels, T=2.0, alpha=0.9, ignore_index=-100):
            """student/teacher_logits: [batch, seq, vocab]; labels: [batch, seq] (next-token ids)."""
            V = student_logits.size(-1)
            mask = (labels != ignore_index).reshape(-1)            # skip padding / prompt tokens

            s = (student_logits / T).reshape(-1, V)[mask]
            t = (teacher_logits / T).reshape(-1, V)[mask].detach()   # no gradient into the teacher

            # KL(p_T || q_S): F.kl_div expects log-probs for the input, (log-)probs for the target
            kl = F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1),
                          log_target=True, reduction="batchmean")

            ce = F.cross_entropy(student_logits.reshape(-1, V)[mask], labels.reshape(-1)[mask])
            return alpha * (T * T) * kl + (1 - alpha) * ce
      `}</Code>
      <Help title="Storing teacher logits: top-k and the vocabulary problem">
        <p>
          A full distribution over a 256k vocabulary is 512 KB per token in BF16. For a trillion-token run that is
          absurd to store, so there are two options. <strong>Online</strong>: run the teacher alongside the student
          and compute its logits on the fly — simple, but every student step now pays for a (much larger) teacher
          forward pass. <strong>Offline</strong>: precompute and store only the top-k teacher probabilities (k ≈ 8–128)
          per position, renormalise or lump the rest into an “other” bucket. Because LLM distributions are very
          peaked, the top 32 tokens usually hold &gt; 95% of the mass, so little is lost.
        </p>
        <p>
          Logit distillation also needs teacher and student to share a <strong>tokenizer</strong> — the two
          distributions must be over the same vocabulary. That is why families distil within themselves (Llama 70B →
          8B → 1B, Gemma large → small), and why cross-family distillation usually falls back to the sequence-level
          method below.
        </p>
      </Help>
      <h2>Three flavours of LLM distillation</h2>
      <p>
        For language models “distillation” covers a family of methods that differ in <em>who writes the text</em> and{' '}
        <em>what signal comes back from the teacher</em>.
      </p>
      <table>
        <thead>
          <tr>
            <th>flavour</th>
            <th>text the student trains on</th>
            <th>teacher signal</th>
            <th>needs</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>logit (token-level)</td>
            <td>a fixed corpus</td>
            <td>full / top-k distribution at every position</td>
            <td>teacher weights, same tokenizer</td>
          </tr>
          <tr>
            <td>sequence-level</td>
            <td>text the <em>teacher</em> generated</td>
            <td>just the sampled tokens (plain SFT)</td>
            <td>only teacher outputs — even via an API</td>
          </tr>
          <tr>
            <td>on-policy</td>
            <td>text the <em>student</em> generates</td>
            <td>teacher log-probs on each student token</td>
            <td>teacher weights (or log-prob access)</td>
          </tr>
        </tbody>
      </table>

      <h3>Sequence-level distillation = synthetic data</h3>
      <p>
        Kim &amp; Rush (2016) noticed you can get much of the benefit without touching logits: let the teacher{' '}
        <em>generate</em> outputs (e.g. with beam search or sampling) and fine-tune the student on them with ordinary
        cross-entropy. Today this is simply called <strong>training on synthetic data</strong>, and it is everywhere:
        the instruction-tuning sets of chapter 9, the rewritten and textbook-style pretraining data of chapter 5 (the
        Phi models were built largely this way), and the reasoning traces below. Its advantages are practical: it works
        across tokenizers and model families, needs only black-box access to the teacher, and the generated dataset can
        be filtered (keep only answers that pass unit tests or match a reference) before training.
      </p>
      <p>
        What it loses is the dark knowledge: each generated token is again a single sample from <M>p_T</M>. It makes up
        for it with <em>cleaner</em> samples — the teacher’s text is more consistent and less noisy than the web, which
        is easier for a small model to fit.
      </p>

      <h3>On-policy distillation and exposure bias</h3>
      <p>
        Both previous methods are <strong>off-policy</strong>: the student only ever trains on text it did not write.
        At inference time, though, it is fed <em>its own</em> previous tokens (chapter 6). The moment it makes a mistake
        that the teacher never would — a slightly wrong step in a derivation — it is in a state it has never been
        trained on, and errors compound. This train/test mismatch is called <strong>exposure bias</strong>, and it is
        worst for small students and long generations such as reasoning chains.
      </p>
      <p>
        <strong>On-policy distillation</strong> (GKD, Agarwal et al. 2023; MiniLLM, Gu et al. 2023; used for the small
        Qwen3 models in 2025) fixes it by flipping who writes:
      </p>
      <ol>
        <li>The student samples a completion <M>{'y_1 \\dots y_n'}</M> for a prompt.</li>
        <li>
          The teacher runs one forward pass over that completion and returns its distribution (or just log-prob) at
          every position.
        </li>
        <li>
          The student is trained to lower a per-token divergence, typically the <em>reverse</em> KL{' '}
          <M>{'\\mathrm{KL}(q_S \\,\\|\\, p_T)'}</M>, on its own tokens.
        </li>
      </ol>
      <p>
        It looks like the RL of chapter 9 — the student samples, a critic scores — but the reward is{' '}
        <em>dense</em>: instead of one 0/1 at the end of a 2,000-token answer, every token gets a grade (“the teacher
        found this token 30× less likely than you did”). That makes it far more sample-efficient than RL, while still
        teaching the student how to recover from its own mistakes, because those mistakes are now in the training data
        with the teacher saying what to do next.
      </p>
      <Help title="Forward vs reverse KL: covering vs seeking modes">
        <p>
          <M>{'\\mathrm{KL}(p_T \\| q_S)'}</M> (forward, used in logit distillation) heavily penalises the student for
          giving near-zero probability where the teacher has mass, so it is <strong>mode-covering</strong>: a small
          student spreads itself thin to cover all the teacher’s options, and may put mass in the gaps between them,
          producing bland or incoherent samples.
        </p>
        <p>
          <M>{'\\mathrm{KL}(q_S \\| p_T)'}</M> (reverse) penalises the student for putting mass where the teacher has
          little, so it is <strong>mode-seeking</strong>: the student picks a subset of good answers and does them well.
          For a capacity-limited student that is usually what you want, and the reverse KL is also the natural choice
          when the samples come from the student — you can estimate it from <M>{'\\log q_S(y_t) - \\log p_T(y_t)'}</M>{' '}
          on the sampled tokens alone.
        </p>
      </Help>

      <h2>Distilling reasoning</h2>
      <p>
        The most famous example of sequence-level distillation is the DeepSeek-R1 release (January 2025). Alongside
        the 671B reasoning model trained with RLVR (chapter 9), DeepSeek published six “R1-Distill” models built on
        Qwen2.5 (1.5B, 7B, 14B, 32B) and Llama 3 (8B, 70B). They were made with <strong>SFT only</strong>: about
        800k samples generated by R1 (≈ 600k reasoning traces, filtered for correct answers, plus ≈ 200k general
        examples), no RL at all. R1-Distill-Qwen-32B clearly beat the earlier QwQ-32B-Preview on maths benchmarks, and
        even the 1.5B model scored well on AIME-style problems.
      </p>
      <p>
        The paper also ran the obvious control: large-scale RL directly on Qwen-32B reached roughly QwQ-Preview level,
        well <em>below</em> the distilled 32B. The lesson: discovering a reasoning strategy with RL is hard and needs a
        strong model; <em>copying</em> a strategy that already exists is cheap. So the standard pipeline became “RL the
        big model, distil into the small ones”, often followed by a short on-policy or RL phase on the student.
      </p>
      <Callout kind="info" title="Why small reasoners got good so fast">
        A reasoning trace is an unusually rich target: it shows the intermediate steps, the checks and the
        backtracking, not just the answer. A student that copies 600k such traces learns a procedure, which is far
        easier than discovering it from a 0/1 reward. It does not, however, give the student knowledge it lacks — a
        1.5B model can learn to set up a proof, but not to remember facts it has no room to store.
      </Callout>
      <h2>Pruning + distillation: the Minitron recipe</h2>
      <p>
        Training a student from random weights still costs a full pretraining run. A cheaper route is to{' '}
        <strong>start the student as a cut-down copy of the teacher</strong> and use distillation to repair the damage.
        NVIDIA’s Minitron work (Muralidharan et al., 2024) made this a standard recipe:
      </p>
      <ol>
        <li>
          <strong>Estimate importance.</strong> Run the teacher on a small calibration set (around a thousand samples)
          and record activation magnitudes for every attention head, MLP neuron, embedding channel and layer.
        </li>
        <li>
          <strong>Prune.</strong> <em>Width</em> pruning removes the least important heads, MLP neurons and hidden
          channels in every layer (e.g. MLP 14,336 → 9,216, hidden 4,096 → 3,072). <em>Depth</em> pruning removes whole
          layers — typically those whose output is nearly identical to their input, often in the middle-to-late stack.
        </li>
        <li>
          <strong>Distil.</strong> Retrain the pruned model with logit distillation (forward KL against the original
          teacher) on tens to ~100 billion tokens.
        </li>
      </ol>
      <p>
        Pruning Nemotron-4 15B to 8B and 4B this way needed up to <strong>40× fewer training tokens</strong> than
        training those sizes from scratch, at similar or better quality; Llama-3.1-Minitron 4B was cut from Llama 3.1 8B
        with roughly 94B tokens. Width pruning generally beat depth pruning at equal size, though depth-pruned models
        are faster because there are fewer sequential layers. Meta’s Llama 3.2 1B and 3B were also made by structured
        pruning of Llama 3.1 8B followed by distillation, using logits from the 8B and 70B models as targets.
      </p>
      <Callout kind="tip" title="Why the pruned copy is a good start">
        The pruned network keeps the teacher’s embeddings, most of its attention patterns and its residual-stream
        “language”. Distillation then has to fix a damaged model, not grow one — the loss is already far below a random
        initialisation after step 0, and the soft targets tell each remaining weight exactly how to compensate for what
        was removed.
      </Callout>

      <h2>The “overtrained small model” view</h2>
      <p>
        Chapter 5’s Chinchilla rule says compute-optimal training uses about 20 tokens per parameter — 160B tokens for an
        8B model. Llama 3 8B was trained on 15T tokens, close to <strong>1,900 tokens per parameter</strong>, and Qwen3’s
        small models on about 36T. By Chinchilla’s accounting this is wildly “overtrained”. It is deliberate: Chinchilla
        minimises <em>training</em> compute, but a popular model is trained once and then served for trillions of tokens,
        and serving cost scales with parameter count. Once you count inference, the optimum shifts to smaller models
        trained far longer (Sardana et al., “Beyond Chinchilla-Optimal”, 2023). Loss keeps falling past 20 tokens/param,
        just slowly.
      </p>
      <p>
        Distillation makes that trade even better. Each token carries a soft target instead of a single sample, so a
        student reaches a given loss in fewer tokens than it would on raw text — and the teacher only has to be trained
        once to serve a whole family of students. Two limits apply. Studies of distillation scaling (e.g. Busbridge et
        al., 2025) find it pays off mainly when the teacher already exists or is reused for many students; if you must
        train a teacher just for one student, plain pretraining is often as good. And there is a{' '}
        <strong>capacity gap</strong>: a teacher far bigger than the student is not always better, because the student
        cannot represent its distribution; a mid-size teacher (or an intermediate “assistant”) can work better.
      </p>

      <h2>Distil, quantize or LoRA?</h2>
      <p>
        All three make models cheaper or more useful, but they answer different questions (see chapter 10 for
        quantization and LoRA):
      </p>
      <table>
        <thead>
          <tr>
            <th></th>
            <th>quantize</th>
            <th>LoRA / QLoRA</th>
            <th>distil (± prune)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>what changes</td>
            <td>bits per weight, same model</td>
            <td>behaviour, same size</td>
            <td>a new, smaller model</td>
          </tr>
          <tr>
            <td>typical saving</td>
            <td>2–4× memory and speed</td>
            <td>none at inference</td>
            <td>2–10×+ in parameters</td>
          </tr>
          <tr>
            <td>cost</td>
            <td>minutes–hours, a little calibration data</td>
            <td>one GPU, thousands of examples</td>
            <td>a cluster, billions of tokens + teacher passes</td>
          </tr>
          <tr>
            <td>use it when…</td>
            <td>the model is good but too big for your hardware</td>
            <td>the model is the right size but needs a new skill or style</td>
            <td>you need a much smaller/faster model, or one narrow task done cheaply</td>
          </tr>
        </tbody>
      </table>
      <p>
        They stack. A typical small-model release is pruned and distilled by the lab, quantized to 4 bits by the
        community, and LoRA-tuned by the end user. For a single narrow task (classifying support tickets, extracting
        fields), a cheap form of distillation is within anyone’s reach: generate a few thousand labelled examples with a
        big model, filter them, and LoRA-tune a 1–4B model on them — sequence-level distillation on a budget.
      </p>

      <h2>Caveats</h2>
      <ul>
        <li>
          <strong>Licences and terms.</strong> Many API providers’ terms forbid using outputs to build competing models,
          and open-weight licences can attach conditions to derivatives (Llama’s licence, for instance, requires
          derived models to carry “Llama” in their name). Check before you distil and before you publish.
        </li>
        <li>
          <strong>Capability ceiling.</strong> A student rarely exceeds its teacher on what the teacher was good at, and
          it inherits the teacher’s mistakes, biases and refusals. Knowledge needs parameters to store it, so small
          students lose most on long-tail facts — reasoning style transfers much better than knowledge.
        </li>
        <li>
          <strong>Benchmark overfit.</strong> Synthetic data is usually generated from prompts that resemble benchmarks,
          and can leak benchmark items outright. Distilled small models often look excellent on maths and coding
          leaderboards and noticeably weaker in open-ended use. Evaluate on your own tasks (chapter 11).
        </li>
        <li>
          <strong>Narrowing.</strong> Heavy distillation on one domain (e.g. maths traces) can make a model verbose,
          over-think simple questions, or regress elsewhere; good recipes mix in general data.
        </li>
      </ul>

      <h2>Summary</h2>
      <ul>
        <li>Distillation trains a student to match a teacher’s full output distribution, not just the observed token.</li>
        <li>Soft targets carry the ranking of alternatives — one is worth hundreds of hard labels; temperature exposes the small ones.</li>
        <li>The loss is KL(teacher ‖ student) = soft cross-entropy minus a constant; scale by T² when using temperature.</li>
        <li>Logit distillation needs teacher weights and a shared tokenizer; sequence-level distillation is SFT on teacher text.</li>
        <li>On-policy distillation grades the student’s own samples token by token, fixing exposure bias with a dense signal.</li>
        <li>R1-Distill showed copying reasoning traces beats RL on small models; prune + distil (Minitron) cuts tokens by up to 40×.</li>
        <li>Quantize to fit hardware, LoRA to adapt, distil to shrink — and mind licences, the capability ceiling and benchmark overfit.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A teacher gives logits $(6, 4.5, 4, 3.5, 0)$. What happens to its distribution when you raise the distillation temperature from $T=1$ to $T=4$?',
    options: [
      'It gets flatter: the top token drops (0.69 → 0.33) and unlikely tokens gain, so the student sees their relative ranking more clearly',
      'It gets sharper: the top token approaches probability 1',
      'Nothing changes, because softmax is invariant to scaling the logits',
      'The ranking of the tokens is reversed',
    ],
    answer: 0,
    explain: 'Dividing logits by $T>1$ shrinks their differences, so softmax becomes flatter and entropy rises (1.35 → 2.19 bits). The ranking is preserved, but small probabilities like “rug” vs “moon” become large enough to matter in the loss. Softmax is invariant to *adding* a constant, not to scaling.',
  },
  {
    type: 'mcq',
    prompt: 'Why is minimising $\\mathrm{KL}(p_T \\| q_S)$ equivalent to minimising the cross-entropy $H(p_T, q_S)$ with the teacher’s soft targets?',
    options: [
      '$\\mathrm{KL} = H(p_T, q_S) - H(p_T)$, and the teacher entropy $H(p_T)$ does not depend on the student',
      'Because KL is symmetric, so it equals cross-entropy both ways',
      'They are only equivalent when the teacher is one-hot',
      'Because the $T^2$ factor cancels the entropy term',
    ],
    answer: 0,
    explain: 'Expanding the log ratio gives soft cross-entropy minus the teacher’s entropy. The entropy is a constant with respect to the student’s parameters, so the gradients are identical. KL is not symmetric, and the equivalence holds for any teacher distribution (with a one-hot teacher, both reduce to ordinary next-token cross-entropy).',
  },
  {
    type: 'mcq',
    prompt: 'What problem does **on-policy** distillation specifically address that sequence-level distillation (SFT on teacher outputs) does not?',
    options: [
      'Exposure bias: the student is trained on its own generations, so it learns what to do after its own mistakes',
      'It removes the need for any teacher model',
      'It lets teacher and student use different tokenizers without any extra work',
      'It makes the student larger than the teacher',
    ],
    answer: 0,
    explain: 'Off-policy methods only show the student text it did not write, so at inference time its own errors lead it into unfamiliar states. On-policy distillation samples from the student and has the teacher score every token, giving a dense, per-token signal on exactly the states the student visits. It still needs the teacher (and its log-probs, so normally a compatible tokenizer).',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** statements that are true of the DeepSeek-R1-Distill models and the Minitron recipe.',
    options: [
      'R1-Distill models were made by SFT on about 800k R1-generated samples, without RL',
      'In DeepSeek’s comparison, RL directly on a 32B base model did worse than distilling R1 into it',
      'Minitron starts the student as a pruned copy of the teacher, then repairs it with logit distillation',
      'Pruning + distillation needs more training tokens than training the small model from scratch',
    ],
    answer: [0, 1, 2],
    explain: 'The first three are the key findings: copying reasoning traces is cheaper and better than rediscovering them with RL on a small model, and a pruned teacher is a far better starting point than random weights. The last is false — Minitron reported needing up to 40× fewer tokens than training from scratch.',
  },
];
