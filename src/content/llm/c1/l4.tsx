import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { FoundationsOptimizerWidget, FoundationsScheduleWidget } from '../../../widgets/llm/FoundationsOptimizers';

export default function Lesson() {
  return (
    <>
      <p>
        Backpropagation hands us a gradient for every parameter. What we <em>do</em> with it is the job of the{' '}
        <strong>optimizer</strong>, and it matters enormously: the same model and data can train beautifully, crawl, or
        blow up depending on the update rule, the learning rate and how it changes over time. Almost every LLM since 2019
        was trained with the same recipe — <strong>AdamW with warmup and decay, plus gradient clipping</strong> — and
        this lesson explains each piece of it and how to read a loss curve.
      </p>

      <h2>Stochastic gradient descent</h2>
      <p>
        The true loss is an average over the whole training set — trillions of tokens for an LLM. Computing its exact
        gradient before every step is impossible. Instead we estimate it from a random <strong>mini-batch</strong>:
      </p>
      <MB>{'g_t = \\frac{1}{B}\\sum_{i \\in \\text{batch}_t} \\nabla_\\theta\\, \\ell_i(\\theta_t), \\qquad \\theta_{t+1} = \\theta_t - \\eta\\, g_t'}</MB>
      <p>
        That is <strong>stochastic gradient descent</strong> (SGD). The mini-batch gradient is an unbiased but noisy
        estimate of the true gradient; its noise shrinks like <M>{'1/\\sqrt{B}'}</M>. LLM batches are measured in tokens:
        a typical pretraining batch is a few million tokens (e.g. 1,024 sequences × 4,096 tokens ≈ 4.2 M), so a 15-trillion-token
        run is roughly 3.6 million optimizer steps.
        <Help title="Epochs, steps and batch size">
          <p>
            An <strong>epoch</strong> is one pass over the dataset. Small models are trained for many epochs; LLM
            pretraining typically sees most data about once (sometimes high-quality sources a few times), so people talk
            in tokens and steps rather than epochs.
          </p>
          <p>
            Doubling the batch halves the gradient variance but also halves the number of steps for the same data. Up
            to a <em>critical batch size</em>, bigger batches let you take proportionally larger steps and train faster
            in wall-clock time on more GPUs; beyond it, extra batch is mostly wasted compute. The critical batch size
            grows as the loss falls, which is why some runs ramp the batch size up during training.
          </p>
        </Help>
      </p>
      <p>
        The noise is not purely a nuisance: it lets the optimizer bounce out of sharp, narrow minima and settle in broad,
        flat ones that tend to generalise better. But it also means that at a fixed learning rate the loss never
        converges exactly; the parameters jitter around a minimum with an amplitude proportional to <M>{'\\eta'}</M>.
      </p>

      <h2>The problem: ravines</h2>
      <p>
        Real loss landscapes are very unevenly curved: steep in some directions, almost flat in others. The learning rate
        must be small enough not to overshoot in the steepest direction (for a quadratic with curvature <M>{'\\lambda'}</M>
        , plain GD diverges once <M>{'\\eta > 2/\\lambda'}</M>), which makes it far too small for the flat directions. The
        widget below shows a valley 20× steeper in one direction than the other.
      </p>
      <FoundationsOptimizerWidget />

      <h2>Momentum</h2>
      <p>
        Momentum keeps a running “velocity” — an exponentially weighted sum of past gradients — and steps along it:
      </p>
      <MB>{'v_t = \\beta\\, v_{t-1} + g_t, \\qquad \\theta_{t+1} = \\theta_t - \\eta\\, v_t'}</MB>
      <p>
        With <M>{'\\beta = 0.9'}</M>, a gradient that points the same way step after step builds up to{' '}
        <M>{'1/(1-\\beta) = 10'}</M> times its size, while components that flip sign every step (the zig-zag across a
        ravine) largely cancel. Physically: a heavy ball rolling downhill, which gathers speed along the valley floor and
        is not deflected much by the walls.
      </p>

      <h2>Adam: a per-parameter step size</h2>
      <p>
        Adam (Kingma & Ba, 2014) adds a second running average, of the <em>squared</em> gradient, and divides by its
        square root. Every parameter gets its own effective step size:
      </p>
      <MB>{'\\begin{aligned} m_t &= \\beta_1 m_{t-1} + (1-\\beta_1)\\, g_t &&\\text{(1st moment: direction)}\\\\ v_t &= \\beta_2 v_{t-1} + (1-\\beta_2)\\, g_t^2 &&\\text{(2nd moment: typical size)}\\\\ \\hat m_t &= m_t / (1-\\beta_1^t),\\quad \\hat v_t = v_t/(1-\\beta_2^t) &&\\text{(bias correction)}\\\\ \\theta_{t+1} &= \\theta_t - \\eta\\, \\frac{\\hat m_t}{\\sqrt{\\hat v_t} + \\epsilon} \\end{aligned}'}</MB>
      <p>
        The ratio <M>{'\\hat m / \\sqrt{\\hat v}'}</M> is roughly “average gradient divided by typical gradient size”, a
        dimensionless number between about −1 and 1. So each parameter moves by <em>at most about</em>{' '}
        <M>{'\\eta'}</M> per step, regardless of whether its raw gradients are <M>{'10^{-6}'}</M> or <M>{'10^{2}'}</M>.
        Steep directions are automatically damped and flat ones amplified — exactly what the ravine needed. And when a
        gradient is mostly noise (sign keeps flipping), <M>{'\\hat m'}</M> is small relative to{' '}
        <M>{'\\sqrt{\\hat v}'}</M> and the step shrinks.
        <Help title="Why the bias correction?">
          <p>
            Both averages start at zero. After the first step, <M>{'m_1 = (1-\\beta_1)g_1 = 0.1\\,g_1'}</M> — ten times
            too small — and <M>{'v_1 = 0.001\\,g_1^2'}</M>, a thousand times too small. Dividing by{' '}
            <M>{'1-\\beta^t'}</M> undoes this: <M>{'\\hat m_1 = g_1'}</M>, <M>{'\\hat v_1 = g_1^2'}</M>. So the very first
            update is <M>{'\\eta \\cdot g_1/|g_1| = \\pm\\eta'}</M> for every parameter: a sign step.
          </p>
          <p>
            As <M>t</M> grows the correction factors go to 1 and vanish. With <M>{'\\beta_2 = 0.95'}</M> (common for LLMs)
            that takes about a hundred steps; with 0.999, a few thousand.
          </p>
        </Help>
      </p>
      <Callout kind="info" title="Typical LLM hyperparameters">
        <M>{'\\beta_1 = 0.9'}</M>, <M>{'\\beta_2 = 0.95'}</M> (lower than the textbook 0.999, so the second moment adapts
        faster to sudden gradient changes and reduces loss spikes), <M>{'\\epsilon = 10^{-8}'}</M>, peak learning rate
        around <M>{'3\\times10^{-4}'}</M> for a ~7 B model (smaller for larger models), weight decay 0.1, gradient
        clipping at a global norm of 1.0.
      </Callout>

      <h2>AdamW: weight decay done right</h2>
      <p>
        <strong>Weight decay</strong> shrinks every weight a little each step, <M>{'\\theta \\leftarrow \\theta - \\eta\\lambda\\theta'}</M>
        , which keeps weights from growing without bound and acts as a regulariser. The classic way to get it was to add{' '}
        <M>{'\\tfrac{\\lambda}{2}\\lVert\\theta\\rVert^2'}</M> to the loss (L2 regularisation). With plain SGD the two are
        identical. With Adam they are not: the L2 term’s gradient <M>{'\\lambda\\theta'}</M> gets divided by{' '}
        <M>{'\\sqrt{\\hat v}'}</M>, so parameters with large gradients are barely decayed at all.
      </p>
      <p>
        <strong>AdamW</strong> (Loshchilov & Hutter) <em>decouples</em> the decay: apply the Adam update to the loss
        gradient only, then shrink the weights separately:
      </p>
      <MB>{'\\theta_{t+1} = \\theta_t - \\eta\\Big(\\frac{\\hat m_t}{\\sqrt{\\hat v_t}+\\epsilon} + \\lambda\\, \\theta_t\\Big)'}</MB>
      <p>
        That is the default optimizer for transformers. By convention, decay is applied to the big weight matrices but
        not to biases, normalisation gains, and often not to embeddings.
      </p>
      <Code lang="python" title="A typical PyTorch setup">{`
        decay    = [p for n, p in model.named_parameters() if p.dim() >= 2]   # weight matrices
        no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]    # norms, biases
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.1},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=3e-4, betas=(0.9, 0.95), eps=1e-8,
        )

        for step, (tokens, targets) in enumerate(loader):
            for g in opt.param_groups:
                g["lr"] = lr_schedule(step)               # warmup + decay, see below
            logits = model(tokens)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
      `}</Code>

      <h3>The memory bill</h3>
      <p>
        Adam stores two extra numbers (<M>m</M> and <M>v</M>) per parameter, usually in FP32. A standard mixed-precision
        training setup holds, per parameter:
      </p>
      <table>
        <thead>
          <tr>
            <th>Item</th>
            <th>Bytes / parameter</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>BF16 weights (used in forward/backward)</td>
            <td>2</td>
          </tr>
          <tr>
            <td>BF16 gradients</td>
            <td>2</td>
          </tr>
          <tr>
            <td>FP32 master copy of the weights</td>
            <td>4</td>
          </tr>
          <tr>
            <td>Adam first moment m (FP32)</td>
            <td>4</td>
          </tr>
          <tr>
            <td>Adam second moment v (FP32)</td>
            <td>4</td>
          </tr>
          <tr>
            <td>
              <strong>Total</strong>
            </td>
            <td>
              <strong>16</strong>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        For a 70 B model that is <M>{'70\\times10^9 \\times 16 \\approx 1.1'}</M> TB before a single activation is stored
        — versus 140 GB just to <em>run</em> it in BF16. This is why training needs clusters while inference fits on one
        node, why optimizer state is sharded across GPUs (ZeRO/FSDP, chapter 5), and why fine-tuning at home relies on
        LoRA, which only trains (and keeps Adam state for) a tiny fraction of the parameters (chapter 10).
      </p>

      <h2>Gradient clipping</h2>
      <p>
        Occasionally a bad batch or a numerical hiccup produces a gradient many times larger than usual. One such step can
        throw the model far away from where it was. <strong>Global-norm clipping</strong> computes the length of the
        whole gradient vector (all parameters together) and, if it exceeds a threshold <M>c</M>, scales it down:
      </p>
      <MB>{'g \\leftarrow g \\cdot \\min\\Big(1,\\; \\frac{c}{\\lVert g \\rVert}\\Big)'}</MB>
      <p>
        The direction is preserved; only the length is capped. With <M>{'c = 1.0'}</M> and a gradient of norm 8, every
        component is multiplied by 0.125. Logging the pre-clip gradient norm is one of the best health signals you have.
      </p>

      <h2>Learning-rate schedules</h2>
      <p>
        No single learning rate is right for the whole run. Early on, a large rate is dangerous: weights are random, Adam’s
        moment estimates are poor, and a few big updates can push activations into a bad regime. Late in training, a large
        rate keeps the parameters jittering around the minimum (the SGD noise from above). So the rate is varied over time:
      </p>
      <ul>
        <li>
          <strong>Warmup</strong>: ramp linearly from 0 to the peak over the first ~0.5–2% of steps (often a few thousand).
        </li>
        <li>
          <strong>Cosine decay</strong>: follow half a cosine from the peak down to ~10% of it at the final step. The
          long-time default (GPT-3, Llama).
        </li>
        <li>
          <strong>Warmup–stable–decay (WSD)</strong>: hold the peak flat, then decay quickly over the last 10–20%. It
          matches cosine at the end, but you don’t have to fix the total length in advance and can branch decayed
          checkpoints off the stable phase — handy for scaling-law studies and for continuing pretraining.
        </li>
      </ul>
      <FoundationsScheduleWidget />

      <h2>Reading a loss curve</h2>
      <p>
        The training loss, logged every step and smoothed, is your main window into a run. For an LLM it looks
        characteristic: a steep drop in the first few thousand steps (from ≈ <M>{'\\ln V \\approx 11'}</M> as the model
        learns token frequencies, then common words and grammar), followed by a long, slow, roughly power-law decline —
        and a visible extra drop when the learning rate decays at the end.
      </p>
      <table>
        <thead>
          <tr>
            <th>Symptom</th>
            <th>Likely cause</th>
            <th>Typical fix</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Loss goes to NaN or shoots up in the first steps</td>
            <td>Learning rate too high, no or too short warmup</td>
            <td>Lower peak LR, longer warmup</td>
          </tr>
          <tr>
            <td>Loss plateaus high from the start</td>
            <td>Learning rate too low, bug in data or masking, dead units</td>
            <td>LR sweep; overfit a single batch to test the pipeline</td>
          </tr>
          <tr>
            <td>Sudden spike, then slow recovery</td>
            <td>Bad batch, instability in attention logits, too-high LR</td>
            <td>Clip gradients, lower β₂, normalise queries/keys; restart from an earlier checkpoint skipping the batch</td>
          </tr>
          <tr>
            <td>Training loss falls but validation loss rises</td>
            <td>Overfitting (data seen too many times)</td>
            <td>More or fresher data, fewer epochs, more regularisation</td>
          </tr>
          <tr>
            <td>Gradient norm creeping steadily upward</td>
            <td>Growing weights or logits; an early warning of instability</td>
            <td>Check weight decay, consider lowering the LR</td>
          </tr>
        </tbody>
      </table>
      <Callout kind="tip" title="The most useful debugging trick">
        Before a big run, train on a single small batch until the loss is near zero. If the model cannot memorise eight
        examples, something in the pipeline (labels shifted by one token, a wrong mask, a frozen layer) is broken —
        and no amount of tuning will fix it.
      </Callout>
      <p>
        Large runs are mostly stable but not always: published reports describe loss spikes that were handled by
        rewinding to an earlier checkpoint and skipping the offending data. Many architectural details you will meet
        later — pre-norm blocks, QK-normalisation, logit soft-capping, careful initialisation — exist mainly to keep
        these training dynamics smooth at scale.
      </p>

      <h2>Try it: SGD vs momentum vs Adam</h2>
      <p>
        The cell trains the same small regression network with three optimizers implemented from scratch in NumPy, so
        you can see every line of each update rule.
      </p>
      <PyRunner
        code={`
          import numpy as np

          def make_problem(seed=0):
              rng = np.random.default_rng(seed)
              X = rng.normal(size=(256, 8)) * np.array([1, 1, 1, 1, 5, 5, 0.2, 0.2])  # badly scaled inputs
              y = np.sin(X[:, 0]) + 0.5 * X[:, 4] * 0.2 + 0.1 * rng.normal(size=256)
              W1 = rng.normal(0, 0.5, (8, 32)); W2 = rng.normal(0, 0.2, (32, 1))
              return X, y[:, None], [W1, W2]

          def loss_and_grads(X, y, params, rng):
              W1, W2 = params
              idx = rng.choice(len(X), 32, replace=False)          # mini-batch of 32
              x, t = X[idx], y[idx]
              h = np.maximum(0, x @ W1); pred = h @ W2
              err = pred - t
              loss = (err ** 2).mean()
              g_pred = 2 * err / len(x)
              gW2 = h.T @ g_pred
              gW1 = x.T @ ((g_pred @ W2.T) * (h > 0))
              return loss, [gW1, gW2]

          def train(kind, lr, steps=600):
              X, y, params = make_problem()
              rng = np.random.default_rng(1)
              m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
              hist = []
              for t in range(1, steps + 1):
                  loss, grads = loss_and_grads(X, y, params, rng)
                  hist.append(loss)
                  for i, (p, g) in enumerate(zip(params, grads)):
                      if kind == "sgd":
                          p -= lr * g
                      elif kind == "momentum":
                          m[i] = 0.9 * m[i] + g
                          p -= lr * m[i]
                      else:  # adamw
                          m[i] = 0.9 * m[i] + 0.1 * g
                          v[i] = 0.95 * v[i] + 0.05 * g * g
                          mh, vh = m[i] / (1 - 0.9 ** t), v[i] / (1 - 0.95 ** t)
                          p -= lr * (mh / (np.sqrt(vh) + 1e-8) + 0.01 * p)
              return np.mean(hist[:20]), np.mean(hist[-50:])

          for kind, lr in [("sgd", 0.01), ("momentum", 0.002), ("adamw", 0.01)]:
              start, end = train(kind, lr)
              print(f"{kind:9s} lr={lr:<6} loss: first 20 steps {start:7.3f} -> last 50 steps {end:6.3f}")

          print("\\nsgd with a 5x larger lr=0.05 (the badly scaled inputs make this unstable):")
          with np.errstate(all="ignore"):
              print(train("sgd", 0.05))
        `}
      />
      <Help title="Beyond Adam: Muon, Lion and friends">
        <p>
          AdamW remains the default, but newer optimizers are appearing in production LLM training. The most prominent
          is <strong>Muon</strong>, which treats each weight matrix as a whole: it takes the momentum matrix and
          approximately orthogonalises it (a few Newton–Schulz iterations), so the update changes all directions of the
          matrix by a similar amount. Moonshot AI reported training its Kimi K2 model with a Muon variant, and several
          2025–2026 open models followed.
        </p>
        <p>
          Others, like Lion (which uses only the sign of a momentum mix), aim to cut Adam’s memory cost. The shared theme:
          normalise update sizes per parameter or per matrix, so the learning rate means the same thing everywhere.
        </p>
      </Help>

      <h2>Summary</h2>
      <p>
        One optimizer step in a modern LLM run: sample a few million tokens, compute the cross-entropy loss and its
        gradient by backprop, clip the global gradient norm to 1.0, update the moment estimates, and move each weight by
        roughly <M>{'\\eta'}</M> in the direction of its smoothed, normalised gradient, minus a little weight decay —
        with <M>{'\\eta'}</M> set by a warmup-then-decay schedule. Repeat a few million times. Chapter 5 turns this loop
        into compute budgets and scaling laws.
      </p>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Why does Adam divide the update by $\\sqrt{\\hat v_t}$?',
    options: [
      'To give each parameter its own step size, so steep and flat directions move at a similar pace',
      'To make the gradient unbiased',
      'To add regularisation like weight decay',
      'To reduce memory usage',
    ],
    answer: 0,
    explain: '$\\hat v$ tracks the typical squared gradient of each parameter. Dividing by its square root normalises the update to roughly $\\pm\\eta$, damping steep directions and amplifying flat ones.',
  },
  {
    type: 'mcq',
    prompt: 'What does AdamW change compared with Adam + L2 regularisation?',
    options: [
      'Weight decay is applied directly to the weights, not passed through the adaptive $1/\\sqrt{\\hat v}$ scaling',
      'It removes the second-moment estimate',
      'It uses a larger $\\beta_2$',
      'It applies weight decay only to biases',
    ],
    answer: 0,
    explain: 'With L2 inside the loss, the decay gradient $\\lambda\\theta$ gets rescaled by Adam, so parameters with large gradients are barely decayed. AdamW decouples the decay so every weight shrinks by the same fraction $\\eta\\lambda$.',
  },
  {
    type: 'mcq',
    prompt: 'Roughly how much memory do BF16 weights + gradients + FP32 master weights + Adam states need for a 7 B-parameter model?',
    options: ['≈ 112 GB', '≈ 14 GB', '≈ 28 GB', '≈ 1.1 TB'],
    answer: 0,
    explain: '16 bytes per parameter × $7\\times10^9$ = 112 GB, before activations. Just running the model in BF16 needs 14 GB.',
  },
  {
    type: 'mcq',
    prompt: 'The global gradient norm is 4 and the clip threshold is 1.0. What does clipping do?',
    options: [
      'Multiplies every gradient component by 0.25, keeping the direction',
      'Sets every component larger than 1.0 to 1.0',
      'Skips the update entirely',
      'Divides the learning rate by 4 for the rest of training',
    ],
    answer: 0,
    explain: 'Global-norm clipping rescales the whole gradient vector to length $c$: factor $\\min(1, c/\\lVert g\\rVert) = 0.25$. Per-component clipping (option 2) would change the direction.',
  },
  {
    type: 'mcq',
    prompt: 'Why do LLM training runs start with a learning-rate warmup?',
    options: [
      'Early on, weights are random and Adam’s moment estimates are unreliable, so large steps can destabilise training',
      'To make the final loss lower by spending more steps at a low learning rate',
      'Because GPUs need to warm up',
      'To reduce the memory needed for optimizer state',
    ],
    answer: 0,
    explain: 'The first updates are the riskiest: the second-moment estimate is based on very few gradients and the network is far from a stable regime. Ramping the rate up over a few thousand steps avoids early blow-ups.',
  },
];
