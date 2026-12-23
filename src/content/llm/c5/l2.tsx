import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { ComputeAllocatorWidget } from '../../../widgets/llm/PretrainingCompute';

export default function Lesson() {
  return (
    <>
      <p>
        A frontier pretraining run costs tens of millions of dollars and months of time on thousands of GPUs. You get to
        do it once. So before you start you must answer: how big should the model be? How many tokens? What loss will
        it reach? The remarkable fact that makes these questions answerable is that language-model loss follows{' '}
        <strong>scaling laws</strong> — smooth, predictable power laws in model size, data and compute, measured on
        small runs and extrapolated over many orders of magnitude.
      </p>

      <h2>Loss is a power law</h2>
      <p>
        Kaplan et al. (OpenAI, 2020) trained hundreds of transformers from thousands to billions of parameters and
        plotted test loss on log-log axes. When one resource is the bottleneck, loss falls as a straight line — a power
        law:
      </p>
      <MB>{'L(N) \\approx \\Big(\\frac{N_c}{N}\\Big)^{\\alpha_N}, \\qquad L(D) \\approx \\Big(\\frac{D_c}{D}\\Big)^{\\alpha_D}, \\qquad L(C) \\approx \\Big(\\frac{C_c}{C}\\Big)^{\\alpha_C}'}</MB>
      <p>
        with small exponents (they found <M>{'\\alpha_N \\approx 0.076'}</M>, <M>{'\\alpha_D \\approx 0.095'}</M>,{' '}
        <M>{'\\alpha_C \\approx 0.05'}</M>). Small exponents mean <em>diminishing but never-ending</em> returns: doubling{' '}
        <M>N</M> multiplies the loss by <M>{'2^{-0.076} \\approx 0.949'}</M>, a 5% reduction — every doubling, for as far as
        anyone has measured. To halve the loss through model size alone you would need <M>{'2^{1/0.076} \\approx 9{,}000'}</M>
        × more parameters.
        <Help title="Why do power laws show up at all?">
          <p>
            Nobody has a complete derivation, but a useful intuition: language contains a huge number of patterns with
            a heavy-tailed (Zipf-like) frequency distribution — a few extremely common ones (grammar, frequent words)
            and an endless tail of rarer ones (specific facts, niche syntax, rare reasoning patterns).
          </p>
          <p>
            A bigger model or more data lets you learn patterns further down the tail. If pattern frequencies follow a
            power law, the loss reduction from capturing “the next ones down” does too. Each doubling buys the next slice
            of rarer knowledge, each slice worth a bit less than the last.
          </p>
          <p>
            Power laws also appear for vision, speech, code and multimodal models, which suggests the phenomenon is
            about learning from natural data, not something specific to transformers or text.
          </p>
        </Help>
      </p>
      <Callout kind="info" title="Loss has a floor">
        Text is not perfectly predictable: “The capital of France is …” has one right answer, but “My favourite colour
        is …” does not. Even a perfect model has an irreducible loss equal to the entropy of the text (chapter 2). So
        realistic fits add a constant: <M>{'L = E + (\\ldots)'}</M>. Scaling only shrinks the <em>reducible</em> part.
      </Callout>
      <h2>The compute budget: C ≈ 6ND</h2>
      <p>
        Chapter 1 showed that a forward pass costs about 2 FLOPs per parameter per token (one multiply, one add) and the
        backward pass about twice that. For a model with <M>N</M> parameters trained on <M>D</M> tokens:
      </p>
      <MB>{'C \\approx 6\\,N\\,D \\quad \\text{FLOPs}'}</MB>
      <p>Plug in some famous runs:</p>
      <table>
        <thead>
          <tr>
            <th>model</th>
            <th>N</th>
            <th>D</th>
            <th>C = 6ND</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>GPT-3</td>
            <td>175 B</td>
            <td>300 B</td>
            <td>
              <M>{'3.2\\times10^{23}'}</M>
            </td>
          </tr>
          <tr>
            <td>Gopher</td>
            <td>280 B</td>
            <td>300 B</td>
            <td>
              <M>{'5.0\\times10^{23}'}</M>
            </td>
          </tr>
          <tr>
            <td>Chinchilla</td>
            <td>70 B</td>
            <td>1.4 T</td>
            <td>
              <M>{'5.9\\times10^{23}'}</M>
            </td>
          </tr>
          <tr>
            <td>Llama 3 8B</td>
            <td>8 B</td>
            <td>15 T</td>
            <td>
              <M>{'7.2\\times10^{23}'}</M>
            </td>
          </tr>
          <tr>
            <td>DeepSeek-V3 (MoE)</td>
            <td>37 B active</td>
            <td>14.8 T</td>
            <td>
              <M>{'3.3\\times10^{24}'}</M>
            </td>
          </tr>
          <tr>
            <td>Llama 3 405B</td>
            <td>405 B</td>
            <td>15.6 T</td>
            <td>
              <M>{'3.8\\times10^{25}'}</M>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        For a mixture-of-experts model, <M>N</M> is the number of <strong>active</strong> parameters per token (chapter
        8): DeepSeek-V3 stores 671 B parameters but each token only passes through 37 B of them, so it trained for about a
        tenth of Llama 3 405B’s compute on a similar number of tokens.
        <Help title="What 6ND leaves out">
          <p>
            The formula counts only the weight matrix multiplications. Attention scores (<M>{'QK^\\top'}</M> and the
            weighted sum of <M>V</M>) add roughly <M>{'6\\, L\\, n_{\\text{ctx}}\\, d'}</M> FLOPs per token for
            training (forward + backward, counting the causal mask’s saving). For Llama 3 8B (<M>{'L=32'}</M>,{' '}
            <M>{'d=4096'}</M>) at 8k context this is <M>{'6.4\\times10^9'}</M> versus <M>{'6N = 4.8\\times10^{10}'}</M>,
            about 13% extra; at 128k context it would be twice the 6N term — which is why long-context training is done
            in a short, separate stage.
          </p>
          <p>
            Activation checkpointing (lesson 3) re-runs parts of the forward pass and adds up to another 33% of real
            hardware FLOPs that 6ND does not count. That is why papers distinguish <strong>MFU</strong> (model FLOPs,
            6ND-style) from <strong>HFU</strong> (hardware FLOPs actually executed).
          </p>
        </Help>
      </p>

      <h3>From FLOPs to GPU-days and dollars</h3>
      <p>
        A GPU has a peak throughput (an H100 does about 989 TFLOP/s in dense BF16), but real training achieves only a
        fraction of it — the <strong>model FLOPs utilisation</strong> (MFU), typically 35–50% for large dense runs,
        because of communication, memory-bound operations and pipeline bubbles (lesson 3).
      </p>
      <MB>{'\\text{time} = \\frac{C}{n_{\\text{GPU}} \\times \\text{peak} \\times \\text{MFU}}'}</MB>
      <p>Worked example — Llama 3 405B on 16,384 H100s at 40% MFU:</p>
      <MB>{'\\frac{3.8\\times10^{25}}{16{,}384 \\times 9.89\\times10^{14} \\times 0.40} \\approx 5.9\\times10^{6}\\text{ s} \\approx 68\\text{ days}'}</MB>
      <p>
        In GPU-hours that is <M>{'3.8\\times10^{25} / (9.89\\times10^{14}\\times0.4) / 3600 \\approx 27'}</M> million —
        close to the ~31 million H100-hours Meta reported for the 405B model (Meta reported 38–43% MFU). At a rough $2
        per GPU-hour, that is on the order of $50–60 M for one training run, before any failed experiments. The same
        arithmetic is why you cannot simply “try a few sizes” at frontier scale.
      </p>
      <h2>Chinchilla: how to split a fixed budget</h2>
      <p>
        Given <M>C</M>, you can train a big model on few tokens or a small model on many — every pair with{' '}
        <M>{'6ND = C'}</M> costs the same. Which is best? Hoffmann et al. (DeepMind, 2022, the “Chinchilla” paper)
        trained over 400 models and fitted a loss surface in both variables:
      </p>
      <MB>{'L(N, D) = E + \\frac{A}{N^{\\alpha}} + \\frac{B}{D^{\\beta}}'}</MB>
      <p>Each term has a meaning:</p>
      <ul>
        <li>
          <M>E</M> — the irreducible entropy of text, the floor.
        </li>
        <li>
          <M>{'A/N^{\\alpha}'}</M> — the penalty for a finite model: even with infinite data, a small network cannot
          represent everything.
        </li>
        <li>
          <M>{'B/D^{\\beta}'}</M> — the penalty for finite data: even an infinite model has only seen so much.
        </li>
      </ul>
      <p>
        A later re-analysis of the same data (Besiroglu et al., Epoch AI, 2024) gives <M>{'E = 1.82'}</M>,{' '}
        <M>{'A = 482'}</M>, <M>{'B = 2085'}</M>, <M>{'\\alpha = 0.348'}</M>, <M>{'\\beta = 0.366'}</M>; the widget below uses
        these. The exact constants depend on the data and tokenizer, so only the <em>shape</em> transfers between labs.
      </p>
      <p>
        Minimising <M>L</M> along the curve <M>{'D = C/(6N)'}</M> (set the derivative to zero) gives power laws for the
        optimal split:
      </p>
      <MB>{'N_{\\text{opt}} \\propto C^{\\,\\beta/(\\alpha+\\beta)} \\approx C^{0.51}, \\qquad D_{\\text{opt}} \\propto C^{\\,\\alpha/(\\alpha+\\beta)} \\approx C^{0.49}'}</MB>
      <p>
        Because <M>{'\\alpha \\approx \\beta'}</M>, parameters and tokens should grow <strong>together</strong>, each
        roughly as <M>{'\\sqrt{C}'}</M>: 10× more compute → about 3.2× bigger model and 3.2× more tokens. The ratio stays
        near the famous rule of thumb of <strong>~20 tokens per parameter</strong>.
        <Help title="The derivation in three lines">
          <p>
            Substitute <M>{'D = C/(6N)'}</M>: <M>{'L(N) = E + A N^{-\\alpha} + B (C/6)^{-\\beta} N^{\\beta}'}</M>.
          </p>
          <p>
            Set <M>{'dL/dN = 0'}</M>: <M>{'\\alpha A N^{-\\alpha-1} = \\beta B (C/6)^{-\\beta} N^{\\beta-1}'}</M>, so{' '}
            <M>{'N^{\\alpha+\\beta} = \\frac{\\alpha A}{\\beta B} (C/6)^{\\beta}'}</M>.
          </p>
          <p>
            Hence <M>{'N_{\\text{opt}} = G\\,(C/6)^{\\beta/(\\alpha+\\beta)}'}</M> with{' '}
            <M>{'G = (\\alpha A / \\beta B)^{1/(\\alpha+\\beta)}'}</M>, and <M>{'D_{\\text{opt}} = (C/6)/N_{\\text{opt}}'}</M>.
            At the optimum the two penalty terms are in the fixed ratio{' '}
            <M>{'\\frac{A/N^\\alpha}{B/D^\\beta} = \\frac{\\beta}{\\alpha}'}</M> — neither resource is “the” bottleneck.
          </p>
        </Help>
      </p>
      <table>
        <thead>
          <tr>
            <th>compute C</th>
            <th>
              optimal <M>N</M>
            </th>
            <th>
              optimal <M>D</M>
            </th>
            <th>tokens / param</th>
            <th>predicted loss</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <M>{'10^{21}'}</M>
            </td>
            <td>2.8 B</td>
            <td>60 B</td>
            <td>22</td>
            <td>2.31</td>
          </tr>
          <tr>
            <td>
              <M>{'10^{23}'}</M>
            </td>
            <td>29 B</td>
            <td>570 B</td>
            <td>19</td>
            <td>2.04</td>
          </tr>
          <tr>
            <td>
              <M>{'10^{25}'}</M>
            </td>
            <td>310 B</td>
            <td>5.3 T</td>
            <td>17</td>
            <td>1.92</td>
          </tr>
        </tbody>
      </table>
      <p>
        The paper’s headline result: Gopher (280 B parameters, 300 B tokens) had been trained with far too few tokens.
        Chinchilla — 70 B parameters on 1.4 T tokens, roughly the same compute — beat it on almost every benchmark. With
        the fit above: Gopher <M>{'L(280\\text{B}, 300\\text{B}) = 2.00'}</M>, Chinchilla{' '}
        <M>{'L(70\\text{B}, 1.4\\text{T}) = 1.98'}</M>, and Chinchilla is 4× cheaper to run.
      </p>
      <ComputeAllocatorWidget />
      <p>
        Move the compute slider and watch the optimum (the dot on the dashed frontier) slide right and down. Then shift
        the model size off the optimum: the iso-FLOP curve is <em>flat</em> near the bottom, so a model 2× too small or
        too large costs only a little loss — while 10× off costs a lot.
      </p>
      <Callout kind="tip" title="Why Kaplan got a different answer">
        Kaplan et al. had concluded that model size should grow much faster than data (<M>{'N \\propto C^{0.73}'}</M>),
        which is how GPT-3 ended up with only 1.7 tokens per parameter. The main culprit: they used the same learning-rate
        schedule length for every run, so runs stopped early were judged at a point where their schedule had not
        decayed — systematically under-rating long training on small models. Excluding embedding parameters and using
        mostly small models also shifted the fit. Lesson: scaling-law conclusions are only as good as the
        hyperparameters of the small runs behind them.
      </Callout>
      <h2>Beyond Chinchilla: paying for inference</h2>
      <p>
        Chinchilla answers “what is the best model I can <em>train</em> for C FLOPs?”. But a successful model is then
        used for billions of requests, and each generated token costs about <M>{'2N'}</M> FLOPs. A smaller model trained
        on far more tokens than “optimal” pays a little extra at training time and saves on every token it ever serves.
        That is why every popular open model is heavily <strong>overtrained</strong>.
      </p>
      <p>Worked example with the fit above, for Llama 3 8B (8 B parameters, 15 T tokens):</p>
      <ul>
        <li>
          Its compute is <M>{'6 \\times 8\\times10^9 \\times 15\\times10^{12} = 7.2\\times10^{23}'}</M> FLOPs. The
          compute-optimal model for that budget would be ~81 B parameters on 1.5 T tokens, reaching <M>{'L = 1.971'}</M>.
          The 8 B model reaches <M>{'L = 2.025'}</M>.
        </li>
        <li>
          The compute-optimal model that reaches 2.025 is ~34 B parameters, needing only{' '}
          <M>{'1.3\\times10^{23}'}</M> FLOPs. So the 8 B model spent <M>{'5.9\\times10^{23}'}</M> extra training FLOPs.
        </li>
        <li>
          In exchange it saves <M>{'2 \\times (34 - 8)\\times10^9 = 5.2\\times10^{10}'}</M> FLOPs on every generated token.
          Break-even: <M>{'5.9\\times10^{23} / 5.2\\times10^{10} \\approx 1.1\\times10^{13}'}</M> tokens — about 11 T
          tokens served, which a widely deployed model passes quickly. And it fits on a laptop.
        </li>
      </ul>
      <p>
        Two caveats keep overtraining from going to infinity. Returns shrink: past a few thousand tokens per parameter,
        the <M>{'A/N^{\\alpha}'}</M> term dominates and extra data barely helps. And good data runs out — which is where
        lesson 1’s concerns (repetition, synthetic data) come back in.
      </p>
      <Callout kind="info" title="Where MoE fits in">
        Mixture-of-experts attacks the same trade-off from the other side. Training and inference compute scale with{' '}
        <em>active</em> parameters, while knowledge capacity grows with <em>total</em> parameters. A model like the Mistral
        5 notes describe — 512 routed experts, of which only the top 10 plus one shared expert run per token — gets the
        loss of a much larger dense model at the per-token cost of a small one. Scaling laws for MoE add the number of
        experts (or the sparsity) as a third axis; chapter 8 covers them.
      </Callout>
      <h2>Doing it yourself: fit small runs, extrapolate</h2>
      <p>
        This is how labs actually use scaling laws (Chinchilla’s “IsoFLOP” approach). For a handful of small budgets,
        train several model sizes each, find the best size per budget, fit a straight line through the optima in
        log-log space, and extrapolate to the budget you can afford once. Below, the “training runs” are simulated from
        the fit above plus noise; the code only sees the noisy losses.
      </p>
      <PyRunner
        title="IsoFLOP fit and extrapolation"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)

          def true_loss(N, D):  # hidden from the "experimenter"
              return 1.82 + 482.01 / N**0.3478 + 2085.43 / D**0.3658

          budgets = [1e18, 3e18, 1e19, 3e19, 1e20]            # small, affordable runs
          best_N = []
          for C in budgets:
              Ns = np.sqrt(C / 120) * np.logspace(-0.75, 0.75, 9)   # sizes around a 20-tokens/param guess
              L = true_loss(Ns, C / (6 * Ns)) + rng.normal(0, 0.005, len(Ns))
              a, b, c = np.polyfit(np.log10(Ns), L, 2)         # parabola through the iso-FLOP curve
              n_star = 10 ** (-b / (2 * a))                    # its minimum
              best_N.append(n_star)
              print(f"C={C:.0e}: best N ~ {n_star/1e6:7.0f} M, tokens/param ~ {C/(6*n_star**2):5.1f}")

          slope, icept = np.polyfit(np.log10(budgets), np.log10(best_N), 1)
          print(f"\\nfitted exponent: N_opt ~ C^{slope:.3f}   (theory: 0.513)")

          C_big = 1e24
          N_big = 10 ** (icept + slope * np.log10(C_big))
          print(f"extrapolated to C=1e24: N ~ {N_big/1e9:.0f} B, D ~ {C_big/(6*N_big)/1e12:.2f} T tokens")
          print(f"predicted loss there: {true_loss(N_big, C_big/(6*N_big)):.3f}")
        `}
      />
      <p>
        Change the seed or the noise level: the fitted exponent wobbles by a few hundredths, and extrapolating four
        orders of magnitude amplifies that into a sizable error in <M>{'N_{\\text{opt}}'}</M>. Fortunately the iso-FLOP
        curve is flat near its minimum, so an error of 30% in model size costs almost nothing in loss. Real labs also fit
        many more runs and check the prediction on an intermediate-size run before committing. (Here the hidden law’s
        true optimum at <M>{'10^{24}'}</M> is about 96 B parameters on 1.7 T tokens.)
      </p>

      <h2>What scaling laws do not tell you</h2>
      <ul>
        <li>
          <strong>Downstream abilities.</strong> Loss improves smoothly, but a particular benchmark can sit near chance
          and then rise quickly — the much-discussed “emergent abilities”. Part of that is a measurement artefact
          (all-or-nothing metrics such as exact match turn smooth progress into a jump; Schaeffer et al., 2023), but
          mapping loss to capabilities remains much less predictable than loss itself.
        </li>
        <li>
          <strong>Data quality.</strong> The constants <M>{'E, A, B'}</M> belong to one dataset. Better data (lesson 1)
          shifts the whole curve down — equivalent to a multiplier on compute.
        </li>
        <li>
          <strong>Hyperparameters.</strong> The optimal learning rate and batch size change with scale. Labs fit scaling
          laws for those too, or use a parameterisation like <strong>μP</strong> (maximal update parametrization), which
          rescales initialisation and per-layer learning rates with width so that hyperparameters tuned on a small model
          transfer to a large one.
        </li>
        <li>
          <strong>Post-training and test-time compute.</strong> Reinforcement learning on reasoning (chapter 9) and
          letting a model “think” longer at inference have their own, separate scaling curves.
        </li>
      </ul>
      <Callout kind="tip" title="Reading a model card with this lesson">
        When a 2026 write-up says “X B total / Y B active, trained on Z T tokens”, you can now compute{' '}
        <M>{'6 \\cdot Y \\cdot Z'}</M> FLOPs, compare tokens-per-active-parameter with Chinchilla’s 20, estimate GPU-days
        at 40% MFU, and recognise a deliberately overtrained, inference-friendly design.
      </Callout>

      <h2>Summary</h2>
      <ul>
        <li>
          Loss falls as a power law in parameters, data and compute, down to an irreducible floor:{' '}
          <M>{'L = E + A/N^{\\alpha} + B/D^{\\beta}'}</M>.
        </li>
        <li>
          Training compute <M>{'C \\approx 6ND'}</M> (active parameters for MoE); time ={' '}
          <M>{'C / (n_{\\text{GPU}} \\cdot \\text{peak} \\cdot \\text{MFU})'}</M>.
        </li>
        <li>
          Compute-optimal (Chinchilla): <M>N</M> and <M>D</M> both grow ≈ <M>{'\\sqrt{C}'}</M>, ~20 tokens per
          parameter; Gopher-style undertraining wastes compute.
        </li>
        <li>
          Deployed models are overtrained on purpose (Llama 3 8B: ~1,875 tokens/param) because inference costs{' '}
          <M>{'2N'}</M> per token forever.
        </li>
        <li>Scaling laws predict loss well and capabilities less well; they are fitted on small runs and extrapolated.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Roughly how many FLOPs does it take to train a dense 7 B-parameter model on 2 T tokens?',
    options: ['$8.4 \\times 10^{22}$', '$2.8 \\times 10^{22}$', '$1.4 \\times 10^{22}$', '$8.4 \\times 10^{25}$'],
    answer: 0,
    explain: '$C \\approx 6ND = 6 \\times 7\\times10^9 \\times 2\\times10^{12} = 8.4\\times10^{22}$. $2.8\\times10^{22}$ would be forward-only ($2ND$).',
  },
  {
    type: 'mcq',
    prompt: 'Your compute budget grows 100×. Following Chinchilla, how should the model size and the number of training tokens change?',
    options: ['Both about 10×', 'Model 100×, tokens unchanged', 'Model unchanged, tokens 100×', 'Model about 50×, tokens about 2×'],
    answer: 0,
    explain: 'With $\\alpha \\approx \\beta$, $N_{\\text{opt}}$ and $D_{\\text{opt}}$ each scale like $C^{\\approx 0.5}$: $\\sqrt{100} = 10$. Option 4 is closer to the older Kaplan recommendation.',
  },
  {
    type: 'mcq',
    prompt: 'Why are models like Llama 3 8B trained on far more tokens than the Chinchilla-optimal ~20 per parameter?',
    options: [
      'A smaller model reaching a given loss is much cheaper to serve, which outweighs the extra training compute over its lifetime',
      'Chinchilla’s law only applies to models above 100 B parameters',
      'Training on more tokens is always compute-optimal',
      'Small models cannot be trained on fewer tokens',
    ],
    answer: 0,
    explain: 'Overtraining costs extra training FLOPs for a given loss but saves $2N$ FLOPs on every generated token; for a widely used model the inference savings dominate.',
  },
  {
    type: 'mcq',
    prompt: 'A run needs $10^{24}$ FLOPs. You have 2,048 GPUs with a peak of $10^{15}$ FLOP/s each and expect 40% MFU. About how long will training take?',
    options: ['≈ 14 days', '≈ 6 days', '≈ 35 days', '≈ 1.4 days'],
    answer: 0,
    explain: '$10^{24} / (2048 \\times 10^{15} \\times 0.4) \\approx 1.22\\times10^{6}$ s ≈ 14 days.',
  },
  {
    type: 'mcq',
    prompt: 'In $L(N, D) = E + A/N^{\\alpha} + B/D^{\\beta}$, what does $E$ represent?',
    options: [
      'The irreducible loss — the entropy of the text, which no model can go below',
      'The loss of a randomly initialised model',
      'The embedding size',
      'The loss contribution of the attention layers',
    ],
    answer: 0,
    explain: 'As $N, D \\to \\infty$ both penalty terms vanish and the loss tends to $E$: natural text is inherently uncertain. A random model starts near $\\ln V$, far above it.',
  },
];
