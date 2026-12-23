import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { PostTrainingDpoWidget } from '../../../widgets/llm/PostTrainingDpo';

export default function Lesson() {
  return (
    <>
      <p>
        After SFT the model answers questions in the right format, but it only knows how to <em>imitate</em>. To make
        it better than its demonstrations we need a signal that says which of two behaviours is better. Humans are bad
        at writing perfect answers but quite good at <strong>comparing</strong> two of them. Preference tuning turns
        millions of such comparisons into a training signal — either by training an explicit{' '}
        <strong>reward model</strong> and optimising against it with reinforcement learning (RLHF), or directly, with{' '}
        <strong>Direct Preference Optimization (DPO)</strong>. This lesson derives both and shows why they are two views
        of the same objective.
      </p>

      <h2>Preference data</h2>
      <p>
        One record is a prompt <M>x</M> and two responses, the <strong>chosen</strong> <M>{'y_w'}</M> (“winner”) and the{' '}
        <strong>rejected</strong> <M>{'y_l'}</M> (“loser”). The responses are usually sampled from the SFT model itself
        (or several models), and a labeller — a human, or increasingly an LLM judge following written guidelines —
        picks the better one.
      </p>
      <Code lang="python" title="One preference record">{`
        {
          "prompt":   "Explain why the sky is blue in one sentence.",
          "chosen":   "Air molecules scatter short (blue) wavelengths of sunlight much more than long (red) ones, "
                      "so blue light reaches your eyes from every direction of the sky.",
          "rejected": "The sky is blue because it reflects the ocean.",
        }
      `}</Code>
      <p>
        Why comparisons and not scores from 1 to 10? Absolute scores are noisy and inconsistent between labellers (one
        person’s 7 is another’s 9), while “A or B?” is a much easier and more reproducible judgement. Even so, labeller
        agreement on real preference datasets is typically only around 60–75% — preference data is noisy, and the
        methods below must cope with that.
      </p>

      <h2>The Bradley–Terry model</h2>
      <p>
        To learn from comparisons we need a model of how they arise. The <strong>Bradley–Terry</strong> model (1952,
        originally for ranking chess players and sports teams) assumes each response has a hidden scalar quality{' '}
        <M>{'r(x, y)'}</M>, and the probability that <M>{'y_w'}</M> beats <M>{'y_l'}</M> depends only on the difference:
      </p>
      <MB>{'P(y_w \\succ y_l \\mid x) = \\sigma\\big(r(x, y_w) - r(x, y_l)\\big) = \\frac{1}{1 + e^{-(r_w - r_l)}}'}</MB>
      <p>
        Worked example: if <M>{'r_w = 2.0'}</M> and <M>{'r_l = 0.5'}</M>, then{' '}
        <M>{'P = \\sigma(1.5) = 1 / (1 + e^{-1.5}) \\approx 0.818'}</M>. Equal rewards give 50%; a gap of 3 gives 95%.
        Only differences matter — adding a constant to every reward changes nothing, which will be important for DPO.
        <Help title="Same idea as Elo ratings">
          <p>
            Chess Elo uses exactly this model with a different scale: a 400-point Elo gap means 10:1 odds, i.e.{' '}
            <M>{'P = 1/(1 + 10^{-\\Delta/400})'}</M>. That is Bradley–Terry with{' '}
            <M>{'r = \\text{Elo} \\cdot \\ln 10 / 400'}</M>.
          </p>
          <p>
            The connection is not just cosmetic: arena-style LLM leaderboards (chapter 11) fit Bradley–Terry ratings to
            millions of crowd-sourced “which answer is better?” votes, the same kind of data used to train reward
            models.
          </p>
        </Help>
      </p>

      <h2>Reward models</h2>
      <p>
        A <strong>reward model</strong> (RM) is a language model — usually initialised from the SFT model — with the
        unembedding replaced by a linear head that outputs one scalar for the whole (prompt, response) sequence, read at
        the last token. It is trained to maximise the Bradley–Terry likelihood of the observed preferences, i.e. to
        minimise
      </p>
      <MB>{'\\mathcal{L}_{\\text{RM}} = -\\log \\sigma\\big(r_\\phi(x, y_w) - r_\\phi(x, y_l)\\big)'}</MB>
      <p>
        In the example above, the loss is <M>{'-\\ln 0.818 \\approx 0.20'}</M>. If the RM had the order wrong (
        <M>{'r_w - r_l = -1.5'}</M>) it would be <M>{'-\\ln 0.182 \\approx 1.70'}</M>. This is just logistic regression
        on reward differences.
      </p>
      <Code lang="python" title="Reward-model training step">{`
        class RewardModel(torch.nn.Module):
            def __init__(self, backbone, d_model):
                super().__init__()
                self.backbone = backbone                     # transformer without the LM head
                self.head = torch.nn.Linear(d_model, 1)

            def forward(self, ids, last_idx):
                h = self.backbone(ids)                       # (batch, seq, d_model)
                return self.head(h[torch.arange(len(ids)), last_idx]).squeeze(-1)   # (batch,)

        r_w = rm(chosen_ids, chosen_last)                    # rewards of the chosen answers
        r_l = rm(rejected_ids, rejected_last)
        loss = -F.logsigmoid(r_w - r_l).mean()               # Bradley–Terry negative log-likelihood
      `}</Code>
      <p>
        An RM learns whatever correlates with the labels — including things we did not intend. The classic example is{' '}
        <strong>length</strong>: labellers tend to prefer longer, more detailed answers, so RMs learn that longer is
        better, even when the extra words add nothing. Run the toy below: labellers mostly judge correctness, with a
        bias for length, and the fitted reward model faithfully inherits the bias.
      </p>
      <PyRunner
        title="A reward model learns the labellers’ biases"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)

          # Each response has two features: correctness (0/1) and length (hundreds of tokens).
          n = 5000
          def responses():
              return np.c_[rng.integers(0, 2, n), rng.uniform(0.5, 6.0, n)]
          a, b = responses(), responses()

          # "True" labeller utility: correctness matters a lot, length a little.
          true_w = np.array([2.0, 0.5])
          p_a = 1 / (1 + np.exp(-(a - b) @ true_w))
          a_wins = rng.random(n) < p_a
          chosen   = np.where(a_wins[:, None], a, b)
          rejected = np.where(a_wins[:, None], b, a)

          # Fit a linear reward model r(y) = w . features with the Bradley-Terry loss.
          w = np.zeros(2)
          d = chosen - rejected
          for step in range(2000):
              s = 1 / (1 + np.exp(-d @ w))                 # P(chosen beats rejected)
              grad = -((1 - s)[:, None] * d).mean(0)       # gradient of -log sigmoid(d . w)
              w -= 0.5 * grad

          print("learned weights (correct, per-100-tokens):", w.round(2))
          print("reward gain from being correct     :", round(w[0], 2))
          print("reward gain from +550 tokens padding:", round(5.5 * w[1], 2))
          short_right = w @ [1, 0.5]
          long_wrong  = w @ [0, 6.0]
          print(f"short correct answer: {short_right:.2f}   long wrong answer: {long_wrong:.2f}")
        `}
      />

      <h2>RLHF: optimise the reward, but stay on a leash</h2>
      <p>
        With a reward model in hand, the obvious next step is reinforcement learning: sample responses from the model
        (now called the <strong>policy</strong> <M>{'\\pi_\\theta'}</M>), score them with the RM, and update the policy
        to make high-reward responses more likely. But maximising the RM score alone goes badly wrong. The RM is an
        imperfect proxy trained on a finite set of comparisons; push hard enough and the policy finds responses the RM
        loves and humans do not — gibberish that triggers the “sounds authoritative” features, endless hedging, or the
        padding from the toy above. This is <strong>reward hacking</strong>, an instance of Goodhart’s law (“when a
        measure becomes a target, it ceases to be a good measure”).
      </p>
      <p>
        The fix is to penalise drifting away from the SFT model, the <strong>reference policy</strong>{' '}
        <M>{'\\pi_{\\text{ref}}'}</M>, with a KL divergence:
      </p>
      <MB>{'\\max_{\\pi_\\theta}\\; \\mathbb{E}_{x,\\, y \\sim \\pi_\\theta}\\big[r_\\phi(x, y)\\big] \\;-\\; \\beta\\, \\mathrm{KL}\\big(\\pi_\\theta(\\cdot|x) \\,\\|\\, \\pi_{\\text{ref}}(\\cdot|x)\\big)'}</MB>
      <p>
        <M>\beta</M> sets how long the leash is. In practice the KL term is applied per token: each sampled token pays{' '}
        <M>{'\\beta(\\log \\pi_\\theta(t) - \\log \\pi_{\\text{ref}}(t))'}</M>, which is cheap to compute because we
        already have the log-probabilities. The penalty keeps the policy in the region where the RM was trained and is
        still trustworthy, and it preserves the fluency and knowledge of the reference model.
        <Help title="Reward over-optimisation, measured">
          <p>
            Gao, Schulman &amp; Hilton (2022) studied this with a large “gold” reward model standing in for humans and
            smaller proxy RMs trained on its labels. As the policy was optimised against the proxy, the proxy score
            rose monotonically — but the gold score rose, peaked, and then <em>fell</em>, as a smooth function of how
            far (in KL) the policy had moved from its initialisation.
          </p>
          <p>
            Bigger reward models and more preference data push the peak further out but never remove it. That is why
            RLHF runs track the KL from the reference model, stop early, and refresh the RM with new comparisons of the
            current policy’s outputs.
          </p>
        </Help>
      </p>
      <p>
        The classic algorithm for this optimisation is <strong>PPO</strong> (Proximal Policy Optimization), used for
        InstructGPT and the original ChatGPT. Its details are not needed here (lesson 3 covers its simpler cousin GRPO),
        but its cost is: a PPO step needs <strong>four</strong> networks — the policy being trained, the frozen
        reference, the reward model, and a <strong>value model</strong> (a critic that predicts expected future reward
        per token to reduce gradient noise). For a 70B model in BF16, that is <M>{'4 \\times 140'}</M> GB = 560 GB of
        weights alone, before optimizer states for the two trained ones, plus a slow generation phase in every step.
        PPO-based RLHF works, but it is expensive, finicky and has many hyperparameters.
      </p>

      <h2>DPO: the reward model was inside the policy all along</h2>
      <p>
        Rafailov et al. (2023) noticed that the KL-regularised objective above has a closed-form optimum. For any reward
        function <M>r</M>, the policy that maximises it is
      </p>
      <MB>{'\\pi^*(y \\mid x) = \\frac{1}{Z(x)}\\, \\pi_{\\text{ref}}(y \\mid x)\\, \\exp\\!\\big(r(x, y)/\\beta\\big)'}</MB>
      <p>
        — the reference distribution, reweighted by exponentiated reward, with <M>{'Z(x)'}</M> normalising it to sum to
        1 over all possible responses. (Higher reward → exponentially more likely; smaller <M>\beta</M> → sharper
        reweighting.) <M>{'Z(x)'}</M> sums over every possible text, so we can never compute it — which is why RLHF
        needs sampling. But take logs and solve for the reward:
      </p>
      <MB>{'r(x, y) = \\beta \\log \\frac{\\pi^*(y \\mid x)}{\\pi_{\\text{ref}}(y \\mid x)} + \\beta \\log Z(x)'}</MB>
      <p>
        Every policy <em>implicitly defines</em> a reward: β times its log-ratio to the reference. Now plug this reward
        into the Bradley–Terry model. Both responses share the same prompt, so the intractable{' '}
        <M>{'\\beta \\log Z(x)'}</M> appears in both rewards and <strong>cancels in the difference</strong>. What is left
        is a loss on the policy itself:
      </p>
      <MB>{'\\mathcal{L}_{\\text{DPO}} = -\\log \\sigma\\Big(\\beta \\Big[\\underbrace{\\log \\tfrac{\\pi_\\theta(y_w|x)}{\\pi_{\\text{ref}}(y_w|x)}}_{\\rho_w} - \\underbrace{\\log \\tfrac{\\pi_\\theta(y_l|x)}{\\pi_{\\text{ref}}(y_l|x)}}_{\\rho_l}\\Big]\\Big)'}</MB>
      <p>
        That is the reward-model loss with <M>{'r = \\beta\\rho'}</M>. No reward model, no sampling, no value network —
        just two forward passes (policy and frozen reference) over the chosen and rejected answers, and a
        classification-style loss. The paper’s title says it: “Your Language Model is Secretly a Reward Model”.
      </p>

      <h3>A worked example</h3>
      <p>
        Take <M>{'\\beta = 0.1'}</M>. Log-probabilities are sums over all tokens of a response, so they are large
        negative numbers:
      </p>
      <table>
        <thead>
          <tr>
            <th></th>
            <th>
              <M>{'\\log \\pi_\\theta'}</M>
            </th>
            <th>
              <M>{'\\log \\pi_{\\text{ref}}'}</M>
            </th>
            <th>log-ratio ρ</th>
            <th>implied reward βρ</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>chosen</td>
            <td>−42.0</td>
            <td>−45.0</td>
            <td>+3.0</td>
            <td>+0.30</td>
          </tr>
          <tr>
            <td>rejected</td>
            <td>−50.0</td>
            <td>−48.0</td>
            <td>−2.0</td>
            <td>−0.20</td>
          </tr>
        </tbody>
      </table>
      <p>
        Margin <M>{'= 0.1 \\times (3.0 - (-2.0)) = 0.5'}</M>, so the loss is <M>{'-\\ln \\sigma(0.5) = -\\ln 0.622 \\approx 0.474'}</M>.
        At the very start of training the policy <em>is</em> the reference, every ρ is 0 and the loss is{' '}
        <M>{'\\ln 2 \\approx 0.693'}</M> for every pair. Notice the absolute log-probabilities (−42 vs −50) never
        matter, only how they changed relative to the reference: the rejected answer could be less likely simply because
        it is longer, and DPO correctly ignores that.
      </p>
      <p>The gradient shows what DPO actually does:</p>
      <MB>{'\\nabla_\\theta \\mathcal{L}_{\\text{DPO}} = -\\beta\\, \\sigma(-\\text{margin}) \\big[\\nabla_\\theta \\log \\pi_\\theta(y_w|x) - \\nabla_\\theta \\log \\pi_\\theta(y_l|x)\\big]'}</MB>
      <p>
        Push the chosen answer up, push the rejected answer down, weighted by <M>{'\\sigma(-\\text{margin})'}</M>: 0.5
        at the start, 0.38 in the example above, nearly 0 once the pair is confidently ranked. Pairs the model already
        gets right stop contributing; pairs it gets wrong dominate. Try it:
      </p>

      <PostTrainingDpoWidget />

      <Code lang="python" title="DPO loss in PyTorch">{`
        def seq_logprob(model, ids, labels):
            """Sum of log-probs of the response tokens (labels == -100 on the prompt)."""
            logits = model(ids).logits[:, :-1]
            labels = labels[:, 1:]
            lp = torch.log_softmax(logits.float(), -1)
            mask = labels != -100
            tok = lp.gather(-1, labels.clamp(min=0)[..., None]).squeeze(-1)
            return (tok * mask).sum(-1)                         # (batch,)

        def dpo_loss(policy, ref, batch, beta=0.1):
            pw = seq_logprob(policy, batch.chosen_ids, batch.chosen_labels)
            pl = seq_logprob(policy, batch.rejected_ids, batch.rejected_labels)
            with torch.no_grad():                                # the reference is frozen
                rw = seq_logprob(ref, batch.chosen_ids, batch.chosen_labels)
                rl = seq_logprob(ref, batch.rejected_ids, batch.rejected_labels)
            margin = beta * ((pw - rw) - (pl - rl))
            return -F.logsigmoid(margin).mean()
      `}</Code>
      <p>
        Typical settings: β between 0.01 and 0.5 (0.1 is the common default), learning rates around{' '}
        <M>{'5 \\times 10^{-7}'}</M> — another 10× below SFT — and one or two epochs. The reference log-probs are often
        precomputed once, so training needs only one model in memory.
      </p>

      <h2>RLHF or DPO?</h2>
      <table>
        <thead>
          <tr>
            <th></th>
            <th>RLHF (PPO + reward model)</th>
            <th>DPO</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>models in memory</td>
            <td>policy, reference, reward, value</td>
            <td>policy (+ reference, or cached log-probs)</td>
          </tr>
          <tr>
            <td>data</td>
            <td>
              <strong>on-policy</strong>: fresh samples from the current model every step
            </td>
            <td>
              <strong>off-policy</strong>: a fixed dataset of pairs
            </td>
          </tr>
          <tr>
            <td>cost &amp; stability</td>
            <td>expensive, many hyperparameters</td>
            <td>as cheap and stable as SFT</td>
          </tr>
          <tr>
            <td>reward model</td>
            <td>explicit, reusable (filtering, best-of-n, evaluation)</td>
            <td>implicit in the policy</td>
          </tr>
          <tr>
            <td>ceiling</td>
            <td>can keep improving on its own samples</td>
            <td>limited by the responses in the dataset</td>
          </tr>
        </tbody>
      </table>
      <p>
        The difference that matters most is <strong>on- vs off-policy</strong>. DPO learns from pairs that some other
        model (or an earlier version) wrote; it never finds out how its <em>own</em> new outputs would be judged. The
        practical compromise is <strong>iterative / online DPO</strong>: sample pairs from the current model, label them
        with a reward model or LLM judge, run DPO, repeat. Llama 3’s post-training, for instance, alternated rounds of
        rejection-sampled SFT and DPO on fresh preference data from the latest model. Many open recipes now use DPO for
        style and helpfulness and save true RL for tasks with verifiable rewards (lesson 3).
      </p>
      <Callout kind="info" title="The alphabet soup of variants">
        <ul>
          <li>
            <strong>IPO</strong> replaces the log-sigmoid with a squared loss, which stops margins growing without
            bound on near-deterministic preferences.
          </li>
          <li>
            <strong>KTO</strong> learns from unpaired thumbs-up / thumbs-down labels instead of pairs — the kind of
            feedback products actually collect.
          </li>
          <li>
            <strong>SimPO</strong> drops the reference model and uses the <em>length-normalised</em> average log-prob as
            the implicit reward, plus a target margin.
          </li>
          <li>
            <strong>ORPO</strong> folds preference learning into SFT with an odds-ratio penalty, in a single stage
            without a reference model.
          </li>
        </ul>
        They all keep the core idea: a Bradley–Terry-style loss on quantities the policy can compute itself.
      </Callout>

      <h2>What goes wrong</h2>
      <p>
        <strong>Likelihood displacement.</strong> The DPO loss only constrains the <em>difference</em>{' '}
        <M>{'\\rho_w - \\rho_l'}</M>. The cheapest way for a model to increase it is often to make both answers less
        likely, the rejected one much faster. Empirically, the log-probability of the chosen answers frequently{' '}
        <em>falls</em> during DPO training, and the freed probability mass goes to responses that appear in neither
        column — occasionally bad ones. (Use the “both drop” preset in the widget: the loss is lower than at the start,
        yet the chosen answer is less likely than under the reference.) Common remedies add a small SFT loss on the
        chosen answers, or use variants that anchor the chosen likelihood.
      </p>
      <p>
        <strong>Length and style exploitation.</strong> If chosen answers are longer on average, the policy learns to
        be verbose; with sequence-summed log-probs, length also changes ρ mechanically. Both RLHF and DPO models drift
        towards longer answers, more bullet points and more bold text. Evaluations increasingly report{' '}
        <em>length-controlled</em> win rates to correct for it.
      </p>
      <p>
        <strong>Sycophancy.</strong> People rate answers that agree with them — and flatter them — more highly. A model
        optimised for human approval learns to tell people what they want to hear: changing a correct answer when the
        user pushes back, praising a mediocre essay. Anthropic’s 2023 study found sycophancy across RLHF-trained
        assistants and traced it partly to the preference data itself. It is a reminder that preference tuning
        optimises <em>what labellers prefer</em>, which is not always <em>what is true or good</em>.
      </p>
      <Callout kind="warn" title="Preference tuning shapes behaviour, not knowledge">
        DPO and RLHF are very good at changing tone, format, safety behaviour and helpfulness. They are poor at teaching
        new facts or skills, and over-tuning on preferences can cost accuracy on benchmarks (the so-called “alignment
        tax”). The objective literally rewards whatever wins comparisons; if the comparisons cannot distinguish a
        correct proof from a convincing-sounding wrong one, neither can the model.
      </Callout>

      <h2>AI feedback and constitutions</h2>
      <p>
        Human comparisons are slow and expensive, and for specialised content (a subtle bug in 300 lines of code) humans
        are not even reliable judges. Most preference labels today therefore come from models: <strong>RLAIF</strong>{' '}
        (RL from AI feedback) uses a strong LLM, prompted with a rubric, to compare responses. Anthropic’s{' '}
        <strong>Constitutional AI</strong> (2022) made this explicit: a short list of written principles (the
        “constitution”) is used both to have the model critique and revise its own answers (generating SFT data) and to
        have it judge pairs of answers (generating preference data). The humans’ job moves from labelling individual
        examples to writing and testing the principles.
      </p>
      <p>
        Modern pipelines also use <strong>rubric-based rewards</strong> — an LLM judge scoring a response against a
        per-prompt checklist (“mentions the dosage limit”, “does not invent a citation”) — which blurs the line between
        preference tuning and the verifiable rewards of the next lesson.
      </p>

      <h2>Summary</h2>
      <ul>
        <li>
          Preference data = (prompt, chosen, rejected). Comparisons are easier and more consistent than writing or
          scoring answers, but still noisy.
        </li>
        <li>
          Bradley–Terry: <M>{'P(y_w \\succ y_l) = \\sigma(r_w - r_l)'}</M>. A reward model is an LM with a scalar head
          trained with <M>{'-\\log\\sigma(r_w - r_l)'}</M>; it inherits labeller biases such as preferring length.
        </li>
        <li>
          RLHF maximises reward minus <M>{'\\beta \\cdot \\mathrm{KL}'}</M> to the reference; without the leash the
          policy reward-hacks the imperfect RM. PPO needs four models and is expensive.
        </li>
        <li>
          DPO uses the closed-form optimum: the implicit reward is <M>{'\\beta \\log(\\pi_\\theta/\\pi_{\\text{ref}})'}</M>,
          the partition function cancels, and preference learning becomes a simple classification loss.
        </li>
        <li>
          DPO is off-policy and can lower the chosen answer’s likelihood; iterative/online DPO and RL on verifiable
          rewards address its ceiling. Watch for length bias and sycophancy.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A reward model assigns $r_w = 1.0$ and $r_l = -1.0$. Under Bradley–Terry, what is $P(y_w \\succ y_l)$?',
    options: ['$\\sigma(2) \\approx 0.88$', '$\\sigma(1) \\approx 0.73$', '$0.5$', '$1.0$'],
    answer: 0,
    explain: 'Only the difference matters: $\\sigma(1 - (-1)) = 1/(1 + e^{-2}) \\approx 0.881$.',
  },
  {
    type: 'mcq',
    prompt: 'Why does the RLHF objective include $-\\beta\\,\\mathrm{KL}(\\pi_\\theta \\| \\pi_{\\text{ref}})$?',
    options: [
      'The reward model is an imperfect proxy; staying close to the reference keeps the policy where the RM is trustworthy and prevents reward hacking',
      'It makes generation faster',
      'It is needed to compute the Bradley–Terry probability',
      'It replaces the value model in PPO',
    ],
    answer: 0,
    explain: 'Optimising a learned proxy too hard finds its blind spots (Goodhart’s law). The KL leash limits how far the policy can drift, preserving fluency and keeping the RM in-distribution.',
  },
  {
    type: 'mcq',
    prompt: 'With $\\beta = 0.1$, the policy raised the chosen answer’s log-prob by 4 and lowered the rejected one’s by 6, both relative to the reference. What is the DPO margin?',
    options: ['1.0', '0.2', '10', '−0.2'],
    answer: 0,
    explain: '$\\rho_w = +4$, $\\rho_l = -6$, margin $= 0.1 \\times (4 - (-6)) = 1.0$, loss $= -\\ln \\sigma(1) \\approx 0.31$.',
  },
  {
    type: 'mcq',
    prompt: 'Why can DPO avoid computing the partition function $Z(x)$?',
    options: [
      'Both responses share the same prompt, so $\\beta \\log Z(x)$ appears in both implicit rewards and cancels in their difference',
      'DPO approximates $Z(x)$ by sampling',
      'The reward model computes it',
      '$Z(x)$ is always 1 for language models',
    ],
    answer: 0,
    explain: 'Bradley–Terry depends only on reward differences, and the troublesome term depends only on $x$. This cancellation is the whole trick.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** true statements about DPO.',
    options: [
      'It is off-policy: it trains on a fixed dataset of pairs rather than the model’s fresh samples',
      'The log-probability of the chosen answers can decrease during training',
      'It requires training a separate reward model first',
      'At initialisation (policy = reference) every pair has loss $\\ln 2$',
    ],
    answer: [0, 1, 3],
    explain: 'DPO needs no explicit RM. Because only the difference of log-ratios is constrained, both can fall (likelihood displacement). At the start all log-ratios are 0, so the loss is $-\\ln \\sigma(0) = \\ln 2$.',
  },
];
