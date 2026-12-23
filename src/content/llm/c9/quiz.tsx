import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Roughly what fraction of a frontier model’s training **tokens** are SFT tokens, if pretraining uses 15T tokens and SFT 2B?',
    options: ['About 0.01%', 'About 1%', 'About 10%', 'About 50%'],
    answer: 0,
    explain: '$2 \\times 10^9 / 1.5 \\times 10^{13} \\approx 1.3 \\times 10^{-4}$, i.e. ~0.013%. SFT changes behaviour with very little data because the knowledge is already there from pretraining.',
  },
  {
    type: 'mcq',
    prompt: 'Why are chat-template markers like `<|im_start|>` single special tokens that user text cannot produce?',
    options: [
      'So users cannot forge role boundaries (e.g. a fake system turn) just by typing the marker’s characters',
      'To make the vocabulary smaller',
      'Because BPE cannot represent the `|` character',
      'So that they are ignored by attention',
    ],
    answer: 0,
    explain: 'If typed text could produce real role markers, injecting a fake “system” instruction would be trivial. The tokenizer splits the literal string into ordinary tokens instead.',
  },
  {
    type: 'mcq',
    prompt: 'In SFT, labels for prompt tokens are set to `-100`. What does this do?',
    options: [
      'Those positions are skipped by `cross_entropy(ignore_index=-100)`, so only assistant tokens contribute to the loss',
      'It removes the prompt tokens from the forward pass',
      'It gives prompt tokens a strongly negative reward',
      'It marks them as padding in the attention mask',
    ],
    answer: 0,
    explain: 'The prompt is still processed (the answer depends on it); it is just not a prediction target.',
  },
  {
    type: 'mcq',
    prompt: 'Two responses have reward-model scores $r_w = 0.5$ and $r_l = 0.5$. What is the reward-model loss on this pair?',
    options: ['$\\ln 2 \\approx 0.693$', '$0$', '$0.5$', '$\\infty$'],
    answer: 0,
    explain: '$-\\log \\sigma(0) = -\\log 0.5 = \\ln 2$. The model is maximally unsure; the gradient pushes $r_w$ up and $r_l$ down.',
  },
  {
    type: 'mcq',
    prompt: 'An RLHF run optimises a reward model for longer and longer. Real human ratings rise, then fall, while the RM score keeps rising. This is called…',
    options: ['Reward over-optimisation / reward hacking', 'Catastrophic forgetting', 'Exposure bias', 'Likelihood displacement'],
    answer: 0,
    explain: 'The RM is a proxy. Pushed far from the reference policy, the model exploits its errors (Goodhart’s law). The KL penalty and early stopping limit this.',
  },
  {
    type: 'mcq',
    prompt: 'In DPO, what plays the role of the reward of a response $y$?',
    options: [
      '$\\beta \\log \\dfrac{\\pi_\\theta(y|x)}{\\pi_{\\text{ref}}(y|x)}$ (up to a prompt-only constant)',
      'The output of a separately trained reward model',
      '$\\log \\pi_\\theta(y|x)$ alone',
      'The length of $y$',
    ],
    answer: 0,
    explain: 'From the closed-form optimum of KL-regularised reward maximisation, $r = \\beta \\log(\\pi^*/\\pi_{\\text{ref}}) + \\beta \\log Z(x)$; the $Z(x)$ term cancels in Bradley–Terry.',
  },
  {
    type: 'mcq',
    prompt: 'With $\\beta = 0.2$: chosen log-ratio $+1$, rejected log-ratio $-4$. What is the DPO loss?',
    options: ['$-\\ln \\sigma(1) \\approx 0.31$', '$-\\ln \\sigma(-0.6) \\approx 1.04$', '$-\\ln \\sigma(5) \\approx 0.007$', '$\\ln 2$'],
    answer: 0,
    explain: 'Margin $= 0.2 \\times (1 - (-4)) = 1$, so the loss is $-\\ln \\sigma(1) = \\ln(1 + e^{-1}) \\approx 0.313$.',
  },
  {
    type: 'mcq',
    prompt: 'What is the main practical advantage of GRPO over PPO for LLM reinforcement learning?',
    options: [
      'It replaces the learned value model with the mean (and std) of rewards in a group of samples for the same prompt',
      'It does not need to sample from the model',
      'It removes the need for any reward',
      'It trains on human-written demonstrations only',
    ],
    answer: 0,
    explain: 'The group baseline removes a whole network the size of the policy from training, saving memory and avoiding the difficulty of learning a per-token value function for sparse rewards.',
  },
  {
    type: 'mcq',
    prompt: 'A GRPO group of 8 has 2 correct samples (reward 1) and 6 wrong (reward 0). What advantage does each correct sample get?',
    options: ['$\\approx +1.73$', '$+0.75$', '$+2.65$', '$+1.0$'],
    answer: 0,
    explain: 'Mean $= 0.25$, std $= \\sqrt{0.25 \\times 0.75} \\approx 0.433$, so $A = 0.75/0.433 \\approx 1.73$; each wrong sample gets $-0.25/0.433 \\approx -0.58$.',
  },
  {
    type: 'mcq',
    prompt: 'Majority voting over 32 samples makes accuracy **worse** than a single sample. Which situation explains this?',
    options: [
      'Single-sample accuracy is below 50% and the wrong samples mostly agree on one wrong answer',
      'The wrong answers are all different from each other',
      'The verifier is perfect',
      'The temperature is 0.6',
    ],
    answer: 0,
    explain: 'Voting amplifies whatever answer is most common. If one wrong answer is more popular than the right one, more votes make it win more reliably.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** reasons a 2026 benchmark table reports reasoning-token counts next to scores.',
    options: [
      'The same model can score much higher at a higher thinking effort',
      'Tokens determine cost and latency — e.g. 10,000 thinking tokens at 22 tok/s is over 7 minutes',
      'Reasoning tokens are free because they are hidden',
      'More reasoning tokens always means a better model',
    ],
    answer: [0, 1],
    explain: 'Hidden tokens still have to be generated, paid for and waited on. A model is only “better” for you if its extra score is worth its extra tokens; overthinking is a known failure.',
  },
  {
    type: 'mcq',
    prompt: 'Order the R1 pipeline correctly.',
    options: [
      'Cold-start SFT → reasoning RL → rejection sampling + SFT → RL for all scenarios',
      'Reasoning RL → pretraining → DPO → SFT',
      'DPO → cold-start SFT → distillation → reasoning RL',
      'Rejection sampling → pretraining → reasoning RL → cold-start SFT',
    ],
    answer: 0,
    explain: 'A small readable SFT set gives RL a clean starting format; RL builds reasoning; rejection sampling distils it (plus general data) back via SFT; a final RL stage mixes verifiable rewards and preference reward models.',
  },
  {
    type: 'code',
    prompt: 'Complete the DPO loss for a batch of preference pairs, given summed log-probs of the chosen (`w`) and rejected (`l`) answers under the policy and the frozen reference.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1):',
      {
        options: [
          '    margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))',
          '    margin = beta * (pi_w - pi_l)',
          '    margin = (pi_w - ref_w) - beta * (pi_l - ref_l)',
        ],
        answer: 0,
        explain: 'The implicit reward of each answer is β times its log-ratio to the reference; the loss uses the difference of the two rewards. Dropping the reference (option 2) would reward the policy for absolute likelihood, e.g. for short answers.',
      },
      {
        options: [
          '    return np.mean(np.logaddexp(0.0, -margin))',
          '    return np.mean(-margin)',
          '    return np.mean(np.logaddexp(0.0, margin))',
        ],
        answer: 0,
        explain: '$-\\log \\sigma(m) = \\log(1 + e^{-m})$, computed stably as `logaddexp(0, -m)`. Option 2 is unbounded below; option 3 penalises correct rankings.',
      },
    ],
    explain: 'DPO is the Bradley–Terry loss with the reward replaced by $\\beta\\log(\\pi_\\theta/\\pi_{\\text{ref}})$.',
    harness: `z = np.zeros(3)
assert np.isclose(dpo_loss(z, z, z, z), np.log(2))
assert np.isclose(dpo_loss(np.array([-42.0]), np.array([-50.0]), np.array([-45.0]), np.array([-48.0])), np.log1p(np.exp(-0.5)))
assert dpo_loss(np.array([-40.0]), np.array([-60.0]), np.array([-45.0]), np.array([-45.0])) < 0.2
print('all tests passed')`,
  },
];

export default quiz;
