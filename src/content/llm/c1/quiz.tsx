import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'In attention, a query $q$ and a key $k$ (both 128-dimensional) are compared with $q \\cdot k$. What does a large positive dot product indicate?',
    options: [
      'The vectors point in similar directions (and/or are long)',
      'The vectors are perpendicular',
      'The vectors are identical',
      'The key comes later in the sequence',
    ],
    answer: 0,
    explain: '$q\\cdot k = \\lVert q\\rVert\\lVert k\\rVert\\cos\\theta$: large when the angle is small and the vectors are long. Perpendicular vectors give 0.',
  },
  {
    type: 'mcq',
    prompt: 'A weight matrix has $P$ parameters. About how many FLOPs does pushing one token through it cost?',
    options: ['$2P$', '$P$', '$P^2$', '$6P$'],
    answer: 0,
    explain: 'One multiply and one add per weight. Summed over a model this gives the $2N$ FLOPs-per-token forward-pass rule; training (forward + backward) is about $6N$.',
  },
  {
    type: 'mcq',
    prompt: 'Two candidate tokens have logits 5.0 and 2.7. Roughly how many times more likely is the first?',
    options: ['≈ 10×', '≈ 2.3×', '≈ 1.85×', 'It depends on the other logits'],
    answer: 0,
    explain: 'The probability ratio is $e^{5.0-2.7} = e^{2.3} \\approx 10$, independent of the other logits — they only affect the shared denominator.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** statements about softmax that are true.',
    options: [
      'Adding the same constant to all logits leaves the output unchanged',
      'Implementations subtract the max logit to avoid overflow',
      'As temperature → 0 it approaches a one-hot argmax',
      'It can change which option is ranked highest',
    ],
    answer: [0, 1, 2],
    explain: 'Softmax is shift-invariant, the max-subtraction trick relies on that, and low temperature sharpens towards argmax. Since exp is monotonic, the ranking never changes.',
  },
  {
    type: 'mcq',
    prompt: 'Why can a 2-layer network with ReLU compute XOR while a 2-layer network without any activation cannot?',
    options: [
      'Without the non-linearity the two layers collapse into one linear map, and XOR is not linearly separable',
      'ReLU adds more parameters',
      'XOR needs negative weights, which only ReLU networks allow',
      'Linear networks cannot have biases',
    ],
    answer: 0,
    explain: '$W_2(W_1x+b_1)+b_2$ is affine in $x$, and no affine function outputs 0,1,1,0 on the four corners. The ReLU bends the space between the layers.',
  },
  {
    type: 'mcq',
    prompt: 'In a dense LLM like Llama 3 8B, where do most of the parameters live?',
    options: ['In the feed-forward (SwiGLU) blocks', 'In the attention softmax', 'In the biases', 'In the optimizer state'],
    answer: 0,
    explain: 'Each layer’s three $4096\\times14336$ matrices are ≈176 M parameters; over 32 layers ≈5.6 B of the 8 B. Mixture-of-experts models attack exactly this part.',
  },
  {
    type: 'mcq',
    prompt: 'A model with a 100,000-token vocabulary has just been initialised and predicts a uniform distribution. What is its cross-entropy loss per token?',
    options: ['$\\ln 100000 \\approx 11.5$', '0', '1', '$100000$'],
    answer: 0,
    explain: 'The correct token gets probability $10^{-5}$, so the loss is $-\\ln 10^{-5} = 5\\ln 10 \\approx 11.51$ nats. Real training curves start near this value.',
  },
  {
    type: 'mcq',
    prompt: 'For a single example the logits are $(0, \\ln 3)$ and the correct class is 1. What is $\\partial L/\\partial z$ for cross-entropy loss?',
    options: ['$(0.25, -0.25)$', '$(-0.25, 0.25)$', '$(0.75, -0.75)$', '$(0, -1)$'],
    answer: 0,
    explain: 'Softmax gives $p = (1/4, 3/4)$. Subtract the target $(0, 1)$: $(0.25, -0.25)$. Gradient descent raises the correct logit by an amount proportional to how wrong the model was.',
  },
  {
    type: 'mcq',
    prompt: 'Backpropagation computes the gradient of the loss with respect to all $N$ parameters at a cost of…',
    options: [
      'About two forward passes’ worth of compute, regardless of $N$',
      'One forward pass per parameter',
      '$N^2$ operations',
      'It is free once the loss is computed',
    ],
    answer: 0,
    explain: 'Reverse-mode differentiation walks the graph once backwards; each layer needs two matrix products ($GW^{\\top}$ and $X^{\\top}G$), i.e. ≈2× the forward cost. Forward-mode would need a pass per parameter.',
  },
  {
    type: 'mcq',
    prompt: 'Gradients reaching the first layer of a deep plain (non-residual) network are vanishingly small. Which remedies help? Select all that apply.',
    options: ['Residual connections', 'Non-saturating activations such as SiLU instead of sigmoid', 'Careful initialisation and normalisation', 'Using a larger vocabulary'],
    answer: [0, 1, 2],
    explain: 'The gradient is a product of per-layer factors. Residuals add an identity path, ReLU-like activations keep local derivatives near 1, and initialisation/normalisation keep scales stable. Vocabulary size is irrelevant.',
  },
  {
    type: 'mcq',
    prompt: 'A run’s loss is fine for 20k steps, then spikes sharply and recovers slowly. Which is the **least** likely explanation?',
    options: ['The learning rate warmup was too short', 'A bad or unusual data batch', 'Growing attention logits / numerical instability', 'A learning rate that is too high for this stage of training'],
    answer: 0,
    explain: 'Warmup affects only the first few thousand steps. Mid-run spikes usually come from bad batches or instabilities, handled with clipping, lower $\\beta_2$, QK-norm, or rewinding and skipping data.',
  },
  {
    type: 'code',
    prompt: 'Complete one AdamW update for a single parameter array.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def adamw_step(p, g, m, v, t, lr=1e-3, b1=0.9, b2=0.95, eps=1e-8, wd=0.1):',
      '    m = b1 * m + (1 - b1) * g',
      {
        options: ['    v = b2 * v + (1 - b2) * g * g', '    v = b2 * v + (1 - b2) * g', '    v = b2 * v + g * g'],
        answer: 0,
        explain: 'The second moment is an exponential moving average of the **squared** gradient.',
      },
      '    m_hat = m / (1 - b1 ** t)',
      '    v_hat = v / (1 - b2 ** t)',
      {
        options: [
          '    p = p - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * p)',
          '    p = p - lr * (m_hat + wd * p) / (np.sqrt(v_hat) + eps)',
          '    p = p - lr * m_hat / v_hat',
        ],
        answer: 0,
        explain: 'AdamW applies weight decay outside the adaptive scaling. Putting it inside (option 2) is Adam + L2, which decays high-gradient weights less.',
      },
      '    return p, m, v',
    ],
    harness: `p, m, v = np.array([1.0, -2.0]), np.zeros(2), np.zeros(2)
p, m, v = adamw_step(p, np.array([0.5, -4.0]), m, v, t=1)
# first step: bias-corrected update is a sign step of size lr, plus decay
assert np.allclose(p, [1.0 - 1e-3 * (1 + 0.1), -2.0 - 1e-3 * (-1 - 0.2)], atol=1e-6), p
print('all tests passed', p)`,
  },
];

export default quiz;
