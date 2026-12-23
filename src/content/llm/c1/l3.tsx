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
        A freshly initialised network computes garbage. Training turns it into something useful by repeating one loop
        billions of times: run the network on some data, measure how wrong it was with a single number — the{' '}
        <strong>loss</strong> — and nudge every weight slightly in the direction that would have made the loss smaller.
        The hard part is finding that direction for billions of weights at once. <strong>Backpropagation</strong> does it
        at the cost of roughly two extra forward passes, and it is nothing more than the chain rule applied carefully.
      </p>

      <h2>Loss functions: one number that says “how wrong”</h2>
      <p>
        A loss <M>{'L(\\theta)'}</M> maps the parameters <M>{'\\theta'}</M> (all weights, flattened into one long vector)
        to a single non-negative number, averaged over training examples. Two losses cover almost everything:
      </p>
      <table>
        <thead>
          <tr>
            <th>Task</th>
            <th>Loss</th>
            <th>Formula (one example)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Predict a number</td>
            <td>Mean squared error</td>
            <td>
              <M>{'(\\hat y - y)^2'}</M>
            </td>
          </tr>
          <tr>
            <td>Predict a category (e.g. the next token)</td>
            <td>Cross-entropy</td>
            <td>
              <M>{'-\\log p_\\theta(y)'}</M>
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        Cross-entropy is the loss of every LLM. The model outputs a probability distribution over the vocabulary
        (softmax of logits); the loss is minus the log of the probability it assigned to the token that actually came
        next. Some reference points worth memorising:
      </p>
      <table>
        <thead>
          <tr>
            <th>Probability of the correct token</th>
            <th>Loss (nats)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>1.0 (certain and right)</td>
            <td>0</td>
          </tr>
          <tr>
            <td>0.5</td>
            <td>0.69</td>
          </tr>
          <tr>
            <td>0.1</td>
            <td>2.30</td>
          </tr>
          <tr>
            <td>1 / 131,072 (uniform guess over a 131k vocabulary)</td>
            <td>11.78</td>
          </tr>
          <tr>
            <td>0.0001 (confident and wrong)</td>
            <td>9.21</td>
          </tr>
        </tbody>
      </table>
      <p>
        So a fresh LLM starts at a loss of about <M>{'\\ln V'}</M> (≈ 11–12 for modern vocabularies), and a well-trained
        one ends around 1.5–2.5 nats per token on typical web text. Being confidently wrong is punished hard and without
        bound — that is what pushes the model to hedge when it is unsure.
        <Help title="Where cross-entropy comes from: maximum likelihood">
          <p>
            Training on a corpus means choosing <M>{'\\theta'}</M> to make the observed text as probable as possible.
            The probability of a whole dataset is a product of per-token probabilities; products of thousands of small
            numbers underflow and are awkward to differentiate, so we take the log, which turns the product into a sum,
            and negate it so we can <em>minimise</em>:
          </p>
          <MB>{'L(\\theta) = -\\frac{1}{N}\\sum_{t=1}^{N} \\log p_\\theta(y_t \\mid \\text{context}_t)'}</MB>
          <p>
            That is exactly the average cross-entropy. Minimising it is maximum-likelihood estimation, the same
            principle behind fitting a normal distribution by its sample mean. Chapter 2 connects it to perplexity:{' '}
            <M>{'e^{L}'}</M> is the effective number of tokens the model is choosing between.
          </p>
        </Help>
      </p>

      <h2>The gradient: which way is downhill?</h2>
      <p>
        Imagine the loss as a landscape over parameter space. The <strong>gradient</strong>{' '}
        <M>{'\\nabla_\\theta L'}</M> is the vector of partial derivatives <M>{'\\partial L / \\partial \\theta_i'}</M>:
        for each parameter, how fast the loss changes when you nudge that parameter alone. It points in the direction of
        steepest <em>ascent</em>, so we step the other way:
      </p>
      <MB>{'\\theta \\leftarrow \\theta - \\eta\\, \\nabla_\\theta L'}</MB>
      <p>
        <M>{'\\eta'}</M> is the <strong>learning rate</strong>. This is <strong>gradient descent</strong>. Worked example
        with one parameter: <M>{'L(w) = (3w - 6)^2'}</M>, minimum at <M>{'w = 2'}</M>. The derivative is{' '}
        <M>{"L'(w) = 2\\cdot3\\,(3w - 6) = 18w - 36"}</M>. Start at <M>{'w = 0'}</M> with <M>{'\\eta = 0.05'}</M>:
      </p>
      <table>
        <thead>
          <tr>
            <th>step</th>
            <th>w</th>
            <th>L(w)</th>
            <th>L′(w)</th>
            <th>update −η·L′</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>0</td>
            <td>0.000</td>
            <td>36.00</td>
            <td>−36.0</td>
            <td>+1.800</td>
          </tr>
          <tr>
            <td>1</td>
            <td>1.800</td>
            <td>0.36</td>
            <td>−3.6</td>
            <td>+0.180</td>
          </tr>
          <tr>
            <td>2</td>
            <td>1.980</td>
            <td>0.0036</td>
            <td>−0.36</td>
            <td>+0.018</td>
          </tr>
          <tr>
            <td>3</td>
            <td>1.998</td>
            <td>0.000036</td>
            <td>−0.036</td>
            <td>+0.0018</td>
          </tr>
        </tbody>
      </table>
      <p>
        Each step removes 90% of the remaining error. Try <M>{'\\eta = 0.12'}</M> in your head: the first step is{' '}
        <M>{'+4.32'}</M>, overshooting to 4.32, and the error then <em>grows</em> by a factor of 1.16 every step — the
        iteration diverges. Too large a learning rate makes training explode; too small makes it crawl. Lesson 4 is
        about handling this in billions of dimensions.
      </p>

      <h2>The chain rule on a computational graph</h2>
      <p>
        A network is a composition of simple functions. The chain rule says how derivatives of compositions work: if{' '}
        <M>{'y = f(u)'}</M> and <M>{'u = g(x)'}</M>, then{' '}
        <M>{'\\frac{dy}{dx} = \\frac{dy}{du}\\cdot\\frac{du}{dx}'}</M>. Local derivatives multiply along the path. Write the
        computation as a graph of elementary operations and you can compute the derivative of the output with respect to
        every input by walking the graph <em>backwards</em>, multiplying local derivatives as you go.
      </p>
      <h3>Worked example: one neuron, by hand</h3>
      <p>
        One input <M>{'x = 2'}</M>, weight <M>{'w = 0.5'}</M>, bias <M>{'b = -0.5'}</M>, ReLU, target <M>{'y = 2'}</M>,
        squared-error loss. Forward pass, recording every intermediate value:
      </p>
      <MB>{'z = wx + b = 0.5, \\quad a = \\mathrm{ReLU}(z) = 0.5, \\quad L = (a - y)^2 = 2.25'}</MB>
      <p>Backward pass, from the loss towards the parameters, one local derivative at a time:</p>
      <table>
        <thead>
          <tr>
            <th>Quantity</th>
            <th>Local rule</th>
            <th>Value</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <M>{'\\partial L/\\partial a'}</M>
            </td>
            <td>
              <M>{'2(a - y)'}</M>
            </td>
            <td>−3</td>
          </tr>
          <tr>
            <td>
              <M>{'\\partial L/\\partial z'}</M>
            </td>
            <td>
              <M>{'\\partial L/\\partial a \\cdot \\mathrm{ReLU}\'(z)'}</M>, with <M>{"\\mathrm{ReLU}'(0.5) = 1"}</M>
            </td>
            <td>−3</td>
          </tr>
          <tr>
            <td>
              <M>{'\\partial L/\\partial w'}</M>
            </td>
            <td>
              <M>{'\\partial L/\\partial z \\cdot x'}</M>
            </td>
            <td>−6</td>
          </tr>
          <tr>
            <td>
              <M>{'\\partial L/\\partial b'}</M>
            </td>
            <td>
              <M>{'\\partial L/\\partial z \\cdot 1'}</M>
            </td>
            <td>−3</td>
          </tr>
        </tbody>
      </table>
      <p>
        Both gradients are negative, so gradient descent increases <M>w</M> and <M>b</M> — which raises the output
        towards the target, as it should. With <M>{'\\eta = 0.05'}</M>: <M>{'w = 0.8'}</M>, <M>{'b = -0.35'}</M>, new
        output <M>{'1.25'}</M>, new loss <M>{'0.5625'}</M> — a 75% reduction in one step. Notice that{' '}
        <M>{'\\partial L/\\partial w'}</M> is “upstream gradient times input”: weights attached to large inputs get large
        gradients.
      </p>

      <h2>Backpropagation through a layer</h2>
      <p>
        For a linear layer <M>{'Y = XW'}</M> (batch of tokens as rows, <M>{'X \\in \\mathbb{R}^{B\\times n}'}</M>,{' '}
        <M>{'W \\in \\mathbb{R}^{n\\times m}'}</M>), suppose the layers above have already handed us{' '}
        <M>{'G = \\partial L / \\partial Y'}</M>, same shape as <M>Y</M>. The chain rule, organised into matrices, gives:
      </p>
      <MB>{'\\frac{\\partial L}{\\partial W} = X^{\\top} G \\quad (n\\times m), \\qquad \\frac{\\partial L}{\\partial X} = G\\, W^{\\top} \\quad (B\\times n)'}</MB>
      <p>
        The first is the gradient we use to update the weights; the second is passed down to the layer below, which
        repeats the process. Two facts follow immediately:
      </p>
      <ul>
        <li>
          <strong>Cost.</strong> The forward pass is one matrix product; the backward pass is two of the same size. So
          training costs about <strong>3×</strong> the forward FLOPs — the origin of the “<M>{'6N'}</M> FLOPs per
          training token” rule (<M>{'2N'}</M> forward + <M>{'4N'}</M> backward) used for compute budgets.
        </li>
        <li>
          <strong>Memory.</strong> Computing <M>{'X^\\top G'}</M> needs <M>X</M>, the layer’s input from the forward pass.
          Every intermediate activation must be kept until the backward pass reaches it. For long sequences and big
          batches these <strong>activations</strong> dominate training memory, which is why tricks like activation
          checkpointing (recompute instead of store) exist.
        </li>
      </ul>
      <Help title="Why reverse mode? Forward-mode vs reverse-mode differentiation">
        <p>
          You could also push derivatives <em>forwards</em>: for each parameter, propagate “how does every intermediate
          change if I wiggle this parameter?”. That costs one pass per parameter — billions of passes.
        </p>
        <p>
          Reverse mode propagates “how does the single loss change if I wiggle this intermediate?” backwards. Because
          there is just one output (the scalar loss), one backward pass yields the derivative with respect to{' '}
          <em>all</em> inputs and parameters at once. Backpropagation (Rumelhart, Hinton & Williams, 1986) is reverse-mode
          automatic differentiation applied to neural networks.
        </p>
      </Help>

      <h3>The gradient of softmax + cross-entropy</h3>
      <p>
        The most important gradient in this track has a beautifully simple form. With logits <M>z</M>, probabilities{' '}
        <M>{'p = \\operatorname{softmax}(z)'}</M> and correct class <M>y</M>, the loss <M>{'L = -\\log p_y'}</M> has
        gradient
      </p>
      <MB>{'\\frac{\\partial L}{\\partial z_i} = p_i - \\mathbb{1}[i = y]'}</MB>
      <p>
        Predicted probability minus target. The correct token’s logit is pushed up by <M>{'1 - p_y'}</M> (a lot if the
        model was wrong, barely at all if it was already confident), and every other logit is pushed down by its own
        probability. Example: logits <M>{'(2, 1, 0)'}</M>, <M>{'p = (0.665, 0.245, 0.090)'}</M>, correct class 1: gradient{' '}
        <M>{'(0.665, -0.755, 0.090)'}</M>. The entries always sum to zero — consistent with softmax ignoring a shared
        shift.
        <Help title="Deriving p − onehot(y)">
          <p>
            Write <M>{'L = -z_y + \\log\\sum_j e^{z_j}'}</M>. The derivative of the first term with respect to{' '}
            <M>{'z_i'}</M> is <M>{'-1'}</M> if <M>{'i = y'}</M> and 0 otherwise. The derivative of the log-sum-exp is{' '}
            <M>{'e^{z_i} / \\sum_j e^{z_j} = p_i'}</M>. Add them up.
          </p>
          <p>
            Frameworks fuse softmax and cross-entropy into one operation (<code>F.cross_entropy</code> takes raw
            logits) precisely to use this stable, cheap formula instead of differentiating through a separate softmax.
          </p>
        </Help>
      </p>

      <h2>Backprop from scratch, and checking it</h2>
      <p>
        The cell trains a two-layer MLP classifier on a toy problem with a hand-written backward pass, and verifies one
        gradient entry numerically with a finite difference — the standard way to test a backward implementation.
      </p>
      <PyRunner
        code={`
          import numpy as np
          rng = np.random.default_rng(0)

          # toy data: 3 classes arranged in rings, 2-D inputs
          N = 300
          r = rng.uniform(0, 3, N)
          ang = rng.uniform(0, 2 * np.pi, N)
          X = np.c_[r * np.cos(ang), r * np.sin(ang)]
          y = np.minimum(r.astype(int), 2)

          d_in, d_h, K = 2, 32, 3
          W1 = rng.normal(0, np.sqrt(2 / d_in), (d_in, d_h)); b1 = np.zeros(d_h)
          W2 = rng.normal(0, np.sqrt(1 / d_h), (d_h, K));     b2 = np.zeros(K)

          def forward_backward(W1, b1, W2, b2, need_grads=True):
              Z1 = X @ W1 + b1                 # (N, d_h)
              A1 = np.maximum(0, Z1)           # ReLU
              Z2 = A1 @ W2 + b2                # logits (N, K)
              Z2s = Z2 - Z2.max(1, keepdims=True)
              P = np.exp(Z2s); P /= P.sum(1, keepdims=True)
              loss = -np.log(P[np.arange(N), y]).mean()
              if not need_grads:
                  return loss
              G2 = P.copy(); G2[np.arange(N), y] -= 1; G2 /= N   # dL/dZ2 = (p - onehot)/N
              dW2 = A1.T @ G2;  db2 = G2.sum(0)
              G1 = (G2 @ W2.T) * (Z1 > 0)                         # back through ReLU
              dW1 = X.T @ G1;   db1 = G1.sum(0)
              return loss, (dW1, db1, dW2, db2)

          # gradient check on one weight
          loss, (dW1, *_ ) = forward_backward(W1, b1, W2, b2)
          eps = 1e-5
          Wp, Wm = W1.copy(), W1.copy(); Wp[0, 3] += eps; Wm[0, 3] -= eps
          numeric = (forward_backward(Wp, b1, W2, b2, False) - forward_backward(Wm, b1, W2, b2, False)) / (2 * eps)
          print(f"analytic {dW1[0, 3]:.6f}   numeric {numeric:.6f}")

          print(f"initial loss {loss:.3f}   (ln 3 = {np.log(3):.3f})")
          lr = 0.5
          for step in range(1, 1501):
              loss, (dW1, db1, dW2, db2) = forward_backward(W1, b1, W2, b2)
              W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2
              if step % 300 == 0:
                  print(f"step {step:4d}  loss {loss:.3f}")
        `}
      />
      <p>
        In real code you never write the backward pass yourself. PyTorch records every operation in the forward pass
        and runs the reverse walk when you call <code>.backward()</code>:
      </p>
      <Code lang="python" title="The same idea with autograd">{`
        import torch, torch.nn.functional as F

        w = torch.tensor(0.5, requires_grad=True)
        b = torch.tensor(-0.5, requires_grad=True)
        loss = (F.relu(w * 2.0 + b) - 2.0) ** 2   # the hand-worked neuron from above
        loss.backward()
        print(w.grad, b.grad)                     # tensor(-6.) tensor(-3.)

        # a training step for any model looks like this:
        # logits = model(tokens)                       # forward, graph recorded
        # loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))
        # loss.backward()                              # fills p.grad for every parameter
        # optimizer.step(); optimizer.zero_grad()
      `}</Code>

      <h2>Vanishing and exploding gradients</h2>
      <p>
        Backprop multiplies local derivatives along the path from the loss to each weight. In a deep network that path
        passes through many layers, and the gradient reaching layer 1 is roughly a product of one factor per layer. If
        the typical factor is 0.8, then after 50 layers the gradient has shrunk by <M>{'0.8^{50} \\approx 10^{-5}'}</M>{' '}
        (vanishing); at 1.2 it has grown by <M>{'1.2^{50} \\approx 9000'}</M> (exploding). Early layers either stop
        learning or receive wildly oversized updates.
      </p>
      <table>
        <thead>
          <tr>
            <th>Remedy</th>
            <th>How it helps</th>
            <th>Where in this track</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Non-saturating activations</td>
            <td>Local derivative ≈ 1 for active units</td>
            <td>Lesson 2</td>
          </tr>
          <tr>
            <td>Careful initialisation</td>
            <td>Keeps per-layer factors near 1 at the start</td>
            <td>Lesson 2</td>
          </tr>
          <tr>
            <td>Residual connections</td>
            <td>
              <M>{'\\partial(x + f(x))/\\partial x = I + \\partial f/\\partial x'}</M>: an identity path the gradient can
              always take
            </td>
            <td>Chapter 4</td>
          </tr>
          <tr>
            <td>Normalisation (RMSNorm)</td>
            <td>Re-scales activations so their size cannot drift layer to layer</td>
            <td>Chapter 4</td>
          </tr>
          <tr>
            <td>Gradient clipping</td>
            <td>Caps the global gradient norm (typically at 1.0) to survive rare spikes</td>
            <td>Lesson 4</td>
          </tr>
        </tbody>
      </table>
      <Callout kind="info" title="The recurrent-network connection">
        A recurrent network applies the same weights at every time step, so the gradient from token 1000 to token 1 is a
        product of 999 near-identical factors — vanishing or exploding is almost guaranteed. That is a key reason
        attention, which connects any two tokens in one hop, replaced RNNs (chapter 3). Linear-attention models such as
        DeltaNet (chapter 7) reintroduce a recurrence, and their designs are largely about keeping that product stable.
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A model assigns probability 0.25 to the correct next token. What is its cross-entropy loss for that token (natural log)?',
    options: ['≈ 1.39', '≈ 0.25', '≈ 0.60', '≈ 2.00'],
    answer: 0,
    explain: '$-\\ln 0.25 = \\ln 4 \\approx 1.386$ nats. (In bits it would be exactly 2.)',
  },
  {
    type: 'mcq',
    prompt: 'Logits $(1, 1, 1, 1)$, correct class 0. What is $\\partial L / \\partial z$ for cross-entropy loss?',
    options: ['$(-0.75, 0.25, 0.25, 0.25)$', '$(0.25, 0.25, 0.25, 0.25)$', '$(-1, 0, 0, 0)$', '$(0.75, -0.25, -0.25, -0.25)$'],
    answer: 0,
    explain: 'Softmax gives $p = (0.25, 0.25, 0.25, 0.25)$; subtract the one-hot target $(1,0,0,0)$. Gradient descent then raises logit 0 and lowers the others.',
  },
  {
    type: 'mcq',
    prompt: 'For a linear layer $Y = XW$ with upstream gradient $G = \\partial L / \\partial Y$, what is $\\partial L / \\partial W$?',
    options: ['$X^{\\top} G$', '$G W^{\\top}$', '$G X$', '$W^{\\top} G$'],
    answer: 0,
    explain: '$X^{\\top}G$ has shape $(n\\times B)(B\\times m) = (n\\times m)$, matching $W$. $GW^{\\top}$ is the gradient with respect to $X$, passed on to the layer below.',
  },
  {
    type: 'mcq',
    prompt: 'Why does a training step cost roughly 3× the FLOPs of a forward pass?',
    options: [
      'The backward pass computes two matrix products per layer (gradients for the inputs and for the weights) for each one in the forward pass',
      'The optimizer update needs two extra forward passes',
      'Cross-entropy is three times as expensive as softmax',
      'Gradients are stored in 3× higher precision',
    ],
    answer: 0,
    explain: 'Forward: $XW$. Backward: $GW^{\\top}$ and $X^{\\top}G$, each the same size. Hence $2N$ (forward) + $4N$ (backward) = $6N$ FLOPs per training token.',
  },
  {
    type: 'mcq',
    prompt: 'Why must activations from the forward pass be kept in memory during training?',
    options: [
      'The weight gradient of each layer, $X^{\\top}G$, needs that layer’s input $X$',
      'They are needed to compute the loss',
      'The optimizer stores them as momentum',
      'They are not needed; only weights are stored',
    ],
    answer: 0,
    explain: 'Every layer needs its saved input (and things like ReLU masks) to compute its backward pass. Activation checkpointing trades this memory for recomputation.',
  },
];
