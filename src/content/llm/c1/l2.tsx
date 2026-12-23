import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { FoundationsActivationsWidget, FoundationsReluFitWidget } from '../../../widgets/llm/FoundationsActivations';

export default function Lesson() {
  return (
    <>
      <p>
        A neural network is a function with millions or billions of adjustable numbers, built by stacking a very simple
        unit many times. This lesson builds that unit — the neuron — then the layer, then the multi-layer network, and
        explains the one ingredient that makes stacking worthwhile: a <strong>non-linear activation</strong>. By the end
        you will be able to read the feed-forward block of a modern LLM (a “SwiGLU MLP”) and count its parameters.
      </p>

      <h2>One neuron</h2>
      <p>
        A neuron takes an input vector <M>{'x \\in \\mathbb{R}^{n}'}</M>, computes a weighted sum plus a bias, and passes
        the result through an activation function <M>{'\\phi'}</M>:
      </p>
      <MB>{'y = \\phi\\Big(\\sum_{i=1}^{n} w_i x_i + b\\Big) = \\phi(w \\cdot x + b)'}</MB>
      <p>
        That is a dot product from the previous lesson — a similarity between the input and a learned “template”{' '}
        <M>w</M> — shifted by <M>b</M> and squashed or clipped by <M>{'\\phi'}</M>. With <M>{'\\phi = \\mathrm{ReLU}'}</M>{' '}
        (<M>{'\\max(0, \\cdot)'}</M>) the neuron is a <strong>feature detector</strong>: it outputs zero unless the input
        matches its template strongly enough to overcome the bias, and then responds in proportion to how strongly.
      </p>
      <p>
        Worked example: <M>{'w = (0.5, -1, 2)'}</M>, <M>{'b = -1'}</M>, <M>{'x = (2, 1, 1)'}</M>. The pre-activation is{' '}
        <M>{'1 - 1 + 2 - 1 = 1'}</M>, so <M>{'\\mathrm{ReLU}(1) = 1'}</M>. With <M>{'x = (0, 1, 0)'}</M> the
        pre-activation is <M>{'-2'}</M> and the neuron stays silent.
        <Help title="The biological analogy (and its limits)">
          <p>
            The name comes from a 1940s–50s cartoon of a brain cell: inputs arrive at synapses with different strengths
            (weights), the cell sums them, and fires if the total exceeds a threshold (the bias). Rosenblatt’s 1958
            perceptron used exactly this with a step function.
          </p>
          <p>
            Modern networks have drifted far from biology — real neurons spike, have complex dendrites and don’t learn by
            backpropagation. Treat “neuron” as a name for “one output coordinate of a linear layer plus activation”, no
            more.
          </p>
        </Help>
      </p>

      <h2>A layer: many neurons in parallel</h2>
      <p>
        Put <M>m</M> neurons side by side, each with its own weight vector, and stack those vectors as the rows of a
        matrix <M>{'W \\in \\mathbb{R}^{m\\times n}'}</M>. The whole layer is one matrix–vector product, a bias vector and
        an element-wise activation:
      </p>
      <MB>{'h = \\phi(Wx + b), \\qquad W \\in \\mathbb{R}^{m\\times n},\\; b \\in \\mathbb{R}^{m}'}</MB>
      <p>
        This layer has <M>{'mn + m'}</M> parameters. The part without <M>{'\\phi'}</M> — <M>{'Wx + b'}</M> — is called a{' '}
        <strong>linear</strong> (or dense, or fully-connected) layer; in PyTorch it is <code>nn.Linear(n, m)</code>.
        Many modern LLMs drop the bias entirely (<code>bias=False</code>): with billions of weights, biases add almost
        nothing and complicate some tricks such as tensor-parallel sharding.
      </p>

      <h2>Why the non-linearity is essential</h2>
      <p>
        Stack two linear layers without an activation: <M>{'W_2(W_1x + b_1) + b_2 = (W_2W_1)x + (W_2b_1 + b_2)'}</M>. That
        is just <em>another</em> linear layer, with matrix <M>{'W_2W_1'}</M>. A hundred linear layers in a row still
        collapse into one, and a linear function can only draw flat planes: it cannot even compute XOR.
      </p>
      <p>
        Insert a non-linear <M>{'\\phi'}</M> between them and the collapse no longer happens. Each layer can now bend
        the space, and composition of bends can represent extremely complicated functions. The classic proof is XOR:
      </p>
      <table>
        <thead>
          <tr>
            <th>
              <M>{'x_1, x_2'}</M>
            </th>
            <th>
              <M>{'h_1 = \\mathrm{ReLU}(x_1 + x_2)'}</M>
            </th>
            <th>
              <M>{'h_2 = \\mathrm{ReLU}(x_1 + x_2 - 1)'}</M>
            </th>
            <th>
              <M>{'y = h_1 - 2h_2'}</M>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>0, 0</td>
            <td>0</td>
            <td>0</td>
            <td>0</td>
          </tr>
          <tr>
            <td>0, 1</td>
            <td>1</td>
            <td>0</td>
            <td>1</td>
          </tr>
          <tr>
            <td>1, 0</td>
            <td>1</td>
            <td>0</td>
            <td>1</td>
          </tr>
          <tr>
            <td>1, 1</td>
            <td>2</td>
            <td>1</td>
            <td>0</td>
          </tr>
        </tbody>
      </table>
      <p>
        Two hidden ReLU neurons and one linear output compute XOR exactly — something no purely linear model can do.
      </p>

      <h3>Universal approximation</h3>
      <p>
        The XOR trick generalises. Each ReLU unit <M>{'\\mathrm{ReLU}(x - t)'}</M> is a “hinge” that adds a kink at{' '}
        <M>t</M>; a weighted sum of hinges is a piecewise-linear curve, and with enough pieces a piecewise-linear curve
        can follow any continuous function as closely as you like. This is the <strong>universal approximation
        theorem</strong>: a single hidden layer, wide enough, can approximate any continuous function on a bounded
        region.
      </p>
      <FoundationsReluFitWidget />
      <Callout kind="warn" title="What the theorem does not say">
        It guarantees that good weights <em>exist</em>, not that training will find them, nor that the required width
        is reasonable — for many functions one hidden layer needs exponentially many units. In practice{' '}
        <strong>depth</strong> is far more efficient: each layer re-uses the features computed by the previous one, so
        complexity can grow multiplicatively with depth rather than additively with width. That is why LLMs have 30–100
        layers rather than one enormous one.
      </Callout>

      <h2>A tour of activation functions</h2>
      <p>
        Any non-linearity would break the linear collapse, but the choice matters for training. During backpropagation
        (next lesson) every gradient passing through a unit is multiplied by the activation’s derivative{' '}
        <M>{"\\phi'"}</M>. If <M>{"\\phi'"}</M> is near zero over large ranges, gradients die on their way through a deep
        stack. Compare the curves and their derivatives:
      </p>
      <FoundationsActivationsWidget />
      <table>
        <thead>
          <tr>
            <th>Activation</th>
            <th>Formula</th>
            <th>Where you see it</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>sigmoid</td>
            <td>
              <M>{'1/(1+e^{-x})'}</M>
            </td>
            <td>Gates (LSTM, GLU variants, gated attention), binary probabilities</td>
          </tr>
          <tr>
            <td>tanh</td>
            <td>
              <M>{'\\tanh x'}</M>
            </td>
            <td>Classic RNNs; logit soft-capping in some LLMs</td>
          </tr>
          <tr>
            <td>ReLU</td>
            <td>
              <M>{'\\max(0,x)'}</M>
            </td>
            <td>Most CNNs, the original 2017 Transformer</td>
          </tr>
          <tr>
            <td>GELU</td>
            <td>
              <M>{'x\\,\\Phi(x)'}</M>
            </td>
            <td>BERT, GPT-2/3, many encoders</td>
          </tr>
          <tr>
            <td>SiLU (Swish)</td>
            <td>
              <M>{'x\\,\\sigma(x)'}</M>
            </td>
            <td>Inside SwiGLU: Llama, Mistral, Qwen, DeepSeek and most 2024–2026 LLMs</td>
          </tr>
        </tbody>
      </table>
      <p>
        The trend is clear: from saturating squashers (sigmoid, tanh), whose gradients vanish on both sides, to
        ReLU-like functions that pass gradients through unchanged for positive inputs, to smooth versions of ReLU (GELU,
        SiLU) that avoid the hard corner at 0 and give negative inputs a small, non-zero gradient.
        <Help title="Dead ReLUs">
          <p>
            If a ReLU unit’s pre-activation becomes negative for every input — say a large update pushed its bias very
            negative — its output and its gradient are zero everywhere. No gradient means no update, so it never
            recovers: the unit is “dead”. With high learning rates a sizeable fraction of a ReLU network can die.
          </p>
          <p>
            GELU and SiLU have a small negative lobe and non-zero gradient for moderately negative inputs, which makes
            this failure much rarer. That, plus slightly better measured quality, is why they replaced ReLU in
            language models.
          </p>
        </Help>
      </p>

      <h2>Multi-layer perceptrons</h2>
      <p>
        A <strong>multi-layer perceptron</strong> (MLP) alternates linear layers and activations. A two-layer MLP — the
        shape used inside every transformer block — expands the input to a wider hidden dimension, applies the
        non-linearity, and projects back:
      </p>
      <MB>{'\\mathrm{MLP}(x) = W_2\\,\\phi(W_1 x), \\qquad W_1 \\in \\mathbb{R}^{d_{ff}\\times d},\\; W_2 \\in \\mathbb{R}^{d \\times d_{ff}}'}</MB>
      <p>
        The classic choice is <M>{'d_{ff} = 4d'}</M>. A useful mental model: each of the <M>{'d_{ff}'}</M> hidden units is
        a key–value memory. Row <M>i</M> of <M>{'W_1'}</M> is a <em>key</em> that detects a pattern in the input; when it
        fires, column <M>i</M> of <M>{'W_2'}</M> — a <em>value</em> — is added to the output, weighted by how strongly it
        fired. Interpretability research finds that many of these units really do respond to recognisable patterns and
        promote related next tokens.
      </p>

      <h3>The gated MLP: SwiGLU</h3>
      <p>
        Modern LLMs use a <strong>gated</strong> variant with three matrices instead of two. One projection (the{' '}
        <em>gate</em>) is passed through SiLU and multiplied element-wise with a second projection (the <em>up</em>{' '}
        projection), then a third matrix projects down:
      </p>
      <MB>{'\\mathrm{SwiGLU}(x) = W_{\\text{down}}\\big(\\operatorname{SiLU}(W_{\\text{gate}}\\,x) \\odot W_{\\text{up}}\\,x\\big)'}</MB>
      <p>
        The <M>{'\\odot'}</M> lets one linear projection modulate the other multiplicatively, which empirically gives
        better quality per parameter. To keep the parameter count comparable with a <M>{'4d'}</M> classic MLP, the hidden
        width is usually shrunk to about <M>{'\\tfrac{8}{3}d'}</M> (then rounded), but many recent models go wider.
      </p>
      <Code lang="python" title="SwiGLU feed-forward block in PyTorch">{`
        import torch, torch.nn as nn, torch.nn.functional as F

        class SwiGLU(nn.Module):
            def __init__(self, d_model: int, d_ff: int):
                super().__init__()
                self.gate = nn.Linear(d_model, d_ff, bias=False)
                self.up   = nn.Linear(d_model, d_ff, bias=False)
                self.down = nn.Linear(d_ff, d_model, bias=False)

            def forward(self, x):                  # x: (batch, tokens, d_model)
                return self.down(F.silu(self.gate(x)) * self.up(x))
      `}</Code>

      <h3>Counting parameters: a worked example</h3>
      <p>
        Take Llama 3 8B’s published shape: <M>{'d = 4096'}</M>, <M>{'d_{ff} = 14336'}</M>, 32 layers, no biases. One
        SwiGLU block has three matrices of <M>{'4096 \\times 14336'}</M>:
      </p>
      <MB>{'3 \\times 4096 \\times 14336 = 176{,}160{,}768 \\approx 176\\text{M per layer}'}</MB>
      <p>
        Times 32 layers is about <strong>5.6 B</strong> parameters — roughly 70% of the whole 8 B model. Feed-forward
        blocks are where most of a dense LLM’s parameters (and FLOPs) live. That is precisely why{' '}
        <strong>mixture-of-experts</strong> (chapter 8) targets them: replace one big MLP by hundreds of small “expert”
        MLPs and run only a few per token. When the Mistral 5 notes talk about 512 routed experts with top-10 routing,
        every one of those experts is a small gated MLP like the one above.
      </p>

      <h2>A forward pass you can run</h2>
      <p>
        The cell builds a tiny MLP in NumPy, checks the XOR network from above, and demonstrates the linear-collapse
        argument numerically.
      </p>
      <PyRunner
        code={`
          import numpy as np

          relu = lambda z: np.maximum(0, z)
          silu = lambda z: z / (1 + np.exp(-z))

          # --- the hand-built XOR network ---
          W1 = np.array([[1., 1.], [1., 1.]]); b1 = np.array([0., -1.])
          w2 = np.array([1., -2.])
          X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
          print("XOR:", relu(X @ W1.T + b1) @ w2)

          # --- two linear layers without activation collapse into one ---
          rng = np.random.default_rng(0)
          A, B = rng.normal(size=(16, 8)), rng.normal(size=(4, 16))
          x = rng.normal(size=8)
          print("collapse holds:", np.allclose(B @ (A @ x), (B @ A) @ x))
          print("with ReLU:     ", np.allclose(B @ relu(A @ x), (B @ A) @ x))

          # --- a SwiGLU block, d=8, d_ff=24 ---
          d, d_ff = 8, 24
          Wg, Wu = rng.normal(size=(2, d_ff, d)) / np.sqrt(d)
          Wd = rng.normal(size=(d, d_ff)) / np.sqrt(d_ff)
          tokens = rng.normal(size=(5, d))                     # 5 tokens
          out = (silu(tokens @ Wg.T) * (tokens @ Wu.T)) @ Wd.T
          print("SwiGLU out shape:", out.shape, " params:", Wg.size + Wu.size + Wd.size)
        `}
      />

      <h2>Depth, width and initialisation</h2>
      <p>
        Before training, weights are set randomly — but the scale matters. If each layer multiplies the typical size
        of its input by 1.1, after 80 layers the signal has grown by <M>{'1.1^{80} \\approx 2000'}</M>; by 0.9, it has
        shrunk to <M>{'0.9^{80} \\approx 0.0002'}</M>. Either way the network is untrainable. The fix is to draw weights
        with standard deviation around <M>{'1/\\sqrt{n_{\\text{in}}}'}</M>, so that each output — a sum of{' '}
        <M>{'n_{\\text{in}}'}</M> terms — keeps roughly unit variance (the <M>{'\\sqrt{d}'}</M> fact from lesson 1, in
        reverse).
        <Help title="Xavier and He initialisation">
          <p>
            A pre-activation <M>{'z = \\sum_{i=1}^{n} w_i x_i'}</M> with independent zero-mean terms has variance{' '}
            <M>{'n\\,\\mathrm{Var}(w)\\,\\mathbb{E}[x^2]'}</M>. Choosing <M>{'\\mathrm{Var}(w) = 1/n'}</M> keeps it at the
            input’s scale (Xavier/Glorot, for tanh-like units).
          </p>
          <p>
            ReLU zeroes half its inputs, halving the second moment, so He initialisation uses{' '}
            <M>{'\\mathrm{Var}(w) = 2/n'}</M> to compensate. LLMs typically use a small fixed standard deviation such as
            0.02, often scaled down further for the layers that write into the residual stream, plus normalisation
            layers (chapter 4) that re-standardise activations so the scale cannot drift.
          </p>
        </Help>
      </p>
      <p>
        Two more ingredients make very deep networks trainable, and you will meet both inside the transformer block:{' '}
        <strong>residual connections</strong> (<M>{'x + f(x)'}</M>, so each layer only adds a correction and the identity
        path carries signal and gradient straight through) and <strong>normalisation</strong> (RMSNorm). For now, the key
        picture is: a deep network is a long pipeline of “linear map, then bend”, and its billions of parameters are
        the entries of the linear maps.
      </p>
      <Callout kind="tip" title="Vocabulary you now have">
        <strong>neuron</strong> (one output coordinate), <strong>linear/dense layer</strong> (<M>{'Wx+b'}</M>),{' '}
        <strong>activation</strong> (<M>{'\\phi'}</M>), <strong>hidden size</strong> (width of an intermediate vector),{' '}
        <strong>MLP / FFN</strong> (expand–activate–project), <strong>gated MLP / SwiGLU</strong> (two up projections,
        one gated by SiLU), <strong>parameters</strong> (all weights and biases).
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A network has 10 linear layers stacked with **no** activation functions between them. What can it represent?',
    options: ['Only linear (affine) functions — the same as a single layer', 'Any continuous function', 'Any polynomial of degree 10', 'Only the identity function'],
    answer: 0,
    explain: 'A composition of affine maps is affine: $W_2(W_1x+b_1)+b_2 = (W_2W_1)x + (W_2b_1+b_2)$. Without non-linearities depth adds nothing.',
  },
  {
    type: 'mcq',
    prompt: '`nn.Linear(4096, 1024)` with a bias. How many parameters does it have?',
    options: ['4,195,328', '4,194,304', '5,120', '4,096'],
    answer: 0,
    explain: 'The weight matrix is $1024 \\times 4096 = 4{,}194{,}304$ entries, plus 1,024 biases (one per output neuron) = 4,195,328.',
  },
  {
    type: 'mcq',
    prompt: 'Why did smooth ReLU-like activations (GELU, SiLU) replace sigmoid and tanh as hidden activations?',
    options: [
      'Their derivative stays near 1 for positive inputs, so gradients do not vanish through many layers',
      'They are bounded, which keeps activations small',
      'They are linear, which makes training convex',
      'They are cheaper to compute than a matrix product',
    ],
    answer: 0,
    explain: 'Sigmoid and tanh saturate: their derivatives are tiny for large |x| (sigmoid’s is at most 0.25), and gradients shrink multiplicatively through a deep stack. ReLU-like functions pass gradient through for positive inputs.',
  },
  {
    type: 'mcq',
    prompt: 'A SwiGLU block has $d = 2048$ and $d_{ff} = 8192$, no biases. How many parameters does it have?',
    options: ['$3 \\cdot 2048 \\cdot 8192 \\approx 50.3$M', '$2 \\cdot 2048 \\cdot 8192 \\approx 33.6$M', '$2048 \\cdot 8192 \\approx 16.8$M', '$2048^2 \\approx 4.2$M'],
    answer: 0,
    explain: 'Three matrices of $2048\\times8192$: gate, up and down. That third matrix is why gated MLPs use a smaller $d_{ff}$ (≈ 8/3·d) than the classic 4·d when matching parameter counts.',
  },
];
