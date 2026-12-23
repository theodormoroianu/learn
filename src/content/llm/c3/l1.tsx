import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { AttentionRnnWidget } from '../../../widgets/llm/Attention';

export default function Lesson() {
  return (
    <>
      <p>
        The previous chapter ended with a promise: a network that reads the prefix <M>{'x_{<t}'}</M> and outputs a
        distribution over the next token. The hard part is hidden in the words “reads the prefix”. The prefix can be
        three tokens or three hundred thousand, and the token that decides the answer can sit anywhere in it. This lesson
        looks at how language models handled that before 2017 — recurrent networks — why that approach hits a wall, and
        how <strong>attention</strong> replaced it with one simple, parallel operation.
      </p>

      <h2>The problem: variable-length context</h2>
      <p>Consider predicting the last word of each of these:</p>
      <ul>
        <li>“The cat sat on the ___” — the useful context is two tokens back.</li>
        <li>
          “The <strong>keys</strong> to the old cabinet in the hallway <strong>___</strong> missing” — to choose “are”
          over “is”, the model must find the plural subject eight tokens back, skipping a distracting singular
          “cabinet”.
        </li>
        <li>
          A 40-page contract that defines “the Supplier” on page 2 and asks on page 39 who must pay the shipping costs —
          the answer is tens of thousands of tokens back.
        </li>
      </ul>
      <p>
        A neural network takes a fixed-size input, so we need some way to squeeze a variable-length prefix into what
        the final layer sees. Three historical answers:
      </p>
      <table>
        <thead>
          <tr>
            <th>approach</th>
            <th>how the prefix is summarised</th>
            <th>main limitation</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>n-gram / fixed window MLP (Bengio et al., 2003)</td>
            <td>only the last <M>n</M> tokens, concatenated</td>
            <td>anything older than <M>n</M> tokens is invisible; parameters grow with <M>n</M></td>
          </tr>
          <tr>
            <td>recurrent network (RNN, LSTM)</td>
            <td>a running state vector <M>{'h_t'}</M> updated once per token</td>
            <td>fixed-size bottleneck, sequential, fading memory</td>
          </tr>
          <tr>
            <td>attention (2014–2017)</td>
            <td>keep <em>every</em> token’s vector and look back at all of them, weighting by relevance</td>
            <td>cost grows with the square of the length (chapter 7 deals with that)</td>
          </tr>
        </tbody>
      </table>

      <h2>Recurrent networks</h2>
      <p>
        A recurrent neural network (RNN) keeps a hidden state <M>{'h_t \\in \\mathbb{R}^d'}</M> and updates it with the
        same weights at every step:
      </p>
      <MB>{'h_t = \\tanh\\!\\left(W_h\\, h_{t-1} + W_x\\, x_t + b\\right), \\qquad \\text{logits}_t = W_U\\, h_t'}</MB>
      <p>
        Here <M>{'x_t'}</M> is the embedding of token <M>t</M> (chapter 2), and <M>{'h_t'}</M> is supposed to summarise
        everything the model has read so far. It is an elegant idea: one small set of weights handles any length, and
        the state at step <M>t</M> depends on all earlier tokens.
      </p>
      <Code lang="python" title="An RNN language model, one step at a time">{`
        import torch

        d, V = 512, 50_000
        E   = torch.randn(V, d) * 0.02        # embeddings
        W_h = torch.randn(d, d) * 0.02
        W_x = torch.randn(d, d) * 0.02
        W_U = torch.randn(d, V) * 0.02        # unembedding

        def rnn_logits(tokens):
            h = torch.zeros(d)
            out = []
            for tok in tokens:                # <- a Python loop over time: step t needs h_{t-1}
                h = torch.tanh(W_h @ h + W_x @ E[tok])
                out.append(h @ W_U)
            return torch.stack(out)           # (T, V): one next-token distribution per position
      `}</Code>
      <p>That loop is where all three problems live.</p>

      <h3>Problem 1: a fixed-size bottleneck</h3>
      <p>
        Whatever the model will ever need from the prefix must fit into one vector of <M>d</M> numbers. With{' '}
        <M>{'d = 1{,}024'}</M> in 16-bit floats that is 2 KB — for a 100,000-token document of roughly 400 KB of text.
        The network has to decide, at the moment it reads each token, what to keep and what to overwrite, without knowing
        which details a later question will ask about. Compare reading a book once with no notes versus being allowed to
        flip back to any page.
      </p>

      <h3>Problem 2: fading memory and vanishing gradients</h3>
      <p>
        Information from token <M>{'t - d'}</M> reaches <M>{'h_t'}</M> only by passing through <M>d</M> applications of the
        update. By the chain rule (chapter 1), the gradient that tells the network how to use that old token is a product
        of <M>d</M> Jacobians:
      </p>
      <MB>{'\\frac{\\partial h_t}{\\partial h_{t-d}} = \\prod_{s=t-d+1}^{t} \\frac{\\partial h_s}{\\partial h_{s-1}} = \\prod_{s} \\operatorname{diag}\\!\\big(1 - h_s^2\\big)\\, W_h'}</MB>
      <p>
        If the typical “gain” of each factor is a little below 1, the product shrinks exponentially; a little above 1, it
        explodes. With a gain of 0.9, a token 100 steps back contributes <M>{'0.9^{100} \\approx 2.7 \\times 10^{-5}'}</M>{' '}
        of its signal. Even 0.99 leaves only <M>{'4 \\times 10^{-5}'}</M> after 1,000 steps. The network can’t learn
        long-range dependencies it can’t get a gradient for.
      </p>
      <AttentionRnnWidget />
      <Help title="LSTMs and GRUs: the partial fix">
        <p>
          The <strong>LSTM</strong> (Hochreiter &amp; Schmidhuber, 1997) adds a separate <em>cell state</em>{' '}
          <M>{'c_t'}</M> updated additively: <M>{'c_t = f_t \\odot c_{t-1} + i_t \\odot \\tilde c_t'}</M>, where the{' '}
          <strong>forget gate</strong> <M>{'f_t \\in (0,1)^d'}</M> and <strong>input gate</strong> <M>{'i_t'}</M> are
          computed from the current input. When the forget gate sits near 1, the gradient flows back almost undamped — a
          “highway” through time. GRUs (2014) are a slimmer variant of the same idea.
        </p>
        <p>
          This made LSTMs the workhorse of NLP from roughly 2014 to 2018 (machine translation, speech recognition, the
          first neural language models that wrote convincing sentences). But gating only slows the fade; it does not fix
          the fixed-size bottleneck or the sequential loop.
        </p>
        <p>
          Keep the forget gate in mind: “gated” linear recurrences with exactly this kind of decay are back in 2025–2026
          models — the <em>Gated DeltaProduct</em> layers in the Mistral 5 notes are a descendant (chapter 7).
        </p>
      </Help>

      <h3>Problem 3: it can’t be parallelised over time</h3>
      <p>
        Step <M>t</M> needs <M>{'h_{t-1}'}</M>, so training on a 4,096-token sequence requires 4,096 dependent steps, each a
        small matrix-vector product. GPUs are fast because they run thousands of multiply-adds <em>at once</em> on large
        matrices; a long chain of tiny dependent operations leaves most of the chip idle. This mattered more than anything
        else: scaling (chapter 5) is about pushing as many tokens as possible through the hardware, and RNNs could not use
        modern hardware efficiently.
      </p>
      <Callout kind="info" title="What we actually want">
        Every position should be able to look <strong>directly</strong> at every earlier position (path length 1, no
        fading), <strong>choose</strong> what to read based on content (not on distance), and all positions should be
        computed <strong>in parallel</strong>. Attention delivers all three.
      </Callout>

      <h2>The attention idea (Bahdanau et al., 2014)</h2>
      <p>
        Attention first appeared in machine translation. The standard 2014 design was an <em>encoder</em> RNN that read
        the French sentence into a single vector, and a <em>decoder</em> RNN that produced the English sentence from it.
        Translation quality collapsed on long sentences — the whole sentence had to fit through one vector.
      </p>
      <p>
        Bahdanau, Cho and Bengio’s fix: <strong>keep all the encoder states</strong> <M>{'h_1, \\dots, h_n'}</M>, and at
        each output step let the decoder build a fresh summary tailored to what it needs right now:
      </p>
      <ol>
        <li>
          <strong>Score</strong> every source position against the decoder’s current state <M>s</M>:{' '}
          <M>{'e_j = \\text{score}(s, h_j)'}</M>.
        </li>
        <li>
          <strong>Normalise</strong> the scores with a softmax (chapter 1): <M>{'a_j = e^{e_j} / \\sum_k e^{e_k}'}</M>.
          The weights are positive and sum to 1.
        </li>
        <li>
          <strong>Mix</strong>: the context vector is the weighted average <M>{'c = \\sum_j a_j h_j'}</M>.
        </li>
      </ol>
      <p>
        When producing “cat”, the weights concentrate on “chat”; when producing “sat”, on “assis”. Nothing had to survive a
        long recurrent chain: the decoder reads the relevant source vector directly. And because every step is
        differentiable (a softmax and a weighted sum), the network <em>learns</em> where to look by ordinary gradient
        descent, with no supervision about alignments.
      </p>

      <h3>Worked example</h3>
      <p>
        Three stored vectors and a query state <M>{'s = (0.5,\\ 2)'}</M>, using the simplest score, the dot product
        (Luong et al., 2015; Bahdanau used a small MLP instead):
      </p>
      <table>
        <thead>
          <tr>
            <th>j</th>
            <th>
              <M>{'h_j'}</M>
            </th>
            <th>
              score <M>{'s \\cdot h_j'}</M>
            </th>
            <th>
              <M>{'e^{\\text{score}}'}</M>
            </th>
            <th>
              weight <M>{'a_j'}</M>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>1</td>
            <td>(1, 0)</td>
            <td>0.5</td>
            <td>1.65</td>
            <td>0.078</td>
          </tr>
          <tr>
            <td>2</td>
            <td>(0, 1)</td>
            <td>2.0</td>
            <td>7.39</td>
            <td>0.348</td>
          </tr>
          <tr>
            <td>3</td>
            <td>(1, 1)</td>
            <td>2.5</td>
            <td>12.18</td>
            <td>0.574</td>
          </tr>
          <tr>
            <td colSpan={3}>sum</td>
            <td>21.22</td>
            <td>1.000</td>
          </tr>
        </tbody>
      </table>
      <p>
        Context: <M>{'c = 0.078\\,(1,0) + 0.348\\,(0,1) + 0.574\\,(1,1) = (0.652,\\ 0.922)'}</M>. Position 1 is three
        positions “away” in the list but that plays no role at all — only how well its vector matches the query does.
      </p>
      <Help title="Why a softmax and not just “pick the best match”?">
        <p>
          A hard choice (argmax) has zero gradient almost everywhere: nudging the scores slightly doesn’t change which
          item is picked, so the network gets no signal about how to improve its scoring. A softmax is a smooth
          approximation of argmax. Every weight responds a little to every score, so gradients flow to the query, to all
          the stored vectors, and to whatever produced them.
        </p>
        <p>
          The softmax can still become nearly hard when one score dominates by a few units, so the network can learn
          crisp lookups where they help (“copy this name”) and broad averages where they help (“what is the general topic
          here?”). The next lesson shows how the score scale controls this.
        </p>
      </Help>

      <h2>“Attention is all you need” (2017)</h2>
      <p>
        For three years attention was an add-on to RNNs. Vaswani et al. then asked: if every position can look at every
        other position directly, why keep the recurrence at all? The <strong>Transformer</strong> drops it entirely. In{' '}
        <strong>self-attention</strong>, the sequence attends to <em>itself</em>: every token produces a query, and all
        tokens are candidates to be read. One layer turns <M>n</M> input vectors into <M>n</M> output vectors, each a
        context-aware mixture of the inputs; stacking dozens of such layers (with feed-forward layers in between, chapter
        4) builds up increasingly abstract representations.
      </p>
      <table>
        <thead>
          <tr>
            <th>per layer, sequence length n, width d</th>
            <th>RNN</th>
            <th>self-attention</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>longest path between two tokens</td>
            <td>
              <M>{'O(n)'}</M> steps
            </td>
            <td>
              <M>{'O(1)'}</M>: one hop
            </td>
          </tr>
          <tr>
            <td>sequential operations (training)</td>
            <td>
              <M>{'O(n)'}</M>
            </td>
            <td>
              <M>{'O(1)'}</M>: all positions at once
            </td>
          </tr>
          <tr>
            <td>compute</td>
            <td>
              <M>{'O(n\\,d^2)'}</M>
            </td>
            <td>
              <M>{'O(n^2 d + n\\,d^2)'}</M>
            </td>
          </tr>
          <tr>
            <td>memory carried while generating</td>
            <td>
              one state, <M>{'O(d)'}</M>, constant
            </td>
            <td>
              all past keys/values, <M>{'O(n\\,d)'}</M>, growing
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        Attention wins decisively on the first two rows, which is what made it possible to train on trillions of tokens.
        It loses on the last two: the <M>{'n^2'}</M> score matrix and a memory that grows with every token. At{' '}
        <M>{'n = 128{,}000'}</M> there are <M>{'1.6 \\times 10^{10}'}</M> query–key pairs per head per layer. Much of
        modern LLM engineering — the KV cache (chapter 6), FlashAttention, sparse and linear attention (chapter 7) — is
        about paying less for those two rows.
      </p>
      <Callout kind="tip" title="Full circle: recurrence is back">
        The Mistral 5 notes describe <em>hybrid attention</em>: some layers use sparse attention (each query reads only
        2,048 selected positions), others use <em>Gated DeltaProduct</em> linear attention — a layer with a fixed-size
        state updated token by token, i.e. a carefully designed RNN that can still be trained in parallel. Modern models
        mix the two ideas from this lesson: exact lookup where precision matters, a compressed running memory where it is
        cheap. You’ll have everything needed to understand that by the end of chapter 7.
      </Callout>

      <h2>Try it: a fading chain versus one direct hop</h2>
      <p>
        The cell below runs a random tanh RNN for 100 steps and tracks the norm of the Jacobian{' '}
        <M>{'\\partial h_t / \\partial h_0'}</M> — how much the state still depends on where it started. Then it does the
        attention version: 1,000 stored key vectors, and a query built to match position 3.
      </p>
      <PyRunner
        code={`
          import numpy as np
          rng = np.random.default_rng(0)
          d = 32
          W = rng.normal(0, 1 / np.sqrt(d), (d, d))   # random recurrent matrix, typical gain ≈ 1

          print("RNN: norm of dh_t/dh_0 (how much h_t still 'remembers' h_0)")
          for gain in [0.5, 1.0, 2.0]:
              h, J, row = np.zeros(d), np.eye(d), []
              for t in range(1, 101):
                  h = np.tanh(gain * W @ h + rng.normal(0, 1, d))    # x_t = random input
                  J = np.diag(1 - h**2) @ (gain * W) @ J              # chain rule, one more factor
                  if t in (1, 10, 50, 100):
                      row.append(f"t={t}: {np.linalg.norm(J, 2):.1e}")
              print(f"  gain {gain}:", "   ".join(row))

          print()
          print("Attention: find position 3 among 1,000 stored tokens")
          n = 1000
          keys = rng.normal(size=(n, d))
          q = 3.0 * keys[3]                        # a query that 'asks for' token 3's content
          scores = keys @ q / np.sqrt(d)
          w = np.exp(scores - scores.max())
          w /= w.sum()
          print(f"  most attended position: {w.argmax()}, weight {w[3]:.4f}")
          print(f"  path length: 1 step, whatever the distance")
        `}
      />
      <p>
        With gains 0.5 and 1.0 the dependence shrinks by many orders of magnitude within tens of steps — the tanh
        derivatives <M>{'1 - h^2 < 1'}</M> eat into every factor. With gain 2.0 it does not vanish; it stays large or
        grows. That is the opposite failure: the network is in a chaotic regime where tiny changes far back swing the
        state wildly, so gradients are huge and noisy (the “exploding” side). There is only a narrow band in between,
        and it doesn’t stay put during training. Attention retrieves position 3 out of 1,000 with essentially all of its weight. Change{' '}
        <code>keys[3]</code> to <code>keys[997]</code>: the result is just as sharp, because distance never enters the
        computation.
      </p>
      <Help title="So is attention position-blind?">
        <p>
          Yes — and that is a problem we must fix. The dot product between a query and a key only sees their contents, so
          plain self-attention treats the input as a <em>set</em>: shuffle the tokens and each output is the same, just
          shuffled. “Dog bites man” and “man bites dog” would look identical. Transformers therefore inject position
          information into the vectors, today mostly with rotary embeddings (RoPE), which rotate queries and keys by an
          angle proportional to their position so the dot product depends on relative distance. That is chapter 4.
        </p>
      </Help>

      <h2>Summary</h2>
      <ul>
        <li>An RNN squeezes the whole prefix into one fixed-size state, updated sequentially.</li>
        <li>
          Gradients through <M>d</M> steps are products of <M>d</M> Jacobians, so long-range signals vanish or explode;
          gating (LSTM) helps but doesn’t remove the bottleneck.
        </li>
        <li>The sequential loop wastes parallel hardware, which blocked scaling.</li>
        <li>
          Attention keeps every position’s vector, scores them against a query, softmaxes the scores and takes a
          weighted average: path length 1, content-based, fully parallel.
        </li>
        <li>
          The price is <M>{'O(n^2)'}</M> compute and a memory that grows with the context — the motivation for the
          efficient and hybrid attention of chapter 7.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A simple RNN multiplies a token’s influence by roughly 0.9 per step. About how much of it survives 50 steps later?',
    options: ['≈ 0.5% ($0.9^{50} \\approx 0.005$)', '≈ 45% ($0.9 \\times 50$)', '≈ 10%', 'All of it, the weights are shared'],
    answer: 0,
    explain:
      'The factor compounds: $0.9^{50} = e^{50 \\ln 0.9} \\approx e^{-5.3} \\approx 0.005$. Exponential decay with distance is the vanishing-gradient problem.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** reasons why RNN language models were replaced by attention-based models.',
    options: [
      'The whole prefix must fit in one fixed-size state vector',
      'Training requires a sequential loop over time, which uses GPUs poorly',
      'Gradients to distant tokens vanish or explode',
      'RNNs cannot process sequences of variable length',
    ],
    answer: [0, 1, 2],
    explain:
      'RNNs handle any length — that was their appeal — but they compress it into a fixed-size state, can’t be parallelised over time, and struggle to learn long-range dependencies.',
  },
  {
    type: 'mcq',
    prompt: 'Attention scores for three positions are $(0, 0, \\ln 2)$. What are the attention weights?',
    options: ['$(0.25, 0.25, 0.5)$', '$(0, 0, 1)$', '$(1/3, 1/3, 1/3)$', '$(0, 0, 0.69)$'],
    answer: 0,
    explain: 'Softmax: $e^0 = 1, 1, e^{\\ln 2} = 2$, total 4, so the weights are $1/4, 1/4, 2/4$.',
  },
  {
    type: 'mcq',
    prompt: 'What is the main *cost* of self-attention compared with an RNN?',
    options: [
      'Compute grows with $n^2$ and the memory of past tokens grows with $n$ instead of staying constant',
      'It cannot be trained with gradient descent because it uses a softmax',
      'Distant tokens have a longer path to the output',
      'It needs a separate weight matrix for every position',
    ],
    answer: 0,
    explain:
      'Every query is compared with every key ($n^2$ scores), and generation must keep all past keys and values. Path length is 1 and the weights are shared across positions.',
  },
];
