import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { FoundationsSoftmaxWidget } from '../../../widgets/llm/FoundationsSoftmax';

export default function Lesson() {
  return (
    <>
      <p>
        Strip away the hype and a large language model is a very long chain of three operations: <strong>dot
        products</strong>, <strong>matrix multiplications</strong> and a handful of simple element-wise functions — one of
        which, <strong>softmax</strong>, turns raw scores into probabilities. Inside a model like Mistral or Llama, every
        token is a vector of a few thousand numbers, and more than 99% of the arithmetic is multiplying such vectors by
        big weight matrices. Get fluent with these three ideas and every later diagram in this track becomes readable.
      </p>

      <h2>Vectors: lists of numbers with geometry</h2>
      <p>
        A <strong>vector</strong> <M>{'x \\in \\mathbb{R}^d'}</M> is just <M>d</M> numbers. In an LLM the important
        vectors are <em>hidden states</em>: the model’s internal representation of a token, with{' '}
        <M>{'d = d_{\\text{model}}'}</M> typically between 2,048 and 8,192. You can’t picture 4,096 dimensions, but the
        geometry of 2 or 3 dimensions carries over surprisingly well: vectors have a <strong>length</strong> and point in
        a <strong>direction</strong>, and directions can encode meaning (“plural”, “French”, “negative sentiment”).
      </p>
      <p>
        The length (L2 <strong>norm</strong>) is <M>{'\\lVert x \\rVert = \\sqrt{\\sum_i x_i^2}'}</M>. The single most
        important operation on two vectors is the <strong>dot product</strong>:
      </p>
      <MB>{'a \\cdot b = \\sum_{i=1}^{d} a_i b_i = \\lVert a \\rVert \\, \\lVert b \\rVert \\cos\\theta'}</MB>
      <p>
        The left form is what the computer does (multiply pairwise, add up). The right form is what it <em>means</em>: the
        dot product is large and positive when the vectors point the same way, zero when they are perpendicular, and
        negative when they point in opposite directions. Dividing out the lengths gives the{' '}
        <strong>cosine similarity</strong> <M>{'\\cos\\theta'}</M>, a pure “same direction?” score between −1 and 1.
        <Help title="Why does Σ aᵢbᵢ equal |a||b|cos θ?">
          <p>
            Expand the squared length of the difference: <M>{'\\lVert a-b \\rVert^2 = \\lVert a\\rVert^2 + \\lVert b\\rVert^2 - 2\\,a\\cdot b'}</M>
            . The law of cosines from school geometry says the same side of the triangle has length{' '}
            <M>{'\\lVert a\\rVert^2 + \\lVert b\\rVert^2 - 2\\lVert a\\rVert\\lVert b\\rVert\\cos\\theta'}</M>. Compare
            the two and the identity drops out.
          </p>
          <p>
            Nothing in the argument depends on the number of dimensions: any two vectors span a plane, and inside that
            plane ordinary 2-D geometry applies. That is why “angle between two 4,096-dimensional hidden states” is a
            perfectly meaningful phrase.
          </p>
        </Help>
      </p>
      <h3>Worked example</h3>
      <p>
        Take <M>{'a = (1, 2, 2)'}</M> and <M>{'b = (2, 0, 1)'}</M>. Then <M>{'a \\cdot b = 1\\cdot2 + 2\\cdot0 + 2\\cdot1 = 4'}</M>
        , <M>{'\\lVert a\\rVert = \\sqrt{1+4+4} = 3'}</M>, <M>{'\\lVert b\\rVert = \\sqrt{5} \\approx 2.236'}</M>, so the
        cosine similarity is <M>{'4 / 6.708 \\approx 0.60'}</M> — an angle of about 53°. Somewhat aligned.
      </p>
      <Callout kind="tip" title="Where you will meet the dot product again">
        <ul>
          <li>
            <strong>Attention</strong> (chapter 3) scores how relevant token <M>j</M> is to token <M>i</M> with a dot
            product <M>{'q_i \\cdot k_j'}</M> between a “query” and a “key” vector.
          </li>
          <li>
            The <strong>output layer</strong> (chapter 2) scores every vocabulary entry by a dot product between the final
            hidden state and that token’s embedding.
          </li>
          <li>
            <strong>Retrieval</strong> (chapter 11) finds relevant documents by cosine similarity of embeddings.
          </li>
        </ul>
      </Callout>

      <h3>Dot products grow with dimension</h3>
      <p>
        One fact you will need later: if the entries of <M>a</M> and <M>b</M> are independent with mean 0 and variance 1,
        the dot product is a sum of <M>d</M> independent terms of variance 1, so it has variance <M>d</M> and a typical
        size of <M>{'\\sqrt{d}'}</M>. With <M>{'d = 128'}</M> (a common attention head size) random dot products are
        around <M>{'\\pm 11'}</M>; with <M>{'d = 4096'}</M>, around <M>{'\\pm 64'}</M>. Fed into an exponential, numbers
        that large are a problem — which is exactly why attention divides its scores by <M>{'\\sqrt{d}'}</M>.
        <Help title="High-dimensional vectors are almost always nearly perpendicular">
          <p>
            The cosine similarity of two random vectors is the dot product (size <M>{'\\sqrt d'}</M>) divided by the
            product of lengths (each about <M>{'\\sqrt d'}</M>), i.e. about <M>{'1/\\sqrt{d}'}</M>. In 4,096 dimensions
            two random directions have <M>{'|\\cos\\theta| \\approx 0.016'}</M>: practically orthogonal.
          </p>
          <p>
            This has a striking consequence: a <M>d</M>-dimensional space contains <em>far more</em> than <M>d</M>{' '}
            “almost orthogonal” directions. Models exploit this to store many more features than they have dimensions
            (called <strong>superposition</strong>), each feature a direction that barely interferes with the others.
          </p>
        </Help>
      </p>

      <h2>Matrices: many dot products at once</h2>
      <p>
        A matrix <M>{'W \\in \\mathbb{R}^{m \\times n}'}</M> is a grid of numbers, and multiplying it by a vector is just
        a stack of dot products: output entry <M>i</M> is row <M>i</M> of <M>W</M> dotted with the input. Geometrically,
        a matrix is a <strong>linear map</strong> — it rotates, stretches, squashes and projects vectors, mapping an{' '}
        <M>n</M>-dimensional space into an <M>m</M>-dimensional one. A neural-network “layer” is mostly this.
      </p>
      <p>
        The matrix product <M>{'C = AB'}</M> of an <M>{'m\\times k'}</M> and a <M>{'k\\times n'}</M> matrix is an{' '}
        <M>{'m\\times n'}</M> matrix with <M>{'C_{ij} = \\sum_{t} A_{it} B_{tj}'}</M>: row <M>i</M> of <M>A</M> dotted
        with column <M>j</M> of <M>B</M>. The inner dimensions must agree; they disappear in the result.
      </p>
      <MB>{'\\underbrace{\\begin{pmatrix}1 & 2 & 0\\\\ 0 & 1 & 3\\end{pmatrix}}_{2\\times3}\\underbrace{\\begin{pmatrix}1 & 0\\\\ 2 & 1\\\\ 0 & 4\\end{pmatrix}}_{3\\times2} = \\underbrace{\\begin{pmatrix}5 & 2\\\\ 2 & 13\\end{pmatrix}}_{2\\times2}'}</MB>
      <p>
        Check one entry: <M>{'C_{22} = 0\\cdot0 + 1\\cdot1 + 3\\cdot4 = 13'}</M>. Each output entry costs <M>k</M>{' '}
        multiplications and <M>k</M> additions, so the whole product costs about <M>{'2mkn'}</M> floating-point operations
        (<strong>FLOPs</strong>).
      </p>

      <h3>The shape discipline of a transformer</h3>
      <p>
        In practice we process many tokens at once. Stack the hidden states of a sequence of <M>T</M> tokens as the rows of
        a matrix <M>{'X \\in \\mathbb{R}^{T\\times d}'}</M>. One matrix product <M>{'XW'}</M> with{' '}
        <M>{'W \\in \\mathbb{R}^{d \\times d_{\\text{out}}}'}</M> transforms every token at once — the same weights applied
        to each row. Reading architecture notes is largely a matter of tracking these shapes:
      </p>
      <table>
        <thead>
          <tr>
            <th>Operation</th>
            <th>Shapes</th>
            <th>FLOPs</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>One token through a square layer</td>
            <td>
              <M>{'(1\\times d)(d\\times d)'}</M>
            </td>
            <td>
              <M>{'2d^2'}</M> ≈ 33.6 M for <M>{'d=4096'}</M>
            </td>
          </tr>
          <tr>
            <td>2,048 tokens through the same layer</td>
            <td>
              <M>{'(2048\\times d)(d\\times d)'}</M>
            </td>
            <td>≈ 68.7 G</td>
          </tr>
          <tr>
            <td>Feed-forward up-projection</td>
            <td>
              <M>{'(T\\times d)(d\\times 4d)'}</M>
            </td>
            <td>
              <M>{'8Td^2'}</M>
            </td>
          </tr>
          <tr>
            <td>Output scores over a 131,072-token vocabulary</td>
            <td>
              <M>{'(T\\times d)(d\\times 131072)'}</M>
            </td>
            <td>
              <M>{'2 \\cdot 131072 \\cdot d'}</M> per token
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        A rule of thumb follows directly: a weight matrix with <M>P</M> parameters costs <M>{'2P'}</M> FLOPs per token
        (one multiply and one add per weight). Summed over a whole model, that gives the famous “<M>{'2N'}</M> FLOPs per
        token for a forward pass” for a model with <M>N</M> parameters — you will use it for compute budgets in chapter 5
        and speed estimates in chapter 10.
        <Help title="Rows or columns? The nn.Linear convention">
          <p>
            Maths texts usually write column vectors and <M>{'y = Wx'}</M>. Code almost always stores a batch of tokens as
            rows and writes <M>{'Y = XW'}</M>. They are the same thing transposed.
          </p>
          <p>
            PyTorch’s <code>nn.Linear(d_in, d_out)</code> stores its weight as shape <code>(d_out, d_in)</code> and
            computes <code>x @ W.T + b</code>. So when a checkpoint lists a tensor of shape <code>[14336, 4096]</code>,
            that is a layer mapping 4,096-dimensional inputs to 14,336-dimensional outputs. Knowing this lets you read
            model sizes straight off a weight file.
          </p>
        </Help>
      </p>
      <Callout kind="info" title="Why GPUs love this">
        A matrix product does <M>{'2mkn'}</M> FLOPs but only touches <M>{'mk + kn + mn'}</M> numbers. For big square
        matrices the ratio of arithmetic to memory traffic grows with size, which is exactly what GPU tensor cores are
        built for. Keep this “arithmetic intensity” idea in mind: it explains why training is compute-bound while
        generating one token at a time is memory-bound (chapter 6).
      </Callout>

      <h3>Batches and broadcasting in NumPy</h3>
      <p>
        Real code adds a batch dimension (several sequences at once), and often a head dimension. NumPy’s <code>@</code>{' '}
        operator multiplies the last two axes and treats leading axes as a batch. Run the cell and check the shapes:
      </p>
      <PyRunner
        code={`
          import numpy as np
          rng = np.random.default_rng(0)

          B, T, d, d_ff = 2, 5, 8, 32          # batch, tokens, model width, hidden width
          X = rng.normal(size=(B, T, d))        # hidden states for 2 sequences of 5 tokens
          W = rng.normal(size=(d, d_ff)) / np.sqrt(d)

          H = X @ W                             # same W applied to every token of every sequence
          print("X", X.shape, "@ W", W.shape, "->", H.shape)

          # one entry is one dot product:
          print(np.isclose(H[1, 3, 7], X[1, 3] @ W[:, 7]))

          # FLOPs: 2 * (rows) * (inner) * (cols)
          print("FLOPs:", 2 * B * T * d * d_ff)

          # random dot products grow like sqrt(d)
          for dim in (16, 128, 4096):
              a, b = rng.normal(size=(2, 1000, dim))
              dots = (a * b).sum(-1)
              print(f"d={dim:5d}  std of a.b = {dots.std():6.1f}   sqrt(d) = {np.sqrt(dim):6.1f}")
        `}
      />

      <h2>Softmax: turning scores into probabilities</h2>
      <p>
        Matrix products produce unconstrained real numbers. But a language model must output a{' '}
        <strong>probability distribution</strong> over its vocabulary: non-negative numbers that sum to 1. The bridge is
        the softmax function. Given a vector of scores (called <strong>logits</strong>) <M>{'z \\in \\mathbb{R}^K'}</M>:
      </p>
      <MB>{'\\operatorname{softmax}(z)_i = \\frac{e^{z_i}}{\\sum_{j=1}^{K} e^{z_j}}'}</MB>
      <p>
        Exponentiating makes everything positive and preserves the order (bigger logit → bigger probability); dividing by
        the sum normalises. Worked example with <M>{'z = (2, 1, 0)'}</M>:
      </p>
      <table>
        <thead>
          <tr>
            <th>
              <M>{'z_i'}</M>
            </th>
            <th>
              <M>{'e^{z_i}'}</M>
            </th>
            <th>
              <M>{'p_i'}</M> (T = 1)
            </th>
            <th>T = 0.5</th>
            <th>T = 2</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>2</td>
            <td>7.389</td>
            <td>0.665</td>
            <td>0.867</td>
            <td>0.506</td>
          </tr>
          <tr>
            <td>1</td>
            <td>2.718</td>
            <td>0.245</td>
            <td>0.117</td>
            <td>0.307</td>
          </tr>
          <tr>
            <td>0</td>
            <td>1.000</td>
            <td>0.090</td>
            <td>0.016</td>
            <td>0.186</td>
          </tr>
          <tr>
            <td>sum</td>
            <td>11.107</td>
            <td>1</td>
            <td>1</td>
            <td>1</td>
          </tr>
        </tbody>
      </table>
      <p>
        The last two columns use a <strong>temperature</strong> <M>T</M>: softmax of <M>{'z/T'}</M>. Dividing by{' '}
        <M>{'T < 1'}</M> stretches the gaps between logits (sharper distribution); <M>{'T > 1'}</M> shrinks them
        (flatter). As <M>{'T \\to 0'}</M> softmax becomes a hard <code>argmax</code>, which is where its name comes from —
        it is a “soft” version of the maximum.
      </p>
      <FoundationsSoftmaxWidget />

      <h3>Three properties worth memorising</h3>
      <ol>
        <li>
          <strong>Only differences matter.</strong> <M>{'\\operatorname{softmax}(z + c) = \\operatorname{softmax}(z)'}</M>{' '}
          for any constant <M>c</M>, because <M>{'e^{c}'}</M> cancels between numerator and denominator. So logits have
          no absolute meaning; a gap of <M>{'\\Delta'}</M> between two logits means a probability ratio of{' '}
          <M>{'e^{\\Delta}'}</M>. A gap of 2.3 is a factor of 10.
        </li>
        <li>
          <strong>Log-probabilities are logits minus a constant.</strong>{' '}
          <M>{'\\log p_i = z_i - \\log\\sum_j e^{z_j}'}</M>. The second term is the <em>log-sum-exp</em> (LSE), a smooth
          maximum of the logits. Training losses are computed directly in this log space (chapter 2).
        </li>
        <li>
          <strong>It is easy to overflow.</strong> <M>{'e^{1000}'}</M> is infinity in floating point, and in 16-bit
          formats even <M>{'e^{12}'}</M> overflows FP16. Using property 1, implementations subtract the maximum logit
          first, so the largest exponent is <M>{'e^0 = 1'}</M> and nothing overflows.
        </li>
      </ol>
      <Code lang="python" title="Numerically stable softmax and log-softmax">{`
        import numpy as np

        def softmax(z, T=1.0, axis=-1):
            z = np.asarray(z, dtype=np.float64) / T
            z = z - z.max(axis=axis, keepdims=True)   # shift: changes nothing, prevents overflow
            e = np.exp(z)
            return e / e.sum(axis=axis, keepdims=True)

        def log_softmax(z, axis=-1):
            m = z.max(axis=axis, keepdims=True)
            return z - m - np.log(np.exp(z - m).sum(axis=axis, keepdims=True))

        softmax([2.0, 1.0, 0.0])          # array([0.665, 0.245, 0.090])
        softmax([1002.0, 1001.0, 1000.0]) # same answer, no overflow
      `}</Code>
      <p>
        Why the exponential and not, say, dividing each score by the sum of absolute values?
        <Help title="Why exponentials? Three good reasons">
          <p>
            <strong>Multiplicative evidence.</strong> With exponentials, adding to a logit multiplies the odds. Evidence
            from different features combines additively in logit space, which is exactly what a linear layer produces.
            This is the same reason logistic regression uses the logistic (two-class softmax) function.
          </p>
          <p>
            <strong>Clean gradients.</strong> The gradient of <M>{'-\\log p_y'}</M> with respect to the logits is simply{' '}
            <M>{'p - \\text{onehot}(y)'}</M>: predicted minus target. You will derive this in lesson 3; it is one of the
            reasons training is so stable.
          </p>
          <p>
            <strong>Maximum entropy.</strong> Among all distributions with a given expected score, the softmax
            (Boltzmann) distribution is the one that assumes the least. Physicists know it as the Boltzmann distribution,
            and <M>T</M> really is the temperature in that analogy.
          </p>
        </Help>
      </p>

      <h2>Putting the pieces together</h2>
      <p>
        Here is a preview of the final step of every LLM, using only this lesson’s tools. The model’s last hidden state{' '}
        <M>{'h \\in \\mathbb{R}^{d}'}</M> is multiplied by an output matrix <M>{'W_U \\in \\mathbb{R}^{d \\times V}'}</M>{' '}
        — one dot product per vocabulary entry — and softmax turns the <M>V</M> logits into next-token probabilities:
      </p>
      <MB>{'p(\\text{next token}) = \\operatorname{softmax}(h\\, W_U)'}</MB>
      <p>
        With <M>{'d = 4096'}</M> and a 131,072-token vocabulary that is 537 million weights and about a gigaFLOP per
        generated token for this one layer. Attention uses the very same recipe on a smaller scale: dot products between
        token vectors, softmax to turn them into weights that sum to 1, and a weighted average. Everything else in this
        chapter is about how the weight matrices get their values.
      </p>
      <Callout kind="warn" title="Common confusion">
        “Logits” in the LLM world means the raw pre-softmax scores, not the statistical log-odds of a single
        probability. A model’s logits are only defined up to an additive constant (property 1), so comparing raw logits
        across positions or models is usually meaningless — compare probabilities or log-probabilities instead.
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What is the cosine similarity of $a = (1, 0, 1)$ and $b = (0, 2, 0)$?',
    options: ['0', '1', '0.5', '2'],
    answer: 0,
    explain: 'The dot product is $1\\cdot0 + 0\\cdot2 + 1\\cdot0 = 0$, so the vectors are perpendicular and the cosine similarity is 0, whatever their lengths.',
  },
  {
    type: 'mcq',
    prompt: 'A batch `X` has shape `(32, 1024, 4096)` (sequences, tokens, width) and `W` has shape `(4096, 14336)`. What is the shape of `X @ W`, and roughly how many FLOPs does it cost?',
    options: [
      '`(32, 1024, 14336)`, about $2 \\cdot 32 \\cdot 1024 \\cdot 4096 \\cdot 14336 \\approx 3.8\\times10^{12}$',
      '`(32, 4096, 14336)`, about $32 \\cdot 4096 \\cdot 14336$',
      '`(1024, 14336)`, about $2 \\cdot 1024 \\cdot 14336$',
      'It is an error: the shapes do not match',
    ],
    answer: 0,
    explain: 'The last axis of `X` (4096) meets the first axis of `W` and disappears; leading axes are batch axes. Each of the $32\\cdot1024\\cdot14336$ outputs costs 4096 multiply-adds, i.e. $2\\cdot4096$ FLOPs.',
  },
  {
    type: 'mcq',
    prompt: 'Logits $(3, 1)$ are changed to $(103, 101)$. What happens to the softmax probabilities?',
    options: ['Nothing — softmax only depends on differences', 'They both move towards 0.5', 'The first one becomes almost exactly 1', 'Overflow: they become NaN in any implementation'],
    answer: 0,
    explain: 'Adding the same constant to every logit cancels. Both cases give $p_1 = 1/(1+e^{-2}) \\approx 0.881$. A naive implementation might overflow at larger shifts, which is why we subtract the maximum first.',
  },
  {
    type: 'mcq',
    prompt: 'What does lowering the softmax temperature from 1 to 0.5 do?',
    options: [
      'Makes the distribution sharper: the top option gains probability',
      'Makes the distribution flatter: options become more equal',
      'Changes which option is most likely',
      'Nothing, temperature only matters during training',
    ],
    answer: 0,
    explain: 'Dividing logits by $T = 0.5$ doubles every gap, so ratios $e^{\\Delta}$ are squared. Order is preserved, so the argmax never changes; for $z = (2,1,0)$ the top probability rises from 0.665 to 0.867.',
  },
  {
    type: 'mcq',
    prompt: 'Entries of two 256-dimensional vectors are independent with mean 0 and variance 1. What is the typical size (standard deviation) of their dot product?',
    options: ['16', '256', '1', '0'],
    answer: 0,
    explain: 'A sum of 256 independent terms of variance 1 has variance 256 and standard deviation $\\sqrt{256} = 16$. That growth with $\\sqrt d$ is why attention scales scores by $1/\\sqrt{d}$.',
  },
];
