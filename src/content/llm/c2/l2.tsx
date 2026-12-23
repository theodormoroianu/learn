import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { LanguageModelingUnembedWidget } from '../../../widgets/llm/LanguageModelingEmbeddings';

export default function Lesson() {
  return (
    <>
      <p>
        The tokenizer hands the model a list of integers like <code>[791, 8415, 7731, 389, 279, 5634]</code>. Integers
        are labels, not quantities — token 8415 is not “bigger” than token 791 in any useful sense — so the very first
        layer of every LLM turns each id into a learned vector, and the very last layer turns a vector back into a score
        for every id in the vocabulary. These two layers, the <strong>embedding</strong> and the{' '}
        <strong>unembedding</strong>, are the model’s interface to text. Everything in between (chapters 3–4) works purely
        on vectors.
      </p>

      <h2>The embedding table: an id selects a row</h2>
      <p>
        An embedding layer is just a matrix <M>{'E \\in \\mathbb{R}^{V \\times d}'}</M>: one row of <M>d</M> numbers for
        each of the <M>V</M> tokens. Embedding token <M>i</M> means “take row <M>i</M>”. Formally that is multiplying a{' '}
        <strong>one-hot</strong> vector <M>{'e_i'}</M> (all zeros except a 1 at position <M>i</M>) by <M>E</M>:
      </p>
      <MB>{'x = e_i^{\\top} E = E_{i,:}'}</MB>
      <p>
        Nobody actually builds the one-hot vector — that would be a 128,256-long vector with a single 1, multiplied
        against a huge matrix to select one row. Frameworks implement it as an indexed memory read (a “gather”), which
        costs essentially nothing. But the one-hot view is useful: it shows the embedding is an ordinary linear layer, so
        it is trained by ordinary backpropagation.
      </p>
      <h3>Worked example</h3>
      <p>
        A toy vocabulary of five tokens with <M>d = 3</M>:
      </p>
      <table>
        <thead>
          <tr>
            <th>id</th>
            <th>token</th>
            <th>row of <M>E</M></th>
          </tr>
        </thead>
        <tbody>
          <tr><td>0</td><td><code>" the"</code></td><td>(0.1, 0.3, −0.2)</td></tr>
          <tr><td>1</td><td><code>" cat"</code></td><td>(0.9, −0.4, 0.5)</td></tr>
          <tr><td>2</td><td><code>" dog"</code></td><td>(0.0, 0.8, 0.7)</td></tr>
          <tr><td>3</td><td><code>" sat"</code></td><td>(−0.6, 0.2, 0.1)</td></tr>
          <tr><td>4</td><td><code>" mat"</code></td><td>(0.4, 0.4, −0.9)</td></tr>
        </tbody>
      </table>
      <p>
        The input <code>[0, 1, 3]</code> (“the cat sat”) becomes the <M>{'3 \\times 3'}</M> matrix whose rows are rows 0, 1
        and 3 of <M>E</M>. In general a sequence of <M>T</M> ids becomes a <M>{'T \\times d'}</M> matrix <M>X</M> — the
        shape every later layer expects.
      </p>
      <Code lang="python" title="PyTorch: an embedding layer is a lookup">{`
        import torch, torch.nn as nn

        V, d = 128_256, 4096                 # Llama 3 8B sizes
        emb = nn.Embedding(V, d)             # weight: (V, d), ~525 M parameters
        ids = torch.tensor([[791, 8415, 7731, 389, 279, 5634]])   # (batch=1, T=6)
        x = emb(ids)                         # (1, 6, 4096) — six rows of emb.weight
        assert torch.equal(x[0, 2], emb.weight[7731])
      `}</Code>
      <Help title="Gradients only touch the rows that were used">
        <p>
          Because <M>{'x = e_i^{\\top}E'}</M>, the gradient of the loss with respect to <M>E</M> is{' '}
          <M>{'e_i \\, (\\partial L/\\partial x)^{\\top}'}</M>: zero everywhere except row <M>i</M>. In one training step only
          the rows of tokens present in the batch get a gradient (summed over all their occurrences).
        </p>
        <p>
          This is why rare tokens are a problem: a token that appears once in a billion tokens gets a gradient update very
          rarely, and with weight decay its vector may drift towards zero. The “glitch tokens” of the previous lesson are
          the extreme case — rows that were essentially never trained.
        </p>
      </Help>

      <h2>What the vectors learn</h2>
      <p>
        At initialisation the rows are random. Training pushes each row wherever it is most useful for predicting the
        next token, and the result is a geometry where <strong>tokens used in similar contexts end up close
        together</strong>: <code>" cat"</code> near <code>" dog"</code>, <code>" Paris"</code> near <code>" Berlin"</code>,{' '}
        <code>" running"</code> near <code>" jogging"</code>. Closeness is measured by cosine similarity (lesson 1 of
        chapter 1). Directions in the space can also carry meaning: the famous word2vec observation was that{' '}
        <M>{'v_{\\text{king}} - v_{\\text{man}} + v_{\\text{woman}}'}</M> lands near <M>{'v_{\\text{queen}}'}</M>.
      </p>
      <Help title="Why does similar use lead to similar vectors?">
        <p>
          Suppose <i>cat</i> and <i>dog</i> are followed by nearly the same words (“sat”, “ate”, “barked”/“meowed”, “’s
          owner”…). The rest of the network wants to produce nearly the same predictions after either. The cheapest way to
          achieve that is to give them nearly the same input vector, plus a small difference along a few directions that
          encode what does differ. Gradient descent finds that solution because every update moves both rows towards
          what helps predict their (largely shared) contexts.
        </p>
        <p>
          This is the <strong>distributional hypothesis</strong> of linguistics — “you shall know a word by the company it
          keeps” (Firth, 1957) — turned into an optimisation problem.
        </p>
      </Help>
      <Callout kind="info" title="Input embeddings are context-free">
        Row <M>i</M> is the same whether <code>" bank"</code> appears in “river bank” or “bank loan”. The embedding is
        only the <em>starting point</em> of the <strong>residual stream</strong>: each transformer layer adds information
        from the surrounding tokens, and by the middle layers the vector at that position clearly encodes which sense is
        meant. The embedding table stores “what this token usually means”; attention and feed-forward layers
        disambiguate.
      </Callout>

      <h2>How big is the table?</h2>
      <p>
        <M>{'V \\times d'}</M> parameters — and with today’s large vocabularies that is a lot:
      </p>
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>
              <M>V</M>
            </th>
            <th>
              <M>d</M>
            </th>
            <th>
              <M>{'V \\cdot d'}</M>
            </th>
            <th>Share of all parameters</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>GPT-2 small</td><td>50,257</td><td>768</td><td>38.6 M</td><td>31% of 124 M (tied)</td></tr>
          <tr><td>Gemma 2 2B</td><td>256,000</td><td>2,304</td><td>590 M</td><td>≈ 23% of 2.6 B (tied)</td></tr>
          <tr><td>Llama 3 8B</td><td>128,256</td><td>4,096</td><td>525 M</td><td>×2 (untied) = 1.05 B ≈ 13% of 8.0 B</td></tr>
          <tr><td>Llama 3 70B</td><td>128,256</td><td>8,192</td><td>1.05 B</td><td>×2 = 2.1 B ≈ 3% of 70.6 B</td></tr>
        </tbody>
      </table>
      <p>
        The pattern: in small models the vocabulary matrices are a huge fraction of the parameters, in large models they
        are a rounding error. That is one reason small models usually <em>tie</em> their input and output matrices (below)
        and big ones don’t bother. It also matters for quantization (chapter 10): embedding and output layers are often
        kept at higher precision because they are sensitive and, for big models, cheap.
      </p>

      <h2>The unembedding: from a vector to a score for every token</h2>
      <p>
        After the last transformer layer (and a final normalisation), each position holds a hidden state{' '}
        <M>{'h \\in \\mathbb{R}^d'}</M>. The model must turn it into a probability distribution over the next token. The{' '}
        <strong>unembedding</strong> (also called the <strong>LM head</strong> or output projection) is a matrix{' '}
        <M>{'W_U \\in \\mathbb{R}^{d \\times V}'}</M> with one column <M>{'u_j'}</M> per token. It produces one{' '}
        <strong>logit</strong> per token, and softmax turns logits into probabilities:
      </p>
      <MB>{'z = h\\,W_U \\in \\mathbb{R}^V, \\qquad z_j = h \\cdot u_j, \\qquad p_j = \\frac{e^{z_j}}{\\sum_{k=1}^{V} e^{z_k}}'}</MB>
      <p>
        Read <M>{'z_j = h \\cdot u_j'}</M> geometrically: the hidden state is a <em>direction</em> in which the model
        “points”, and every token is scored by how well its output vector aligns with that direction. Predicting “a
        furry pet comes next” means steering <M>h</M> towards the region where the <code>" cat"</code> and{' '}
        <code>" dog"</code> columns live.
      </p>
      <h3>Worked example</h3>
      <p>
        Use the toy table above as the output vectors too (<M>{'W_U = E^{\\top}'}</M>) and suppose the last layer produced{' '}
        <M>{'h = (1.0,\\ 0.5,\\ -1.0)'}</M>. The logits are dot products with each row:
      </p>
      <table>
        <thead>
          <tr>
            <th>token</th>
            <th>
              <M>{'z_j = h \\cdot u_j'}</M>
            </th>
            <th>
              <M>{'p_j'}</M>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr><td><code>" the"</code></td><td>0.1 + 0.15 + 0.2 = 0.45</td><td>0.183</td></tr>
          <tr><td><code>" cat"</code></td><td>0.9 − 0.2 − 0.5 = 0.20</td><td>0.143</td></tr>
          <tr><td><code>" dog"</code></td><td>0.0 + 0.4 − 0.7 = −0.30</td><td>0.087</td></tr>
          <tr><td><code>" sat"</code></td><td>−0.6 + 0.1 − 0.1 = −0.60</td><td>0.064</td></tr>
          <tr><td><code>" mat"</code></td><td>0.4 + 0.2 + 0.9 = 1.50</td><td><strong>0.523</strong></td></tr>
        </tbody>
      </table>
      <p>
        The model predicts <code>" mat"</code> with 52%. If <code>" mat"</code> really is next, the training loss for
        this position is <M>{'-\\ln 0.523 \\approx 0.65'}</M> — the topic of the next lesson.
      </p>
      <LanguageModelingUnembedWidget />
      <Help title="Why the length of h acts like a temperature">
        <p>
          Scaling <M>h</M> by a factor <M>c</M> multiplies every logit by <M>c</M>, which is exactly softmax with
          temperature <M>{'1/c'}</M>. So the model controls its <em>confidence</em> with the norm of <M>h</M> and its{' '}
          <em>choice</em> with the direction. This is one reason a final normalisation layer sits right before the
          unembedding: it keeps the norm under control, and its learned gain sets the typical sharpness.
        </p>
      </Help>

      <h2>Weight tying</h2>
      <p>
        <M>E</M> maps tokens to vectors; <M>{'W_U'}</M> maps vectors to tokens. Both have <M>{'V \\times d'}</M> entries,
        so an obvious idea is to use the <em>same</em> matrix for both: <M>{'W_U = E^{\\top}'}</M>. This is{' '}
        <strong>weight tying</strong> (Press & Wolf, 2017).
      </p>
      <table>
        <thead>
          <tr>
            <th></th>
            <th>Tied</th>
            <th>Untied</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Parameters</td>
            <td>
              <M>{'Vd'}</M> once
            </td>
            <td>
              <M>{'2Vd'}</M>
            </td>
          </tr>
          <tr>
            <td>Rare tokens</td>
            <td>output gradients (which reach every token through the softmax) also train the input rows</td>
            <td>input rows of rare tokens are trained only when they occur</td>
          </tr>
          <tr>
            <td>Flexibility</td>
            <td>“what this token is” and “when to predict it” must share one vector</td>
            <td>each role gets its own vector</td>
          </tr>
          <tr>
            <td>Typical users</td>
            <td>GPT-2, Gemma, Llama 3.2 1B/3B, many small models</td>
            <td>Llama 3 8B/70B, most large models</td>
          </tr>
        </tbody>
      </table>

      <h2>The cost of a big vocabulary at the output</h2>
      <p>
        The embedding lookup is free, but the unembedding is a full matrix multiply: <M>{'2dV'}</M> FLOPs per token. For
        Llama 3 8B that is <M>{'2 \\times 4096 \\times 128{,}256 \\approx 1.05'}</M> GFLOPs, about 6.5% of the ≈ 16
        GFLOPs (<M>{'2N'}</M>) of a whole forward pass — noticeable, and a larger share for small models with big
        vocabularies.
      </p>
      <p>
        During training the bigger problem is <strong>memory</strong>. The logits form a <M>{'T \\times V'}</M> matrix for
        every sequence. A batch of 65,536 tokens with <M>{'V = 128{,}256'}</M> in FP32 is{' '}
        <M>{'65{,}536 \\times 128{,}256 \\times 4'}</M> bytes ≈ <strong>33.6 GB</strong> — just for the logits, before
        the softmax and its gradient. Training frameworks therefore use <strong>fused / chunked cross-entropy</strong>{' '}
        kernels that compute the loss and gradient a slice of the vocabulary or sequence at a time and never materialise
        the full matrix.
      </p>
      <Callout kind="tip" title="Pad the vocabulary to a nice number">
        GPUs are fastest when matrix dimensions are multiples of 64 or 128. GPT-2’s 50,257 is awkward; Karpathy’s nanoGPT
        pads it to 50,304 (= 64 × 786) and gets a measurable speed-up for free — the extra 47 rows are simply never used.
        Many model configs therefore list a slightly larger “vocab size” than the tokenizer actually has.
      </Callout>

      <h2>Putting the two ends together</h2>
      <Code lang="python" title="The two ends of a GPT-style model">{`
        import torch, torch.nn as nn, torch.nn.functional as F

        class TinyLM(nn.Module):
            def __init__(self, V=50_304, d=768, n_layers=12, tie=True):
                super().__init__()
                self.embed = nn.Embedding(V, d)                 # (V, d)
                self.blocks = nn.ModuleList([Block(d) for _ in range(n_layers)])  # chapter 4
                self.norm = nn.RMSNorm(d)
                self.lm_head = nn.Linear(d, V, bias=False)      # weight: (V, d)
                if tie:
                    self.lm_head.weight = self.embed.weight     # one shared Parameter

            def forward(self, ids):              # ids: (B, T) integers
                x = self.embed(ids)              # (B, T, d)   context-free vectors
                for blk in self.blocks:
                    x = blk(x)                   # (B, T, d)   contextual vectors
                return self.lm_head(self.norm(x))  # (B, T, V) logits, one row per position
      `}</Code>
      <p>
        Note the shapes: the model outputs a logit vector at <em>every</em> position, not just the last. During generation
        only the last one is used; during training all <M>T</M> are used at once, each predicting the token that follows
        it. That is the subject of the next lesson.
      </p>
      <Help title="The logit lens: unembedding the middle of the model">
        <p>
          Because every layer adds to the same residual stream, you can apply the final norm and <M>{'W_U'}</M> to the
          hidden state after <em>any</em> layer and see what the model “would predict now”. This trick (the{' '}
          <strong>logit lens</strong>) shows predictions gradually sharpening with depth: early layers often favour the
          input token itself or generic continuations, while later layers converge on the final answer.
        </p>
        <p>
          It also shows why the unembedding direction of a token is meaningful throughout the network: writing along{' '}
          <M>{'u_j'}</M> anywhere in the stream raises the eventual logit of token <M>j</M>.
        </p>
      </Help>
      <Help title="Embedding scale and initialisation">
        <p>
          Embedding rows are typically initialised with small random values (standard deviation around 0.02 in GPT-2
          style models). The original Transformer and Gemma multiply embeddings by <M>{'\\sqrt{d}'}</M> so their scale
          matches the rest of the residual stream; Llama does not. With tied weights, this choice also affects the initial
          size of the logits, so implementations differ in small, easy-to-get-wrong details when porting weights between
          frameworks.
        </p>
      </Help>

      <h2>Summary</h2>
      <ul>
        <li>
          Embedding: a <M>{'V \\times d'}</M> table; token <M>i</M> → row <M>i</M>. Equivalent to one-hot × matrix,
          implemented as a lookup.
        </li>
        <li>Learned rows place tokens with similar usage close together; context is added by later layers.</li>
        <li>
          Unembedding: logits <M>{'z = hW_U'}</M>, one dot product per vocabulary entry, then softmax. Direction of{' '}
          <M>h</M> chooses, its length sets confidence.
        </li>
        <li>Tying shares one matrix for both ends; common for small models where vocabulary parameters dominate.</li>
        <li>Big vocabularies cost parameters, <M>{'2dV'}</M> FLOPs per token and huge logit tensors in training.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What does an embedding layer do with token id 7731?',
    options: [
      'Returns row 7731 of a learned $V \\times d$ matrix',
      'Converts 7731 to binary and feeds the bits to the network',
      'Divides 7731 by the vocabulary size to get a number in [0, 1]',
      'Looks the token up in a fixed, pre-trained word2vec table that is never updated',
    ],
    answer: 0,
    explain:
      'Embedding = one-hot × matrix = row selection. The matrix is a normal trainable parameter of the LLM; ids themselves carry no numeric meaning.',
  },
  {
    type: 'mcq',
    prompt: 'A hidden state is $h = (2, 0)$ and two tokens have output vectors $u_a = (1, 1)$ and $u_b = (0, 3)$. Which has the higher logit?',
    options: ['$a$ (logit 2 vs 0)', '$b$ (logit 3 vs 2)', 'They tie', 'It depends on the softmax'],
    answer: 0,
    explain: 'Logits are dot products: $h\\cdot u_a = 2$, $h \\cdot u_b = 0$. Softmax preserves the ranking, it only rescales into probabilities.',
  },
  {
    type: 'mcq',
    prompt: 'Llama 3 8B ($V = 128{,}256$, $d = 4096$) does **not** tie its embeddings. Roughly how many parameters are in its embedding plus output matrices?',
    options: ['≈ 1.05 B', '≈ 525 M', '≈ 128 M', '≈ 4.1 B'],
    answer: 0,
    explain: '$128{,}256 \\times 4096 \\approx 525$ M per matrix; untied means two of them ≈ 1.05 B, about 13% of the model.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** true statements about weight tying ($W_U = E^\\top$).',
    options: [
      'It removes $V \\cdot d$ parameters',
      'It is most attractive for small models with large vocabularies',
      'It makes the unembedding matrix multiply free',
      'Output-side gradients then also update the input vectors of rare tokens',
    ],
    answer: [0, 1, 3],
    explain:
      'Tying saves one $V\\times d$ matrix — a big fraction of a small model — and lets the dense output gradient train every row. The $2dV$ FLOPs of computing the logits remain.',
  },
];
