import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { LanguageModelingLossWidget } from '../../../widgets/llm/LanguageModelingLoss';

export default function Lesson() {
  return (
    <>
      <p>
        Every pretrained LLM — GPT, Llama, Mistral, Gemma, DeepSeek — is trained on the same single task:{' '}
        <strong>given the tokens so far, predict the next one</strong>. No labels, no human annotation: the text itself
        supplies the answers. This lesson makes that objective precise, shows why one sequence yields thousands of training
        examples at once, and introduces the two numbers you will see on every training curve and model card:{' '}
        <strong>cross-entropy loss</strong> and <strong>perplexity</strong>.
      </p>

      <h2>A language model is a probability distribution over text</h2>
      <p>
        A language model assigns a probability to any sequence of tokens <M>{'x_1, \\dots, x_T'}</M>. The{' '}
        <strong>chain rule of probability</strong> lets us factor that joint probability, exactly and without any
        assumption, into a product of next-token conditionals:
      </p>
      <MB>{'p(x_1, x_2, \\dots, x_T) = \\prod_{t=1}^{T} p(x_t \\mid x_1, \\dots, x_{t-1}) = \\prod_{t=1}^{T} p(x_t \\mid x_{<t})'}</MB>
      <p>
        So if a network can output a good distribution for the next token given any prefix, it is a complete model of
        text. That is what a decoder-only transformer does: at position <M>t</M> it reads the prefix and outputs logits
        over the vocabulary (previous lesson), and softmax turns them into <M>{'p_\\theta(\\cdot \\mid x_{<t})'}</M>.
        Models built this way are called <strong>autoregressive</strong>: they generate text by sampling a token, appending
        it, and repeating.
      </p>
      <p>
        For example, <M>{'p(\\text{the cat sat}) = p(\\text{the}) \\cdot p(\\text{cat} \\mid \\text{the}) \\cdot p(\\text{sat} \\mid \\text{the cat})'}</M>.
        In practice the first factor is conditioned on a beginning-of-sequence token, so even the first word is a “next
        token”.
      </p>
      <Help title="Why can’t we just predict whole sentences?">
        <p>
          The number of possible sentences is astronomically large (<M>{'V^T'}</M>: for <M>{'V = 10^5'}</M> and{' '}
          <M>{'T = 20'}</M> that is <M>{'10^{100}'}</M>), so no network can output a probability for each. The chain rule
          breaks the problem into <M>T</M> classification problems with only <M>V</M> classes each — a softmax over 100k
          options is easy. The price is that generation is sequential: token <M>t+1</M> can’t be produced before token{' '}
          <M>t</M> is chosen. Chapter 6 is largely about working around that.
        </p>
      </Help>

      <h2>One sequence, many training examples</h2>
      <p>
        Take a training sequence of <M>T + 1</M> tokens. The inputs are the first <M>T</M> tokens and the targets are the
        same sequence <strong>shifted left by one</strong>:
      </p>
      <table>
        <thead>
          <tr>
            <th>position</th>
            <th>0</th>
            <th>1</th>
            <th>2</th>
            <th>3</th>
            <th>4</th>
            <th>5</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>input</td>
            <td><code>&lt;bos&gt;</code></td>
            <td><code>The</code></td>
            <td><code> cat</code></td>
            <td><code> sat</code></td>
            <td><code> on</code></td>
            <td><code> the</code></td>
          </tr>
          <tr>
            <td>target</td>
            <td><code>The</code></td>
            <td><code> cat</code></td>
            <td><code> sat</code></td>
            <td><code> on</code></td>
            <td><code> the</code></td>
            <td><code> mat</code></td>
          </tr>
        </tbody>
      </table>
      <p>
        A single forward pass produces logits at every position, and each position is scored against its own target. One
        8,192-token sequence is therefore 8,192 classification examples trained in parallel. What makes this legal is the{' '}
        <strong>causal mask</strong> in attention (chapter 3): position <M>t</M> can only see positions <M>{'\\le t'}</M>,
        so it can’t cheat by peeking at its target. Feeding the <em>true</em> previous tokens rather than the model’s own
        guesses is called <strong>teacher forcing</strong>.
      </p>
      <Callout kind="info" title="Why this objective is so powerful">
        To predict the next token of arbitrary internet text well, a model has to model grammar, facts (“The capital of
        France is …”), arithmetic (“17 × 3 = …”), code semantics, the beliefs of characters in a story and the style of
        each author. Nothing in the objective asks for those skills explicitly; they are just the cheapest way to lower
        the loss on trillions of tokens. That is why “just next-token prediction” produces such general capabilities.
      </Callout>

      <h2>Cross-entropy: the loss for one prediction</h2>
      <p>
        At each position the model outputs a distribution <M>p</M> over the vocabulary, and the data says the correct token
        was <M>y</M>. The loss is the <strong>negative log-probability of the correct token</strong>:
      </p>
      <MB>{'\\ell = -\\ln p(y \\mid x_{<t})'}</MB>
      <p>
        This is the cross-entropy between the one-hot “truth” and the model’s distribution — every other entry of the
        one-hot vector is zero and drops out. Some reference points:
      </p>
      <table>
        <thead>
          <tr>
            <th>p(correct)</th>
            <th>loss (nats)</th>
            <th>interpretation</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>1.0</td><td>0</td><td>certain and right</td></tr>
          <tr><td>0.5</td><td>0.69</td><td>a coin flip between two options</td></tr>
          <tr><td>0.1</td><td>2.30</td><td>right answer was a 1-in-10 guess</td></tr>
          <tr><td>0.001</td><td>6.91</td><td>badly surprised</td></tr>
          <tr><td>1 / 128,256</td><td>11.76</td><td>uniform guess over Llama 3’s vocabulary</td></tr>
          <tr><td>→ 0</td><td>→ ∞</td><td>“impossible” event happened: unbounded penalty</td></tr>
        </tbody>
      </table>
      <p>
        The training loss is the <strong>mean</strong> of <M>{'\\ell'}</M> over all positions in the batch:
      </p>
      <MB>{'\\mathcal{L}(\\theta) = -\\frac{1}{N}\\sum_{t=1}^{N} \\ln p_\\theta(x_t \\mid x_{<t})'}</MB>
      <p>
        Minimising this is <strong>maximum-likelihood estimation</strong>: it maximises the probability the model assigns
        to the training corpus. Averaging log-probabilities rather than multiplying probabilities also keeps the numbers
        sane — the probability of a whole document underflows any floating-point format.
      </p>

      <h3>Worked example: one sentence</h3>
      <p>
        Suppose a small model gives the correct tokens of “The cat sat on the mat.” these probabilities:
      </p>
      <table>
        <thead>
          <tr>
            <th>target</th>
            <th>cat</th>
            <th>sat</th>
            <th>on</th>
            <th>the</th>
            <th>mat</th>
            <th>.</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>p</td><td>0.02</td><td>0.15</td><td>0.55</td><td>0.70</td><td>0.25</td><td>0.60</td></tr>
          <tr><td>−ln p</td><td>3.91</td><td>1.90</td><td>0.60</td><td>0.36</td><td>1.39</td><td>0.51</td></tr>
        </tbody>
      </table>
      <p>
        The mean loss is <M>{'8.66 / 6 \\approx 1.44'}</M> nats. Notice where the loss comes from: the first content word
        (“cat” — one of thousands of plausible continuations of “The”) contributes more than the four easy tokens combined.
        Real loss is dominated by genuinely unpredictable tokens: names, numbers, the start of a new idea.
      </p>
      <LanguageModelingLossWidget />

      <h3>The gradient is beautifully simple</h3>
      <p>
        You derived this in chapter 1: for softmax followed by cross-entropy, the gradient with respect to the logits is
      </p>
      <MB>{'\\frac{\\partial \\ell}{\\partial z} = p - \\text{onehot}(y)'}</MB>
      <p>
        Every wrong token’s logit is pushed down in proportion to the probability it stole, and the correct token’s logit
        is pushed up by <M>{'1 - p_y'}</M>. A confident correct prediction produces almost no gradient; a confident wrong
        one produces a large one. Through the unembedding (<M>{'z = hW_U'}</M>), this vector flows back into the hidden
        state and from there into every layer of the model.
      </p>

      <h2>Perplexity</h2>
      <p>
        Loss in nats is not very intuitive, so it is often reported as <strong>perplexity</strong>:
      </p>
      <MB>{'\\text{PPL} = \\exp(\\mathcal{L}) = \\Big(\\prod_{t=1}^{N} p(x_t \\mid x_{<t})\\Big)^{-1/N}'}</MB>
      <p>
        Perplexity is the inverse geometric-mean probability of the correct tokens, and it reads as an{' '}
        <strong>effective branching factor</strong>: a perplexity of 7.4 means the model is, on average, as uncertain as if
        it were choosing uniformly among 7.4 equally likely tokens. Our sentence above has <M>{'e^{1.44} \\approx 4.2'}</M>.
      </p>
      <table>
        <thead>
          <tr>
            <th>loss (nats/token)</th>
            <th>perplexity</th>
            <th>roughly</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>11.76</td><td>128,256</td><td>untrained model, uniform over Llama 3’s vocabulary</td></tr>
          <tr><td>≈ 7.5</td><td>≈ 1,800</td><td>a unigram model: knows word frequencies, ignores context</td></tr>
          <tr><td>≈ 3.0</td><td>≈ 20</td><td>a small model early in training</td></tr>
          <tr><td>2.0</td><td>7.4</td><td>a decent model on web text</td></tr>
          <tr><td>1.5</td><td>4.5</td><td>a strong model on web text</td></tr>
        </tbody>
      </table>
      <p>
        Because <M>{'\\exp'}</M> is steep, small loss improvements are large perplexity improvements: going from 2.0 to
        1.9 nats cuts perplexity by 10%. Training curves in papers are almost always plotted as loss, and a final loss
        difference of 0.02–0.05 between two architectures is considered meaningful.
      </p>
      <Help title="Nats, bits and why there is a floor">
        <p>
          With the natural log, loss is in <strong>nats</strong>; with <M>{'\\log_2'}</M>, in <strong>bits</strong> (1 nat
          = 1.443 bits). In bits, the loss is literally the number of bits per token an arithmetic coder driven by the
          model would need to compress the text — <strong>prediction is compression</strong>.
        </p>
        <p>
          Cross-entropy decomposes as <M>{'H(P_{\\text{data}}, p_\\theta) = H(P_{\\text{data}}) + D_{\\text{KL}}(P_{\\text{data}} \\,\\|\\, p_\\theta)'}</M>.
          The KL term is zero only if the model matches the true distribution of text; the entropy term is the inherent
          unpredictability of language, which no model can remove. That is the “irreducible loss” term in the scaling laws
          of chapter 5: loss approaches a floor, never zero.
        </p>
      </Help>

      <h2>Comparing models with different tokenizers: bits per byte</h2>
      <p>
        Loss per token depends on what a token is. A tokenizer with longer tokens packs more text into each prediction,
        so each prediction is harder and the per-token loss is higher — even if the model is better. To compare across
        tokenizers, normalise by the amount of raw text instead:
      </p>
      <MB>{'\\text{bits per byte} = \\frac{\\mathcal{L}_{\\text{nats/token}}}{\\ln 2} \\cdot \\frac{\\#\\text{tokens}}{\\#\\text{bytes}}'}</MB>
      <p>
        Example: model A has 2.2 nats/token with 4.2 bytes per token; model B has 2.0 nats/token with 3.5 bytes per token.
        A: <M>{'2.2 / (0.693 \\times 4.2) \\approx 0.76'}</M> bits/byte. B: <M>{'2.0 / (0.693 \\times 3.5) \\approx 0.82'}</M>.
        Model A is the better compressor of text even though its per-token loss is worse.
      </p>
      <Callout kind="warn" title="Low perplexity ≠ useful assistant">
        Perplexity measures how well a model predicts a particular corpus. It is the right metric for pretraining, but it
        says nothing directly about following instructions, honesty or reasoning — those are shaped by post-training
        (chapter 9) and measured with benchmarks (chapter 11). Perplexities are also only comparable on the same evaluation
        text with the same tokenizer.
      </Callout>

      <h2>The training step in code</h2>
      <Code lang="python" title="Next-token loss in PyTorch">{`
        import torch.nn.functional as F

        # tokens: (B, T+1) integer ids from the data loader
        inputs  = tokens[:, :-1]          # (B, T)   everything except the last token
        targets = tokens[:, 1:]           # (B, T)   shifted left by one
        logits  = model(inputs)           # (B, T, V)

        loss = F.cross_entropy(           # log-softmax + pick correct entry + mean
            logits.reshape(-1, logits.size(-1)),   # (B*T, V)
            targets.reshape(-1),                   # (B*T,)
        )
        loss.backward()                   # p - onehot flows back through every layer
        ppl = loss.exp()
      `}</Code>
      <p>
        <code>F.cross_entropy</code> takes raw logits, not probabilities: it computes a numerically stable log-softmax
        internally (subtracting the max logit, as in chapter 1). Applying softmax yourself and then taking the log is
        slower and can produce <code>-inf</code> when a probability underflows to zero.
      </p>
      <Help title="What is masked out of the loss?">
        <p>
          Not every position counts. Padding tokens (when sequences of different lengths share a batch) get target{' '}
          <code>-100</code>, PyTorch’s default <code>ignore_index</code>, so they contribute nothing. In supervised
          fine-tuning (chapter 9) the prompt tokens are usually masked too, so the model is trained only on the answers.
          In pretraining, documents are concatenated with an end-of-text token between them and every position is used.
        </p>
      </Help>

      <h2>Try it: a bigram language model</h2>
      <p>
        The simplest possible language model conditions only on the previous token: <M>{'p(x_t \\mid x_{t-1})'}</M>,
        estimated by counting. It is the same objective with a much weaker model, and it already shows the key concepts:
        a uniform baseline at <M>{'\\ln V'}</M>, lower loss on the training text than on unseen text, and occasional large
        per-token losses for surprises.
      </p>
      <PyRunner
        code={`
          import math
          from collections import Counter

          train = ("the cat sat on the mat . the dog sat on the rug . the cat ate the fish . "
                   "a dog ate a bone . the cat saw the dog . a cat sat on a mat .").split()
          test = "the dog sat on the mat . a cat ate the bone .".split()

          vocab = sorted(set(train) | set(test))
          V = len(vocab)
          uni = Counter(train)
          bi = Counter(zip(train, train[1:]))

          def p_next(prev, tok, alpha=0.1):
              """Bigram probability with add-alpha smoothing (never exactly zero)."""
              return (bi[prev, tok] + alpha) / (uni[prev] + alpha * V)

          def evaluate(tokens, alpha=0.1):
              nll = [-math.log(p_next(a, b, alpha)) for a, b in zip(tokens, tokens[1:])]
              loss = sum(nll) / len(nll)            # mean cross-entropy in nats
              return loss, math.exp(loss)

          print(f"vocabulary: {V} tokens, uniform baseline loss = ln V = {math.log(V):.3f}, ppl = {V}")
          for name, toks in [("train", train), ("test", test)]:
              loss, ppl = evaluate(toks)
              print(f"{name:5s}: loss {loss:.3f} nats = {loss / math.log(2):.3f} bits, perplexity {ppl:.2f}")

          # per-token view of the test sentence
          for a, b in zip(test, test[1:]):
              p = p_next(a, b)
              print(f"p({b!r:7} | {a!r:7}) = {p:.3f}   loss {-math.log(p):.2f}")
        `}
      />
      <p>
        The test perplexity (≈ 4.2) is higher than the training perplexity (≈ 3.1): the model memorised its training
        text. The biggest single loss is <code>bone</code> after <code>the</code> (4.53 nats) — that bigram never occurred
        in training, so only the smoothing term <code>alpha</code> keeps its probability above zero. Try{' '}
        <code>alpha=0.001</code> and watch that one token blow up the average: exactly the “confidently wrong” penalty
        from the widget. A transformer is the same idea with a far better <M>{'p(x_t \\mid x_{<t})'}</M> that looks at the
        whole prefix and generalises from similar contexts instead of exact counts.
      </p>

      <h2>From training to generation — and predicting further ahead</h2>
      <p>
        At inference time the same network is used in a loop: run the prefix, take the logits at the <em>last</em>{' '}
        position, pick a token (greedily or by sampling — chapter 6), append it, repeat. One forward pass per generated
        token is why speeds are quoted in tokens per second (the Mistral 5 notes quote ≈ 22 tok/s on a DGX Spark).
      </p>
      <p>
        Some recent models add a <strong>multi-token prediction (MTP)</strong> head: extra output layers trained to
        predict token <M>{'t+2'}</M> (and sometimes further) from position <M>t</M>, using the same cross-entropy loss. It
        gives a denser training signal, and at inference the extra predictions can be used as cheap drafts that the main
        model verifies (speculative decoding, chapter 6). DeepSeek-V3 popularised the idea; the Mistral 5 write-up also
        lists an MTP head. It is still next-token prediction — just for more than one “next”.
      </p>

      <h2>Summary</h2>
      <ul>
        <li>Chain rule: <M>{'p(x_{1:T}) = \\prod_t p(x_t \\mid x_{<t})'}</M>; a model of the next token is a model of all text.</li>
        <li>Inputs and targets are the same sequence shifted by one; the causal mask makes all <M>T</M> positions valid examples in one pass.</li>
        <li>Loss = mean of <M>{'-\\ln p(\\text{correct})'}</M>; uniform baseline <M>{'\\ln V'}</M>; gradient on logits <M>{'p - \\text{onehot}'}</M>.</li>
        <li>Perplexity = <M>{'e^{\\text{loss}}'}</M>, an effective number of choices; compare across tokenizers with bits per byte.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A training sequence has 4,097 tokens. How many next-token predictions does one forward pass get trained on?',
    options: ['4,096', '1', '4,097', '$4{,}096^2$'],
    answer: 0,
    explain:
      'Inputs are tokens 1…4,096, targets are tokens 2…4,097: one prediction per input position, all computed in parallel thanks to the causal mask.',
  },
  {
    type: 'mcq',
    prompt: 'The model assigns probability 0.25 to the correct next token. What is the cross-entropy loss for that position?',
    options: ['$\\ln 4 \\approx 1.39$ nats', '0.25', '$-0.25 \\ln 0.25 \\approx 0.35$', '4'],
    answer: 0,
    explain: 'Loss is $-\\ln p(\\text{correct}) = -\\ln 0.25 = \\ln 4 \\approx 1.386$ nats (exactly 2 bits).',
  },
  {
    type: 'mcq',
    prompt: 'A model’s validation loss is 2.3 nats/token. What is its perplexity, roughly?',
    options: ['≈ 10', '≈ 2.3', '≈ 4.9', '≈ 200'],
    answer: 0,
    explain: '$e^{2.3} \\approx 9.97$: as uncertain, on average, as a uniform choice among about 10 tokens.',
  },
  {
    type: 'mcq',
    prompt: 'Model A reports 2.4 nats/token and model B 2.1 nats/token on the same text, but A’s tokenizer uses far fewer tokens for it. What can you conclude?',
    options: [
      'Nothing yet — convert both to bits per byte (or per character) first',
      'B is better because its loss is lower',
      'A is better because it uses fewer tokens',
      'They are equal because losses are always comparable',
    ],
    answer: 0,
    explain:
      'Per-token losses depend on how much text a token covers. Multiply by tokens/bytes (and divide by $\\ln 2$) to get bits per byte, which is tokenizer-independent.',
  },
  {
    type: 'mcq',
    prompt: 'Why does `F.cross_entropy` take logits rather than probabilities?',
    options: [
      'It computes a numerically stable log-softmax internally; softmax-then-log can underflow to $\\log 0 = -\\infty$',
      'Probabilities are not differentiable',
      'Logits are always positive',
      'It is faster to sort logits',
    ],
    answer: 0,
    explain: 'Log-softmax as $z_y - \\max z - \\ln\\sum e^{z - \\max z}$ never takes the log of an underflowed zero, and is cheaper too.',
  },
];
