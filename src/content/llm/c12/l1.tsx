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
        So far we have treated a trained transformer as a function we understand <em>structurally</em>: embeddings, a
        residual stream, attention heads, MLPs, an unembedding. We know exactly which multiplications run. What we do
        not know, just from the architecture, is <em>what the numbers mean</em> — why a particular model answers
        “Paris”, refuses one request and accepts another, or confidently makes up a citation.{' '}
        <strong>Mechanistic interpretability</strong> is the attempt to reverse-engineer that: to find the variables the
        network computes with and the algorithms (circuits) that connect them. This lesson tours the main tools, from
        the cheap and simple (probes, the logit lens) to the expensive and powerful (sparse autoencoders, attribution
        graphs, causal interventions), and is honest about what they can and cannot tell you.
      </p>

      <h2>Why look inside?</h2>
      <p>Behavioural testing — prompts in, answers out — only sees the surface. Looking inside helps with:</p>
      <table>
        <thead>
          <tr>
            <th>goal</th>
            <th>what interpretability adds</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Debugging</td>
            <td>
              Why does the model get <code>9.11 &gt; 9.9</code> wrong? Is it using a “version number” or “date” feature
              instead of decimal comparison? Knowing the mechanism points to the fix (data, prompt, or training).
            </td>
          </tr>
          <tr>
            <td>Safety</td>
            <td>
              Evaluations can be gamed: a model may behave well <em>because it notices it is being tested</em>. Internal
              features for deception, evaluation-awareness or harmful intent are a second, independent signal.
            </td>
          </tr>
          <tr>
            <td>Trust and science</td>
            <td>
              Is the model reasoning or pattern-matching? Is its chain of thought (chapter 9) a faithful account of the
              computation, or a story written afterwards? Only the internals can answer.
            </td>
          </tr>
          <tr>
            <td>Control</td>
            <td>Once you find the direction for a concept, you can add or remove it at inference time (steering).</td>
          </tr>
        </tbody>
      </table>
      <p>
        The object we study is almost always the <strong>residual stream</strong> from chapter 4: the vector{' '}
        <M>{'x_\\ell \\in \\mathbb{R}^{d}'}</M> at each position and layer, to which every attention head and MLP
        reads from and writes into by addition:
      </p>
      <MB>{'x_{\\ell+1} = x_\\ell + \\text{Attn}_\\ell(x_\\ell) + \\text{MLP}_\\ell\\big(x_\\ell + \\text{Attn}_\\ell(x_\\ell)\\big)'}</MB>
      <p>
        Because the stream is a <em>sum</em> of contributions, it behaves like a shared bus or a whiteboard: components
        communicate by writing vectors that later components read with a linear map. That additivity is what makes
        most of the techniques below possible.
      </p>

      <h2>Linear probes: is the information there?</h2>
      <p>
        The simplest question: does the activation at layer <M>{'\\ell'}</M> <em>contain</em> some property — the part
        of speech of the current token, whether a statement is true, the board state in a game? Collect activations{' '}
        <M>{'x^{(i)}'}</M> for many inputs with known labels <M>{'y^{(i)}'}</M>, and train a tiny classifier on top:
      </p>
      <MB>{'\\hat y = \\sigma\\big(w^\\top x + b\\big)'}</MB>
      <p>
        The model is frozen; only <M>w</M> and <M>b</M> (about <M>d</M> numbers) are learned. If a linear probe
        reaches high held-out accuracy, the property is <strong>linearly decodable</strong> from that layer. Sweeping
        the probe over layers gives a picture of <em>where</em> information appears: token identity is perfect at layer
        0, syntax tends to peak in early-middle layers, more abstract properties (sentiment, truthfulness of a claim,
        a character’s location in a story) in the middle.
      </p>
      <Callout kind="warn" title="Decodable ≠ used">
        A probe shows the information is <em>present</em>, not that the model <em>uses</em> it. With{' '}
        <M>{'d = 4096'}</M> dimensions, a flexible probe can sometimes extract a property the network never relies on
        (or learn the task itself). Standard hygiene: keep probes linear, compare against a control task with random
        labels, and — best — confirm with an intervention: if you remove the direction <M>w</M> from the stream, does
        the behaviour change?
      </Callout>
      <Help title="A famous probe result: Othello-GPT">
        <p>
          Li et al. (2023) trained a small GPT only on sequences of legal Othello moves (strings like “D3 C5 F6 …”),
          never showing it a board. Probes could nevertheless read off the full 8×8 board state from the residual
          stream. The twist: linear probes worked much better when the classes were “<em>mine</em> / <em>theirs</em> /
          empty” rather than “black / white / empty” — the model represented the board relative to the player to move.
          Nanda and colleagues then <em>edited</em> those directions to flip a square, and the model’s predicted legal
          moves changed accordingly. That is the gold standard: decode, then intervene, and watch the behaviour follow.
        </p>
      </Help>

      <h2>The logit lens: reading intermediate layers as predictions</h2>
      <p>
        The final layer turns the residual stream into logits with the unembedding:{' '}
        <M>{'\\text{logits} = W_U \\,\\text{RMSNorm}(x_L)'}</M>. The <strong>logit lens</strong> (nostalgebraist, 2020)
        simply applies the same final norm and <M>{'W_U'}</M> to an <em>intermediate</em> stream <M>{'x_\\ell'}</M> and
        asks: “if the model had to answer now, what would it say?” No training is needed.
      </p>
      <Code lang="python" title="Logit lens in a few lines (PyTorch-style pseudocode)">{`
        prompt = "The Eiffel Tower is located in the city of"
        hs = model(tokens(prompt), output_hidden_states=True).hidden_states  # L+1 tensors [1, T, d]
        for layer, h in enumerate(hs):
            logits = model.lm_head(model.norm(h[0, -1]))   # last position only
            top = logits.softmax(-1).topk(3)
            print(layer, [tok.decode(i) for i in top.indices], top.values.round(2))
      `}</Code>
      <p>
        A typical (illustrative) output for a mid-sized model: early layers predict junk or echo the input (“of”,
        “the”); somewhere in the middle “Paris” appears in the top-5; by the last third it dominates and the remaining
        layers mostly sharpen confidence. This supports the residual-stream picture from chapter 4: each layer makes an{' '}
        <em>incremental</em> edit to a running guess, rather than recomputing everything from scratch.
      </p>
      <Help title="Tuned lens, and why the plain logit lens can mislead">
        <p>
          Early layers do not live in the same “basis” as the final layer, so the plain lens is noisy there and works
          poorly for some model families. The <strong>tuned lens</strong> (Belrose et al., 2023) trains one small affine
          map per layer, <M>{'x_\\ell \\mapsto A_\\ell x_\\ell + b_\\ell'}</M>, to best predict the final output before
          unembedding. It gives much cleaner layer-by-layer predictions. Both are views of what is linearly readable
          as a <em>next-token</em> prediction — intermediate computations that are not about the next token (e.g. “this
          is a question about geography”) are invisible to them.
        </p>
      </Help>

      <h2>Features as directions: the linear representation hypothesis</h2>
      <p>
        Probes and the logit lens both work with <em>linear</em> read-outs, and they work surprisingly well. The{' '}
        <strong>linear representation hypothesis</strong> says this is no accident: the model represents a concept (a{' '}
        <strong>feature</strong>) as a <em>direction</em> <M>{'u_f'}</M> in activation space, and how strongly the
        concept is present is the size of the component along it:
      </p>
      <MB>{'x \\;\\approx\\; \\sum_f a_f\\, u_f, \\qquad a_f \\ge 0 \\text{ mostly zero}'}</MB>
      <p>
        The intuition goes back to word embeddings (chapter 2): <M>{'v_{\\text{king}} - v_{\\text{man}} + v_{\\text{woman}} \\approx v_{\\text{queen}}'}</M>{' '}
        works because “gender” and “royalty” are roughly separate directions. Why would a transformer favour linear
        features? Because everything downstream reads the stream through linear maps (<M>{'W_Q, W_K, W_V'}</M>, the
        MLP’s input matrix, <M>{'W_U'}</M>). A feature stored as a direction can be read by any later component with a
        single dot product; a feature stored in some curved, nonlinear way would need extra layers to decode.
      </p>
      <p>
        Note what the hypothesis does <em>not</em> say: features do not have to line up with individual{' '}
        <strong>neurons</strong> (coordinates of the MLP hidden layer). Looking at single neurons, you mostly find{' '}
        <strong>polysemantic</strong> ones — a neuron that fires for academic citations, Korean text and HTTP headers.
        The next two sections explain why, and what to do about it.
      </p>
      <Help title="Not everything is a straight line">
        <p>
          The hypothesis is an approximation, not a law. Some features are clearly <em>multi-dimensional</em>: days of
          the week and months of the year have been found arranged on circles in a 2-D subspace (Engels et al., 2024),
          which makes “Tuesday + 2 days” a rotation. Numbers seem to be represented partly with periodic (Fourier-like)
          components. These are still <em>low-dimensional linear subspaces</em>, so the toolbox mostly still applies —
          but “one concept = one vector” is too simple.
        </p>
      </Help>

      <h2>Circuits: induction heads and in-context learning</h2>
      <p>
        If features are the variables, <strong>circuits</strong> are the code: specific heads and MLPs that read some
        features and write others. The best-understood circuit in transformers is the <strong>induction head</strong>{' '}
        (Elhage, Olsson et al., Anthropic 2021–22). It implements the rule:
      </p>
      <Callout kind="info" title="The induction rule">
        If the current token is <code>A</code>, look back for an earlier occurrence of <code>A</code>, and predict the
        token that came <em>after</em> it. “… Harry Potter … Harry” → predict “Potter”.
      </Callout>
      <p>
        It takes <strong>two heads in different layers</strong> working together — a single attention layer cannot do
        it, because the query (current token <code>A</code>) has to match a key that encodes “the token <em>before</em>{' '}
        me was <code>A</code>”:
      </p>
      <ol>
        <li>
          A <strong>previous-token head</strong> in an earlier layer attends from each position to the position just
          before it (an easy pattern with RoPE, chapter 4) and copies that token’s identity into the stream. Now the
          stream at “Potter” also says “preceded by Harry”.
        </li>
        <li>
          The <strong>induction head</strong> in a later layer uses the current token (“Harry”) as its query and those
          “preceded by …” features as keys. Its QK circuit matches “Harry” against “preceded by Harry”, so it attends to
          the earlier “Potter”; its OV circuit copies “Potter” into the stream, where <M>{'W_U'}</M> turns it into a
          high logit. The K vector depends on the output of the earlier head, which is called <em>K-composition</em>.
        </li>
      </ol>
      <p>
        Why it matters: induction heads appear abruptly early in training, in a visible “bump” of the loss curve, at
        the same moment the model’s ability to use long context (loss on token 500 vs token 50) improves sharply. They
        are the simplest mechanism behind <strong>in-context learning</strong> (chapter 3’s motivation for attention):
        copying and continuing patterns from the prompt. Fancier versions match on <em>meaning</em> rather than exact
        tokens (“fuzzy” induction, translation, few-shot examples), and they are a good part of why few-shot prompts
        work at all.
      </p>
      <Help title="Other circuits that have been traced">
        <ul>
          <li>
            <strong>Indirect object identification</strong> (Wang et al., 2022) in GPT-2 small: “When Mary and John went
            to the store, John gave a drink to” → “Mary”. About 26 heads in classes like duplicate-token heads,
            S-inhibition heads and name-mover heads.
          </li>
          <li>
            <strong>Greater-than</strong> in GPT-2: “The war lasted from 1732 to 17” → predicts years after 32, via MLPs
            that boost the right range of number tokens.
          </li>
          <li>
            <strong>Modular addition</strong> in a small trained network (Nanda et al., 2023): the network learned to
            add mod 113 using discrete Fourier features and trig identities — a circuit found by reading the weights,
            then confirmed by ablating the frequencies.
          </li>
        </ul>
      </Help>

      <h2>Superposition: more features than dimensions</h2>
      <p>
        A model with <M>{'d = 4096'}</M> needs to know about far more than 4,096 concepts — every person, programming
        language, legal concept, mood. If features had to be orthogonal, it could hold at most <M>d</M> of them. The{' '}
        <strong>superposition hypothesis</strong> (Elhage et al., “Toy Models of Superposition”, 2022): the model stores{' '}
        <em>many more</em> features than dimensions, as directions that are only <em>nearly</em> orthogonal, and
        tolerates a little interference between them. It works because features are <strong>sparse</strong>: any given
        token activates only a handful.
      </p>
      <h3>Worked example: 3 features in 2 dimensions</h3>
      <p>
        Put three unit directions 120° apart in a 2-D plane:
      </p>
      <MB>{'u_1 = (1,\\ 0), \\quad u_2 = (-\\tfrac12,\\ \\tfrac{\\sqrt3}{2}), \\quad u_3 = (-\\tfrac12,\\ -\\tfrac{\\sqrt3}{2}), \\qquad u_i \\cdot u_j = -\\tfrac12 \\ (i \\ne j)'}</MB>
      <p>
        Store features by <M>{'x = \\sum_f a_f u_f'}</M> and read them back by <M>{'\\hat a_f = \\text{ReLU}(u_f \\cdot x)'}</M>:
      </p>
      <table>
        <thead>
          <tr>
            <th>active features</th>
            <th>x</th>
            <th>u₁·x, u₂·x, u₃·x</th>
            <th>after ReLU</th>
            <th>verdict</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>only f₁ = 1</td>
            <td>(1, 0)</td>
            <td>1, −0.5, −0.5</td>
            <td>1, 0, 0</td>
            <td>perfect</td>
          </tr>
          <tr>
            <td>only f₂ = 1</td>
            <td>(−0.5, 0.866)</td>
            <td>−0.5, 1, −0.5</td>
            <td>0, 1, 0</td>
            <td>perfect</td>
          </tr>
          <tr>
            <td>f₁ = f₂ = 1</td>
            <td>(0.5, 0.866)</td>
            <td>0.5, 0.5, −1</td>
            <td>0.5, 0.5, 0</td>
            <td>interference: both halved</td>
          </tr>
        </tbody>
      </table>
      <p>
        Three features in two dimensions, recovered exactly <em>as long as only one is active at a time</em>. The
        negative interference is clipped away by the nonlinearity; the cost only shows up when features co-occur. If
        each feature is active on, say, 1% of tokens, two co-occurring is rare, so the trade is worth it.
      </p>
      <p>
        In high dimensions this gets dramatically better. Random unit vectors in <M>{'\\mathbb{R}^d'}</M> have dot
        products of typical size <M>{'1/\\sqrt d'}</M> — for <M>{'d = 4096'}</M>, about 0.016. And the number of
        vectors you can pack with all pairwise <M>{'|\\cos| < \\varepsilon'}</M> grows <em>exponentially</em> in{' '}
        <M>d</M> (roughly <M>{'e^{c\\, d\\, \\varepsilon^2}'}</M>, the Johnson–Lindenstrauss phenomenon). A 4096-wide
        stream can hold millions of nearly-orthogonal directions. Superposition is also why single neurons are
        polysemantic: each feature’s direction is spread over many neurons, and each neuron participates in many
        features.
      </p>
      <PyRunner
        title="Toy superposition: 2,000 features in 256 dimensions"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)

          d, n = 256, 2000                                  # 2000 features, 256-dim stream
          U = rng.standard_normal((n, d))
          U /= np.linalg.norm(U, axis=1, keepdims=True)     # random unit directions

          G = U @ U.T
          np.fill_diagonal(G, 0)
          print(f"{n} directions in {d} dims: mean |cos| = {np.abs(G).mean():.3f}, "
                f"max |cos| = {np.abs(G).max():.3f}  (1/sqrt(d) = {1/np.sqrt(d):.3f})")

          def trial(k, trials=200, thresh=0.5):
              hits = false_pos = 0
              for _ in range(trials):
                  active = rng.choice(n, size=k, replace=False)
                  a = np.zeros(n)
                  a[active] = rng.uniform(1, 2, size=k)     # k features "on"
                  x = a @ U                                 # write: sum of directions
                  read = U @ x                              # read: dot with every direction
                  found = np.flatnonzero(read > thresh)     # ReLU-with-bias style detector
                  hits += np.isin(active, found).sum()
                  false_pos += (~np.isin(found, active)).sum()
              return hits / (k * trials), false_pos / trials

          for k in [1, 3, 10, 30, 100]:
              rec, fp = trial(k)
              print(f"k = {k:3d} active: recall {rec:.2f}, false positives per input {fp:6.1f}")
        `}
      />
      <p>
        Run it and change <code>d</code>, <code>n</code> and the threshold. With one or three active features, nearly
        everything is recovered with almost no false alarms — eight times more features than dimensions, for free.
        As <code>k</code> grows, the interference terms add up like a random walk (about{' '}
        <M>{'\\sqrt{k}/\\sqrt{d}'}</M> times the feature size) and false positives climb. Sparsity is what pays for
        superposition. Doubling <code>d</code> lets you pack many more features at the same error.
      </p>

      <h2>Sparse autoencoders: un-mixing the features</h2>
      <p>
        If the stream is a sparse sum of many feature directions, we can try to recover them with{' '}
        <strong>dictionary learning</strong>: learn an overcomplete set of directions (a dictionary) such that every
        activation is a sparse combination of them. The workhorse is the <strong>sparse autoencoder (SAE)</strong>{' '}
        (Bricken et al. 2023; Cunningham et al. 2023), trained on billions of residual-stream vectors from a frozen
        model:
      </p>
      <MB>{'f(x) = \\text{ReLU}\\big(W_{\\text{enc}}(x - b_{\\text{dec}}) + b_{\\text{enc}}\\big) \\in \\mathbb{R}^{m}, \\qquad \\hat x = W_{\\text{dec}}\\, f(x) + b_{\\text{dec}}'}</MB>
      <MB>{'\\mathcal{L} = \\underbrace{\\lVert x - \\hat x \\rVert^2}_{\\text{reconstruct}} \\; + \\; \\lambda \\underbrace{\\textstyle\\sum_i f_i(x)\\, \\lVert W_{\\text{dec},:,i} \\rVert}_{\\text{be sparse}}'}</MB>
      <p>
        The dictionary size <M>m</M> is much larger than <M>d</M> — 16× to 256× or more; Anthropic’s 2024 SAEs on
        Claude 3 Sonnet had up to ~34 million features. The L1 penalty (or a hard <strong>TopK</strong> rule: keep only
        the <M>k</M> largest, e.g. <M>{'k = 64'}</M>) forces each input to be explained by a few active latents. Each
        column of <M>{'W_{\\text{dec}}'}</M> is a candidate feature direction; the matching row of{' '}
        <M>{'W_{\\text{enc}}'}</M> is its detector.
      </p>
      <Code lang="python" title="A minimal TopK SAE (PyTorch)">{`
        class TopKSAE(nn.Module):
            def __init__(self, d=4096, m=65536, k=64):
                super().__init__()
                self.enc = nn.Linear(d, m)
                self.dec = nn.Linear(m, d)
                self.k = k
            def forward(self, x):
                pre = self.enc(x - self.dec.bias)
                top = pre.topk(self.k, dim=-1)                       # keep k latents per token
                f = torch.zeros_like(pre).scatter(-1, top.indices, top.values.relu())
                return self.dec(f), f

        # train on cached activations from ONE layer of a frozen model
        x_hat, f = sae(acts)                  # acts: [batch, 4096]
        loss = ((acts - x_hat) ** 2).sum(-1).mean()
      `}</Code>
      <h3>What the features look like</h3>
      <p>
        You interpret a latent by collecting the text snippets that activate it most (and, increasingly, by having an
        LLM write a label and scoring that label’s predictions). Many are strikingly clean and{' '}
        <strong>monosemantic</strong>, far more than neurons:
      </p>
      <ul>
        <li>
          concrete: “the Golden Gate Bridge” (in English, other languages <em>and</em> in images for multimodal
          models), “DNA sequences”, “Python <code>import</code> lines”, “base64”;
        </li>
        <li>abstract: “code containing a security vulnerability”, “sycophantic praise”, “inner conflict”, “a secret being kept”;</li>
        <li>
          structural: “inside a quoted string”, “the end of a list item”, “this token is the second number in an
          addition”.
        </li>
      </ul>
      <Callout kind="tip" title="Golden Gate Claude">
        In May 2024 Anthropic clamped the “Golden Gate Bridge” SAE feature to a large value inside Claude 3 Sonnet. The
        model then brought the bridge into every answer and even described <em>itself</em> as the bridge. It was a
        vivid demonstration that a single learned direction is causally used by the model, not just correlated with
        the topic.
      </Callout>
      <Help title="Transcoders, crosscoders, and the problems with plain SAEs">
        <p>
          A plain SAE explains <em>what is in</em> one activation, not <em>how it was computed</em>. A{' '}
          <strong>transcoder</strong> instead learns a sparse replacement for an MLP: it reads the MLP’s input and is
          trained to reproduce the MLP’s <em>output</em> through sparse latents. Then a feature’s effect on later
          features is a clean linear path. <strong>Cross-layer transcoders</strong> let a latent read at one layer and
          write to all later layers; <strong>crosscoders</strong> learn one dictionary shared across several layers or
          even two models (e.g. a base model and its chat version, to see which features fine-tuning added).
        </p>
        <p>
          Known issues: <em>dead</em> latents that never fire; <em>feature splitting</em> (a bigger SAE splits “bird”
          into “songbird”, “seabird”…, so there is no single right size); <em>feature absorption</em> (a “starts with
          S” latent silently fails on “snake” because a “snake” latent absorbed it); and the{' '}
          <strong>reconstruction gap</strong> — splicing the SAE’s <M>{'\\hat x'}</M> back into the model typically
          raises the language-model loss noticeably, so part of the computation lives in the unexplained “dark matter”
          error term.
        </p>
      </Help>

      <h2>Attribution graphs: tracing a whole computation</h2>
      <p>
        Combine the pieces: replace every MLP with a cross-layer transcoder, freeze the attention patterns for one
        prompt, and the model becomes (for that prompt) a graph of sparse, interpretable features connected by linear
        edges. An <strong>attribution graph</strong> (Anthropic’s “circuit tracing” work, 2025) records how much each
        active feature contributes to each later feature and to the output logit, then prunes to the important paths.
        Error terms are kept as explicit nodes, so you can see how much is left unexplained.
      </p>
      <p>Examples reported on Claude 3.5 Haiku include:</p>
      <ul>
        <li>
          <strong>Two-hop reasoning</strong>: “the capital of the state containing Dallas is” → features for “Texas”
          activate in the middle, then feed “Austin”. The intermediate step is really computed internally, not
          skipped.
        </li>
        <li>
          <strong>Planning in poetry</strong>: when writing a rhyming couplet, features for candidate rhyme words
          (“rabbit”) become active at the <em>start</em> of the second line, before any of it is written, and steer the
          words leading up to them.
        </li>
        <li>
          <strong>Arithmetic</strong>: 36 + 59 is computed by parallel paths — one estimating the rough magnitude, one
          computing the last digit exactly — yet asked how it did it, the model describes the school carry algorithm.
          Its explanation of its own reasoning was not faithful to the mechanism.
        </li>
      </ul>

      <h2>Activation patching: from correlation to causation</h2>
      <p>
        Everything so far finds candidates. To show a component actually <em>matters</em>, you intervene. The standard
        experiment is <strong>activation patching</strong> (also called causal tracing or interchange intervention):
      </p>
      <ol>
        <li>
          Run a <strong>clean</strong> prompt (“The Eiffel Tower is in the city of” → Paris) and a{' '}
          <strong>corrupted</strong> one that differs minimally (“The Colosseum is in the city of” → Rome). Cache all
          activations.
        </li>
        <li>
          Re-run the corrupted prompt, but <em>overwrite</em> one activation — one head’s output, one MLP at one
          position, or one SAE feature — with its value from the clean run.
        </li>
        <li>
          Measure how much of the clean behaviour comes back, e.g. the logit difference{' '}
          <M>{'\\text{logit}(\\text{Paris}) - \\text{logit}(\\text{Rome})'}</M>, normalised so 0 = corrupted and 1 =
          clean.
        </li>
      </ol>
      <Code lang="python" title="Patching one layer’s residual stream at one position (pseudocode)">{`
        clean_cache = run_with_cache(model, clean_tokens)

        def patch_hook(resid, layer, pos):
            resid[:, pos] = clean_cache[layer][:, pos]     # transplant clean activation
            return resid

        for layer in range(n_layers):
            for pos in range(seq_len):
                logits = run_with_hooks(model, corrupt_tokens, hook=(layer, pos, patch_hook))
                score[layer, pos] = (ld(logits) - ld_corrupt) / (ld_clean - ld_corrupt)
      `}</Code>
      <p>
        The resulting layer × position heat-map shows where the decisive information sits. ROME (Meng et al., 2022)
        used this to find that factual associations flow through middle-layer MLPs at the <em>last token of the
        subject</em> (“Tower”), and then edited a single MLP matrix to make the model believe the Eiffel Tower is in
        Rome. Variants: <strong>ablation</strong> (replace with zero or the mean — cruder, can push the model
        off-distribution), and <strong>attribution patching</strong>, a first-order gradient approximation{' '}
        <M>{'(a_{\\text{clean}} - a_{\\text{corr}}) \\cdot \\partial \\text{metric} / \\partial a'}</M> that scores every
        component in one backward pass instead of one forward pass each.
      </p>

      <h2>Steering vectors and the refusal direction</h2>
      <p>
        If concepts are directions, you can <strong>steer</strong> a model by adding a direction to the residual stream
        during generation — no fine-tuning, just one vector addition per layer per token:
      </p>
      <MB>{'x_\\ell \\;\\leftarrow\\; x_\\ell + \\alpha\\, v, \\qquad v = \\overline{x_\\ell}\\big|_{\\text{concept}} - \\overline{x_\\ell}\\big|_{\\text{baseline}}'}</MB>
      <p>
        The simplest recipe is the <strong>difference of means</strong>: average the activations at layer{' '}
        <M>{'\\ell'}</M> over prompts that show a behaviour (e.g. enthusiastic replies) and over ones that don’t, and
        subtract. Adding <M>{'\\alpha v'}</M> with <M>{'\\alpha'}</M> of a few times the typical projection pushes the
        model towards the behaviour; negative <M>{'\\alpha'}</M> pushes away. Too large an <M>{'\\alpha'}</M> breaks
        fluency. Contrastive activation addition and “persona vectors” (for traits like sycophancy or making things up)
        are refinements of the same idea, and such vectors can also be used as <em>monitors</em>: watch the projection
        onto them during deployment or training.
      </p>
      <p>
        The most striking case is <strong>refusal</strong>. Arditi et al. (2024) found that across many open chat
        models, refusing harmful requests is mediated by essentially <strong>one direction</strong>{' '}
        <M>{'\\hat r'}</M> (difference of means between harmful and harmless instructions). Projecting it out of every
        layer’s output,
      </p>
      <MB>{'x \\;\\leftarrow\\; x - (\\hat r^\\top x)\\, \\hat r,'}</MB>
      <p>
        makes the model comply with requests it used to refuse; <em>adding</em> it makes the model refuse harmless
        ones (“I can’t help with writing a poem about cats”). Baking the projection into the weights (orthogonalising
        each matrix that writes to the stream) is the community technique known as <strong>abliteration</strong>.
      </p>
      <Callout kind="warn" title="What this says about post-training">
        The preference tuning and safety training of chapter 9 can produce behaviour that sits in a thin,
        low-dimensional “switch” on top of capabilities that are still fully present. That is good for understanding
        and for monitoring — and a reason why open-weight models cannot rely on refusal training alone as a safety
        guarantee: anyone with the weights can find and remove the direction in minutes.
      </Callout>

      <h2>Honest limits</h2>
      <table>
        <thead>
          <tr>
            <th>limit</th>
            <th>why it matters</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Faithfulness</td>
            <td>
              An SAE feature is a <em>model of</em> the model. Its label is a human (or LLM) guess from top activations
              and can be wrong for the weak activations that make up most of its use. Reconstruction error means some
              computation is simply not captured.
            </td>
          </tr>
          <tr>
            <td>Illusions</td>
            <td>
              Patching and steering can succeed by pushing activations off-distribution or by activating a dormant
              pathway the model doesn’t normally use. Interpretations need several independent lines of evidence.
            </td>
          </tr>
          <tr>
            <td>Scale and cost</td>
            <td>
              SAEs for a frontier model mean caching billions of activations and training dictionaries with tens of
              millions of latents — per layer. Attribution graphs are built one prompt at a time and still take a human
              hours to read.
            </td>
          </tr>
          <tr>
            <td>Coverage</td>
            <td>
              Attention is usually frozen rather than explained; long chains of reasoning across thousands of tokens,
              and new architectures (MoE routing, linear attention), are far less studied.
            </td>
          </tr>
          <tr>
            <td>No ground truth</td>
            <td>
              There is no agreed definition of a “true” feature. Different SAE sizes give different, equally valid
              decompositions.
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        Still, the field has moved from “neural nets are black boxes” to reading recognisable concepts, plans and
        algorithms out of production-scale models, and the cheap tools — probes, logit lens, difference-of-means
        directions, patching — run on a laptop for any small open model.
      </p>

      <h2>Summary</h2>
      <ul>
        <li>The residual stream is a sum of component outputs, so linear read-outs and edits are the natural tools.</li>
        <li>Linear probes show what is decodable at each layer; confirm with an intervention before claiming it is used.</li>
        <li>The logit lens applies the unembedding to intermediate layers and shows predictions forming gradually.</li>
        <li>Features ≈ directions (linear representation hypothesis); circuits connect them. Induction heads (two composed heads) power copying and much of in-context learning.</li>
        <li>Superposition packs many more sparse features than dimensions into nearly-orthogonal directions, which is why neurons are polysemantic.</li>
        <li>Sparse autoencoders and transcoders recover monosemantic features; attribution graphs trace them through a prompt.</li>
        <li>Activation patching tests causality; steering vectors and the refusal direction show behaviour can be controlled by single directions.</li>
        <li>All of it is approximate: labels can mislead, reconstructions are imperfect, and it is expensive at scale.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A linear probe on layer 12 predicts whether a statement is true with 90% held-out accuracy. What can you conclude?',
    options: [
      'Truth is linearly decodable from layer 12; whether the model actually uses that direction needs an intervention to show',
      'The model uses this direction to decide what to output',
      'Layer 12 contains a neuron dedicated to truth',
      'Nothing — probes on frozen models are meaningless',
    ],
    answer: 0,
    explain: 'A probe measures presence, not use. To show the model relies on the direction, remove or patch it and check the behaviour changes. And a linear direction is generally spread over many neurons, not one.',
  },
  {
    type: 'mcq',
    prompt: 'Why does an induction head need a **previous-token head** in an earlier layer?',
    options: [
      'The key at the earlier “Potter” must encode “preceded by Harry”, which only exists after a head has copied the previous token into that position',
      'Attention cannot look backwards without a previous-token head',
      'The previous-token head computes the softmax for the induction head',
      'It prevents the induction head from attending to the current token',
    ],
    answer: 0,
    explain: 'The induction head’s query is the current token “Harry”. It must match a key that says “the token before me was Harry”. That information is written into the stream at “Potter” by an earlier previous-token head — K-composition across two layers.',
  },
  {
    type: 'mcq',
    prompt: 'Three features are stored at 120° in 2-D ($u_i \\cdot u_j = -\\tfrac12$) and read with $\\text{ReLU}(u_f \\cdot x)$. If features 1 and 2 are both active with value 1, what is read out?',
    options: ['0.5, 0.5, 0', '1, 1, 0', '1, 1, −1', '0.5, 0.5, −1'],
    answer: 0,
    explain: '$x = u_1 + u_2 = (0.5, 0.866)$. Dot products: $u_1 \\cdot x = 1 - 0.5 = 0.5$, the same for $u_2$, and $u_3 \\cdot x = -0.5 - 0.5 = -1$, which ReLU clips to 0. The interference halves both active features — the price of superposition when features co-occur.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** true statements about the refusal direction and steering.',
    options: [
      'It can be estimated as the difference of mean activations on harmful vs harmless instructions',
      'Projecting it out, $x \\leftarrow x - (\\hat r^\\top x)\\hat r$, makes many chat models stop refusing',
      'Adding it can make a model refuse harmless requests',
      'It can only be removed by retraining the model with RLHF',
    ],
    answer: [0, 1, 2],
    explain: 'Arditi et al. (2024) found refusal is mediated by roughly one direction, found by a difference of means. Ablating it removes refusal and adding it induces refusal. No retraining is needed: the projection can even be folded into the weights (“abliteration”).',
  },
];
