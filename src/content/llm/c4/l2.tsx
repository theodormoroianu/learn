import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { TransformerRopeWidget } from '../../../widgets/llm/TransformerRope';

export default function Lesson() {
  return (
    <>
      <p>
        Here is an uncomfortable fact about the block from the last lesson: it has no idea what order the tokens are in.
        Attention compares every query with every key by content alone, and the FFN and norms act on each position
        separately. Shuffle the input and you just get the same outputs, shuffled. “Dog bites man” and “man bites dog”
        would look identical. This lesson covers how models inject word order — from the original sinusoids to{' '}
        <strong>rotary position embeddings (RoPE)</strong>, which nearly every 2024–2026 LLM uses.
      </p>

      <h2>The problem: attention is a bag of tokens</h2>
      <p>
        Recall from chapter 3 that attention is <em>permutation-equivariant</em>: permuting the rows of <M>X</M> permutes
        the rows of the output in the same way and changes nothing else. A score <M>{'q_i \\cdot k_j'}</M> depends on what
        tokens <M>i</M> and <M>j</M> <em>are</em>, never on <em>where</em> they are. But order carries meaning everywhere
        in language: grammar, who-did-what-to-whom, the fact that the previous token usually matters most.
      </p>
      <p>
        There are two broad strategies. <strong>Absolute</strong> schemes give each position <M>p</M> a vector that is
        added to the token embedding once, at the bottom. <strong>Relative</strong> schemes modify attention itself so
        that the score between <M>i</M> and <M>j</M> depends on the offset <M>{'i - j'}</M>. RoPE is technically the
        second kind, implemented in the style of the first.
      </p>
      <Help title="Doesn’t the causal mask already reveal positions?">
        <p>
          Partly. With a causal mask, token 1 attends to one key, token 100 to a hundred. A head that attends uniformly
          therefore produces averages whose statistics depend on position, and the network can learn to decode “roughly
          where am I” from that. Experiments (Kazemnejad et al., 2023) showed decoder-only models with{' '}
          <strong>no positional encoding (NoPE)</strong> can train surprisingly well.
        </p>
        <p>
          But it is an indirect, blurry signal, especially for precise relative positions (“the token just before me”)
          far into a long context. In practice explicit position information trains faster and better — though some
          recent models deliberately leave a fraction of their layers as NoPE (see the end of this lesson).
        </p>
      </Help>

      <h2>Learned absolute position embeddings</h2>
      <p>
        The simplest idea: a second embedding table <M>{'P \\in \\mathbb{R}^{n_{\\max} \\times d}'}</M>, one learned
        vector per position, added to the token embedding: <M>{'x_0[p] = E[\\text{token}_p] + P[p]'}</M>. GPT-2 did this
        with <M>{'n_{\\max} = 1{,}024'}</M> and <M>{'d = 768'}</M> — 786 k parameters.
      </p>
      <p>
        It works, but with two flaws. Position 1,025 simply does not exist: the model cannot run on longer inputs at
        all. And each position is learned independently, so “position 700” and “position 701” only end up similar if the
        data teaches it; rarely seen late positions are poorly trained. Nothing in the parameterisation says that{' '}
        <em>distance</em> is what usually matters.
      </p>

      <h2>Sinusoidal position encodings</h2>
      <p>
        The original transformer instead used a fixed, parameter-free code. Dimension pairs oscillate at geometrically
        spaced frequencies:
      </p>
      <MB>{'PE(p, 2i) = \\sin\\!\\left(\\frac{p}{10000^{2i/d}}\\right), \\qquad PE(p, 2i+1) = \\cos\\!\\left(\\frac{p}{10000^{2i/d}}\\right)'}</MB>
      <p>
        Think of a clock with <M>{'d/2'}</M> hands. The first hand turns once every <M>{'2\\pi \\approx 6.3'}</M>{' '}
        positions, the last one once every ~63,000 (for large <M>d</M>). Fast hands pin down the exact position locally,
        slow hands tell you roughly where you are in a long text — like the bits of a binary counter, but smooth.
      </p>
      <p>
        The clever property: for a fixed offset <M>k</M>, the encoding at <M>{'p + k'}</M> is a{' '}
        <em>rotation</em> of the encoding at <M>p</M>, in every pair:
      </p>
      <MB>{'\\begin{pmatrix} \\sin((p+k)\\omega) \\\\ \\cos((p+k)\\omega) \\end{pmatrix} = \\begin{pmatrix} \\cos k\\omega & \\sin k\\omega \\\\ -\\sin k\\omega & \\cos k\\omega \\end{pmatrix} \\begin{pmatrix} \\sin p\\omega \\\\ \\cos p\\omega \\end{pmatrix}'}</MB>
      <p>
        So relative offsets are, in principle, easy for the network to compute. In practice the code is simply{' '}
        <em>added</em> to the token embedding and then mixed by every projection, so the clean rotation structure is
        muddled by the time it reaches a dot product. RoPE keeps that structure exactly where it is needed.
      </p>

      <h2>Relative position biases: T5 and ALiBi</h2>
      <p>
        If distance is what matters, why not put it straight into the attention score? Relative schemes add a term that
        depends only on the offset <M>{'i - j'}</M>:
      </p>
      <MB>{'s_{ij} = \\frac{q_i \\cdot k_j}{\\sqrt{d_{\\text{head}}}} + b(i - j)'}</MB>
      <table>
        <thead>
          <tr>
            <th>scheme</th>
            <th>bias <M>{'b(i-j)'}</M></th>
            <th>used by</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>T5 relative bias</td>
            <td>a learned scalar per head per distance bucket (exact for small offsets, log-spaced buckets for large)</td>
            <td>T5, Flan-T5</td>
          </tr>
          <tr>
            <td>ALiBi</td>
            <td>
              a fixed linear penalty <M>{'-m_h (i - j)'}</M>, with a different slope <M>{'m_h'}</M> per head
            </td>
            <td>BLOOM, MPT</td>
          </tr>
        </tbody>
      </table>
      <p>
        ALiBi says “the farther away, the less attention”, with some heads very local (steep slope) and some nearly
        global (shallow slope). It extrapolates gracefully to longer inputs, but it hard-codes a recency preference and
        cannot express “attend to exactly 3 tokens back” as sharply. Both schemes lost out to RoPE.
      </p>

      <h2>Rotary position embeddings (RoPE)</h2>
      <p>
        RoPE (Su et al., 2021) makes the score depend on relative position <em>by construction</em>, using rotations.
        Split each query and key vector (per head) into pairs of dimensions. In each pair, rotate the query of the token at
        position <M>m</M> by angle <M>{'m\\theta'}</M>, and the key of the token at position <M>n</M> by{' '}
        <M>{'n\\theta'}</M>:
      </p>
      <MB>{'R(\\alpha) = \\begin{pmatrix} \\cos\\alpha & -\\sin\\alpha \\\\ \\sin\\alpha & \\cos\\alpha \\end{pmatrix}, \\qquad \\tilde q_m = R(m\\theta)\\, q, \\qquad \\tilde k_n = R(n\\theta)\\, k'}</MB>
      <p>
        Rotations preserve lengths, and the dot product of two vectors depends only on their lengths and the angle
        between them. Rotating one by <M>{'m\\theta'}</M> and the other by <M>{'n\\theta'}</M> changes the angle between
        them by exactly <M>{'(m-n)\\theta'}</M>:
      </p>
      <MB>{'\\tilde q_m \\cdot \\tilde k_n = q^\\top R(m\\theta)^\\top R(n\\theta)\\, k = q^\\top R\\big((n-m)\\theta\\big)\\, k'}</MB>
      <p>
        The absolute positions have cancelled. Only the offset survives — yet we never had to compute anything pairwise:
        each token’s <M>q</M> and <M>k</M> is rotated once, according to its own position.
      </p>

      <h3>Worked example</h3>
      <p>
        One pair, <M>{'\\theta = 0.5'}</M> rad, <M>{'q = k = (1, 0)'}</M> (unrotated score 1).
      </p>
      <table>
        <thead>
          <tr>
            <th>query pos m</th>
            <th>key pos n</th>
            <th>q angle</th>
            <th>k angle</th>
            <th>score <M>{'\\cos((m-n)\\theta)'}</M></th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>3</td>
            <td>1</td>
            <td>1.5</td>
            <td>0.5</td>
            <td>cos 1.0 = 0.540</td>
          </tr>
          <tr>
            <td>10</td>
            <td>8</td>
            <td>5.0</td>
            <td>4.0</td>
            <td>cos 1.0 = 0.540</td>
          </tr>
          <tr>
            <td>5</td>
            <td>5</td>
            <td>2.5</td>
            <td>2.5</td>
            <td>cos 0 = 1.000</td>
          </tr>
          <tr>
            <td>7</td>
            <td>1</td>
            <td>3.5</td>
            <td>0.5</td>
            <td>cos 3.0 = −0.990</td>
          </tr>
        </tbody>
      </table>
      <p>
        Same offset, same score, wherever the pair sits in the text. In a real head <M>q</M> and <M>k</M> are not
        identical, so the score is <M>{'|q||k|\\cos(\\varphi + (m-n)\\theta)'}</M>, where <M>{'\\varphi'}</M> is their
        content angle: the model can learn queries that “line up” with keys at a particular offset.
      </p>

      <h3>Many frequencies</h3>
      <p>
        A single frequency is ambiguous — offsets 2 and <M>{'2 + 2\\pi/\\theta'}</M> look the same. So, like the
        sinusoids, RoPE uses a different frequency for each of the <M>{'d_{\\text{head}}/2'}</M> pairs:
      </p>
      <MB>{'\\theta_i = \\text{base}^{-2i/d_{\\text{head}}}, \\qquad i = 0, 1, \\dots, d_{\\text{head}}/2 - 1'}</MB>
      <p>
        For <M>{'d_{\\text{head}} = 128'}</M> (64 pairs), the wavelength <M>{'2\\pi/\\theta_i'}</M> of each pair is:
      </p>
      <table>
        <thead>
          <tr>
            <th>pair i</th>
            <th>base 10,000 (Llama 2)</th>
            <th>base 500,000 (Llama 3)</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>0</td><td>6.3 tokens</td><td>6.3 tokens</td></tr>
          <tr><td>16</td><td>63</td><td>167</td></tr>
          <tr><td>32</td><td>628</td><td>4,443</td></tr>
          <tr><td>48</td><td>6,283</td><td>118,000</td></tr>
          <tr><td>63</td><td>54,000</td><td>2.6 M</td></tr>
        </tbody>
      </table>
      <p>
        Fast pairs encode fine local order (“previous token”, “three back”). Slow pairs barely rotate across the whole
        context, so they act almost like position-free channels the model can use for pure content matching. A larger
        base stretches all wavelengths, so that more pairs stay distinguishable — and unambiguous — over a long context;
        that is why Llama 3 raised it to 500,000 and long-context models go higher still.
      </p>

      <TransformerRopeWidget />

      <h2>Where RoPE lives in the model</h2>
      <p>
        RoPE is not added to the embeddings. It is applied <strong>inside every attention layer</strong>, to the queries
        and keys of every head, right after the projections and before the dot product. Values are not rotated — they
        carry content, and position only needs to influence <em>who attends to whom</em>. RoPE has no parameters at all;
        the cos/sin tables are precomputed once.
      </p>
      <Code lang="python" title="RoPE, Llama style (“rotate half”)">{`
        import torch

        def rope_tables(n_ctx, d_head, base=500_000.0):
            inv_freq = base ** (-torch.arange(0, d_head, 2).float() / d_head)   # θ_i, (d_head/2,)
            ang = torch.outer(torch.arange(n_ctx).float(), inv_freq)            # m·θ_i, (n_ctx, d_head/2)
            ang = torch.cat([ang, ang], dim=-1)                                  # (n_ctx, d_head)
            return ang.cos(), ang.sin()

        def rotate_half(x):                    # pairs dimension j with j + d_head/2
            x1, x2 = x.chunk(2, dim=-1)
            return torch.cat([-x2, x1], dim=-1)

        def apply_rope(x, cos, sin):           # x: (B, h, n, d_head)
            return x * cos + rotate_half(x) * sin

        # inside CausalSelfAttention.forward, after splitting heads:
        #   q = apply_rope(q, cos[pos], sin[pos])
        #   k = apply_rope(k, cos[pos], sin[pos])
        #   scores = q @ k.transpose(-2, -1) / math.sqrt(d_head)   ... as before
      `}</Code>
      <p>
        Check the maths on one pair <M>{'(x_j, x_{j+d/2})'}</M>: the output is{' '}
        <M>{'(x_j\\cos - x_{j+d/2}\\sin,\\; x_{j+d/2}\\cos + x_j\\sin)'}</M> — a rotation. The original paper paired
        neighbouring dimensions <M>{'(x_{2i}, x_{2i+1})'}</M> instead; both are equally valid (the projection weights just
        learn a permuted layout), but mixing the conventions when converting checkpoints is a classic bug.
      </p>
      <Callout kind="info" title="RoPE and the KV cache">
        Because each key is rotated by its own absolute position, a key can be rotated <em>once</em>, when its token is
        processed, and stored in the KV cache already rotated. A new token at position 1,000 rotates only its own query
        and key. The relative-position property then emerges in the dot product for free.
      </Callout>

      <h2>Longer contexts: stretching the rotations</h2>
      <p>
        A model trained on 8 k-token sequences has only ever seen rotation offsets up to 8 k. Beyond that, the slow pairs
        reach angles they never saw in training and quality collapses. Because RoPE is just a formula, though, you can
        change the formula and fine-tune briefly:
      </p>
      <table>
        <thead>
          <tr>
            <th>method</th>
            <th>idea</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>position interpolation</td>
            <td>
              divide positions by <M>s</M> (e.g. 4) so a 32 k context maps onto the trained 0–8 k angle range; squeezes
              local resolution too
            </td>
          </tr>
          <tr>
            <td>raise the base (“NTK-aware”)</td>
            <td>a bigger base slows the slow pairs a lot and the fast pairs hardly at all, keeping local order sharp</td>
          </tr>
          <tr>
            <td>YaRN and relatives</td>
            <td>treat each frequency differently: leave fast pairs alone, interpolate slow ones, adjust the softmax temperature</td>
          </tr>
        </tbody>
      </table>
      <p>
        Chapter 7 returns to these when discussing long-context training; for now remember that a config field like{' '}
        <code>rope_theta: 500000</code> or a <code>rope_scaling</code> block is how a model declares its position scheme
        and its context extension.
      </p>
      <Help title="Why does a bigger base help long context?">
        <p>
          A pair is only useful for telling positions apart within one wavelength; after a full turn, offsets alias. With
          base 10,000 and <M>{'d_{\\text{head}} = 128'}</M>, the slowest pair turns once in ~54 k tokens and many middle
          pairs have wavelengths of a few thousand — at 128 k tokens those all wrap around many times. With base 500,000,
          the slowest wavelength is ~2.6 M tokens, so many more pairs give an unambiguous, smoothly varying signal over a
          128 k context.
        </p>
        <p>
          The cost is local resolution in the middle frequencies. The fastest pair (<M>{'\\theta_0 = 1'}</M>) never
          changes, since <M>{'\\text{base}^0 = 1'}</M>, so the finest local order is always preserved.
        </p>
      </Help>

      <h2>2025–2026 variations</h2>
      <ul>
        <li>
          <strong>Partial RoPE</strong>: rotate only a fraction of each head’s dimensions (GPT-NeoX rotated 25%) and leave
          the rest position-free, giving the head explicit content-only channels.
        </li>
        <li>
          <strong>NoPE layers</strong>: interleave layers without positional encoding, e.g. Llama 4’s “iRoPE” drops RoPE in
          every fourth layer. Those layers attend by content over any distance, which helps length generalisation; the
          RoPE layers handle local order.
        </li>
        <li>
          <strong>Decoupled RoPE</strong> in DeepSeek’s MLA: keys are stored compressed, and rotation does not commute
          with the decompression, so a small separate rotated part is carried alongside (chapter 7).
        </li>
        <li>
          <strong>Hybrid models</strong>: linear-attention and state-space layers (like the Gated DeltaProduct layers in
          the Mistral 5 notes) process tokens as a recurrence, so they are order-aware by construction and normally use
          no positional encoding. Positional schemes then only matter for the softmax-attention layers.
        </li>
      </ul>

      <h2>Try it: RoPE in NumPy</h2>
      <p>
        The cell implements RoPE with interleaved pairs, then checks the three properties from this lesson: lengths are
        preserved, the score depends only on the offset, and (on average) a key that matches the query scores lower the
        farther away it is.
      </p>
      <PyRunner
        code={`
          import numpy as np
          rng = np.random.default_rng(0)

          def rope(x, pos, base=10_000.0):
              """x: (n, d_head). Rotate pairs (x[2i], x[2i+1]) by pos * theta_i."""
              n, dh = x.shape
              theta = base ** (-np.arange(0, dh, 2) / dh)       # (dh/2,)
              ang = np.outer(pos, theta)                         # (n, dh/2)
              cos, sin = np.cos(ang), np.sin(ang)
              x1, x2 = x[:, 0::2], x[:, 1::2]
              out = np.empty_like(x)
              out[:, 0::2] = x1 * cos - x2 * sin
              out[:, 1::2] = x1 * sin + x2 * cos
              return out

          dh = 64
          q = rng.normal(size=(1, dh))
          k = rng.normal(size=(1, dh))
          def score(m, n, a=q, b=k):
              return (rope(a, [m]) @ rope(b, [n]).T).item()

          print("length kept:", np.isclose(np.linalg.norm(rope(q, [77])), np.linalg.norm(q)))
          for m, n in [(5, 2), (105, 102), (5005, 5002), (5, 4)]:
              print(f"m={m:5d} n={n:5d} offset={m - n}: score {score(m, n):+.4f}")

          # Same content (key = query) at growing distance: average over random vectors
          qs = rng.normal(size=(200, dh))
          print("\\nkey == query, mean score / |q|^2 by offset:")
          for r in [0, 1, 2, 4, 8, 32, 128, 512, 2048]:
              s = np.mean([(rope(v[None], [r]) @ rope(v[None], [0]).T).item() / (v @ v) for v in qs])
              print(f"  offset {r:5d}: {s:+.3f}")

          # Wavelengths of the pairs for a real head size
          for base in (10_000, 500_000):
              theta = base ** (-np.arange(0, 128, 2) / 128)
              wl = 2 * np.pi / theta
              print(f"\\nbase {base:>7,}: wavelengths (tokens) of pairs 0,16,32,48,63:",
                    np.round(wl[[0, 16, 32, 48, 63]]).astype(int))
        `}
      />
      <p>
        Offsets 3 give identical scores whether the tokens sit at the start or 5,000 tokens in; offset 1 differs. The
        mean score for a matching key starts at 1 and drifts down with distance (with wiggles) — a mild built-in recency
        bias that RoPE gives “for free”, which the model can override through content.
      </p>

      <h2>Summary</h2>
      <ul>
        <li>
          Attention by itself ignores order; position must be injected. Learned absolute embeddings (GPT-2) cannot
          extrapolate; sinusoids are fixed but get muddled by the projections; T5 and ALiBi add a bias on the offset.
        </li>
        <li>
          <strong>RoPE</strong> rotates each pair of query/key dimensions by <M>{'m\\theta_i'}</M>; the dot product then
          depends only on the offset <M>{'m - n'}</M>. It is applied to <M>Q</M> and <M>K</M> (not <M>V</M>) in every
          attention layer, has no parameters, and works with a KV cache of pre-rotated keys.
        </li>
        <li>
          Frequencies <M>{'\\theta_i = \\text{base}^{-2i/d_{\\text{head}}}'}</M> span fast (local) to slow (global) pairs;
          bigger bases (Llama 3: 500,000) and interpolation/YaRN extend the usable context.
        </li>
        <li>
          Modern twists: partial RoPE, interleaved NoPE layers, decoupled RoPE for MLA, and no positional encoding at all
          in recurrent/linear-attention layers.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Without any positional information, what happens if you reverse the order of the input tokens of a (non-causal) self-attention layer?',
    options: [
      'The outputs are the same vectors, in reversed order',
      'All outputs change unpredictably',
      'The outputs are unchanged and in the original order',
      'The layer raises an error',
    ],
    answer: 0,
    explain:
      'Attention is permutation-equivariant: scores depend only on content, so permuting the inputs permutes the outputs. That is why position must be injected.',
  },
  {
    type: 'mcq',
    prompt: 'With RoPE, a query at position 40 and a key at position 37 have score $s$. Which pair of positions gives the same score (same $q$ and $k$ vectors)?',
    options: ['Query at 1,003, key at 1,000', 'Query at 37, key at 40', 'Query at 80, key at 74', 'Query at 40, key at 40'],
    answer: 0,
    explain:
      'The score depends only on $m - n$. Only (1003, 1000) keeps the offset at 3; (37, 40) has offset −3, which is a rotation in the opposite direction.',
  },
  {
    type: 'mcq',
    prompt: 'Which vectors does RoPE rotate?',
    options: ['Queries and keys', 'Queries, keys and values', 'Only the token embeddings', 'The output of the FFN'],
    answer: 0,
    explain:
      'Position only needs to affect the attention scores $q \\cdot k$. Values carry content and are left alone. RoPE is applied in every attention layer, not once at the input.',
  },
  {
    type: 'mcq',
    prompt: 'For $d_{\\text{head}} = 128$ and base 10,000, what is the frequency $\\theta_i$ of pair $i = 32$, and its wavelength?',
    options: ['$0.01$ rad/token, ≈ 628 tokens', '$1$ rad/token, ≈ 6.3 tokens', '$0.5$ rad/token, ≈ 12.6 tokens', '$10^{-4}$ rad/token, ≈ 62,832 tokens'],
    answer: 0,
    explain: '$\\theta_{32} = 10000^{-64/128} = 10000^{-1/2} = 0.01$. Wavelength $= 2\\pi / 0.01 \\approx 628$ tokens.',
  },
  {
    type: 'mcq',
    prompt: 'Why did Llama 3 raise the RoPE base from 10,000 to 500,000?',
    options: [
      'To slow the rotations so positions stay distinguishable across a much longer context',
      'To make the fastest pair rotate faster for sharper local order',
      'Because a larger base adds learnable parameters',
      'To make the values position-dependent',
    ],
    answer: 0,
    explain:
      'All but the fastest pair rotate more slowly with a bigger base, so they alias (wrap around) only at much larger offsets — useful for 128 k-token contexts. $\\theta_0 = 1$ is unchanged.',
  },
];
