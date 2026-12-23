import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { EfficientAttentionKvCacheWidget } from '../../../widgets/llm/EfficientAttentionKvCache';

export default function Lesson() {
  return (
    <>
      <p>
        Chapter 6 ended with an uncomfortable fact: during decoding, a GPU spends most of its time not computing but{' '}
        <em>reading</em> — the weights once per step, and the whole <strong>KV cache</strong> of every sequence in the
        batch. For Llama 3 8B the cache costs 128 KiB per token; a single 128k-token conversation needs about 17 GB,
        more than the model itself. Every byte of that cache is read again for every new token. So the cache sets both
        how many users fit on a GPU and how fast long-context decoding can be.
      </p>
      <p>
        This chapter is about attacking that cost, and attention’s quadratic compute, from every side. This first
        lesson takes the most direct route: keep softmax attention exactly as it is, but <strong>store less per
        token</strong>. There are two ways to do that — let query heads <em>share</em> keys and values (MQA, GQA), or{' '}
        <em>compress</em> them into a small latent vector (MLA). Between them they explain every attention config you
        will meet in a 2026 model card, including the “sparse MQA” layers of the Mistral 5 notes.
      </p>

      <h2>Where the cache comes from</h2>
      <p>
        Recall multi-head attention (chapter 3). For each token <M>t</M> with residual vector{' '}
        <M>{'h_t \\in \\mathbb{R}^{d}'}</M>, every head <M>i</M> computes its own query, key and value:
      </p>
      <MB>{'q_{t,i} = W_Q^{(i)} h_t, \\qquad k_{t,i} = W_K^{(i)} h_t, \\qquad v_{t,i} = W_V^{(i)} h_t, \\qquad o_{t,i} = \\sum_{s \\le t} \\operatorname{softmax}_s\\!\\Big(\\frac{q_{t,i} \\cdot k_{s,i}}{\\sqrt{d_{\\text{head}}}}\\Big)\\, v_{s,i}'}</MB>
      <p>
        The query is used once, at step <M>t</M>. The keys and values are used by <em>every later</em> query, so they are
        cached. With <M>H</M> heads of size <M>{'d_{\\text{head}}'}</M> and <M>L</M> layers, each token leaves behind
      </p>
      <MB>{'\\underbrace{2}_{K,V} \\times L \\times H \\times d_{\\text{head}} \\ \\text{numbers}'}</MB>
      <p>
        Two things in that formula are fixed by the model’s quality needs: the number of layers and the number of{' '}
        <em>query</em> heads (more heads = more independent “questions” per layer). The idea of this lesson is that the
        number of <em>key/value</em> heads does not have to match. Call it <M>{'n_{kv}'}</M>; the cache is then{' '}
        <M>{'2 L\\, n_{kv}\\, d_{\\text{head}}'}</M> numbers per token, and everything below is a way of making{' '}
        <M>{'n_{kv}\\, d_{\\text{head}}'}</M> small.
      </p>
      <Callout kind="info" title="Two separate costs">
        Keep two quantities apart throughout this chapter. <strong>Memory</strong>: how many bytes the cache occupies
        (limits batch size and context length). <strong>Compute / bandwidth per token</strong>: how many cached bytes a
        new token must read and how many score computations it does (limits speed). MQA, GQA and MLA cut both; the
        sparse attention of lesson 2 cuts mostly the second; the linear attention of lesson 3 removes the first
        altogether.
      </Callout>

      <h2>Multi-query attention: one K/V head for everyone</h2>
      <p>
        Noam Shazeer’s 2019 paper “Fast Transformer Decoding: One Write-Head is All You Need” proposed the extreme:
        keep <M>H</M> query heads, but give the layer a <strong>single</strong> key head and a <strong>single</strong>{' '}
        value head that all query heads share. This is <strong>multi-query attention (MQA)</strong>:
      </p>
      <MB>{'k_t = W_K h_t, \\quad v_t = W_V h_t \\quad (\\text{shared}), \\qquad o_{t,i} = \\sum_{s \\le t} \\operatorname{softmax}_s\\!\\Big(\\frac{q_{t,i} \\cdot k_{s}}{\\sqrt{d_{\\text{head}}}}\\Big)\\, v_{s}'}</MB>
      <p>
        Each head still asks its own question (its own <M>{'q_{t,i}'}</M>) and gets its own softmax, so heads can still
        attend to completely different positions. What they lose is the ability to describe each position in their own
        terms: all heads see the same keys and read out the same values. The cache shrinks by a factor of <M>H</M>.
      </p>
      <p>
        Worked example. A layer with 32 heads of 128 dims caches <M>{'2 \\times 32 \\times 128 = 8192'}</M> numbers per
        token in MHA, and <M>{'2 \\times 128 = 256'}</M> in MQA: 32× less. In BF16, over 32 layers, that is 512 KiB
        versus 16 KiB per token, and at 128k tokens 64 GiB versus 2 GiB.
      </p>
      <Help title="Why sharing K/V also makes decoding faster, not just smaller">
        <p>
          At decode time, attention for one token with MHA reads <M>{'H \\times n \\times d_{\\text{head}}'}</M> cached
          numbers (for context length <M>n</M>) and does about two multiply-adds per number read — arithmetic intensity
          around 1 FLOP per byte, hopelessly memory-bound (chapter 6, <em>The KV cache, prefill &amp; decode</em>).
        </p>
        <p>
          With MQA, the same single key matrix is used by all <M>H</M> query heads. The kernel loads each cached key once
          and multiplies it with an <M>{'H \\times d_{\\text{head}}'}</M> block of queries: the read is <M>H</M> times
          smaller, the FLOPs are the same. Intensity rises by a factor of <M>H</M>, so attention moves toward the
          compute-bound regime where GPUs are efficient. GQA gives the same benefit with the group size in place of{' '}
          <M>H</M>.
        </p>
      </Help>
      <p>
        MQA was used in PaLM (2022) and Falcon, but it has two costs. Quality drops measurably at the same size,
        and training can be less stable. And it fights <strong>tensor parallelism</strong> (chapter 5): when a layer’s
        heads are split across, say, 8 GPUs, each GPU needs the keys and values for its query heads — with one K/V head,
        every GPU must hold a full replica of it, so the memory saving partly evaporates on big servers.
      </p>

      <h2>Grouped-query attention: the compromise everyone adopted</h2>
      <p>
        <strong>Grouped-query attention (GQA)</strong> (Ainslie et al., 2023) interpolates between the two. Split the{' '}
        <M>H</M> query heads into <M>g</M> groups; each group shares one K/V head. <M>g = H</M> is MHA, <M>g = 1</M> is
        MQA. With <M>{'g = 8'}</M>, tensor parallelism over 8 GPUs works perfectly: one K/V head per GPU.
      </p>
      <Code lang="python" title="GQA in PyTorch style (one layer, no cache; shapes in comments)">{`
        import torch, torch.nn.functional as F

        def gqa(x, Wq, Wk, Wv, Wo, H=32, g=8, dh=128):
            B, T, d = x.shape
            q = (x @ Wq).view(B, T, H, dh).transpose(1, 2)    # (B, H, T, dh)   32 query heads
            k = (x @ Wk).view(B, T, g, dh).transpose(1, 2)    # (B, g, T, dh)    8 key heads   <- cached
            v = (x @ Wv).view(B, T, g, dh).transpose(1, 2)    # (B, g, T, dh)    8 value heads <- cached
            # each K/V head serves H // g = 4 consecutive query heads
            k = k.repeat_interleave(H // g, dim=1)            # (B, H, T, dh)  a view-like copy, not cached
            v = v.repeat_interleave(H // g, dim=1)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return o.transpose(1, 2).reshape(B, T, H * dh) @ Wo
      `}</Code>
      <p>
        Note what changed relative to MHA: only the shapes of <code>Wk</code> and <code>Wv</code> (now{' '}
        <M>{'d \\times g\\, d_{\\text{head}}'}</M> instead of <M>{'d \\times H d_{\\text{head}}'}</M>). The
        <code> repeat_interleave</code> is only for clarity; real kernels index the shared head directly and never
        materialise the copies. GQA also saves a few parameters, which models usually spend elsewhere.
      </p>
      <p>GQA became the default almost immediately. Some published configurations:</p>
      <table>
        <thead>
          <tr>
            <th>model</th>
            <th>query heads</th>
            <th>K/V heads</th>
            <th>queries per K/V head</th>
            <th>cache vs MHA</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Llama 2 7B</td>
            <td>32</td>
            <td>32 (MHA)</td>
            <td>1</td>
            <td>1×</td>
          </tr>
          <tr>
            <td>Llama 2 70B, Llama 3 70B</td>
            <td>64</td>
            <td>8</td>
            <td>8</td>
            <td>1/8</td>
          </tr>
          <tr>
            <td>Llama 3 8B, Mistral 7B</td>
            <td>32</td>
            <td>8</td>
            <td>4</td>
            <td>1/4</td>
          </tr>
          <tr>
            <td>Qwen3-235B-A22B</td>
            <td>64</td>
            <td>4</td>
            <td>16</td>
            <td>1/16</td>
          </tr>
          <tr>
            <td>Mistral 5 Nano (softmax layers)</td>
            <td>16</td>
            <td>1 (MQA)</td>
            <td>16</td>
            <td>1/16</td>
          </tr>
        </tbody>
      </table>
      <Help title="Converting an MHA checkpoint to GQA (“uptraining”)">
        <p>
          The GQA paper also showed you do not have to train from scratch. Take a trained MHA model, build each group’s
          K/V projection as the <strong>mean</strong> of the projections of the heads in that group, then continue
          training for a small fraction (about 5%) of the original compute. The model recovers most of the MHA quality
          with the GQA cache.
        </p>
        <p>
          Mean-pooling works because heads in a trained model are partly redundant: many key projections span similar
          subspaces. It is a first hint of the idea behind MLA below — the keys and values of all heads together are
          far lower-rank than their raw size suggests.
        </p>
      </Help>
      <p>
        Why does sharing cost so little? Empirically, the keys and values of different heads are highly correlated —
        they are all linear maps of the same residual vector <M>{'h_t'}</M>, and much of what distinguishes heads is in
        the <em>queries</em> (what each head looks for), not in the keys (how each position advertises itself). With 4–8
        queries per K/V head, the quality loss is usually within noise; at 16+ (and MQA) it becomes measurable and is
        compensated elsewhere, for example with bigger heads (Mistral 5 uses 256-dim heads) or more layers.
      </p>

      <EfficientAttentionKvCacheWidget />

      <h2>Multi-head latent attention: compress instead of share</h2>
      <p>
        DeepSeek-V2 (2024) took a different route. Instead of throwing away K/V heads, cache a single small{' '}
        <strong>latent vector</strong> per token and reconstruct every head’s key and value from it:
      </p>
      <MB>{'c_t = W_{DKV}\\, h_t \\in \\mathbb{R}^{d_c}, \\qquad k^{C}_{t,i} = W_{UK}^{(i)} c_t, \\qquad v_{t,i} = W_{UV}^{(i)} c_t'}</MB>
      <p>
        <M>{'W_{DKV}'}</M> is a <strong>down</strong>-projection (D) shared by all heads; <M>{'W_{UK}^{(i)}'}</M> and{' '}
        <M>{'W_{UV}^{(i)}'}</M> are per-head <strong>up</strong>-projections (U). This is a low-rank factorisation of the
        usual key and value matrices, <M>{'W_K^{(i)} = W_{UK}^{(i)} W_{DKV}'}</M>: all heads’ keys and values live in
        one shared <M>{'d_c'}</M>-dimensional subspace. Only <M>{'c_t'}</M> is cached. In DeepSeek-V3: 128 heads of 128
        dims, but <M>{'d_c = 512'}</M>.
      </p>
      <p>
        Unlike MQA, each head still gets its <em>own</em> keys and values — different linear views of the shared
        latent. That is why MLA can be as good as MHA (the DeepSeek-V2 paper reports it slightly <em>better</em> in their
        ablations, while GQA and MQA were worse) with a cache smaller than aggressive GQA.
      </p>
      <h3>The absorption trick: never decompress at decode time</h3>
      <p>
        If you reconstructed all 128 keys and values for every cached token at every step, MLA would be slower, not
        faster. The trick is associativity. The content score of head <M>i</M> is
      </p>
      <MB>{'q_{t,i}^\\top k^{C}_{s,i} = q_{t,i}^\\top W_{UK}^{(i)} c_s = \\big(\\underbrace{W_{UK}^{(i)\\top} q_{t,i}}_{\\text{absorbed query}}\\big)^{\\!\\top} c_s'}</MB>
      <p>
        Multiply the query by <M>{'W_{UK}^{(i)\\top}'}</M> once (it can even be folded into the query projection) and
        score directly against the cached latents. On the value side, the up-projection commutes with the weighted sum:{' '}
        <M>{'\\sum_s a_s W_{UV}^{(i)} c_s = W_{UV}^{(i)} \\sum_s a_s c_s'}</M>, and <M>{'W_{UV}^{(i)}'}</M> can be
        folded into the output projection. So at decode time MLA is literally{' '}
        <strong>MQA with a 512-dim shared key and value</strong> (the latent itself), and 128 query heads that each live
        in that latent space.
      </p>
      <Callout kind="tip" title="MLA is “MQA in disguise” at decode time">
        This view matters for the rest of the chapter. DeepSeek’s sparse attention (lesson 2) runs on MLA “in MQA mode”,
        selecting one set of positions shared by all heads — exactly the pattern the Mistral 5 notes describe for their
        sparse MQA layers. And it explains MLA’s speed: every cached byte is reused by all 128 heads, so attention
        decoding becomes far less memory-bound. During training and prefill, where many queries are processed at once,
        implementations instead decompress K and V, since that is cheaper when <M>T</M> is large.
      </Callout>

      <h3>The RoPE problem and decoupled keys</h3>
      <p>
        There is a catch. RoPE (chapter 4) rotates queries and keys by position-dependent matrices{' '}
        <M>{'R_t, R_s'}</M>. With RoPE applied to the reconstructed key, the score becomes{' '}
        <M>{'q_t^\\top R_t^\\top R_s W_{UK} c_s'}</M>, and a matrix that depends on <M>s</M> now sits between the query
        and <M>{'W_{UK}'}</M>. You can no longer pre-multiply the query once; absorption breaks.
      </p>
      <p>
        DeepSeek’s fix is <strong>decoupled RoPE</strong>: leave the compressed part position-free, and add a small
        extra key that carries position. Each head gets an extra 64-dim query part <M>{'q^R_{t,i}'}</M>, and there is one
        64-dim rotated key <M>{'k^R_s = \\operatorname{RoPE}_s(W_{KR} h_s)'}</M> <em>shared by all heads</em> (MQA-style)
        and cached next to the latent:
      </p>
      <MB>{'\\text{score}_{i}(t, s) = \\frac{\\big(W_{UK}^{(i)\\top} q^{C}_{t,i}\\big)^{\\!\\top} c_s + q^{R\\,\\top}_{t,i}\\, k^R_s}{\\sqrt{128 + 64}}'}</MB>
      <p>
        Cache per token per layer: <M>{'512 + 64 = 576'}</M> numbers. Compare full MHA with the same 128 heads:{' '}
        <M>{'2 \\times 128 \\times 128 = 32{,}768'}</M> — 57× more. Over DeepSeek-V3’s 61 layers in BF16:{' '}
        <M>{'61 \\times 576 \\times 2 \\approx 70'}</M> KB per token, about half of Llama 3 8B’s 128 KiB, for a model
        with 671 B parameters. (Queries are low-rank compressed too, with a 1,536-dim latent, but that only saves
        activation memory and parameters, not cache.)
      </p>
      <p>The cell below builds a tiny MLA layer and checks that the absorbed computation gives the same output.</p>
      <PyRunner
        title="MLA: naive decompression vs absorbed decode"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)
          d, H, dh, dc, dr, T = 64, 4, 16, 24, 8, 10    # width, heads, head dim, latent, rope dim, tokens
          X = rng.normal(size=(T, d))
          W_dkv = rng.normal(size=(dc, d)) / np.sqrt(d)      # down-projection h -> latent c (shared)
          W_uk = rng.normal(size=(H, dh, dc)) / np.sqrt(dc)  # per-head key up-projection
          W_uv = rng.normal(size=(H, dh, dc)) / np.sqrt(dc)  # per-head value up-projection
          W_q  = rng.normal(size=(H, dh, d)) / np.sqrt(d)    # content query (per head)
          W_qr = rng.normal(size=(H, dr, d)) / np.sqrt(d)    # RoPE query (per head)
          W_kr = rng.normal(size=(dr, d)) / np.sqrt(d)       # RoPE key (ONE, shared by all heads)

          def rope(x, pos):                                  # rotate consecutive pairs by pos * theta_i
              th = 10000.0 ** (-np.arange(0, len(x), 2) / len(x))
              c, s = np.cos(pos * th), np.sin(pos * th)
              out = x.copy()
              out[0::2] = x[0::2] * c - x[1::2] * s
              out[1::2] = x[0::2] * s + x[1::2] * c
              return out

          C  = X @ W_dkv.T                                         # (T, dc)  <- cached
          KR = np.stack([rope(W_kr @ X[s], s) for s in range(T)])  # (T, dr)  <- cached
          print("cached numbers per token:", dc + dr, "| MHA would cache:", 2 * H * dh)

          t, scale = T - 1, 1 / np.sqrt(dh + dr)                   # decode the last token
          def softmax(z):
              e = np.exp(z - z.max()); return e / e.sum()

          naive, absorbed = [], []
          for i in range(H):
              q, qr = W_q[i] @ X[t], rope(W_qr[i] @ X[t], t)
              # (a) naive: rebuild this head's keys and values for every cached token
              K, V = C @ W_uk[i].T, C @ W_uv[i].T                  # (T, dh) each
              naive.append(softmax((K @ q + KR @ qr) * scale) @ V)
              # (b) absorbed: move the query into latent space, never build K or V
              q_lat = W_uk[i].T @ q                                # (dc,)
              a = softmax((C @ q_lat + KR @ qr) * scale)
              absorbed.append(W_uv[i] @ (a @ C))                   # weighted latent, then up-project
          print("max |naive - absorbed| =", np.abs(np.array(naive) - np.array(absorbed)).max())
        `}
      />
      <h2>Choosing between them</h2>
      <table>
        <thead>
          <tr>
            <th />
            <th>cached per token per layer</th>
            <th>quality vs MHA</th>
            <th>notes</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>MHA</td>
            <td>
              <M>{'2 H d_{\\text{head}}'}</M>
            </td>
            <td>baseline</td>
            <td>GPT-2/3, Llama 1–2 small models</td>
          </tr>
          <tr>
            <td>GQA</td>
            <td>
              <M>{'2 g\\, d_{\\text{head}}'}</M>
            </td>
            <td>near-identical for 4–8 queries per group</td>
            <td>the default; maps cleanly onto tensor parallelism</td>
          </tr>
          <tr>
            <td>MQA</td>
            <td>
              <M>{'2 d_{\\text{head}}'}</M>
            </td>
            <td>somewhat worse on its own</td>
            <td>popular again in hybrids, where few softmax layers remain</td>
          </tr>
          <tr>
            <td>MLA</td>
            <td>
              <M>{'d_c + d_{\\text{rope}}'}</M>
            </td>
            <td>matches MHA in DeepSeek’s tests</td>
            <td>more complex (absorption, decoupled RoPE); DeepSeek-V2/V3, Kimi K2</td>
          </tr>
        </tbody>
      </table>
      <p>
        Note the row for MQA. When a model keeps softmax attention in only a handful of layers (lesson 4), each of
        those layers can afford to be generous elsewhere — Mistral 5 Nano’s 8 softmax layers use 16 query heads of 256
        dims sharing a single 256-dim key and value, i.e. 512 cached numbers per token per layer, less than MLA’s 576.
      </p>
      <Help title="Other ways to shrink the cache">
        <ul>
          <li>
            <strong>Quantize it.</strong> Storing K and V in FP8 halves the cache with little loss; serving stacks like
            vLLM support it with one flag. 4-bit KV caches exist but need care, because a few outlier channels in the
            keys dominate the scores.
          </li>
          <li>
            <strong>Share across layers.</strong> Cross-layer attention (Brandon et al., 2024) lets adjacent layers
            reuse one layer’s K/V, halving the cache again; YOCO caches K/V once for the whole upper half of the
            network. Less common in open frontier models.
          </li>
          <li>
            <strong>Cache fewer tokens.</strong> Sliding-window layers only keep the last <M>w</M> tokens (next
            lesson).
          </li>
          <li>
            <strong>Cache no tokens.</strong> Linear-attention and state-space layers keep a fixed-size state instead
            (lesson 3).
          </li>
        </ul>
        <p>These combine multiplicatively: a hybrid with few MQA layers and an FP8 cache stacks three of them.</p>
      </Help>

      <h2>Summary</h2>
      <ul>
        <li>
          The KV cache costs <M>{'2 L\\, n_{kv}\\, d_{\\text{head}}'}</M> numbers per token; the number of K/V heads{' '}
          <M>{'n_{kv}'}</M> need not equal the number of query heads.
        </li>
        <li>
          <strong>MQA</strong>: one K/V head for all queries (<M>H</M>× smaller). <strong>GQA</strong>: one per group
          of queries — the standard compromise, usually 8 K/V heads.
        </li>
        <li>
          Sharing K/V also raises decode arithmetic intensity: each cached byte serves several query heads.
        </li>
        <li>
          <strong>MLA</strong> caches a low-rank latent (512 dims in DeepSeek-V3) plus a 64-dim shared RoPE key. With
          the absorption trick it decodes like MQA over the latent; decoupled RoPE keeps absorption possible.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A model has 48 layers, 40 query heads of 128 dims, and GQA with 8 K/V heads. How many bytes does one token add to the BF16 KV cache?',
    options: ['$48 \\times 8 \\times 128 \\times 2$ = 96 KiB', '$2 \\times 48 \\times 8 \\times 128 \\times 2$ = 192 KiB', '$2 \\times 48 \\times 40 \\times 128 \\times 2$ = 960 KiB', '$2 \\times 8 \\times 128 \\times 2$ = 4 KiB'],
    answer: 1,
    explain: 'K and V (×2), for every layer (48), for every K/V head (8, not the 40 query heads), 128 numbers each, 2 bytes each: 196,608 bytes = 192 KiB.',
  },
  {
    type: 'mcq',
    prompt: 'In GQA with 32 query heads and 8 K/V heads, what is shared?',
    options: [
      'Each group of 4 query heads uses the same keys and values, but computes its own attention weights',
      'Each group of 4 query heads uses the same attention weights',
      'All heads share the same queries',
      'The 8 K/V heads are averaged into one at inference time',
    ],
    answer: 0,
    explain: 'Only keys and values are shared. Each query head has its own query vector and therefore its own softmax over positions.',
  },
  {
    type: 'mcq',
    prompt: 'Why does MLA need a separate, “decoupled” RoPE key?',
    options: [
      'Because RoPE cannot be applied to vectors of size 512',
      'Because a position-dependent rotation between the query and $W_{UK}$ would prevent absorbing $W_{UK}$ into the query',
      'Because the latent vector already contains absolute positions',
      'Because RoPE would make the cache larger than MHA',
    ],
    answer: 1,
    explain: 'With RoPE on the reconstructed key, the score is $q^\\top R_t^\\top R_s W_{UK} c_s$; $R_s$ changes with every cached position, so $W_{UK}$ can no longer be folded into the query once. A small separate rotated key (64 dims, shared by all heads) carries position instead.',
  },
  {
    type: 'mcq',
    prompt: 'Select every statement that is true. (select all that apply)',
    options: [
      'MQA divides the KV cache by the number of query heads',
      'At decode time, MLA with absorption behaves like MQA over the cached latent',
      'GQA makes each decode step read fewer cached bytes per query head',
      'MLA caches one full key and value per head, just in lower precision',
    ],
    answer: [0, 1, 2],
    explain: 'MQA keeps one K/V head instead of H. Absorbed MLA scores every head against the same cached latent, like MQA. GQA reuses each loaded K/V row for a whole group of query heads. MLA caches a compressed latent, not per-head keys.',
  },
];
