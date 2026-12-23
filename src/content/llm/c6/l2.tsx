import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { InferenceDecodeWidget } from '../../../widgets/llm/InferenceDecode';

export default function Lesson() {
  return (
    <>
      <p>
        Lesson 1’s generation loop called <code>model(ids)</code> on the <em>whole</em> sequence for every new token. That
        is correct but absurdly wasteful, and fixing it — with the <strong>KV cache</strong> — changes the economics of
        inference completely. After the fix, generation is no longer limited by how fast a GPU can multiply, but by how
        fast it can <em>read memory</em>. That single fact explains why decoding is slow, why batching is nearly free,
        why 4-bit weights make models faster and not just smaller, why every architecture of 2024–2026 fights to shrink
        the KV cache (chapter 7), and why a figure like “~22 tok/s on a DGX Spark” is predictable from a spec sheet.
      </p>

      <h2>The wasted work</h2>
      <p>
        Generating token <M>{'t+1'}</M> without a cache runs all <M>t</M> previous tokens through every layer again. But
        thanks to the causal mask (chapter 3), nothing about position <M>{'i \\le t'}</M> depends on later tokens: its
        residual stream, its keys and its values are <em>exactly</em> what they were when we first computed them. For
        a 1,000-token generation, the cacheless loop pushes <M>{'1 + 2 + \\dots + 1000 \\approx 500{,}000'}</M> token
        positions through the network to produce 1,000 new ones — 500 times more work than necessary, growing
        quadratically with length.
      </p>
      <p>
        What exactly must be remembered? Look at what a new token needs from the past. Inside each attention layer, the
        new token’s query is compared with the <strong>keys</strong> of all earlier tokens and mixes their{' '}
        <strong>values</strong>. That is the <em>only</em> place where one position reads information from another —
        the feed-forward layers, norms and residual additions all act on each position separately. So per layer we need
        the past keys and values, and nothing else:
      </p>
      <ul>
        <li>
          <strong>Keys and values</strong> of past tokens: needed by every future token → cache them.
        </li>
        <li>
          <strong>Queries</strong> of past tokens: only ever used to compute their <em>own</em> outputs, which are
          finished → never needed again.
        </li>
        <li>
          <strong>Past residual streams and FFN activations</strong>: already folded into the keys and values of later
          layers → never needed again.
        </li>
      </ul>
      <Callout kind="tip" title="The KV cache in one sentence">
        For every layer and every past token, store the key and value vectors once; each new token computes only its
        own <M>{'q, k, v'}</M>, appends its <M>{'k, v'}</M> to the cache, and attends over the cache.
      </Callout>
      <Code lang="python" title="One attention layer with a KV cache (single sequence, PyTorch-style)">{`
        class CachedAttention(nn.Module):
            def forward(self, x, cache, pos):            # x: (new_tokens, d)
                q = rope(self.wq(x).view(-1, n_heads,  d_head), pos)
                k = rope(self.wk(x).view(-1, n_kv,     d_head), pos)
                v =      self.wv(x).view(-1, n_kv,     d_head)
                cache.k = torch.cat([cache.k, k])        # (t, n_kv, d_head): grows by one per step
                cache.v = torch.cat([cache.v, v])        # real engines preallocate instead of cat
                out = attention(q, cache.k, cache.v, causal_offset=pos[0])
                return self.wo(out.reshape(len(x), -1))

        # prefill: the whole prompt in one call       # decode: one token per call
        logits = model(prompt_ids, cache, pos=range(n))   ;   logits = model([tok], cache, pos=[t])
      `}</Code>
      <p>
        Note that keys are cached <em>after</em> RoPE has rotated them (chapter 4): a token’s rotation depends only on
        its own position, which never changes, so the rotated key can be stored once and reused forever.
      </p>
      <PyRunner
        title="A two-layer model, with and without a KV cache"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)
          d, H, L, vocab = 32, 4, 2, 50
          dh = d // H
          def mat(a, b): return rng.normal(size=(a, b)) / np.sqrt(a)
          W = [dict(q=mat(d, d), k=mat(d, d), v=mat(d, d), o=mat(d, d), f1=mat(d, 4 * d), f2=mat(4 * d, d)) for _ in range(L)]
          E = rng.normal(size=(vocab, d))

          def norm(x): return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)

          def attend(q, K, V, offset):          # query i sits at absolute position offset + i
              s = np.einsum('nhd,thd->hnt', q, K) / np.sqrt(dh)
              future = np.arange(len(K))[None, :] > (offset + np.arange(len(q)))[:, None]
              s = np.where(future, -np.inf, s)
              p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
              return np.einsum('hnt,thd->nhd', p, V).reshape(len(q), d)

          def forward(ids, cache=None, offset=0):
              x = E[ids]
              for l, w in enumerate(W):
                  h = norm(x)
                  q, k, v = [(h @ w[m]).reshape(-1, H, dh) for m in 'qkv']
                  if cache is not None:                       # append, then attend over everything
                      cache[l]['k'] = np.concatenate([cache[l]['k'], k])
                      cache[l]['v'] = np.concatenate([cache[l]['v'], v])
                      k, v = cache[l]['k'], cache[l]['v']
                  x = x + attend(q, k, v, offset) @ w['o']
                  x = x + np.maximum(norm(x) @ w['f1'], 0) @ w['f2']
              return x @ E.T                                  # logits for every input position

          prompt, steps = [3, 14, 15, 9, 26], 20

          ids, work = list(prompt), 0                         # 1) no cache: recompute everything
          for _ in range(steps):
              logits = forward(np.array(ids)); work += len(ids)
              ids.append(int(logits[-1].argmax()))

          cache = [dict(k=np.zeros((0, H, dh)), v=np.zeros((0, H, dh))) for _ in range(L)]
          logits = forward(np.array(prompt), cache)          # 2) prefill once ...
          ids2, work2 = list(prompt), len(prompt)
          for _ in range(steps):                              # ... then one token per step
              ids2.append(int(logits[-1].argmax()))
              logits = forward(np.array(ids2[-1:]), cache, offset=len(ids2) - 1); work2 += 1

          print("same tokens:", ids == ids2)
          print("token positions processed: no cache", work, " | with cache", work2)
          full = forward(np.array(ids2))[-1]
          print("max |logit difference| at the last step:", np.abs(full - logits[-1]).max())
          print("cache shape per layer:", cache[0]['k'].shape, "x 2 (K and V) x", L, "layers")
        `}
      />
      <p>
        The tokens are identical and the logits agree to rounding error, while the work drops from 290 to 25 token
        positions. (This toy model has no positional encoding; with RoPE you would rotate <M>q</M> and <M>k</M> by their
        absolute positions before caching, exactly as in the sketch above.)
      </p>

      <h2>How big is the KV cache?</h2>
      <p>
        Per token, every layer stores one key and one value vector for each of its <M>{'n_{kv}'}</M> key/value heads:
      </p>
      <MB>{'\\text{KV bytes per token} = 2 \\times L \\times n_{kv} \\times d_{\\text{head}} \\times \\text{bytes per value}'}</MB>
      <p>
        The 2 is for K and V. In standard multi-head attention <M>{'n_{kv}'}</M> equals the number of query heads;
        grouped-query attention (GQA) lets several query heads share one K/V head, and multi-head latent attention (MLA)
        stores a compressed latent instead — both are chapter 7’s subject. Plugging in published configurations, in
        BF16 (2 bytes):
      </p>
      <table>
        <thead>
          <tr>
            <th>model</th>
            <th>
              <M>L</M>
            </th>
            <th>
              K/V per token per layer
            </th>
            <th>KV per token</th>
            <th>one 128k-token sequence</th>
            <th>BF16 weights</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Llama 2 7B (MHA, 32 KV heads)</td>
            <td>32</td>
            <td>2 × 32 × 128</td>
            <td>512 KiB</td>
            <td>64 GiB (if it supported 128k)</td>
            <td>13.5 GB</td>
          </tr>
          <tr>
            <td>Llama 3 8B (GQA, 8 KV heads)</td>
            <td>32</td>
            <td>2 × 8 × 128</td>
            <td>128 KiB</td>
            <td>16 GiB</td>
            <td>16 GB</td>
          </tr>
          <tr>
            <td>Llama 3 70B (GQA, 8 KV heads)</td>
            <td>80</td>
            <td>2 × 8 × 128</td>
            <td>320 KiB</td>
            <td>40 GiB</td>
            <td>141 GB</td>
          </tr>
          <tr>
            <td>DeepSeek-V3 (MLA, 671 B total)</td>
            <td>61</td>
            <td>512 + 64 (one shared latent)</td>
            <td>≈ 69 KiB</td>
            <td>≈ 8.6 GiB</td>
            <td>≈ 1.3 TB (≈ 671 GB in FP8)</td>
          </tr>
        </tbody>
      </table>
      <p>
        Worked example for Llama 3 8B: <M>{'2 \\times 32 \\times 8 \\times 128 \\times 2 = 131{,}072'}</M> bytes = 128
        KiB per token. A single 128k-token conversation needs <M>{'131{,}072 \\times 131{,}072 \\approx 17.2'}</M> GB —
        more than the model’s own 16 GB of weights. And the cache is <strong>per sequence</strong>: weights are shared
        by every user of a server, KV caches are not. On an 80 GB H100 serving this model, the 64 GB left after the
        weights hold <M>{'64 / 0.54 \\approx 119'}</M> sequences of 4k tokens, but only about 3 of 128k tokens.
        <Help title="Why the KV cache, not the weights, limits a server">
          <p>
            A server’s throughput comes from batching many requests (below). The number of requests it can batch is
            (free memory) ÷ (KV cache per request). Long contexts, long reasoning traces and agents with huge tool
            outputs all push the per-request cache up and the batch size down.
          </p>
          <p>
            That is why the KV-cache formula is the first thing an inference engineer computes for a new model, why
            KV caches are often stored in FP8 (halving them), and why the architecture changes of chapter 7 — GQA, MLA,
            sliding windows, sparse attention, linear attention with a fixed-size state — almost all target this one
            number. The Mistral 5 design mixes sparse MQA (a single K/V head) with Gated DeltaProduct layers whose state
            does not grow with context at all, for exactly this reason.
          </p>
        </Help>
      </p>

      <h2>Two phases: prefill and decode</h2>
      <p>With a cache, serving a request splits into two very different phases.</p>
      <ul>
        <li>
          <strong>Prefill</strong>: run the whole prompt (system prompt, conversation, documents) through the model in
          one pass, all positions in parallel, exactly like a training forward pass. This fills the KV cache and yields
          the logits for the first output token. Its latency is the <strong>time to first token (TTFT)</strong>.
        </li>
        <li>
          <strong>Decode</strong>: generate the answer one token per pass, each pass processing a single new position
          per sequence against the cache. The time per pass is the <strong>time per output token (TPOT)</strong>, or
          inter-token latency; its inverse is the familiar “tokens per second”.
        </li>
      </ul>
      <p>
        The two phases do the same mathematics on differently shaped matrices. In prefill, each weight matrix multiplies
        an <M>{'n \\times d'}</M> block of activations — a big matrix–matrix product. In decode, it multiplies a single
        row: a matrix–vector product. That difference in shape decides which hardware limit you hit.
      </p>

      <h2>Arithmetic intensity and the roofline</h2>
      <p>
        A GPU has two speed limits: how many FLOPs per second its tensor cores can do, and how many bytes per second it
        can stream from memory (HBM) into those cores. An H100 SXM manages about 989 TFLOP/s of dense BF16 and 3.35
        TB/s of bandwidth. The ratio
      </p>
      <MB>{'\\frac{989 \\times 10^{12}\\ \\text{FLOP/s}}{3.35 \\times 10^{12}\\ \\text{B/s}} \\approx 295\\ \\text{FLOP per byte}'}</MB>
      <p>
        is the <strong>ridge point</strong>. A computation’s <strong>arithmetic intensity</strong> is the FLOPs it
        performs per byte it must read. Below the ridge point, the cores sit waiting for data — the computation is{' '}
        <strong>memory-bound</strong> and its time is bytes ÷ bandwidth. Above it, it is{' '}
        <strong>compute-bound</strong> and its time is FLOPs ÷ peak. That is the whole <em>roofline model</em>: time ≈
        max(bytes / bandwidth, FLOPs / peak).
      </p>
      <p>
        Now take one <M>{'d \\times d'}</M> BF16 weight matrix and push <M>B</M> token vectors through it. It costs{' '}
        <M>{'2Bd^2'}</M> FLOPs (one multiply and one add per weight per token) and requires reading the{' '}
        <M>{'2d^2'}</M> bytes of the weight (the activations are tiny by comparison):
      </p>
      <MB>{'\\text{intensity} \\approx \\frac{2 B d^2}{2 d^2} = B \\ \\text{FLOP per byte}'}</MB>
      <p>
        The intensity equals the number of tokens that share one read of the weights. During prefill of a 2,000-token
        prompt, <M>{'B = 2000'}</M>: far above 295, compute-bound, the GPU is used well. During decode of a single
        sequence, <M>{'B = 1'}</M>: the GPU can use at most <M>{'1/295 \\approx 0.3\\%'}</M> of its FLOPs. Decoding is
        memory-bound, and its speed is set by how many bytes each step must read.
      </p>
      <Callout kind="info" title="The decode speed law">
        At batch size 1, every generated token requires reading every (active) weight once, so
        <MB>{'\\text{tokens/s} \\lesssim \\frac{\\text{memory bandwidth}}{\\text{bytes of active weights} + \\text{bytes of KV cache}}'}</MB>
        This is why bandwidth, not FLOPs, is the spec to look at for local inference — and why quantising weights to 4
        bits makes a model roughly 4× faster to decode than BF16, not just 4× smaller.
      </Callout>
      <h3>Worked example: Llama 3 8B on one H100</h3>
      <ul>
        <li>
          <strong>Decode, batch 1, short context:</strong> 16 GB of BF16 weights ÷ 3.35 TB/s = 4.8 ms per token → at
          most ~209 tokens/s. The FLOPs (<M>{'2 \\times 8 \\times 10^9 = 1.6 \\times 10^{10}'}</M>) would take only
          0.016 ms at peak.
        </li>
        <li>
          <strong>Prefill of a 2,000-token prompt:</strong>{' '}
          <M>{'2 \\times 8\\times10^9 \\times 2000 = 3.2\\times10^{13}'}</M> FLOPs ÷ 989 TFLOP/s ≈ 32 ms at peak (more
          like 50–60 ms in practice). Reading 2,000 tokens costs about as much time as writing a dozen.
        </li>
        <li>
          <strong>Decode, batch 64, 4k context each:</strong> the 16 GB of weights are read once for all 64 sequences,
          but each sequence’s cache is read separately: <M>{'64 \\times 4096 \\times 128\\ \\text{KiB} \\approx 34'}</M>{' '}
          GB. Step time ≈ (16 + 34) GB ÷ 3.35 TB/s ≈ 15 ms, i.e. ~66 tokens/s per user but ~4,250 tokens/s in total —
          20× the throughput of batch 1, at a modest cost in per-user speed.
        </li>
      </ul>
      <p>
        The last line contains the central trade-off of LLM serving. Batching is almost free while weights dominate the
        bytes, so providers batch aggressively. But attention over the cache has intensity ≈ 1 no matter the batch size
        (each sequence’s keys and values are used by that sequence’s one query only), so as contexts grow, the KV reads
        take over and batching stops helping.
      </p>

      <InferenceDecodeWidget />
      <p>
        Things to try: with Llama 3 8B on the H100, move the batch from 1 to 64 at 1k context and watch total throughput
        climb almost linearly while the step time barely moves. Then set the context to 128k: the KV cache dominates,
        and at batch 4 the 8B model no longer fits. Switch to Llama 2 7B (no GQA) to see a 4× bigger cache. On the RTX
        4090, try 4-bit weights for the 8B model: four times fewer weight bytes, almost four times the speed.
      </p>
      <PyRunner
        title="Roofline numbers for Llama 3 8B on an H100"
        code={`
          N, L, nq, nkv, dh = 8.03e9, 32, 32, 8, 128          # Llama 3 8B
          BW, PEAK = 3.35e12, 989e12                           # H100 SXM: bytes/s, BF16 FLOP/s
          kv_tok = 2 * L * nkv * dh * 2                        # bytes per token of context

          def step(B, ctx, wbytes=2.0):
              bytes_ = N * wbytes + B * ctx * kv_tok           # weights once + every sequence's cache
              flops = B * (2 * N + 4 * L * ctx * nq * dh)      # matmuls + attention
              t = max(bytes_ / BW, flops / PEAK)
              return t, flops / bytes_, "memory" if bytes_ / BW > flops / PEAK else "compute"

          print(f"KV cache: {kv_tok / 1024:.0f} KiB per token\\n")
          print(" batch   ctx   step(ms)  tok/s/user  tok/s total  FLOP/byte  bound")
          for ctx in (1024, 32768):
              for B in (1, 8, 64, 256):
                  t, I, bound = step(B, ctx)
                  mem = (N * 2 + B * ctx * kv_tok) / 1e9
                  flag = "" if mem <= 80 else f"  (needs {mem:.0f} GB > 80!)"
                  print(f"{B:6d} {ctx:6d} {t*1e3:9.1f} {1/t:11.0f} {B/t:12.0f} {I:10.1f}  {bound}{flag}")

          t, *_ = step(1, 1024, wbytes=4.25 / 8)
          print(f"\\nbatch 1 with 4-bit (MXFP4) weights: {1/t:.0f} tok/s")
        `}
      />

      <h2>Mixture-of-experts and the “22 tok/s” sanity check</h2>
      <p>
        For a mixture-of-experts model (chapter 8), a single token only touches the experts its router picks, so at
        batch 1 the bytes per token are the <strong>active</strong> parameters, not the total. This is the main reason
        MoE models run well on bandwidth-poor hardware: a model can have hundreds of billions of parameters in memory
        but read only a small slice of them per token. (At large batch sizes, different tokens pick different experts,
        the union of experts read per step grows, and the advantage shrinks.)
      </p>
      <p>
        You can now sanity-check performance claims with one division. The Mistral 5 notes report about 22 tok/s on a
        DGX Spark, whose unified LPDDR5x memory delivers 273 GB/s:
      </p>
      <MB>{'\\frac{273\\ \\text{GB/s}}{22\\ \\text{tokens/s}} \\approx 12.4\\ \\text{GB per token}'}</MB>
      <p>
        So each decoded token can read at most ~12 GB (less in practice, since real kernels reach maybe 70–85% of peak
        bandwidth). A dense model the size of a frontier open model could never do this: even 100 B parameters at 4.25
        bits is ~53 GB per token, i.e. ≤ 5 tok/s. The number is plausible only because of the design choices the notes
        describe: just 10 routed experts + 1 shared expert out of 512 are read per token, those experts are stored in
        4-bit MXFP4, only the smaller backbone stays in BF16, and the attention layers keep their per-token cache
        traffic small. Multi-token prediction can push the effective rate even higher, because verifying several
        drafted tokens costs one pass — that is lesson 3.
      </p>
      <Callout kind="warn" title="Prefill is a different story on small machines">
        Bandwidth-rich, compute-poor hardware (Macs, DGX Spark, consumer GPUs with big quantised models) decodes
        acceptably but can be slow at prefill, which is compute-bound: a 30k-token document or agent context must be
        multiplied through every active weight before the first token appears. Always ask for both numbers — prefill
        tokens/s and decode tokens/s — when comparing local setups.
      </Callout>

      <h2>Where else time goes</h2>
      <ul>
        <li>
          <strong>Attention compute in prefill</strong> grows as <M>{'n^2'}</M>: every prompt token attends to every
          earlier one. For an 8B model it overtakes the weight matmuls somewhere in the tens of thousands of tokens,
          which is where FlashAttention and sparse attention (chapter 7) matter most.
        </li>
        <li>
          <strong>Kernel launch and framework overhead</strong>: at batch 1, a decode step is ~hundreds of small kernels;
          engines capture them in CUDA graphs so the CPU does not become the bottleneck.
        </li>
        <li>
          <strong>Sampling</strong> (lesson 1) is negligible, except for sorting a 150k-token vocabulary for top-p —
          which is why engines apply top-k or use sort-free algorithms first.
        </li>
        <li>
          <strong>Multi-GPU communication</strong>: a model split with tensor parallelism (chapter 5) does two
          all-reduces per layer per decode step; their latency adds up over 80 layers.
        </li>
      </ul>

      <h2>Summary</h2>
      <ul>
        <li>
          Because of the causal mask, past keys and values never change; caching them turns generation from quadratic
          recomputation into one new position per step.
        </li>
        <li>
          KV bytes per token = <M>{'2 L\\, n_{kv}\\, d_{\\text{head}} \\times'}</M> bytes: 128 KiB for Llama 3 8B, so a
          128k-token sequence outweighs the model itself. The cache is per sequence and limits batch size.
        </li>
        <li>
          Prefill processes the prompt in parallel and is compute-bound (sets TTFT); decode processes one token per
          sequence per step and is memory-bound (sets TPOT).
        </li>
        <li>
          Arithmetic intensity of a weight matmul ≈ tokens sharing the weight read; below the ridge point (~295 FLOP/B
          on an H100), time = bytes ÷ bandwidth.
        </li>
        <li>
          Decode speed ≲ bandwidth ÷ bytes read per token. Batching amortises the weights but not the KV cache;
          quantisation and MoE shrink the bytes per token.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Why does the KV cache store keys and values of past tokens but not their queries?',
    options: [
      'A past query is only used to compute that past token’s own output, which is already finished; future tokens only read past keys and values',
      'Queries are too large to store',
      'Queries change every time a new token arrives',
      'Queries are recomputed from the keys',
    ],
    answer: 0,
    explain: 'Attention is the only place positions interact, and a new token interacts with the past through its own query against past keys and values. With a causal mask nothing about the past ever changes, so K and V can be computed once.',
  },
  {
    type: 'mcq',
    prompt: 'A model has 48 layers, 8 KV heads with $d_{\\text{head}} = 128$, and stores its cache in FP8 (1 byte). How large is the KV cache of one 32,768-token sequence?',
    options: ['3 GiB', '6 GiB', '1.5 GiB', '24 GiB'],
    answer: 0,
    explain: 'Per token: $2 \\times 48 \\times 8 \\times 128 \\times 1 = 98{,}304$ bytes = 96 KiB. Times 32,768 tokens = 3 GiB.',
  },
  {
    type: 'mcq',
    prompt: 'A 32 B-parameter dense model in 4-bit weights (≈ 0.53 bytes/param) runs on a GPU with 1 TB/s of bandwidth. Roughly what is the best-case decode speed at batch 1 and short context?',
    options: ['≈ 59 tok/s', '≈ 31 tok/s', '≈ 590 tok/s', '≈ 15 tok/s'],
    answer: 0,
    explain: 'Bytes per token ≈ $32\\times10^9 \\times 0.53 \\approx 17$ GB; $1000 / 17 \\approx 59$ tok/s. In BF16 (64 GB) it would be ~16 tok/s — quantisation speeds decoding up, not just shrinks the model.',
  },
  {
    type: 'mcq',
    prompt: 'Why is prefill compute-bound while decode is memory-bound on the same GPU?',
    options: [
      'Prefill pushes many tokens through each weight read (high arithmetic intensity); decode pushes one token per sequence (intensity ≈ batch size)',
      'Prefill does not use the weights',
      'Decode uses more FLOPs per token than prefill',
      'Prefill runs on the CPU',
    ],
    answer: 0,
    explain: 'The intensity of a weight matmul is about the number of tokens sharing one read of the weights. A 2,000-token prompt is far above the ~295 FLOP/byte ridge point of an H100; a single decoding sequence sits at about 1.',
  },
  {
    type: 'mcq',
    prompt: 'A server doubles its decode batch from 64 to 128 sequences. Which statement is most accurate?',
    options: [
      'Total throughput rises because the weight read is shared, but per-sequence KV reads also double, so the gain shrinks as contexts get long',
      'Throughput doubles exactly, regardless of context length',
      'Throughput stays the same because decoding is compute-bound',
      'Each user’s tokens/s doubles',
    ],
    answer: 0,
    explain: 'Weights are read once per step for the whole batch, the KV cache once per sequence. At short context batching is nearly free; at long context the KV term dominates and the step time grows almost in proportion to the batch.',
  },
];
