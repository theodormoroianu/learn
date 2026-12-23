import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { TransformerParamsWidget } from '../../../widgets/llm/TransformerParams';
import { TransformerInActionWidget } from '../../../widgets/llm/TransformerInAction';

export default function Lesson() {
  return (
    <>
      <p>
        You now own every piece: tokens and embeddings (chapter 2), multi-head causal attention (chapter 3), the
        residual block with RMSNorm and SwiGLU (lesson 1) and RoPE (lesson 2). This lesson snaps them together into a
        complete <strong>decoder-only transformer</strong> — the architecture of GPT, Llama, Mistral, Qwen and DeepSeek —
        follows a batch through it shape by shape, and counts exactly where the billions of parameters sit. By the end
        you should be able to look at a <code>config.json</code> and know how big the model is, how much memory it needs
        and roughly how much compute each token costs.
      </p>

      <h2>The whole forward pass</h2>
      <p>
        “Decoder-only” means a single stack of causal blocks (the original 2017 transformer also had an encoder for the
        source sentence; GPT dropped it). For a batch of <M>B</M> sequences of <M>n</M> token ids:
      </p>
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>step</th>
            <th>operation</th>
            <th>output shape</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>1</td>
            <td>token ids</td>
            <td>tokenizer output</td>
            <td>(B, n) integers</td>
          </tr>
          <tr>
            <td>2</td>
            <td>embed</td>
            <td>
              row lookup <M>{'x_0 = E[\\text{ids}]'}</M>
            </td>
            <td>(B, n, d)</td>
          </tr>
          <tr>
            <td>3</td>
            <td>
              <M>L</M> × block
            </td>
            <td>
              <M>{'x \\mathrel{+}= \\operatorname{Attn}_{\\text{RoPE}}(\\operatorname{Norm}(x))'}</M>;{' '}
              <M>{'x \\mathrel{+}= \\operatorname{FFN}(\\operatorname{Norm}(x))'}</M>
            </td>
            <td>(B, n, d)</td>
          </tr>
          <tr>
            <td>4</td>
            <td>final norm</td>
            <td>RMSNorm</td>
            <td>(B, n, d)</td>
          </tr>
          <tr>
            <td>5</td>
            <td>unembed</td>
            <td>
              <M>{'\\text{logits} = x\\, W_U'}</M>
            </td>
            <td>(B, n, V)</td>
          </tr>
          <tr>
            <td>6a</td>
            <td>training</td>
            <td>cross-entropy of position <M>t</M> against token <M>{'t+1'}</M>, averaged</td>
            <td>scalar</td>
          </tr>
          <tr>
            <td>6b</td>
            <td>generation</td>
            <td>softmax / sample from the <em>last</em> position only, append, repeat</td>
            <td>one new token</td>
          </tr>
        </tbody>
      </table>
      <p>
        Notice what is <em>not</em> there: with RoPE there is no position table at step 2 — positions enter inside
        every attention layer. And notice the asymmetry between training and generation. A training step computes
        logits at all <M>n</M> positions at once and gets <M>n</M> next-token predictions from one pass (the causal mask
        keeps it honest). Generation needs only the last row, but must run the model once per new token.
      </p>
      <Callout kind="info" title="Why “one pass per token” is not as bad as it sounds">
        Naively, generating token 1,001 re-runs the model over all 1,000 previous tokens. Thanks to the causal mask
        (chapter 3), nothing about earlier positions can change, so their keys and values are cached and only the new
        token flows through the stack: a (B, 1, d) forward pass that reads the cache in each attention layer. That is
        the KV cache of chapter 6, and it turns generation into a sequence of tiny passes whose cost is dominated by{' '}
        <em>reading the weights</em> from memory.
      </Callout>

      <h2>Model in action: following the tensors</h2>
      <p>
        The table above lists the stages; the widget below runs them on a real (tiny) model: 4 tokens, <M>d = 8</M>, one
        head, 2 layers, every intermediate tensor shown as a row of coloured cells per token. Step through it once in
        prefill mode, then switch to decoding and watch which rows are computed fresh and which are only read.
      </p>
      <TransformerInActionWidget />
      <Callout kind="tip" title="So: are keys and values made token by token, or all at once?">
        Both, depending on which axis you look at. Keys and values exist <b>per layer and per token</b>: in layer{' '}
        <M>l</M>, token <M>i</M>’s key is its own residual-stream row times that layer’s weights,{' '}
        <M>{'k_i = x_i^{(l)} W_K^{(l)}'}</M> (same for <M>v_i</M>). In <b>training and prefill</b> all tokens go at once —
        a single <M>{'X^{(l)} W_K'}</M> matmul yields every token’s key for that layer, and the causal mask keeps token{' '}
        <M>i</M> from using later ones. But <b>layers are sequential</b>: layer 2’s keys need layer 1’s output, so it is
        “all tokens at once, one layer at a time”. In <b>decoding</b> only the new token flows through the stack; in each
        layer it makes its own <M>q, k, v</M>, appends <M>k, v</M> to that layer’s KV cache and attends with <M>q</M> over
        all cached rows. The old rows never change — causality means earlier tokens never saw the new one — which is
        exactly why caching them is valid.
      </Callout>

      <h2>A complete model in 60 lines</h2>
      <p>
        Here is a full Llama-style model in PyTorch — the same structure as the real thing, minus performance tricks. It
        reuses <code>SwiGLU</code> (lesson 1) and <code>rope_tables</code>/<code>apply_rope</code> (lesson 2), and upgrades
        chapter 3’s attention with grouped-query K/V heads.
      </p>
      <Code lang="python" title="A complete decoder-only transformer (Llama architecture)">{`
        import math, torch
        import torch.nn as nn
        import torch.nn.functional as F
        from dataclasses import dataclass

        @dataclass
        class Config:                       # Llama 3 8B values
            vocab: int = 128_256
            d: int = 4096
            n_layers: int = 32
            n_heads: int = 32
            n_kv_heads: int = 8
            d_ff: int = 14_336
            max_ctx: int = 8192
            rope_base: float = 500_000.0

        class Attention(nn.Module):
            def __init__(self, c: Config):
                super().__init__()
                self.h, self.kv, self.dh = c.n_heads, c.n_kv_heads, c.d // c.n_heads
                self.wq = nn.Linear(c.d, self.h * self.dh, bias=False)
                self.wk = nn.Linear(c.d, self.kv * self.dh, bias=False)
                self.wv = nn.Linear(c.d, self.kv * self.dh, bias=False)
                self.wo = nn.Linear(self.h * self.dh, c.d, bias=False)

            def forward(self, x, cos, sin):
                B, n, _ = x.shape
                q = self.wq(x).view(B, n, self.h, self.dh).transpose(1, 2)    # (B, h, n, dh)
                k = self.wk(x).view(B, n, self.kv, self.dh).transpose(1, 2)   # (B, kv, n, dh)
                v = self.wv(x).view(B, n, self.kv, self.dh).transpose(1, 2)
                q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)       # positions enter here
                k = k.repeat_interleave(self.h // self.kv, dim=1)              # GQA: share K/V heads
                v = v.repeat_interleave(self.h // self.kv, dim=1)
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)    # (B, h, n, dh)
                return self.wo(y.transpose(1, 2).reshape(B, n, -1))

        class Block(nn.Module):
            def __init__(self, c: Config):
                super().__init__()
                self.norm1, self.attn = nn.RMSNorm(c.d, eps=1e-5), Attention(c)
                self.norm2, self.ffn = nn.RMSNorm(c.d, eps=1e-5), SwiGLU(c.d, c.d_ff)

            def forward(self, x, cos, sin):
                x = x + self.attn(self.norm1(x), cos, sin)
                return x + self.ffn(self.norm2(x))

        class GPT(nn.Module):
            def __init__(self, c: Config):
                super().__init__()
                self.embed = nn.Embedding(c.vocab, c.d)
                self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
                self.norm = nn.RMSNorm(c.d, eps=1e-5)
                self.unembed = nn.Linear(c.d, c.vocab, bias=False)     # untied in Llama 3
                cos, sin = rope_tables(c.max_ctx, c.d // c.n_heads, c.rope_base)
                self.register_buffer("cos", cos, persistent=False)
                self.register_buffer("sin", sin, persistent=False)

            def forward(self, ids, targets=None):              # ids: (B, n)
                n = ids.shape[1]
                x = self.embed(ids)                             # (B, n, d)
                for blk in self.blocks:
                    x = blk(x, self.cos[:n], self.sin[:n])
                logits = self.unembed(self.norm(x))             # (B, n, V)
                if targets is None:
                    return logits
                return F.cross_entropy(logits.flatten(0, 1), targets.flatten())

            @torch.no_grad()
            def generate(self, ids, steps, temperature=1.0):   # no KV cache: chapter 6
                for _ in range(steps):
                    logits = self(ids)[:, -1] / temperature     # last position only
                    nxt = torch.multinomial(logits.softmax(-1), 1)
                    ids = torch.cat([ids, nxt], dim=1)
                return ids
      `}</Code>
      <p>
        Training is <code>loss = model(ids[:, :-1], targets=ids[:, 1:])</code> followed by <code>loss.backward()</code>{' '}
        and an AdamW step (chapter 1). That is a real LLM: instantiate <code>GPT(Config())</code> and you get 8.03 B
        parameters with exactly Llama 3 8B’s tensor shapes — load its weights and it would produce Llama’s outputs.
        Production code adds a KV cache, fused kernels, mixed precision and parallelism, but no new <em>maths</em>.
      </p>
      <Help title="What a Hugging Face checkpoint looks like from here">
        <p>
          The <code>model.safetensors</code> files are just a dictionary of named tensors matching this structure:{' '}
          <code>model.embed_tokens.weight</code> (128256 × 4096),{' '}
          <code>model.layers.0.self_attn.q_proj.weight</code> (4096 × 4096),{' '}
          <code>model.layers.0.self_attn.k_proj.weight</code> (1024 × 4096),{' '}
          <code>model.layers.0.mlp.gate_proj.weight</code> (14336 × 4096),{' '}
          <code>model.layers.0.input_layernorm.weight</code> (4096), … <code>model.norm.weight</code>,{' '}
          <code>lm_head.weight</code>. (PyTorch stores linear weights as (out, in).)
        </p>
        <p>
          The <code>config.json</code> holds the hyperparameters: <code>hidden_size</code>,{' '}
          <code>num_hidden_layers</code>, <code>num_attention_heads</code>, <code>num_key_value_heads</code>,{' '}
          <code>intermediate_size</code> (= <M>{'d_{ff}'}</M>), <code>vocab_size</code>, <code>rope_theta</code>,{' '}
          <code>rms_norm_eps</code>, <code>tie_word_embeddings</code>. A MoE model adds fields like{' '}
          <code>num_experts</code> and <code>num_experts_per_tok</code>; a hybrid model lists which layers are which
          attention type. Reading those configs is a skill you will use in the capstone.
        </p>
      </Help>

      <h2>Where the parameters live</h2>
      <p>
        With no biases, a Llama-style model has a simple closed-form parameter count. Per layer:
      </p>
      <MB>{'P_{\\text{layer}} = \\underbrace{2d \\cdot h\\,d_{\\text{head}} + 2d \\cdot h_{kv} d_{\\text{head}}}_{W_Q,\\,W_O,\\,W_K,\\,W_V} + \\underbrace{3\\,d\\,d_{ff}}_{\\text{SwiGLU}} + \\underbrace{2d}_{\\text{norms}}'}</MB>
      <MB>{'P = L \\cdot P_{\\text{layer}} + \\underbrace{V d \\cdot (1 \\text{ if tied, else } 2)}_{\\text{embed / unembed}} + \\underbrace{d}_{\\text{final norm}}'}</MB>

      <h3>Llama 3 8B, exactly</h3>
      <table>
        <thead>
          <tr>
            <th>part</th>
            <th>calculation</th>
            <th>parameters</th>
            <th>share</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>attention × 32</td>
            <td>32 × (2·4096² + 2·4096·1024)</td>
            <td>1,342,177,280</td>
            <td>16.7%</td>
          </tr>
          <tr>
            <td>SwiGLU × 32</td>
            <td>32 × 3·4096·14336</td>
            <td>5,637,144,576</td>
            <td>70.2%</td>
          </tr>
          <tr>
            <td>norms</td>
            <td>32 × 2·4096 + 4096</td>
            <td>266,240</td>
            <td>0.003%</td>
          </tr>
          <tr>
            <td>embedding + unembedding</td>
            <td>2 × 128256·4096 (untied)</td>
            <td>1,050,673,152</td>
            <td>13.1%</td>
          </tr>
          <tr>
            <td>
              <strong>total</strong>
            </td>
            <td></td>
            <td>
              <strong>8,030,261,248</strong>
            </td>
            <td></td>
          </tr>
        </tbody>
      </table>
      <p>
        The same arithmetic for GPT-2 small (<M>{'d = 768'}</M>, 12 layers, 12 heads, classic 4<M>d</M> GELU MLP, with
        biases, LayerNorm and 1,024 learned positions, tied embeddings) gives the famous 124,439,808 — of which 31% is
        the embedding table. Scaling up shifts the balance: the per-layer weights grow like <M>{'d^2'}</M> and with{' '}
        <M>L</M>, the vocabulary matrices only like <M>d</M>. Try it:
      </p>
      <TransformerParamsWidget />
      <Callout kind="tip" title="Rule of thumb">
        For a dense model with <M>{'d_{ff} \\approx 3.5d'}</M>, the FFN holds <M>{'10.5d^2'}</M> per layer and GQA attention
        about <M>{'2.25d^2'}</M>–<M>{'2.5d^2'}</M> (depending on the K/V head ratio), so <M>{'P \\approx 13\\,L\\,d^2'}</M>{' '}
        plus the vocabulary. Llama 3 8B (8 of 32 K/V heads: <M>{'2.5d^2 + 10.5d^2 = 13d^2'}</M>):{' '}
        <M>{'13 \\times 32 \\times 4096^2 = 6.98'}</M> B. Llama 3 70B (<M>{'d = 8192'}</M>, <M>{'L = 80'}</M>, 8 of 64
        K/V heads, so <M>{'12.75d^2'}</M>): <M>{'12.75 \\times 80 \\times 8192^2 = 68.4'}</M> B, plus 2.1 B of vocabulary
        = 70.6 B. ✓
      </Callout>

      <h2>Compute and memory per token</h2>
      <p>
        Every weight in a matrix multiply is used once per token for one multiply and one add, so the forward pass costs
        about
      </p>
      <MB>{'\\text{FLOPs per token} \\approx 2P + \\underbrace{4\\,L\\,n_{\\text{ctx}}\\,d_{\\text{attn}}}_{\\text{scores and weighted sum}}'}</MB>
      <p>
        where <M>{'d_{\\text{attn}} = h\\,d_{\\text{head}}'}</M> and <M>{'n_{\\text{ctx}}'}</M> is how many earlier
        tokens the new one attends to. For Llama 3 8B: <M>{'2P \\approx 16'}</M> GFLOP, and the attention term at an
        8 k context is <M>{'4 \\cdot 32 \\cdot 8192 \\cdot 4096 \\approx 4.3'}</M> GFLOP — significant, and growing
        linearly with context, which is the motivation for sparse and linear attention (chapter 7). Training costs
        about three times the forward pass (backward ≈ 2× forward), the famous <M>{'6P'}</M> FLOPs per token of chapter 5.
      </p>
      <p>
        Memory is just as easy for the weights: 8.03 B parameters × 2 bytes (BF16) = 16.1 GB; at 4 bits ≈ 4 GB plus
        a little for scales. And here is the key fact about generation speed: producing one token requires reading{' '}
        <em>every</em> weight from memory once. With 273 GB/s of memory bandwidth (an NVIDIA DGX Spark), a dense 16 GB
        model tops out near <M>{'273 / 16 \\approx 17'}</M> tokens/s, however fast the compute units are.
      </p>
      <Help title="Why MoE and 4-bit experts change this calculation">
        <p>
          In a mixture-of-experts model only the <em>active</em> parameters are read per token: the backbone plus the
          handful of experts the router picked. A model can therefore have hundreds of billions of parameters in total
          but read only a few tens of billions per token. Storing those experts in 4 bits (MXFP4) quarters the bytes again.
          That combination is how the Mistral 5 notes can report ~22 tokens/s for a very large model on a DGX Spark — a
          calculation you will redo exactly in chapter 10.
        </p>
        <p>
          In other words: <strong>total</strong> parameters decide whether the model fits in memory;{' '}
          <strong>active</strong> parameters (in bytes) decide how fast it generates; and the KV cache (chapter 6) adds
          memory and reads that grow with context length.
        </p>
      </Help>

      <h2>A map for the rest of the course</h2>
      <p>
        Every modern architecture is this model with some boxes swapped. Here is where each later chapter plugs in, and
        how the jargon of the Mistral 5 architecture notes maps onto the model you just built:
      </p>
      <table>
        <thead>
          <tr>
            <th>box in our model</th>
            <th>what changes</th>
            <th>Mistral 5 notes</th>
            <th>chapter</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>attention</td>
            <td>share/compress K and V; read fewer keys; replace with a recurrent state</td>
            <td>sparse MQA with a DSA-style indexer (2,048 positions) + Gated DeltaProduct linear attention</td>
            <td>7</td>
          </tr>
          <tr>
            <td>FFN</td>
            <td>many expert FFNs, a router picks a few per token</td>
            <td>Shortcut Latent MoE: 512 routed experts, top-10 + 1 shared</td>
            <td>8</td>
          </tr>
          <tr>
            <td>block wiring</td>
            <td>sublayers reading the same input so they run concurrently</td>
            <td>routed experts fed from before attention, in parallel</td>
            <td>4 (lesson 1), 8</td>
          </tr>
          <tr>
            <td>output head</td>
            <td>extra heads predicting several future tokens</td>
            <td>MTP head</td>
            <td>6</td>
          </tr>
          <tr>
            <td>number formats</td>
            <td>fewer bits per weight with block scales</td>
            <td>4-bit MXFP4 experts + BF16 backbone</td>
            <td>5, 10</td>
          </tr>
        </tbody>
      </table>
      <p>
        The residual stream, pre-norm blocks, RMSNorm, the embedding/unembedding and next-token training stay the same
        throughout. If you can draw the table at the top of this lesson from memory, you can read any of those notes.
      </p>

      <h2>Try it: a whole GPT in NumPy</h2>
      <p>
        A tiny character-level model with every ingredient — embedding, RoPE, GQA, causal mask, RMSNorm, SwiGLU,
        residuals, final norm, unembedding — and random weights. It checks the parameter formula, confirms that the loss
        of an untrained model is about <M>{'\\ln V'}</M> (uniform guessing), verifies causality end to end, and generates
        (gibberish) greedily.
      </p>
      <PyRunner
        code={`
          import numpy as np
          rng = np.random.default_rng(0)

          text = "hello transformer world"
          vocab = sorted(set(text)); V = len(vocab)
          stoi = {c: i for i, c in enumerate(vocab)}
          ids = np.array([stoi[c] for c in text])

          d, L, h, kv, dh, d_ff = 32, 2, 4, 2, 8, 64
          W = lambda *shape, std=0.02: rng.normal(0, std, size=shape)
          P = {"emb": W(V, d, std=1.0), "unemb": W(d, V), "norm_f": np.ones(d)}
          for l in range(L):
              P[f"{l}.norm1"], P[f"{l}.norm2"] = np.ones(d), np.ones(d)
              P[f"{l}.wq"] = W(d, h * dh, std=d**-0.5)
              P[f"{l}.wk"] = W(d, kv * dh, std=d**-0.5)
              P[f"{l}.wv"] = W(d, kv * dh, std=d**-0.5)
              P[f"{l}.wo"] = W(h * dh, d, std=(h * dh)**-0.5)
              P[f"{l}.gate"] = W(d, d_ff, std=d**-0.5)
              P[f"{l}.up"] = W(d, d_ff, std=d**-0.5)
              P[f"{l}.down"] = W(d_ff, d, std=d_ff**-0.5)

          def rmsnorm(x, g): return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6) * g
          def silu(z): return z / (1 + np.exp(-z))
          def softmax(s):
              e = np.exp(s - s.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

          def rope(x, base=10_000.0):                       # x: (heads, n, dh)
              theta = base ** (-np.arange(0, dh, 2) / dh)
              ang = np.outer(np.arange(x.shape[1]), theta)  # (n, dh/2)
              c, s = np.cos(ang), np.sin(ang)
              out = np.empty_like(x)
              out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
              out[..., 1::2] = x[..., 0::2] * s + x[..., 1::2] * c
              return out

          def attention(x, l):
              n = x.shape[0]
              heads = lambda T, k: T.reshape(n, k, dh).transpose(1, 0, 2)
              q = rope(heads(x @ P[f"{l}.wq"], h))           # (h, n, dh)
              k = rope(heads(x @ P[f"{l}.wk"], kv))          # (kv, n, dh)
              v = heads(x @ P[f"{l}.wv"], kv)
              k, v = np.repeat(k, h // kv, 0), np.repeat(v, h // kv, 0)   # GQA
              s = q @ k.transpose(0, 2, 1) / np.sqrt(dh)
              s = np.where(np.triu(np.ones((n, n), bool), 1), -np.inf, s)
              y = (softmax(s) @ v).transpose(1, 0, 2).reshape(n, h * dh)
              return y @ P[f"{l}.wo"]

          def ffn(x, l):
              return (silu(x @ P[f"{l}.gate"]) * (x @ P[f"{l}.up"])) @ P[f"{l}.down"]

          def forward(ids):
              x = P["emb"][ids]                                         # (n, d)
              for l in range(L):
                  x = x + attention(rmsnorm(x, P[f"{l}.norm1"]), l)
                  x = x + ffn(rmsnorm(x, P[f"{l}.norm2"]), l)
              return rmsnorm(x, P["norm_f"]) @ P["unemb"]               # (n, V)

          logits = forward(ids[:-1])
          loss = -np.log(softmax(logits)[np.arange(len(ids) - 1), ids[1:]]).mean()
          print(f"logits {logits.shape}, loss {loss:.3f} vs ln V = {np.log(V):.3f}")

          per_layer = 2 * d * h * dh + 2 * d * kv * dh + 3 * d * d_ff + 2 * d
          print("params counted:", sum(p.size for p in P.values()),
                "| formula:", L * per_layer + 2 * V * d + d)

          ids2 = ids[:-1].copy(); ids2[-1] = (ids2[-1] + 1) % V      # change the last token
          print("earlier logits unchanged:", np.allclose(forward(ids2)[:-1], logits[:-1]))

          seq = [stoi[c] for c in "hello"]
          for _ in range(12):
              seq.append(int(forward(np.array(seq))[-1].argmax()))   # last position only
          print("greedy, untrained:", repr("".join(vocab[i] for i in seq)))
        `}
      />
      <p>
        The loss sits right at <M>{'\\ln V'}</M> because the small unembedding makes all logits nearly equal — the
        starting point of every training run. Changing the last input token leaves every earlier position’s logits
        untouched, through two full layers. Everything chapter 5 does is make this exact function good at predicting
        text, at a scale of trillions of tokens.
      </p>

      <h2>Summary</h2>
      <ul>
        <li>
          Decoder-only forward pass: ids → embedding → <M>L</M> pre-norm blocks (RoPE attention + SwiGLU, residual) →
          final RMSNorm → unembedding → logits <code>(B, n, V)</code>.
        </li>
        <li>
          Training uses all <M>n</M> positions at once (shifted targets, cross-entropy); generation runs the model once
          per new token and uses only the last position’s logits.
        </li>
        <li>
          <M>{'P = L(2d\\,h d_{\\text{head}} + 2d\\,h_{kv} d_{\\text{head}} + 3d\\,d_{ff} + 2d) + Vd\\,(1\\text{ or }2) + d'}</M>.
          Llama 3 8B = 8,030,261,248: 70% FFN, 17% attention, 13% vocabulary, ~0% norms.
        </li>
        <li>
          Forward FLOPs ≈ <M>{'2P'}</M> per token plus an attention term growing with context; generation speed is
          bounded by memory bandwidth ÷ bytes of (active) weights.
        </li>
        <li>Later chapters swap the attention box, the FFN box, the output head and the number formats — nothing else.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What is the shape of the logits a decoder-only model produces for a batch of $B$ sequences of $n$ tokens with vocabulary $V$?',
    options: ['$(B, n, V)$', '$(B, V)$', '$(B, n, d)$', '$(n, n)$'],
    answer: 0,
    explain:
      'The unembedding maps every position’s $d$-vector to $V$ scores. In training all $n$ rows are used (one prediction per position); in generation only the last row.',
  },
  {
    type: 'mcq',
    prompt: 'A dense model has $d = 2{,}048$, $L = 24$, 16 query heads and 4 K/V heads of size 128, $d_{ff} = 8{,}192$ (SwiGLU), $V = 32{,}000$ with **tied** embeddings. Approximately how many parameters does it have?',
    options: ['≈ 1.5 B', '≈ 1.0 B', '≈ 2.4 B', '≈ 0.5 B'],
    answer: 0,
    explain:
      'Attention: $2 \\cdot 2048^2 + 2 \\cdot 2048 \\cdot 512 \\approx 10.5$ M. FFN: $3 \\cdot 2048 \\cdot 8192 \\approx 50.3$ M. Per layer ≈ 60.8 M, × 24 ≈ 1.46 B. Tied vocabulary: $32000 \\cdot 2048 \\approx 65.5$ M. Total ≈ 1.53 B.',
  },
  {
    type: 'mcq',
    prompt: 'During generation without a KV cache, why does the model only use the logits at the last position?',
    options: [
      'The earlier positions predict tokens that are already known; only the last one predicts the new token',
      'The other rows are masked to $-\\infty$',
      'Only the last position goes through the FFN',
      'The unembedding is applied to the mean of all positions',
    ],
    answer: 0,
    explain:
      'Position $t$ predicts token $t+1$. For every position but the last, that token is already in the input, so those predictions are wasted work at inference — one reason caching is used.',
  },
  {
    type: 'mcq',
    prompt: 'A dense 14 B-parameter model is stored in BF16 on a machine with 273 GB/s memory bandwidth. What is the best-case decoding speed for one sequence?',
    options: ['≈ 10 tokens/s', '≈ 20 tokens/s', '≈ 100 tokens/s', '≈ 2 tokens/s'],
    answer: 0,
    explain:
      'Each new token reads all weights once: $14\\text{ B} \\times 2$ bytes = 28 GB. $273 / 28 \\approx 9.8$ tokens/s, ignoring the KV cache.',
  },
  {
    type: 'mcq',
    prompt: 'In Llama 3 8B, which component holds the largest share of the parameters?',
    options: ['The SwiGLU feed-forward layers (~70%)', 'The attention projections (~50%)', 'The embedding and unembedding (~40%)', 'The RMSNorm gains (~10%)'],
    answer: 0,
    explain:
      'FFN: 5.64 B of 8.03 B ≈ 70%. Attention ≈ 17% (GQA shrinks $W_K$, $W_V$), vocabulary matrices ≈ 13%, norms a negligible 266 k.',
  },
  {
    type: 'mcq',
    prompt: 'During prefill of a 1,000-token prompt through a 32-layer model, how are the keys of layer 2 obtained?',
    options: [
      'One matmul of layer 1’s output (all 1,000 rows) with layer 2’s $W_K$, after layer 1 has finished',
      'One matmul of the token embeddings with layer 2’s $W_K$, in parallel with layer 1',
      'Token by token: 1,000 separate passes through layer 2',
      'They are copied from layer 1’s keys, which are shared by all layers',
    ],
    answer: 0,
    explain:
      'Keys are per layer and per token: $K^{(2)} = X^{(2)} W_K^{(2)}$, where $X^{(2)}$ is layer 1’s output. All positions are computed together (the causal mask handles ordering), but layer 2 must wait for layer 1 — all tokens at once, one layer at a time.',
  },
];
