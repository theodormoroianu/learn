import { useState } from 'react';
import { Boxes } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat, Switch } from '../../components/ui/Controls';

interface Cfg {
  V: number;
  d: number;
  L: number;
  dHead: number;
  kv: number;
  ff: number;
  gated: boolean;
  tied: boolean;
  /** GPT-2 extras: biases, LayerNorm (gain + bias), learned positions. */
  gpt2: boolean;
}

type PresetId = 'gpt2' | 'l8' | 'l70';
const PRESETS: Record<PresetId, Cfg & { name: string }> = {
  gpt2: { name: 'GPT-2', V: 50257, d: 768, L: 12, dHead: 64, kv: 12, ff: 3072, gated: false, tied: true, gpt2: true },
  l8: { name: 'Llama 8B', V: 128256, d: 4096, L: 32, dHead: 128, kv: 8, ff: 14336, gated: true, tied: false, gpt2: false },
  l70: { name: 'Llama 70B', V: 128256, d: 8192, L: 80, dHead: 128, kv: 8, ff: 28672, gated: true, tied: false, gpt2: false },
};

function count(c: Cfg) {
  const h = c.d / c.dHead;
  const kvDim = c.kv * c.dHead;
  let attn = c.d * c.d * 2 + c.d * kvDim * 2;
  let ffn = (c.gated ? 3 : 2) * c.d * c.ff;
  let norms = 2 * c.d;
  if (c.gpt2) {
    attn += 3 * c.d + c.d; // qkv + output biases
    ffn += c.ff + c.d;
    norms *= 2; // LayerNorm gain + bias
  }
  const emb = c.V * c.d * (c.tied ? 1 : 2) + (c.gpt2 ? 1024 * c.d : 0);
  const finalNorm = c.gpt2 ? 2 * c.d : c.d;
  const total = emb + c.L * (attn + ffn + norms) + finalNorm;
  return { h, emb, attn: c.L * attn, ffn: c.L * ffn, norms: c.L * norms + finalNorm, total };
}

const fmt = (x: number) => (x >= 1e9 ? `${(x / 1e9).toFixed(2)} B` : x >= 1e6 ? `${(x / 1e6).toFixed(1)} M` : `${(x / 1e3).toFixed(1)} k`);
const fmtBytes = (b: number) => (b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${(b / 1e6).toFixed(0)} MB`);

const fmtFlops = (f: number) => (f >= 1e12 ? `${(f / 1e12).toFixed(2)} TFLOP` : f >= 1e9 ? `${(f / 1e9).toFixed(1)} GFLOP` : `${(f / 1e6).toFixed(0)} MFLOP`);

const PARTS = [
  { key: 'emb', label: 'embeddings', color: 'var(--c1)' },
  { key: 'attn', label: 'attention', color: 'var(--c2)' },
  { key: 'ffn', label: 'feed-forward', color: 'var(--c3)' },
  { key: 'norms', label: 'norms', color: 'var(--c4)' },
] as const;

/** Where the parameters of a decoder-only transformer live. */
export function TransformerParamsWidget() {
  const [preset, setPreset] = useState<PresetId>('l8');
  const [cfg, setCfg] = useState<Cfg>(PRESETS.l8);
  const choose = (p: PresetId) => {
    setPreset(p);
    setCfg(PRESETS[p]);
  };
  const set = (patch: Partial<Cfg>) => setCfg((c) => ({ ...c, ...patch }));
  const r = count(cfg);
  const heads = r.h;

  return (
    <Widget
      title="Where the parameters live"
      icon={<Boxes />}
      help={
        <>
          <p>
            Pick a real configuration, then change the knobs. Attention counts <i>W_Q</i> and <i>W_O</i> (d × d each)
            plus <i>W_K</i> and <i>W_V</i> (d × KV-heads·d_head each). The FFN has 3 matrices of d × d_ff if gated
            (SwiGLU), 2 otherwise. Embeddings count once if tied, twice (embedding + unembedding) if untied.
          </p>
          <p>
            The GPT-2 preset also counts biases, LayerNorm biases and the 1,024 learned position vectors, which gives the
            well-known 124.4 M. Memory is weights only (no KV cache or activations); 4-bit ignores the small overhead of
            block scales.
          </p>
        </>
      }
    >
      <Segmented
        value={preset}
        onChange={choose}
        options={(Object.keys(PRESETS) as PresetId[]).map((k) => ({ value: k, label: PRESETS[k].name }))}
      />
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '4px 18px', marginTop: 10 }}>
        <Slider label="layers L" value={cfg.L} min={1} max={128} onChange={(L) => set({ L })} />
        <Slider
          label="width d"
          value={cfg.d}
          min={cfg.dHead * 4}
          max={cfg.dHead * 128}
          step={cfg.dHead}
          onChange={(d) => set({ d, kv: Math.min(cfg.kv, d / cfg.dHead), ff: Math.round((d * cfg.ff) / cfg.d) })}
          format={(v) => `${v} (${v / cfg.dHead} heads)`}
        />
        <Slider label="KV heads" value={cfg.kv} min={1} max={heads} onChange={(kv) => set({ kv })} format={(v) => (v === heads ? `${v} (MHA)` : v === 1 ? '1 (MQA)' : `${v} (GQA)`)} />
        <Slider label="d_ff / d" value={Math.round((cfg.ff / cfg.d) * 4) / 4} min={1} max={8} step={0.25} onChange={(x) => set({ ff: Math.round(cfg.d * x) })} />
      </div>
      <div className="widget-row">
        <Switch checked={cfg.tied} onChange={(tied) => set({ tied })} label="tied embeddings" />
        <Switch checked={cfg.gated} onChange={(gated) => set({ gated })} label="gated FFN (SwiGLU)" />
      </div>
      <div style={{ display: 'flex', height: 22, borderRadius: 8, overflow: 'hidden', marginTop: 14, border: '1px solid var(--border)' }} role="img" aria-label="Share of parameters by component">
        {PARTS.map((p) => (
          <div key={p.key} title={p.label} style={{ width: `${(r[p.key] / r.total) * 100}%`, background: p.color, transition: 'width .3s' }} />
        ))}
      </div>
      <div className="stats-row">
        {PARTS.map((p) => (
          <Stat key={p.key} k={p.label} v={`${fmt(r[p.key])} · ${((r[p.key] / r.total) * 100).toFixed(p.key === 'norms' ? 2 : 0)}%`} color={p.color} />
        ))}
      </div>
      <div className="stats-row">
        <Stat k="total parameters" v={fmt(r.total)} />
        <Stat k="BF16 weights" v={fmtBytes(r.total * 2)} />
        <Stat k="4-bit weights" v={fmtBytes(r.total * 0.5)} />
        <Stat k="forward FLOPs/token" v={fmtFlops(2 * r.total)} />
      </div>
      <p className="widget-caption">FLOPs ≈ 2 × parameters per token (one multiply + one add per weight), ignoring the attention-score term.</p>
    </Widget>
  );
}
