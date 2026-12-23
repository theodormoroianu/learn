import { useState } from 'react';
import { Database } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';

type Scheme = 'mha' | 'gqa' | 'mqa' | 'mla';

interface KvConfig {
  scheme: Scheme;
  /** layers that keep a KV cache */
  L: number;
  /** query heads */
  H: number;
  /** head dimension */
  dh: number;
  /** K/V heads for GQA */
  g: number;
  /** MLA: compressed latent width */
  latent: number;
  /** MLA: width of the decoupled RoPE key */
  rope: number;
}

const PRESETS: Record<string, { label: string; cfg: KvConfig; note: string }> = {
  llama2: {
    label: 'Llama 2 7B',
    cfg: { scheme: 'mha', L: 32, H: 32, dh: 128, g: 32, latent: 512, rope: 64 },
    note: 'Llama 2 7B: classic multi-head attention, 32 layers × 32 K/V heads of 128 dims.',
  },
  llama3: {
    label: 'Llama 3 8B',
    cfg: { scheme: 'gqa', L: 32, H: 32, dh: 128, g: 8, latent: 512, rope: 64 },
    note: 'Llama 3 8B: same shape, but GQA with 8 K/V heads, each shared by 4 query heads.',
  },
  dsv3: {
    label: 'DeepSeek-V3',
    cfg: { scheme: 'mla', L: 61, H: 128, dh: 128, g: 128, latent: 512, rope: 64 },
    note: 'DeepSeek-V3: MLA caches one 512-dim latent plus one 64-dim RoPE key per token and layer, shared by all 128 heads.',
  },
  m5nano: {
    label: 'Mistral 5 Nano',
    cfg: { scheme: 'mqa', L: 8, H: 16, dh: 256, g: 1, latent: 512, rope: 64 },
    note: 'Mistral 5 Nano: only its 8 softmax layers keep a cache, each MQA with one 256-dim K/V head (the 128-dim indexer key is not counted here).',
  },
};

/** Cached numbers per token per layer. */
export function kvValuesPerLayer(c: KvConfig) {
  switch (c.scheme) {
    case 'mha':
      return 2 * c.H * c.dh;
    case 'gqa':
      return 2 * c.g * c.dh;
    case 'mqa':
      return 2 * c.dh;
    case 'mla':
      return c.latent + c.rope;
  }
}

const fmtBytes = (b: number) => {
  if (b >= 2 ** 40) return `${(b / 2 ** 40).toFixed(2)} TiB`;
  if (b >= 2 ** 30) return `${(b / 2 ** 30).toFixed(b >= 2 ** 34 ? 0 : 1)} GiB`;
  if (b >= 2 ** 20) return `${(b / 2 ** 20).toFixed(1)} MiB`;
  return `${(b / 2 ** 10).toFixed(1)} KiB`;
};

const divisors = (n: number) => Array.from({ length: n }, (_, i) => i + 1).filter((d) => n % d === 0);

export function EfficientAttentionKvCacheWidget() {
  const [preset, setPreset] = useState('llama3');
  const [cfg, setCfg] = useState<KvConfig>(PRESETS.llama3.cfg);
  const [ctxLog, setCtxLog] = useState(17); // 2^17 = 128k
  const [bytes, setBytes] = useState<'2' | '1'>('2');
  const set = (p: Partial<KvConfig>) => {
    setPreset('');
    setCfg((c) => ({ ...c, ...p }));
  };
  const ctx = 2 ** ctxLog;
  const b = Number(bytes);
  const perLayer = kvValuesPerLayer(cfg);
  const perToken = perLayer * cfg.L * b;
  const mhaPerToken = 2 * cfg.H * cfg.dh * cfg.L * b;
  const divs = divisors(cfg.H);
  const gIdx = Math.max(0, divs.indexOf(divs.reduce((best, d) => (Math.abs(d - cfg.g) < Math.abs(best - cfg.g) ? d : best), divs[0])));

  return (
    <Widget
      title="KV-cache calculator: MHA, GQA, MQA, MLA"
      icon={<Database />}
      help={
        <>
          <p>
            Every layer with softmax attention caches, for every token, what later queries will need. For MHA that is
            one key and one value per query head (<i>2·H·d_head</i> numbers); GQA keeps one per <i>group</i> of query
            heads (<i>2·g·d_head</i>); MQA keeps a single key and value (<i>2·d_head</i>); MLA keeps one compressed
            latent plus a small decoupled RoPE key (<i>d_c + d_rope</i>), from which all heads’ keys and values are
            reconstructed.
          </p>
          <p>
            Multiply by layers, bytes per number and context length to get the memory of <b>one</b> sequence. A server
            needs this once per concurrent user, which is why the “× vs MHA” figure matters so much.
          </p>
          <p>“× vs MHA” compares with full multi-head attention using the same layers, heads and head size.</p>
        </>
      }
    >
      <Segmented
        value={preset}
        onChange={(v) => {
          setPreset(v);
          setCfg(PRESETS[v].cfg);
        }}
        options={Object.entries(PRESETS).map(([k, p]) => ({ value: k, label: p.label }))}
      />
      <div style={{ fontSize: 12.5, color: 'var(--muted)', margin: '8px 0' }}>
        {preset ? PRESETS[preset].note : 'Custom configuration.'}
      </div>
      <div style={{ marginBottom: 10 }}>
        <Segmented
          value={cfg.scheme}
          onChange={(scheme) => set({ scheme, g: scheme === 'mha' ? cfg.H : scheme === 'mqa' ? 1 : Math.min(cfg.g, cfg.H) })}
          options={[
            { value: 'mha', label: 'MHA' },
            { value: 'gqa', label: 'GQA' },
            { value: 'mqa', label: 'MQA' },
            { value: 'mla', label: 'MLA' },
          ]}
        />
      </div>
      <div className="widget-controls">
        <Slider label="layers with a KV cache" value={cfg.L} min={1} max={128} onChange={(L) => set({ L })} />
        <Slider
          label="query heads H"
          value={cfg.H}
          min={4}
          max={128}
          step={4}
          onChange={(H) => set({ H, g: Math.min(cfg.g, H) })}
        />
        <Slider label="head dim" value={cfg.dh} min={64} max={256} step={32} onChange={(dh) => set({ dh })} />
        {cfg.scheme === 'gqa' && (
          <Slider
            label="K/V heads g (divides H)"
            value={gIdx}
            min={0}
            max={divs.length - 1}
            onChange={(i) => set({ g: divs[i] })}
            format={(i) => `${divs[i]} (${cfg.H / divs[i]} queries each)`}
          />
        )}
        {cfg.scheme === 'mla' && (
          <>
            <Slider label="latent width d_c" value={cfg.latent} min={128} max={2048} step={64} onChange={(latent) => set({ latent })} />
            <Slider label="RoPE key width" value={cfg.rope} min={0} max={128} step={16} onChange={(rope) => set({ rope })} />
          </>
        )}
        <Slider
          label="context length"
          value={ctxLog}
          min={10}
          max={20}
          onChange={setCtxLog}
          format={(v) => (v >= 20 ? '1M' : `${2 ** (v - 10)}k`)}
        />
        <div>
          <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>cache precision</div>
          <Segmented
            value={bytes}
            onChange={setBytes}
            options={[
              { value: '2', label: 'BF16' },
              { value: '1', label: 'FP8' },
            ]}
          />
        </div>
      </div>
      <div className="stats-row">
        <Stat k="numbers / token / layer" v={perLayer.toLocaleString('en-US')} />
        <Stat k="per token (all layers)" v={fmtBytes(perToken)} color="var(--c1)" />
        <Stat k="one sequence at this context" v={fmtBytes(perToken * ctx)} color="var(--c2)" />
        <Stat k="× smaller than MHA" v={`${(mhaPerToken / perToken).toFixed(perToken === mhaPerToken ? 0 : 1)}×`} />
      </div>
      <p className="widget-caption">
        Try Llama 2 → Llama 3: the same model shape, 4× less cache. Then DeepSeek-V3: 61 layers and 128 heads, yet less
        cache per token than Llama 3 8B.
      </p>
    </Widget>
  );
}
