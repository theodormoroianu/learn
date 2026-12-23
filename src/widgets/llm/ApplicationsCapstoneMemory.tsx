import { useState } from 'react';
import { MemoryStick } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';

/** Published config values (params.json) for the two Mistral 5 preview models. */
export const MISTRAL5 = {
  nano: { label: 'Nano 95B-A7B', mixers: 40, softmax: 8, gdp: 32, gdpHeads: 24 },
  flash: { label: 'Flash 422B-A24B', mixers: 52, softmax: 12, gdp: 40, gdpHeads: 40 },
} as const;

const HEAD_DIM = 256; // one shared K head and one V head (MQA)
const IDX_DIM = 128; // one indexer key per position and layer
const TOPK = 2048;
const GIB = 2 ** 30;

export type Mistral5Size = keyof typeof MISTRAL5;

/** Per-sequence cache memory of the sparse-MQA layers, in bytes. */
export function capstoneKvBytes(size: Mistral5Size, ctx: number, kvBytes: number) {
  const m = MISTRAL5[size];
  const kv = m.softmax * 2 * HEAD_DIM * kvBytes * ctx;
  const idx = m.softmax * IDX_DIM * kvBytes * ctx;
  return { kv, idx };
}

/** Fixed-size Gated DeltaProduct state: heads x (128 x 64) matrix per layer, FP32. */
export function capstoneGdpBytes(size: Mistral5Size) {
  const m = MISTRAL5[size];
  return m.gdp * m.gdpHeads * 128 * 64 * 4;
}

/** A hypothetical "classic" version: every mixer block is full softmax attention with GQA (8 KV heads x 128). */
export function capstoneClassicBytes(size: Mistral5Size, ctx: number, kvBytes: number) {
  return MISTRAL5[size].mixers * 2 * 8 * 128 * kvBytes * ctx;
}

function fmt(bytes: number) {
  if (bytes >= GIB) return `${(bytes / GIB).toFixed(bytes >= 10 * GIB ? 0 : 1)} GiB`;
  if (bytes >= 2 ** 20) return `${(bytes / 2 ** 20).toFixed(0)} MiB`;
  return `${(bytes / 1024).toFixed(0)} KiB`;
}

/**
 * Capstone helper: how much per-sequence memory does Mistral 5 need as the context grows,
 * and how much attention data is read per decoded token?
 */
export function ApplicationsCapstoneMemoryWidget() {
  const [size, setSize] = useState<Mistral5Size>('nano');
  const [dtype, setDtype] = useState<'fp16' | 'fp8'>('fp16');
  const [exp, setExp] = useState(20); // context = 2^exp tokens
  const ctx = 2 ** exp;
  const b = dtype === 'fp16' ? 2 : 1;
  const m = MISTRAL5[size];
  const { kv, idx } = capstoneKvBytes(size, ctx, b);
  const gdp = capstoneGdpBytes(size);
  const total = kv + idx + gdp;
  const classic = capstoneClassicBytes(size, ctx, b);

  // bytes of attention data read for ONE decoded token
  const selected = Math.min(ctx, TOPK);
  const readSparse = m.softmax * (selected * 2 * HEAD_DIM * b + ctx * IDX_DIM * b) + gdp;
  const readClassic = classic / 1; // a full-attention layer reads every cached key and value

  const W = 320;
  const maxV = Math.max(classic, total);
  const barW = (v: number) => Math.max(2, (v / maxV) * (W - 20));
  const bars: [string, number, string][] = [
    ['Mistral 5 (sparse MQA + GDP)', total, 'var(--c1)'],
    [`classic: ${m.mixers} × GQA-8 softmax layers`, classic, 'var(--c2)'],
  ];

  return (
    <Widget
      title="Mistral 5 memory per conversation"
      icon={<MemoryStick />}
      help={
        <>
          <p>
            Values from the published configs: {m.softmax} of {m.mixers} mixer blocks use sparse MQA (one K and one V
            head of 256 dimensions, plus one 128-dimensional indexer key per position); FP16 matches the llama.cpp run, FP8 the vLLM config. The other {m.gdp} are Gated
            DeltaProduct layers with a fixed {m.gdpHeads} × (128 × 64) state each, kept in FP32.
          </p>
          <p>
            The “classic” bar is a hypothetical model with the same number of blocks but full softmax attention in all
            of them, using common GQA settings (8 KV heads × 128 dimensions). It is a reference point, not a real
            model. Real engines also allocate compute buffers that grow with the configured context; those are not
            included here.
          </p>
        </>
      }
    >
      <div className="widget-controls">
        <Segmented
          value={size}
          onChange={setSize}
          options={[
            { value: 'nano', label: 'Nano' },
            { value: 'flash', label: 'Flash' },
          ]}
        />
        <Segmented
          value={dtype}
          onChange={setDtype}
          options={[
            { value: 'fp16', label: 'FP16 cache' },
            { value: 'fp8', label: 'FP8 cache' },
          ]}
        />
        <Slider
          label="context window"
          value={exp}
          min={12}
          max={20}
          onChange={setExp}
          format={(v) => (2 ** v >= 2 ** 20 ? '1M (1,048,576)' : `${2 ** (v - 10)}k tokens`)}
        />
      </div>
      <svg viewBox={`0 0 ${W} 96`} width="100%" style={{ maxWidth: 520, display: 'block', margin: '6px auto' }}>
        {bars.map(([label, v, color], i) => (
          <g key={label}>
            <text x={10} y={18 + i * 44} fontSize={11} fill="var(--muted)">
              {label}: {fmt(v)}
            </text>
            <rect x={10} y={24 + i * 44} width={barW(v)} height={12} rx={3} fill={color} />
          </g>
        ))}
      </svg>
      <div className="stats-row">
        <Stat k="K/V cache" v={fmt(kv)} />
        <Stat k="indexer keys" v={fmt(idx)} />
        <Stat k="GDP state (fixed)" v={fmt(gdp)} />
        <Stat k="vs classic" v={`${(classic / total).toFixed(0)}× smaller`} color="var(--good)" />
        <Stat k="attention bytes read / token" v={fmt(readSparse)} />
        <Stat k="classic: bytes read / token" v={fmt(readClassic)} color="var(--bad)" />
      </div>
      <p className="widget-caption">
        Nano at 1M tokens with an FP16 cache: about 10 GiB, close to the ~10 GiB share of the 21.3 GiB Raschka measured
        when going from an 8k to a 1M window. Note how the indexer, which scores every cached position, becomes the
        largest attention read at long context — yet it is still far below what full attention would read.
      </p>
    </Widget>
  );
}
