import { useState } from 'react';
import { Gauge } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { M } from '../../components/ui/Math';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';

/** Published shapes of three dense models (config.json values). */
const MODELS = {
  l2_7b: { label: 'Llama 2 7B (MHA)', N: 6.74e9, L: 32, nq: 32, nkv: 32, dh: 128 },
  l3_8b: { label: 'Llama 3 8B', N: 8.03e9, L: 32, nq: 32, nkv: 8, dh: 128 },
  l3_70b: { label: 'Llama 3 70B', N: 70.6e9, L: 80, nq: 64, nkv: 8, dh: 128 },
} as const;
type ModelKey = keyof typeof MODELS;

/** Peak dense BF16 tensor throughput and memory bandwidth. DGX Spark FLOPs are an estimate. */
const GPUS = {
  h100: { label: 'H100 SXM', mem: 80e9, bw: 3.35e12, flops: 989e12 },
  rtx4090: { label: 'RTX 4090', mem: 24e9, bw: 1.01e12, flops: 165e12 },
  spark: { label: 'DGX Spark', mem: 128e9, bw: 273e9, flops: 125e12 },
} as const;
type GpuKey = keyof typeof GPUS;

const WFMT = { bf16: 2, fp8: 1, fp4: 4.25 / 8 } as const;
type WFmt = keyof typeof WFMT;

export function kvBytesPerToken(m: { L: number; nkv: number; dh: number }, bytes: number) {
  return 2 * m.L * m.nkv * m.dh * bytes;
}

/** Roofline estimate of one decode step for a batch of B sequences, each with ctx tokens of context. */
export function decodeStep(opts: { N: number; L: number; nq: number; nkv: number; dh: number; wb: number; kvb: number; B: number; ctx: number; bw: number; flops: number }) {
  const { N, L, nq, dh, wb, kvb, B, ctx, bw, flops } = opts;
  const wBytes = N * wb;
  const kvBytes = B * ctx * kvBytesPerToken(opts, kvb);
  const fl = B * (2 * N + 4 * L * ctx * nq * dh);
  const tMem = (wBytes + kvBytes) / bw;
  const tFlop = fl / flops;
  return { wBytes, kvBytes, fl, tMem, tFlop, t: Math.max(tMem, tFlop), intensity: fl / (wBytes + kvBytes) };
}

const gb = (b: number) => (b >= 100e9 ? (b / 1e9).toFixed(0) : (b / 1e9).toFixed(1));
const ms = (s: number) => (s * 1e3 >= 100 ? (s * 1e3).toFixed(0) : (s * 1e3).toFixed(1));
const num = (x: number) => (x >= 1000 ? Math.round(x).toLocaleString('en-US') : x >= 10 ? x.toFixed(0) : x.toFixed(1));

export function InferenceDecodeWidget() {
  const [model, setModel] = useState<ModelKey>('l3_8b');
  const [gpu, setGpu] = useState<GpuKey>('h100');
  const [wf, setWf] = useState<WFmt>('bf16');
  const [kvf, setKvf] = useState<'bf16' | 'fp8'>('bf16');
  const [logCtx, setLogCtx] = useState(12);
  const [logB, setLogB] = useState(0);

  const m = MODELS[model];
  const g = GPUS[gpu];
  const B = 2 ** logB;
  const ctx = 2 ** logCtx;
  const r = decodeStep({ ...m, wb: WFMT[wf], kvb: kvf === 'bf16' ? 2 : 1, B, ctx, bw: g.bw, flops: g.flops });
  const used = r.wBytes + r.kvBytes;
  const fits = used <= g.mem;
  const memBound = r.tMem >= r.tFlop;
  const ridge = g.flops / g.bw;
  const W = 320;
  const scale = Math.max(used, g.mem) * 1.06;
  const wW = (r.wBytes / scale) * W;
  const kW = (r.kvBytes / scale) * W;
  const capX = (g.mem / scale) * W;

  return (
    <Widget
      title="Decode-speed calculator (roofline)"
      icon={<Gauge />}
      help={
        <>
          <p>
            Every decode step reads <b>all the weights</b> once (shared by the whole batch) plus <b>each sequence’s KV
            cache</b>, and does about <M>{'2N'}</M> FLOPs per token for the matmuls plus{' '}
            <M>{'4 L \\cdot n_{\\text{ctx}} \\cdot n_q d_{\\text{head}}'}</M> for attention.
          </p>
          <p>
            Step time is the larger of <i>bytes ÷ bandwidth</i> and <i>FLOPs ÷ peak FLOP/s</i> — the{' '}
            <b>roofline</b> model. Real engines reach maybe 60–85% of either peak, so treat the numbers as upper bounds
            on speed.
          </p>
          <p>
            KV cache per token = <M>{'2 \\cdot L \\cdot n_{kv} \\cdot d_{\\text{head}} \\cdot \\text{bytes}'}</M>. “4-bit”
            means MXFP4: 4 bits per weight plus one 8-bit scale per 32 weights = 4.25 bits. GPU figures are dense BF16
            peaks; the DGX Spark FLOP figure is an estimate.
          </p>
        </>
      }
    >
      <Segmented value={model} onChange={setModel} options={(Object.keys(MODELS) as ModelKey[]).map((k) => ({ value: k, label: MODELS[k].label }))} />
      <div style={{ height: 8 }} />
      <Segmented value={gpu} onChange={setGpu} options={(Object.keys(GPUS) as GpuKey[]).map((k) => ({ value: k, label: GPUS[k].label }))} />
      <svg viewBox={`0 0 ${W} 64`} width="100%" role="img" aria-label="Memory: weights versus KV cache" style={{ marginTop: 12, display: 'block' }}>
        <rect x={0} y={8} width={W} height={28} rx={6} fill="var(--surface-2)" stroke="var(--border)" />
        <rect x={0} y={8} width={wW} height={28} fill="var(--c1)" opacity={0.85} />
        <rect x={wW} y={8} width={kW} height={28} fill="var(--c3)" opacity={0.85} />
        <line x1={capX} x2={capX} y1={2} y2={42} stroke={fits ? 'var(--good)' : 'var(--bad)'} strokeWidth={2.5} />
        <text x={Math.min(capX, W - 2)} y={58} textAnchor={capX > W * 0.7 ? 'end' : 'middle'} style={{ fontSize: 11, fill: 'var(--muted)' }}>
          {gb(g.mem)} GB memory
        </text>
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 14px', fontSize: 12.5, color: 'var(--muted)' }}>
        <span>
          <i style={{ width: 10, height: 10, borderRadius: 2, background: 'var(--c1)', display: 'inline-block', marginRight: 5 }} />
          weights: {gb(r.wBytes)} GB
        </span>
        <span>
          <i style={{ width: 10, height: 10, borderRadius: 2, background: 'var(--c3)', display: 'inline-block', marginRight: 5 }} />
          KV cache: {gb(r.kvBytes)} GB ({(kvBytesPerToken(m, kvf === 'bf16' ? 2 : 1) / 1024).toFixed(0)} KiB/token)
        </span>
      </div>
      <div className="widget-controls">
        <Slider label="context length per sequence" value={logCtx} min={10} max={17} onChange={setLogCtx} format={(v) => `${2 ** (v - 10)}k tokens`} />
        <Slider label="batch (concurrent sequences)" value={logB} min={0} max={8} onChange={setLogB} format={(v) => String(2 ** v)} />
        <div>
          <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>weights</div>
          <Segmented
            value={wf}
            onChange={setWf}
            options={[
              { value: 'bf16', label: 'BF16' },
              { value: 'fp8', label: 'FP8' },
              { value: 'fp4', label: '4-bit' },
            ]}
          />
        </div>
        <div>
          <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>KV cache</div>
          <Segmented
            value={kvf}
            onChange={setKvf}
            options={[
              { value: 'bf16', label: 'BF16' },
              { value: 'fp8', label: 'FP8' },
            ]}
          />
        </div>
      </div>
      <div className="stats-row">
        <Stat k="step time" v={`${ms(r.t)} ms`} />
        <Stat k="tok/s per sequence" v={fits ? num(1 / r.t) : '—'} color="var(--accent)" />
        <Stat k="tok/s total" v={fits ? num(B / r.t) : '—'} />
        <Stat k="bound by" v={!fits ? 'out of memory' : memBound ? 'memory bandwidth' : 'compute'} color={fits ? (memBound ? 'var(--c4)' : 'var(--c5)') : 'var(--bad)'} />
      </div>
      <p className="widget-caption">
        Arithmetic intensity {r.intensity.toFixed(1)} FLOP/byte vs this GPU’s ridge point {ridge.toFixed(0)} FLOP/byte.
        Double the batch at short context: total throughput nearly doubles for free, because the weights are read once
        for everyone. At long context the KV cache — read separately for every sequence — takes over.
      </p>
    </Widget>
  );
}
