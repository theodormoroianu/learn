import { useState } from 'react';
import { MemoryStick } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat, Switch } from '../../components/ui/Controls';

/** Llama-3-like shapes, used only to make the arithmetic concrete. */
const MODELS = {
  '1b': { label: '1B', N: 1.2e9, L: 16, h: 2048 },
  '8b': { label: '8B', N: 8e9, L: 32, h: 4096 },
  '70b': { label: '70B', N: 70e9, L: 80, h: 8192 },
  '405b': { label: '405B', N: 405e9, L: 126, h: 16384 },
} as const;
type ModelKey = keyof typeof MODELS;
type Zero = '0' | '1' | '2' | '3';
type TP = '1' | '2' | '4' | '8';

const GB = 1e9;

export function trainingMemory(opts: {
  N: number;
  L: number;
  h: number;
  seq: number;
  mb: number;
  dp: number;
  tp: number;
  zero: number;
  ckpt: boolean;
}) {
  const { N, L, h, seq, mb, dp, tp, zero, ckpt } = opts;
  const perTP = N / tp;
  const weights = (2 * perTP) / (zero >= 3 ? dp : 1);
  const grads = (2 * perTP) / (zero >= 2 ? dp : 1);
  const optim = (12 * perTP) / (zero >= 1 ? dp : 1);
  // ~34·s·b·h bytes per layer in 16-bit with FlashAttention (Korthikanti et al. 2022), split by TP + sequence parallelism.
  const perLayer = (34 * seq * mb * h) / tp;
  const acts = ckpt ? L * ((2 * seq * mb * h) / tp) + perLayer : L * perLayer;
  return { weights, grads, optim, acts, total: weights + grads + optim + acts };
}

const SEGS = [
  { key: 'weights', label: 'BF16 weights', color: 'var(--c1)' },
  { key: 'grads', label: 'BF16 grads', color: 'var(--c2)' },
  { key: 'optim', label: 'FP32 master + Adam m, v', color: 'var(--c4)' },
  { key: 'acts', label: 'activations', color: 'var(--c3)' },
] as const;

/** Per-GPU memory for mixed-precision Adam training under data / ZeRO / tensor parallelism. */
export function TrainingMemoryWidget() {
  const [model, setModel] = useState<ModelKey>('8b');
  const [logDp, setLogDp] = useState(3);
  const [zero, setZero] = useState<Zero>('0');
  const [tp, setTp] = useState<TP>('1');
  const [seqK, setSeqK] = useState(4);
  const [mb, setMb] = useState(1);
  const [ckpt, setCkpt] = useState(false);
  const [cap, setCap] = useState<'24' | '80' | '192'>('80');

  const m = MODELS[model];
  const dp = 2 ** logDp;
  const r = trainingMemory({ N: m.N, L: m.L, h: m.h, seq: seqK * 1024, mb, dp, tp: Number(tp), zero: Number(zero), ckpt });
  const capB = Number(cap) * GB;
  const scale = Math.max(r.total, capB) * 1.08;
  const W = 320;
  let x = 0;
  const fits = r.total <= capB;
  const f = (b: number) => (b / GB >= 100 ? (b / GB).toFixed(0) : (b / GB).toFixed(1));

  return (
    <Widget
      title="Training-memory calculator"
      icon={<MemoryStick />}
      help={
        <>
          <p>
            Mixed-precision Adam needs about <b>16 bytes per parameter</b> of “model state”: 2 (BF16 weights) + 2 (BF16
            gradients) + 4 (FP32 master weights) + 4 + 4 (Adam’s first and second moments).
          </p>
          <ul>
            <li>
              <b>Data parallel</b> (ZeRO off): every GPU holds a full copy of all 16 bytes/param.
            </li>
            <li>
              <b>ZeRO-1/2/3</b> shard the optimizer state, then also gradients, then also the weights across the
              data-parallel GPUs (ZeRO-3 ≈ PyTorch FSDP).
            </li>
            <li>
              <b>Tensor parallel</b> splits every weight matrix (and, with sequence parallelism, the activations) across
              t GPUs, usually inside one 8-GPU server.
            </li>
            <li>
              Activations use the rough estimate 34·s·b·h bytes per layer (FlashAttention, no s² score matrix);
              full checkpointing keeps only each layer’s 2·s·b·h-byte input and recomputes one layer at a time.
            </li>
          </ul>
          <p>
            Model shapes are Llama-3-like and the estimate ignores the logits buffer, temporary communication buffers
            and fragmentation — budget another 10–20 % in practice.
          </p>
        </>
      }
    >
      <Segmented
        value={model}
        onChange={setModel}
        options={(Object.keys(MODELS) as ModelKey[]).map((k) => ({ value: k, label: MODELS[k].label }))}
      />
      <svg viewBox={`0 0 ${W} 64`} width="100%" role="img" aria-label="Per-GPU memory breakdown" style={{ marginTop: 12, display: 'block' }}>
        <rect x={0} y={8} width={W} height={30} rx={6} fill="var(--surface-2)" stroke="var(--border)" />
        {SEGS.map((s) => {
          const w = (r[s.key] / scale) * W;
          const el = <rect key={s.key} x={x} y={8} width={Math.max(0, w)} height={30} fill={s.color} opacity={0.85} />;
          x += w;
          return el;
        })}
        <line x1={(capB / scale) * W} x2={(capB / scale) * W} y1={2} y2={44} stroke={fits ? 'var(--good)' : 'var(--bad)'} strokeWidth={2.5} />
        <text
          x={Math.min((capB / scale) * W, W - 2)}
          y={58}
          textAnchor={capB / scale > 0.7 ? 'end' : 'middle'}
          style={{ fontSize: 11, fill: 'var(--muted)' }}
        >
          {cap} GB GPU
        </text>
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 14px', fontSize: 12.5, color: 'var(--muted)' }}>
        {SEGS.map((s) => (
          <span key={s.key} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
            <i style={{ width: 10, height: 10, borderRadius: 2, background: s.color, display: 'inline-block' }} />
            {s.label}: {f(r[s.key])} GB
          </span>
        ))}
      </div>
      <div className="widget-controls">
        <Slider label="data-parallel GPUs" value={logDp} min={0} max={10} onChange={setLogDp} format={(v) => String(2 ** v)} />
        <Slider label="sequence length" value={seqK} min={1} max={32} onChange={setSeqK} format={(v) => `${v}k tokens`} />
        <Slider label="micro-batch (sequences)" value={mb} min={1} max={16} onChange={setMb} />
        <div>
          <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>ZeRO stage</div>
          <Segmented
            value={zero}
            onChange={setZero}
            options={[
              { value: '0', label: 'off' },
              { value: '1', label: '1' },
              { value: '2', label: '2' },
              { value: '3', label: '3/FSDP' },
            ]}
          />
        </div>
        <div>
          <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>tensor-parallel degree</div>
          <Segmented
            value={tp}
            onChange={setTp}
            options={(['1', '2', '4', '8'] as TP[]).map((v) => ({ value: v, label: v }))}
          />
        </div>
        <div>
          <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>GPU memory</div>
          <Segmented
            value={cap}
            onChange={setCap}
            options={[
              { value: '24', label: '24 GB' },
              { value: '80', label: '80 GB' },
              { value: '192', label: '192 GB' },
            ]}
          />
        </div>
        <Switch checked={ckpt} onChange={setCkpt} label="activation checkpointing" />
      </div>
      <div className="stats-row">
        <Stat k="model state, 1 GPU" v={`${f(16 * m.N)} GB`} />
        <Stat k="per GPU, this setup" v={`${f(r.total)} GB`} color={fits ? 'var(--good)' : 'var(--bad)'} />
        <Stat k="GPUs in total" v={String(dp * Number(tp))} />
        <Stat k="verdict" v={fits ? 'fits' : 'out of memory'} />
      </div>
    </Widget>
  );
}
