import { useState } from 'react';
import { Calculator } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';

export interface MoeConfig {
  /** model width (residual stream) */
  d: number;
  /** number of MoE layers */
  layers: number;
  /** routed experts per layer */
  E: number;
  /** routed experts per token */
  k: number;
  /** hidden size of one routed expert */
  h: number;
  /** weight matrices per expert: 3 for SwiGLU (gate, up, down), 2 for a plain/squared-ReLU MLP */
  mats: 2 | 3;
  /** shared experts per layer and their hidden size */
  shared: number;
  sharedH: number;
  /** width the routed experts work in (= d for a classic MoE, smaller for latent MoE) */
  latent: number;
}

export const MOE_PRESETS: Record<string, { label: string; cfg: MoeConfig; note: string }> = {
  mixtral: {
    label: 'Mixtral 8x7B',
    cfg: { d: 4096, layers: 32, E: 8, k: 2, h: 14336, mats: 3, shared: 0, sharedH: 0, latent: 4096 },
    note: 'Mixtral 8x7B: 46.7 B total, 12.9 B active (incl. attention and embeddings).',
  },
  dsv3: {
    label: 'DeepSeek-V3',
    cfg: { d: 7168, layers: 58, E: 256, k: 8, h: 2048, mats: 3, shared: 1, sharedH: 2048, latent: 7168 },
    note: 'DeepSeek-V3: 671 B total, 37 B active. 58 of its 61 layers are MoE; the first 3 are dense.',
  },
  m5flash: {
    label: 'Mistral 5 Flash',
    cfg: { d: 5632, layers: 36, E: 512, k: 10, h: 7168, mats: 2, shared: 1, sharedH: 7168, latent: 1536 },
    note: 'Mistral 5 Flash: 422 B total, ~24 B active; values from its params.json (shared-expert size assumed equal to the routed one).',
  },
  m5nano: {
    label: 'Mistral 5 Nano',
    cfg: { d: 3072, layers: 28, E: 512, k: 10, h: 4096, mats: 2, shared: 1, sharedH: 4096, latent: 768 },
    note: 'Mistral 5 Nano: 95 B total, ~7 B active; values from its params.json (shared-expert size assumed equal to the routed one).',
  },
};

/** Parameter counts of the MoE layers only (attention, embeddings and dense layers excluded). */
export function moeCounts(c: MoeConfig) {
  const perExpert = c.mats * c.latent * c.h;
  const routed = c.layers * c.E * perExpert;
  const shared = c.layers * c.shared * c.mats * c.d * c.sharedH;
  const proj = c.latent < c.d ? c.layers * 2 * c.d * c.latent : 0;
  const router = c.layers * c.d * c.E;
  const total = routed + shared + proj + router;
  const activeRouted = c.layers * c.k * perExpert;
  const active = activeRouted + shared + proj + router;
  return { perExpert, routed, shared, proj, router, total, activeRouted, active };
}

export function fmtP(x: number) {
  if (x >= 1e12) return `${(x / 1e12).toFixed(2)} T`;
  if (x >= 1e9) return `${(x / 1e9).toFixed(x >= 1e11 ? 0 : 1)} B`;
  if (x >= 1e6) return `${(x / 1e6).toFixed(1)} M`;
  return `${(x / 1e3).toFixed(0)} k`;
}

const fmtGB = (bytes: number) => (bytes >= 1e12 ? `${(bytes / 1e12).toFixed(2)} TB` : `${(bytes / 1e9).toFixed(bytes >= 1e11 ? 0 : 1)} GB`);

/** MXFP4: 4-bit values plus one 8-bit scale per block of 32 → 4.25 bits per weight. */
const MXFP4_BYTES = 4.25 / 8;

export function MoeParamsWidget() {
  const [preset, setPreset] = useState('m5flash');
  const [cfg, setCfg] = useState<MoeConfig>(MOE_PRESETS.m5flash.cfg);
  const set = (p: Partial<MoeConfig>) => {
    setPreset('');
    setCfg((c) => ({ ...c, ...p }));
  };
  const n = moeCounts(cfg);
  const ratio = cfg.d / cfg.latent;

  return (
    <Widget
      title="MoE parameter calculator: total vs active"
      icon={<Calculator />}
      help={
        <>
          <p>
            Counts the parameters in the <b>MoE layers only</b>: routed experts, shared experts, the router (one
            <i> d × E</i> matrix) and, for a latent MoE, the down/up projections between the model width and the
            experts’ latent width. Attention, embeddings and dense layers are not included, so the totals are a bit
            below the headline model sizes.
          </p>
          <p>
            One routed expert has <i>mats × latent × h</i> weights: 3 matrices for a SwiGLU expert, 2 for the squared-ReLU
            MLP the Mistral 5 / Nemotron experts use. Per token, only <i>k</i> routed experts run, but the shared
            experts, router and projections always run.
          </p>
          <p>
            Memory columns: BF16 = 2 bytes per weight; MXFP4 = 4.25 bits per weight (4-bit values + one 8-bit scale per
            32). “Read per token” is how many bytes of routed-expert weights one token touches in MXFP4 — what limits
            decoding speed at batch size 1.
          </p>
        </>
      }
    >
      <Segmented
        value={preset}
        onChange={(v) => {
          setPreset(v);
          setCfg(MOE_PRESETS[v].cfg);
        }}
        options={Object.entries(MOE_PRESETS).map(([k, p]) => ({ value: k, label: p.label }))}
      />
      <div style={{ fontSize: 12.5, color: 'var(--muted)', margin: '8px 0' }}>
        {preset ? MOE_PRESETS[preset].note : 'Custom configuration.'}
      </div>
      <div className="widget-controls">
        <Slider label="model width d" value={cfg.d} min={1024} max={8192} step={256} onChange={(d) => set({ d, latent: Math.min(cfg.latent === cfg.d ? d : cfg.latent, d) })} />
        <Slider label="MoE layers" value={cfg.layers} min={1} max={64} onChange={(layers) => set({ layers })} />
        <Slider
          label="routed experts E"
          value={Math.log2(cfg.E)}
          min={3}
          max={10}
          onChange={(v) => set({ E: 2 ** v, k: Math.min(cfg.k, 2 ** v) })}
          format={(v) => String(2 ** v)}
        />
        <Slider label="active experts k" value={cfg.k} min={1} max={Math.min(32, cfg.E)} onChange={(k) => set({ k })} />
        <Slider label="expert hidden size h" value={cfg.h} min={256} max={16384} step={256} onChange={(h) => set({ h })} />
        <Slider
          label="expert latent width"
          value={cfg.latent}
          min={256}
          max={cfg.d}
          step={256}
          onChange={(latent) => set({ latent })}
          format={(v) => (v >= cfg.d ? `${v} (no latent)` : `${v} (${(cfg.d / v).toFixed(1)}× smaller)`)}
        />
        <Slider label="shared experts" value={cfg.shared} min={0} max={2} onChange={(shared) => set({ shared, sharedH: cfg.sharedH || cfg.h })} />
      </div>
      <div className="stats-row">
        <Stat k="one routed expert" v={fmtP(n.perExpert)} />
        <Stat k="MoE params total" v={fmtP(n.total)} color="var(--c1)" />
        <Stat k="active per token" v={fmtP(n.active)} color="var(--c2)" />
        <Stat k="active fraction" v={`${((n.active / n.total) * 100).toFixed(1)}%`} />
      </div>
      <div className="stats-row">
        <Stat k="routed experts, BF16" v={fmtGB(n.routed * 2)} />
        <Stat k="routed experts, MXFP4" v={fmtGB(n.routed * MXFP4_BYTES)} />
        <Stat k="expert bytes read / token (MXFP4)" v={fmtGB(n.activeRouted * MXFP4_BYTES)} />
        <Stat k="latent compression" v={ratio > 1.001 ? `${ratio.toFixed(1)}×` : 'none'} />
      </div>
    </Widget>
  );
}
