import { useMemo, useState } from 'react';
import { Copy } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';
import { mulberry32 } from '../../lib/stats';

const PRESETS = {
  boiler: [
    'Breaking news: the city council approved the new budget on Tuesday after a long debate about funding for public parks and libraries. Subscribe to our newsletter for more updates.',
    'BREAKING NEWS - The city council approved the new budget on Tuesday after a long debate about funding for public parks and schools. Subscribe to our newsletter for daily updates!',
  ],
  paraphrase: [
    'The city council approved the new budget on Tuesday after a long debate about funding for public parks and libraries.',
    'After lengthy discussions over money for libraries and parks, councillors voted the budget through on Tuesday.',
  ],
  different: [
    'To install the package, run pip install numpy and then import it in your script as np.',
    'The city council approved the new budget on Tuesday after a long debate about funding for public parks and libraries.',
  ],
} as const;
type PresetKey = keyof typeof PRESETS;

/** 32-bit FNV-1a hash of a string. */
function fnv1a(s: string) {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}
/** MurmurHash3 finaliser: a cheap, well-mixed 32-bit permutation. */
function fmix32(x: number) {
  let h = x >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
}

function shingles(text: string, k: number) {
  const words = text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
  const out = new Set<string>();
  for (let i = 0; i + k <= words.length; i++) out.add(words.slice(i, i + k).join(' '));
  return out;
}

const SEEDS = (() => {
  const r = mulberry32(42);
  return Array.from({ length: 256 }, () => Math.floor(r() * 2 ** 32) >>> 0);
})();

function signature(set: Set<string>, nHash: number) {
  const hs = [...set].map(fnv1a);
  return SEEDS.slice(0, nHash).map((seed) => {
    let m = Infinity;
    for (const h of hs) m = Math.min(m, fmix32(h ^ seed));
    return m;
  });
}

const box: React.CSSProperties = {
  width: '100%',
  minHeight: 78,
  padding: '8px 10px',
  borderRadius: 10,
  border: '1px solid var(--border-strong)',
  background: 'var(--surface-2)',
  color: 'var(--text)',
  fontFamily: 'var(--font-mono)',
  fontSize: 13,
  resize: 'vertical',
  boxSizing: 'border-box',
};

/** Near-duplicate detection with word shingles and MinHash. */
export function MinHashWidget() {
  const [preset, setPreset] = useState<PresetKey>('boiler');
  const [a, setA] = useState<string>(PRESETS.boiler[0]);
  const [b, setB] = useState<string>(PRESETS.boiler[1]);
  const [k, setK] = useState(3);
  const [nHash, setNHash] = useState(64);

  const res = useMemo(() => {
    const sa = shingles(a, k);
    const sb = shingles(b, k);
    let inter = 0;
    sa.forEach((x) => sb.has(x) && inter++);
    const union = sa.size + sb.size - inter;
    const jac = union ? inter / union : 0;
    const ga = signature(sa, nHash);
    const gb = signature(sb, nHash);
    const match = ga.map((x, i) => sa.size > 0 && sb.size > 0 && x === gb[i]);
    const est = match.filter(Boolean).length / nHash;
    return { na: sa.size, nb: sb.size, inter, union, jac, match, est };
  }, [a, b, k, nHash]);

  const pick = (p: PresetKey) => {
    setPreset(p);
    setA(PRESETS[p][0]);
    setB(PRESETS[p][1]);
  };
  const dup = res.est >= 0.5;

  return (
    <Widget
      title="MinHash near-duplicate detector"
      icon={<Copy />}
      help={
        <>
          <p>
            Each document becomes a <b>set of shingles</b> (overlapping runs of k words). Similarity is the Jaccard index
            |A∩B| / |A∪B|.
          </p>
          <p>
            MinHash applies many random hash functions to every shingle and keeps only the <b>minimum</b> per function.
            For one random hash, P(min of A = min of B) equals the Jaccard index exactly, so the fraction of matching
            slots (green squares) is an unbiased estimate of it — from a fixed-size signature, without ever comparing
            the documents directly.
          </p>
          <p>
            Try: change one word in a text and watch how many shingles it destroys (k of them). Larger k is stricter;
            more hash functions give a less noisy estimate (standard error ≈ √(J(1−J)/n)).
          </p>
        </>
      }
    >
      <Segmented
        value={preset}
        onChange={pick}
        options={[
          { value: 'boiler', label: 'boilerplate copy' },
          { value: 'paraphrase', label: 'paraphrase' },
          { value: 'different', label: 'unrelated' },
        ]}
      />
      <div style={{ display: 'grid', gap: 8, marginTop: 10 }}>
        <textarea aria-label="Document A" style={box} value={a} onChange={(e) => setA(e.target.value)} />
        <textarea aria-label="Document B" style={box} value={b} onChange={(e) => setB(e.target.value)} />
      </div>
      <div className="widget-controls">
        <Slider label="shingle size k (words)" value={k} min={1} max={5} onChange={setK} />
        <Slider label="hash functions" value={nHash} min={8} max={256} step={8} onChange={setNHash} />
      </div>
      <div
        aria-label="MinHash signature comparison: green means the slot matches"
        style={{ display: 'flex', flexWrap: 'wrap', gap: 2, marginTop: 12 }}
      >
        {res.match.map((m, i) => (
          <span
            key={i}
            style={{
              width: 9,
              height: 9,
              borderRadius: 2,
              background: m ? 'var(--good)' : 'var(--surface-3)',
              border: '1px solid var(--border)',
            }}
          />
        ))}
      </div>
      <div className="stats-row">
        <Stat k="shingles A / B" v={`${res.na} / ${res.nb}`} />
        <Stat k="shared / union" v={`${res.inter} / ${res.union}`} />
        <Stat k="true Jaccard" v={res.jac.toFixed(2)} color="var(--c1)" />
        <Stat k="MinHash estimate" v={res.est.toFixed(2)} color="var(--c2)" />
      </div>
      <p className="widget-caption">
        With a threshold of 0.5 on the estimate, this pair would be{' '}
        <b style={{ color: dup ? 'var(--bad)' : 'var(--good)' }}>{dup ? 'flagged as a near-duplicate' : 'kept as distinct'}</b>.
        Note that a paraphrase shares meaning but few shingles — MinHash catches copies, not rewordings.
      </p>
    </Widget>
  );
}
