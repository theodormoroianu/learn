import { useState } from 'react';
import { motion } from 'motion/react';
import { Grid3x3 } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented } from '../../components/ui/Controls';

const SHAPES: Record<string, number[]> = {
  '(4, 3)': [4, 3],
  '(3,)': [3],
  '(4, 1)': [4, 1],
  '(1, 3)': [1, 3],
  '(4,)': [4],
  '()': [],
};

function broadcast(a: number[], b: number[]) {
  const n = Math.max(a.length, b.length);
  const pa = [...Array(n - a.length).fill(null), ...a];
  const pb = [...Array(n - b.length).fill(null), ...b];
  const out: (number | null)[] = [];
  const status: ('eq' | 'a1' | 'b1' | 'pad' | 'bad')[] = [];
  for (let i = 0; i < n; i++) {
    const x = pa[i] ?? 1;
    const y = pb[i] ?? 1;
    if (x === y) {
      out.push(x);
      status.push(pa[i] === null || pb[i] === null ? 'pad' : 'eq');
    } else if (x === 1) {
      out.push(y);
      status.push('a1');
    } else if (y === 1) {
      out.push(x);
      status.push('b1');
    } else {
      out.push(null);
      status.push('bad');
    }
  }
  return { pa, pb, out, status, ok: !status.includes('bad') };
}

function Grid({ shape, color, stretched }: { shape: number[]; color: string; stretched?: number[] }) {
  const rows = shape.length === 2 ? shape[0] : 1;
  const cols = shape.length >= 1 ? shape[shape.length - 1] : 1;
  const R = stretched ? (stretched.length === 2 ? stretched[0] : 1) : rows;
  const C = stretched ? (stretched.length >= 1 ? stretched[stretched.length - 1] : 1) : cols;
  return (
    <div style={{ display: 'grid', gridTemplateColumns: `repeat(${C}, 26px)`, gap: 3 }}>
      {Array.from({ length: R * C }, (_, k) => {
        const r = Math.floor(k / C);
        const c = k % C;
        const real = r < rows && c < cols;
        return (
          <motion.span
            key={k}
            initial={{ scale: 0.6, opacity: 0 }}
            animate={{ scale: 1, opacity: real ? 1 : 0.35 }}
            transition={{ delay: k * 0.015 }}
            style={{ width: 26, height: 26, borderRadius: 6, background: color, border: real ? 'none' : `1.5px dashed ${color}` }}
          />
        );
      })}
    </div>
  );
}

export function BroadcastWidget() {
  const [a, setA] = useState('(4, 3)');
  const [b, setB] = useState('(3,)');
  const r = broadcast(SHAPES[a], SHAPES[b]);
  const fmt = (s: (number | null)[]) => `(${s.map((x) => (x === null ? '·' : x)).join(', ')}${s.length === 1 ? ',' : ''})`;
  const outShape = r.out.filter((x): x is number => x !== null);
  return (
    <Widget
      title="Broadcasting: do these shapes combine?"
      icon={<Grid3x3 />}
      help={
        <>
          <p>NumPy (and Polars’ list/array arithmetic) combine arrays of different shapes with three rules:</p>
          <ol>
            <li>Align the shapes on their <strong>right</strong>; pad the shorter shape with 1s on the left.</li>
            <li>In each dimension, the sizes must be equal, or one of them must be 1.</li>
            <li>A dimension of size 1 is (virtually) <strong>stretched</strong> to match the other.</li>
          </ol>
          <p>
            No data is copied when stretching: NumPy uses a stride of 0 for broadcast dimensions, so the same memory is
            read repeatedly. Faded squares in the picture are those virtual repetitions.
          </p>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 10 }}>
        <div className="row">
          <span className="muted" style={{ width: 20, fontWeight: 700 }}>A</span>
          <Segmented value={a} onChange={setA} options={Object.keys(SHAPES).map((k) => ({ value: k, label: k }))} />
        </div>
        <div className="row">
          <span className="muted" style={{ width: 20, fontWeight: 700 }}>B</span>
          <Segmented value={b} onChange={setB} options={Object.keys(SHAPES).map((k) => ({ value: k, label: k }))} />
        </div>
      </div>
      <div className="code-block" style={{ fontFamily: 'var(--font-mono)', fontSize: 13.5, padding: '10px 16px', lineHeight: 1.8 }}>
        <div>A.shape &nbsp;&nbsp;{fmt(r.pa)}</div>
        <div>B.shape &nbsp;&nbsp;{fmt(r.pb)}</div>
        <div style={{ borderTop: '1px solid var(--border)', marginTop: 4, paddingTop: 4 }}>
          result&nbsp;&nbsp;&nbsp;{' '}
          {r.ok ? (
            <b style={{ color: 'var(--good)' }}>{fmt(r.out)}</b>
          ) : (
            <b style={{ color: 'var(--bad)' }}>ValueError: operands could not be broadcast together</b>
          )}
        </div>
        <div className="muted" style={{ fontSize: 12 }}>
          {r.status
            .map((s, i) => `dim ${i}: ${{ eq: 'equal ✓', a1: 'A is 1 → stretch A', b1: 'B is 1 → stretch B', pad: 'padded with 1 → stretch', bad: 'mismatch ✗' }[s]}`)
            .join('  ·  ')}
        </div>
      </div>
      {r.ok && (
        <div className="row" style={{ gap: 28, alignItems: 'flex-start' }}>
          <div>
            <div className="mem-label">A stretched</div>
            <Grid shape={SHAPES[a]} color="var(--c1)" stretched={outShape} />
          </div>
          <div>
            <div className="mem-label">B stretched</div>
            <Grid shape={SHAPES[b]} color="var(--c2)" stretched={outShape} />
          </div>
        </div>
      )}
    </Widget>
  );
}
