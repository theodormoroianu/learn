import { useState } from 'react';
import { Binary } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';

interface Fmt {
  name: string;
  e: number; // exponent bits
  m: number; // mantissa (fraction) bits
  /** "finite-only" format (OCP FP8 E4M3): no infinities, only the all-ones pattern is NaN. */
  fn?: boolean;
}

const FORMATS: Fmt[] = [
  { name: 'FP32', e: 8, m: 23 },
  { name: 'BF16', e: 8, m: 7 },
  { name: 'FP16', e: 5, m: 10 },
  { name: 'FP8 E5M2', e: 5, m: 2 },
  { name: 'FP8 E4M3', e: 4, m: 3, fn: true },
];

type Status = 'exact' | 'rounded' | 'subnormal' | 'underflow' | 'overflow' | 'zero';
interface Enc {
  sign: number;
  exp: number;
  mant: number;
  value: number;
  status: Status;
}

function roundHalfEven(x: number) {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

export function fmtInfo(f: Fmt) {
  const bias = 2 ** (f.e - 1) - 1;
  const topExp = f.fn ? 2 ** f.e - 1 : 2 ** f.e - 2;
  const topMant = f.fn ? 2 ** f.m - 2 : 2 ** f.m - 1;
  return {
    bias,
    topExp,
    topMant,
    max: (1 + topMant / 2 ** f.m) * 2 ** (topExp - bias),
    minNormal: 2 ** (1 - bias),
    minSub: 2 ** (1 - bias - f.m),
    eps: 2 ** -f.m,
  };
}

/** Encode x in a binary floating-point format with round-to-nearest-even. */
export function encode(x: number, f: Fmt): Enc {
  const sign = x < 0 || Object.is(x, -0) ? 1 : 0;
  const a = Math.abs(x);
  const { bias, topExp, topMant } = fmtInfo(f);
  if (a === 0) return { sign, exp: 0, mant: 0, value: 0, status: 'zero' };
  const overflow = (): Enc =>
    f.fn
      ? { sign, exp: 2 ** f.e - 1, mant: 2 ** f.m - 1, value: NaN, status: 'overflow' }
      : { sign, exp: 2 ** f.e - 1, mant: 0, value: sign ? -Infinity : Infinity, status: 'overflow' };
  const emin = 1 - bias;
  let E = Math.floor(Math.log2(a));
  if (2 ** E > a) E--;
  if (2 ** (E + 1) <= a) E++;
  let exp: number;
  let mant: number;
  if (E < emin) {
    const q = roundHalfEven(a / 2 ** (emin - f.m));
    if (q === 0) return { sign, exp: 0, mant: 0, value: 0, status: 'underflow' };
    if (q >= 2 ** f.m) {
      exp = 1;
      mant = 0;
    } else {
      exp = 0;
      mant = q;
    }
  } else {
    let q = roundHalfEven(a / 2 ** (E - f.m));
    if (q === 2 ** (f.m + 1)) {
      E++;
      q = 2 ** f.m;
    }
    exp = E + bias;
    mant = q - 2 ** f.m;
  }
  if (exp > topExp || (exp === topExp && mant > topMant)) return overflow();
  const mag = exp === 0 ? mant * 2 ** (emin - f.m) : (1 + mant / 2 ** f.m) * 2 ** (exp - bias);
  const value = sign ? -mag : mag;
  const status: Status = value === x ? 'exact' : exp === 0 ? 'subnormal' : 'rounded';
  return { sign, exp, mant, value, status };
}

function show(v: number) {
  if (Number.isNaN(v)) return 'NaN';
  if (!Number.isFinite(v)) return v > 0 ? '+∞' : '−∞';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e6 || a < 1e-4) return v.toExponential(6).replace(/\.?0+e/, 'e');
  return String(Number(v.toPrecision(10)));
}

const STATUS: Record<Status, [string, string]> = {
  exact: ['exact', 'var(--good)'],
  zero: ['exact', 'var(--good)'],
  rounded: ['rounded', 'var(--muted)'],
  subnormal: ['subnormal (lost precision)', 'var(--c4)'],
  underflow: ['underflow → 0', 'var(--bad)'],
  overflow: ['overflow', 'var(--bad)'],
};

const PRESETS: [string, string][] = [
  ['0.1', '0.1'],
  ['π', '3.141592653589793'],
  ['1/3', '0.3333333333333333'],
  ['257', '257'],
  ['448', '448'],
  ['65504', '65504'],
  ['70000', '70000'],
  ['1e-5', '1e-5'],
  ['1e-8', '1e-8'],
  ['1e-40', '1e-40'],
];

function Bits({ n, width, color, label }: { n: number; width: number; color: string; label: string }) {
  if (width === 0) return null;
  const s = n.toString(2).padStart(width, '0');
  return (
    <>
      {s.split('').map((c, i) => (
        <span
          key={label + i}
          title={label}
          style={{
            width: 11,
            height: 18,
            lineHeight: '18px',
            textAlign: 'center',
            fontFamily: 'var(--font-mono)',
            fontSize: 11,
            borderRadius: 3,
            background: color,
            color: '#fff',
            opacity: c === '1' ? 1 : 0.5,
          }}
        >
          {c}
        </span>
      ))}
    </>
  );
}

/** Show how one number is stored in FP32 / BF16 / FP16 / FP8. */
export function FloatFormatWidget() {
  const [text, setText] = useState('0.1');
  const x = Number(text.trim());
  const valid = text.trim() !== '' && Number.isFinite(x);
  return (
    <Widget
      title="Floating-point format explorer"
      icon={<Binary />}
      help={
        <>
          <p>
            A float stores <b>sign</b> (red), <b>exponent</b> (blue) and <b>mantissa</b> (green) bits. The value of a
            normal number is (−1)<sup>s</sup> · 1.mantissa₂ · 2<sup>exponent − bias</sup>.
          </p>
          <ul>
            <li>More exponent bits → larger <b>range</b> (BF16 has FP32’s 8, so it almost never overflows).</li>
            <li>
              More mantissa bits → finer <b>precision</b>: the relative gap between neighbouring numbers is 2<sup>−m</sup>.
            </li>
            <li>
              Exponent all zeros means <b>subnormal</b>: tiny numbers with fewer significant bits, then zero
              (underflow). Exponent all ones is reserved for ∞/NaN (E4M3 keeps it for numbers, except one NaN pattern).
            </li>
          </ul>
          <p>Try 70000 (FP16 overflows), 1e-8 (FP16 underflows, BF16 is fine) and 257 (BF16 has only 8 significant bits, so it stores 256).</p>
        </>
      }
    >
      <input
        value={text}
        onChange={(e) => setText(e.target.value)}
        aria-label="Number to encode"
        inputMode="decimal"
        style={{
          width: '100%',
          boxSizing: 'border-box',
          padding: '9px 12px',
          borderRadius: 12,
          border: '1px solid var(--border-strong)',
          background: 'var(--surface-2)',
          color: 'var(--text)',
          fontFamily: 'var(--font-mono)',
          fontSize: 14,
        }}
      />
      <div className="widget-row">
        {PRESETS.map(([l, v]) => (
          <button key={l} type="button" className="btn btn-sm btn-outline" onClick={() => setText(v)}>
            {l}
          </button>
        ))}
      </div>
      {!valid ? (
        <p className="widget-caption">Type a finite number such as 0.1, -2.5 or 6e-5.</p>
      ) : (
        <div style={{ display: 'grid', gap: 12, marginTop: 14 }}>
          {FORMATS.map((f) => {
            const enc = encode(x, f);
            const info = fmtInfo(f);
            const rel = x !== 0 && Number.isFinite(enc.value) ? Math.abs(enc.value - x) / Math.abs(x) : NaN;
            const [st, col] = STATUS[enc.status];
            return (
              <div key={f.name}>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '2px 10px', alignItems: 'baseline', fontSize: 13.5 }}>
                  <b>{f.name}</b>
                  <span style={{ color: 'var(--muted)', fontSize: 12 }}>
                    1+{f.e}+{f.m} bits · max {show(info.max)} · step 2<sup>−{f.m}</sup> ≈ {show(info.eps)}
                  </span>
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 1, margin: '4px 0' }}>
                  <Bits n={enc.sign} width={1} color="var(--c3)" label="sign" />
                  <span style={{ width: 4 }} />
                  <Bits n={enc.exp} width={f.e} color="var(--c2)" label="exponent" />
                  <span style={{ width: 4 }} />
                  <Bits n={enc.mant} width={f.m} color="var(--c1)" label="mantissa" />
                </div>
                <div style={{ fontSize: 13, fontFamily: 'var(--font-mono)', overflowWrap: 'anywhere' }}>
                  → {enc.status === 'overflow' && f.fn ? 'NaN (or saturates to ±448)' : show(enc.value)}{' '}
                  <span style={{ color: col, fontFamily: 'var(--font-sans)' }}>
                    {st}
                    {enc.status === 'rounded' || enc.status === 'subnormal' ? ` · rel. error ${rel.toExponential(1)}` : ''}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </Widget>
  );
}
