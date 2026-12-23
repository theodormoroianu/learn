import { useMemo, useState } from 'react';
import { ChevronLeft, ChevronRight, Combine, RotateCcw } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';

/* ------------------------------------------------------------------ */
/* Shared helpers                                                      */
/* ------------------------------------------------------------------ */

const inputStyle: React.CSSProperties = {
  width: '100%',
  padding: '8px 12px',
  borderRadius: 12,
  border: '1px solid var(--border-strong)',
  background: 'var(--surface-2)',
  color: 'var(--text)',
  fontFamily: 'var(--font-mono)',
  fontSize: 14,
  boxSizing: 'border-box',
};

/** Stable hue per token string so the same token always gets the same colour. */
function hue(s: string) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return ((h >>> 0) % 360 + 360) % 360;
}

/** Make whitespace visible inside a token. */
const show = (t: string) => t.replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '→');

/* ------------------------------------------------------------------ */
/* 1. BPE merge stepper                                                */
/* ------------------------------------------------------------------ */

/** GPT-2-style pre-tokenisation: words keep their leading space; merges never cross chunk borders. */
const PRETOK = / ?[\p{L}\p{N}]+| ?[^\s\p{L}\p{N}]+|\s+/gu;

interface Merge {
  a: string;
  b: string;
  count: number;
}

interface BpeRun {
  chunks: string[];
  /** index into `words` for every chunk of the text */
  chunkWord: number[];
  /** snapshots[k][w] = symbols of word w after k merges */
  snapshots: string[][][];
  merges: Merge[];
  baseVocab: number;
}

function trainBpe(text: string, maxMerges: number): BpeRun {
  const chunks = text.match(PRETOK) ?? [];
  const index = new Map<string, number>();
  const words: string[] = [];
  const freq: number[] = [];
  const chunkWord = chunks.map((c) => {
    let i = index.get(c);
    if (i === undefined) {
      i = words.length;
      index.set(c, i);
      words.push(c);
      freq.push(0);
    }
    freq[i]++;
    return i;
  });
  let syms = words.map((w) => Array.from(w));
  const snapshots = [syms];
  const merges: Merge[] = [];
  const baseVocab = new Set(Array.from(text)).size;
  for (let k = 0; k < maxMerges; k++) {
    const counts = new Map<string, number>();
    syms.forEach((s, wi) => {
      for (let i = 0; i + 1 < s.length; i++) {
        const key = s[i] + '\u0000' + s[i + 1];
        counts.set(key, (counts.get(key) ?? 0) + freq[wi]);
      }
    });
    let best = '';
    let bestN = 1; // a pair must occur at least twice to be worth a merge
    for (const [key, n] of counts) if (n > bestN) [best, bestN] = [key, n];
    if (!best) break;
    const [a, b] = best.split('\u0000');
    syms = syms.map((s) => {
      const out: string[] = [];
      for (let i = 0; i < s.length; i++) {
        if (i + 1 < s.length && s[i] === a && s[i + 1] === b) {
          out.push(a + b);
          i++;
        } else out.push(s[i]);
      }
      return out;
    });
    snapshots.push(syms);
    merges.push({ a, b, count: bestN });
  }
  return { chunks, chunkWord, snapshots, merges, baseVocab };
}

const BPE_PRESETS: Record<string, string> = {
  english: 'the cat sat on the mat. the cat ate the rat. that fat cat sat on that mat, and the rat sat there.',
  suffixes: 'low lower lowest slow slower slowest new newer newest wide wider widest',
  code: 'for i in range(10):\n    total = total + i\n    print(i, total)\nfor j in range(10):\n    total = total - j',
  mixed: 'hello world, hello again. hallo Welt, hallo nochmal. bonjour le monde, bonjour encore.',
};

export function BpeStepperWidget() {
  const [preset, setPreset] = useState<keyof typeof BPE_PRESETS>('english');
  const [text, setText] = useState(BPE_PRESETS.english);
  const [step, setStep] = useState(8);
  const run = useMemo(() => trainBpe(text, 80), [text]);
  const k = Math.min(step, run.merges.length);
  const syms = run.snapshots[k];
  const tokens = run.chunkWord.flatMap((w) => syms[w]);
  const nChars = Array.from(text).length;
  const recent = run.merges.slice(Math.max(0, k - 5), k).map((m, i) => ({ ...m, n: Math.max(0, k - 5) + i + 1 }));
  const pick = (p: string) => {
    setPreset(p as keyof typeof BPE_PRESETS);
    setText(BPE_PRESETS[p]);
    setStep(8);
  };
  return (
    <Widget
      title="BPE merge stepper"
      icon={<Combine />}
      help={
        <>
          <p>
            The widget trains a byte-pair-encoding tokenizer on the text in the box. It starts with one token per
            character, counts every adjacent pair of tokens, merges the most frequent pair into a new token, and
            repeats. The slider replays the merges one at a time.
          </p>
          <ul>
            <li>Same colour = same token id. A middle dot <code>·</code> marks a space, <code>↵</code> a newline.</li>
            <li>
              Text is first split into chunks (a word with its leading space, a run of punctuation, a run of
              whitespace); merges never cross chunk borders, so you never get a token like <code>t·c</code>.
            </li>
            <li>
              Real tokenizers work on UTF-8 <em>bytes</em> rather than characters and learn 30k–250k merges on
              terabytes of text. Here the base alphabet is the characters that occur, to keep things readable.
            </li>
          </ul>
        </>
      }
    >
      <Segmented
        value={preset}
        onChange={pick}
        options={[
          { value: 'english', label: 'English' },
          { value: 'suffixes', label: 'suffixes' },
          { value: 'code', label: 'code' },
          { value: 'mixed', label: '3 languages' },
        ]}
      />
      <textarea
        value={text}
        maxLength={400}
        rows={3}
        aria-label="Training text for the BPE tokenizer"
        onChange={(e) => setText(e.target.value)}
        style={{ ...inputStyle, marginTop: 10, resize: 'vertical', lineHeight: 1.45 }}
      />
      <div
        aria-label="Text split into tokens"
        style={{
          marginTop: 10,
          padding: 10,
          borderRadius: 12,
          border: '1px solid var(--border)',
          background: 'var(--surface-2)',
          fontFamily: 'var(--font-mono)',
          fontSize: 13.5,
          lineHeight: 2,
          wordBreak: 'break-all',
          minHeight: 48,
        }}
      >
        {tokens.map((t, i) => {
          const h = hue(t);
          return (
            <span key={i}>
              <span
                title={JSON.stringify(t)}
                style={{
                  padding: '2px 1px',
                  margin: '0 1px',
                  borderRadius: 4,
                  background: `hsl(${h} 80% 55% / 0.22)`,
                  boxShadow: `inset 0 -2px 0 hsl(${h} 70% 50% / 0.7)`,
                  whiteSpace: 'pre',
                }}
              >
                {show(t)}
              </span>
              {t.includes('\n') && <br />}
            </span>
          );
        })}
      </div>
      <div className="widget-controls">
        <Slider label="merges applied" value={k} min={0} max={Math.max(1, run.merges.length)} onChange={setStep} />
        <div style={{ display: 'flex', gap: 8, alignItems: 'end' }}>
          <button className="btn btn-sm btn-outline" aria-label="Undo one merge" onClick={() => setStep(Math.max(0, k - 1))}>
            <ChevronLeft />
          </button>
          <button
            className="btn btn-sm btn-outline"
            aria-label="Apply the next merge"
            onClick={() => setStep(Math.min(run.merges.length, k + 1))}
          >
            next merge <ChevronRight />
          </button>
          <button className="btn btn-sm btn-ghost" aria-label="Reset to characters" onClick={() => setStep(0)}>
            <RotateCcw />
          </button>
        </div>
      </div>
      <div className="stats-row">
        <Stat k="characters" v={nChars} />
        <Stat k="tokens" v={tokens.length} color="var(--c1)" />
        <Stat k="chars / token" v={(nChars / Math.max(1, tokens.length)).toFixed(2)} />
        <Stat k="vocab size" v={`${run.baseVocab} + ${k}`} />
      </div>
      <div style={{ marginTop: 10, fontFamily: 'var(--font-mono)', fontSize: 13, lineHeight: 1.7 }}>
        {k === 0 ? (
          <span style={{ color: 'var(--muted)' }}>
            No merges yet: one token per character. {run.merges.length} merges are possible on this text.
          </span>
        ) : (
          recent.map((m) => (
            <div key={m.n} style={{ color: m.n === k ? 'var(--text)' : 'var(--muted)', fontWeight: m.n === k ? 650 : 400 }}>
              #{m.n}: “{show(m.a)}” + “{show(m.b)}” → “{show(m.a + m.b)}” <span style={{ color: 'var(--muted)' }}>×{m.count}</span>
            </div>
          ))
        )}
      </div>
    </Widget>
  );
}
