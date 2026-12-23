import { useMemo, useState } from 'react';
import { Binary } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Stat } from '../../components/ui/Controls';

const PRESETS: Record<string, string> = {
  english: 'Hello, world!',
  accents: 'café naïve façade',
  greek: 'Γειά σου κόσμε',
  cjk: '你好，世界',
  emoji: 'ok 👍🏽 🇫🇷',
};

const enc = new TextEncoder();
const hex = (b: number) => b.toString(16).toUpperCase().padStart(2, '0');

/** Shows how text becomes UTF-8 bytes: the 256-symbol alphabet byte-level BPE starts from. */
export function LanguageModelingBytesWidget() {
  const [preset, setPreset] = useState<string>('accents');
  const [text, setText] = useState(PRESETS.accents);
  const chars = useMemo(
    () => Array.from(text.slice(0, 80)).map((c) => ({ c, bytes: Array.from(enc.encode(c)), cp: c.codePointAt(0) ?? 0 })),
    [text],
  );
  const nBytes = chars.reduce((a, x) => a + x.bytes.length, 0);
  const pick = (p: string) => {
    setPreset(p);
    setText(PRESETS[p]);
  };
  return (
    <Widget
      title="Text → Unicode code points → UTF-8 bytes"
      icon={<Binary />}
      help={
        <>
          <p>
            Every character is a Unicode <strong>code point</strong> (a number up to 1,114,111). UTF-8 stores each code
            point in 1 to 4 bytes: ASCII (U+0000–U+007F) takes 1 byte, most European and Greek/Cyrillic letters 2, most
            Chinese/Japanese/Korean characters 3, and emoji 4.
          </p>
          <p>
            Byte-level BPE tokenizers (GPT-2 onwards, Llama 3, Mistral’s Tekken, …) start from these 256 possible byte
            values, so <em>any</em> string can be encoded and there is never an “unknown token”. Merges then glue frequent
            byte sequences together.
          </p>
          <p>Some “characters” are really several code points: 👍🏽 is a thumb plus a skin-tone modifier; a flag is two regional-indicator letters.</p>
        </>
      }
    >
      <Segmented
        value={preset}
        onChange={pick}
        options={[
          { value: 'english', label: 'ASCII' },
          { value: 'accents', label: 'accents' },
          { value: 'greek', label: 'Greek' },
          { value: 'cjk', label: 'Chinese' },
          { value: 'emoji', label: 'emoji' },
        ]}
      />
      <input
        value={text}
        maxLength={80}
        aria-label="Text to encode"
        onChange={(e) => setText(e.target.value)}
        style={{
          width: '100%',
          marginTop: 10,
          padding: '8px 12px',
          borderRadius: 12,
          border: '1px solid var(--border-strong)',
          background: 'var(--surface-2)',
          color: 'var(--text)',
          fontSize: 15,
          boxSizing: 'border-box',
        }}
      />
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 10 }}>
        {chars.map(({ c, bytes, cp }, i) => (
          <div
            key={i}
            title={`U+${cp.toString(16).toUpperCase().padStart(4, '0')}`}
            style={{
              border: '1px solid var(--border)',
              borderRadius: 8,
              padding: '4px 6px',
              background: bytes.length === 1 ? 'var(--surface-2)' : `hsl(${[0, 0, 200, 140, 20][bytes.length]} 70% 55% / 0.18)`,
              textAlign: 'center',
              minWidth: 28,
            }}
          >
            <div style={{ fontSize: 16, whiteSpace: 'pre' }}>{c === ' ' ? '·' : c}</div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--muted)' }}>{bytes.map(hex).join(' ')}</div>
          </div>
        ))}
      </div>
      <div className="stats-row">
        <Stat k="code points" v={chars.length} />
        <Stat k="UTF-8 bytes" v={nBytes} color="var(--c1)" />
        <Stat k="bytes / char" v={(nBytes / Math.max(1, chars.length)).toFixed(2)} />
      </div>
      <p className="widget-caption">
        A model with no merges would need one step per byte: the Chinese greeting costs 3× as many steps as its character
        count suggests. BPE merges recover most of that — but only for scripts that were frequent in the tokenizer’s
        training data.
      </p>
    </Widget>
  );
}
