import { useState } from 'react';
import { motion } from 'motion/react';
import { Type, Layers3, RotateCcw } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Stat } from '../../components/ui/Controls';

const SSO_CAP = { libstdcxx: 15, libcxx: 22, msvc: 15 } as const;

export function SsoWidget() {
  const [text, setText] = useState('hello');
  const [impl, setImpl] = useState<keyof typeof SSO_CAP>('libstdcxx');
  const cap = SSO_CAP[impl];
  const inline = text.length <= cap;
  const size = impl === 'libcxx' ? 24 : 32;
  return (
    <Widget
      title="Small-string optimisation: where do the characters live?"
      icon={<Type />}
      help={
        <>
          <p>
            A <code>std::string</code> object has a fixed size (32 bytes in libstdc++ and MSVC, 24 in libc++). Instead
            of always allocating, implementations reuse the object’s own bytes as a small inline buffer when the string
            is short enough.
          </p>
          <ul>
            <li>
              <strong>libstdc++</strong>: pointer + size + a 16-byte union that is either the capacity or the inline
              buffer → up to 15 chars + the terminating <code>'\0'</code>.
            </li>
            <li>
              <strong>libc++</strong>: a clever bit-packed layout that uses 23 of its 24 bytes for characters → up to 22
              chars.
            </li>
            <li>
              <strong>MSVC</strong>: 16-byte buffer union, size and capacity → 15 chars.
            </li>
          </ul>
          <p>
            Consequences: short strings are cheap to create (no <code>malloc</code>), but <em>moving</em> a short string
            must copy its characters (there is no pointer to steal) and a move does not keep pointers into the old
            string valid.
          </p>
        </>
      }
    >
      <div className="row" style={{ marginBottom: 12 }}>
        <Segmented
          value={impl}
          onChange={setImpl}
          options={[
            { value: 'libstdcxx', label: 'libstdc++' },
            { value: 'libcxx', label: 'libc++' },
            { value: 'msvc', label: 'MSVC' },
          ]}
        />
      </div>
      <input
        value={text}
        maxLength={60}
        onChange={(e) => setText(e.target.value)}
        aria-label="String contents"
        style={{
          width: '100%',
          padding: '10px 14px',
          borderRadius: 12,
          border: '1px solid var(--border-strong)',
          background: 'var(--surface-2)',
          color: 'var(--text)',
          fontFamily: 'var(--font-mono)',
          fontSize: 14,
        }}
      />
      <div className="mem-label">std::string object ({size} bytes, on the stack)</div>
      <div className="mem-row">
        {Array.from({ length: size }, (_, i) => {
          const charStart = size - cap - 1;
          const isChar = inline && i >= charStart && i - charStart < text.length;
          const isNul = inline && i - charStart === text.length;
          const meta = i < (inline ? charStart : impl === 'libcxx' ? 24 : 24);
          return (
            <motion.span
              key={i}
              layout
              className={`mem-cell ${isChar ? 'used' : ''}`}
              style={{ width: 22, height: 30, fontSize: 11, ...(meta && !isChar ? { background: 'var(--surface-3)', borderStyle: 'solid', borderColor: 'transparent' } : {}) }}
            >
              {isChar ? text[i - charStart] : isNul ? '\\0' : meta ? '·' : ''}
            </motion.span>
          );
        })}
      </div>
      {!inline && (
        <>
          <div className="mem-label">heap buffer (allocated with operator new)</div>
          <div className="mem-row">
            {[...text, '\0'].map((c, i) => (
              <motion.span key={i} className="mem-cell used" style={{ width: 22, height: 30, fontSize: 11 }} initial={{ scale: 0 }} animate={{ scale: 1 }}>
                {c === '\0' ? '\\0' : c}
              </motion.span>
            ))}
          </div>
        </>
      )}
      <div className="stats-row">
        <Stat k="length" v={text.length} />
        <Stat k="inline capacity" v={cap} />
        <Stat k="heap allocation?" v={inline ? 'no ✓' : 'yes'} />
      </div>
    </Widget>
  );
}

const CHUNK = 4;

/** std::deque: a map (array of pointers) to fixed-size chunks. */
export function DequeWidget() {
  const [front, setFront] = useState(0); // logical index of first element relative to chunk grid
  const [n, setN] = useState(0);
  const base = 8; // offset so front can go negative
  const first = base + front;
  const last = first + n; // exclusive
  const chunkLo = Math.floor(Math.min(first, base) / CHUNK);
  const chunkHi = Math.floor(Math.max(last - 1, base) / CHUNK);
  const chunks = Array.from({ length: chunkHi - chunkLo + 1 }, (_, i) => chunkLo + i);
  const valueAt = (slot: number) => {
    const idx = slot - first;
    if (idx < 0 || idx >= n) return null;
    return idx;
  };
  return (
    <Widget
      title="Inside std::deque: a map of fixed-size blocks"
      icon={<Layers3 />}
      help={
        <>
          <p>
            A <code>std::deque</code> stores elements in fixed-size blocks (here 4 elements per block; libstdc++ uses
            512 bytes per block, MSVC a tiny 16 bytes). A separate <strong>map</strong> — an array of pointers — points
            to the blocks in order.
          </p>
          <p>
            <code>push_front</code> and <code>push_back</code> fill the first/last block; when it’s full they allocate
            one new block and add its pointer to the map. Existing elements <strong>never move</strong>, so references
            to elements stay valid (iterators, however, are invalidated because they reference the map).
          </p>
          <p>
            Random access <code>d[i]</code> is O(1) but needs two indirections: find the block (<code>(offset + i) /
            block_size</code>) then the slot. That makes deque slower than vector to iterate, but it is ideal for
            queues that grow at both ends.
          </p>
        </>
      }
    >
      <div className="mem-label">map (array of block pointers)</div>
      <div className="mem-row" style={{ marginBottom: 6 }}>
        {chunks.map((c) => (
          <motion.span layout key={c} className="mem-cell" style={{ width: CHUNK * 42 - 4, borderStyle: 'solid', fontSize: 11 }}>
            → block {c - chunkLo}
          </motion.span>
        ))}
      </div>
      <div className="mem-label">blocks</div>
      <div className="mem-row">
        {chunks.map((c) => (
          <motion.div layout key={c} className="mem-row" style={{ gap: 2, padding: 2, borderRadius: 10, border: '1px solid var(--border)' }}>
            {Array.from({ length: CHUNK }, (_, k) => {
              const slot = c * CHUNK + k;
              const v = valueAt(slot);
              return (
                <motion.span key={slot} className={`mem-cell ${v !== null ? 'used' : ''}`} initial={false} animate={{ scale: v !== null ? 1 : 0.92 }}>
                  {v !== null ? v : ''}
                </motion.span>
              );
            })}
          </motion.div>
        ))}
      </div>
      <div className="widget-row">
        <button
          className="btn btn-sm btn-outline"
          disabled={first <= 0}
          onClick={() => {
            setFront((f) => f - 1);
            setN((x) => x + 1);
          }}
        >
          push_front
        </button>
        <button
          className="btn btn-sm btn-primary"
          disabled={last >= 28}
          onClick={() => setN((x) => x + 1)}
        >
          push_back
        </button>
        <button className="btn btn-sm btn-outline" disabled={n === 0} onClick={() => (setFront((f) => f + 1), setN((x) => x - 1))}>
          pop_front
        </button>
        <button className="btn btn-sm btn-ghost" onClick={() => (setFront(0), setN(0))}>
          <RotateCcw /> Reset
        </button>
      </div>
      <p className="widget-caption">
        Numbers show the logical index <code>d[i]</code>. Elements never move when blocks are added — only the map grows.
      </p>
    </Widget>
  );
}
