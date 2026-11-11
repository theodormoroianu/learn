import { useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Plus, RotateCcw, Boxes } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Stat } from '../../components/ui/Controls';

interface State {
  size: number;
  cap: number;
  moves: number;
  reallocs: number;
  addr: number;
  ghost: { cap: number; size: number; addr: number } | null;
  itValid: boolean | null; // null: no iterator held
  history: [number, number][]; // [size, moves/size]
}

const fresh = (): State => ({ size: 0, cap: 0, moves: 0, reallocs: 0, addr: 0x1000, ghost: null, itValid: null, history: [] });

/** Visualises std::vector growth: capacity, reallocation, element moves, iterator invalidation. */
export function VectorGrowth() {
  const [factor, setFactor] = useState<'2' | '1.5'>('2');
  const [s, setS] = useState<State>(fresh);

  const grow = (cap: number) => (cap === 0 ? 1 : Math.max(cap + 1, Math.floor(cap * Number(factor))));

  const push = (k = 1) =>
    setS((st) => {
      let { size, cap, moves, reallocs, addr, ghost, itValid } = st;
      const history = [...st.history];
      ghost = null;
      for (let i = 0; i < k; i++) {
        if (size === cap) {
          const ncap = grow(cap);
          ghost = { cap, size, addr };
          moves += size;
          reallocs++;
          addr += 0x40 * (cap + 3);
          cap = ncap;
          if (itValid) itValid = false;
        }
        size++;
        history.push([size, moves / size]);
      }
      return { size, cap, moves, reallocs, addr, ghost: ghost && ghost.cap > 0 ? ghost : null, itValid, history };
    });

  const reserve = () =>
    setS((st) => {
      const want = Math.max(st.cap, 32);
      if (want === st.cap) return st;
      return { ...st, cap: want, moves: st.moves + st.size, reallocs: st.reallocs + 1, addr: st.addr + 0x800, ghost: st.cap ? { cap: st.cap, size: st.size, addr: st.addr } : null, itValid: st.itValid ? false : st.itValid };
    });

  const cells = Math.max(s.cap, 1);
  const hex = (n: number) => '0x' + n.toString(16).padStart(4, '0');

  return (
    <Widget
      title="std::vector growth, step by step"
      icon={<Boxes />}
      help={
        <>
          <p>
            Each square is one slot in the vector’s heap buffer. Filled squares are constructed elements (
            <code>size()</code>); dashed squares are raw, unconstructed memory (<code>capacity() - size()</code>).
          </p>
          <p>
            When you <code>push_back</code> into a full buffer the vector must <strong>reallocate</strong>: allocate a
            bigger buffer (capacity × growth factor), move (or copy) every existing element across, destroy the old
            elements and free the old buffer. The faded row shows the buffer that was just abandoned.
          </p>
          <p>
            <strong>Element moves per push_back</strong> is the total number of element transfers caused by
            reallocations divided by the number of pushes. With geometric growth it stays bounded by a constant —
            about 1 for factor 2, about 2 for factor 1.5 — which is what “amortised O(1)” means.
          </p>
          <p>
            Click <strong>Hold iterator</strong> to take <code>auto it = v.begin()</code>. After any reallocation that
            iterator points into freed memory: using it is undefined behaviour. <code>reserve()</code> up front avoids
            both the moves and the invalidation.
          </p>
        </>
      }
    >
      <div className="row" style={{ justifyContent: 'space-between', marginBottom: 12 }}>
        <div className="row">
          <span className="muted" style={{ fontSize: 13 }}>growth factor</span>
          <Segmented
            value={factor}
            onChange={(f) => (setFactor(f), setS(fresh()))}
            options={[
              { value: '2', label: '×2 (libstdc++, libc++)' },
              { value: '1.5', label: '×1.5 (MSVC)' },
            ]}
          />
        </div>
      </div>
      <div className="obj-box" style={{ marginBottom: 10 }}>
        <div className="title">std::vector&lt;int&gt; v — the object itself (24 bytes)</div>
        <div className="row" style={{ gap: 18 }}>
          <span>begin = {s.cap ? hex(s.addr) : 'nullptr'}</span>
          <span>end = begin + {s.size}</span>
          <span>end_of_storage = begin + {s.cap}</span>
        </div>
      </div>
      <AnimatePresence>
        {s.ghost && (
          <motion.div key={s.ghost.addr} initial={{ opacity: 0.9 }} animate={{ opacity: 0.45 }} exit={{ opacity: 0, height: 0 }}>
            <div className="mem-label">old buffer @ {hex(s.ghost.addr)} — elements moved out, then freed</div>
            <div className="mem-row">
              {Array.from({ length: s.ghost.cap }, (_, i) => (
                <span key={i} className="mem-cell ghost" style={{ textDecoration: 'line-through' }}>
                  {i}
                </span>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
      <div className="mem-label">
        buffer @ {s.cap ? hex(s.addr) : '—'} · size {s.size} / capacity {s.cap}
      </div>
      <motion.div className="mem-row" key={s.addr} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}>
        {Array.from({ length: cells }, (_, i) =>
          s.cap === 0 ? (
            <span key={i} className="muted" style={{ fontSize: 13 }}>
              (no buffer allocated yet)
            </span>
          ) : (
            <motion.span
              key={i}
              className={`mem-cell ${i < s.size ? 'used' : ''}`}
              initial={i === s.size - 1 ? { scale: 0.3 } : false}
              animate={{ scale: 1 }}
              transition={{ type: 'spring', stiffness: 500, damping: 18 }}
              style={i === 0 && s.itValid !== null ? { outline: `2px solid ${s.itValid ? 'var(--good)' : 'var(--bad)'}`, outlineOffset: 2 } : undefined}
            >
              {i < s.size ? i : ''}
            </motion.span>
          )
        )}
      </motion.div>
      {s.itValid !== null && (
        <div style={{ marginTop: 8, fontSize: 13, fontWeight: 600, color: s.itValid ? 'var(--good)' : 'var(--bad)' }}>
          {s.itValid ? '✓ it = v.begin() is valid' : '✗ it was invalidated by reallocation — dereferencing it is undefined behaviour'}
        </div>
      )}
      <div className="widget-row">
        <button className="btn btn-sm btn-primary" onClick={() => push(1)} disabled={s.size >= 64}>
          <Plus /> push_back
        </button>
        <button className="btn btn-sm btn-outline" onClick={() => push(8)} disabled={s.size >= 57}>
          push_back × 8
        </button>
        <button className="btn btn-sm btn-outline" onClick={reserve} disabled={s.cap >= 32}>
          reserve(32)
        </button>
        <button className="btn btn-sm btn-outline" onClick={() => setS((st) => ({ ...st, itValid: st.size > 0 }))} disabled={s.size === 0}>
          Hold iterator
        </button>
        <button className="btn btn-sm btn-ghost" onClick={() => setS(fresh())}>
          <RotateCcw /> Reset
        </button>
      </div>
      <div className="stats-row">
        <Stat k="size" v={s.size} />
        <Stat k="capacity" v={s.cap} />
        <Stat k="reallocations" v={s.reallocs} />
        <Stat k="element moves" v={s.moves} />
        <Stat k="moves / push" v={s.size ? (s.moves / s.size).toFixed(2) : '—'} />
      </div>
    </Widget>
  );
}
