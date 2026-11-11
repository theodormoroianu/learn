import { useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { ArrowRightLeft, Copy, RotateCcw } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Stat } from '../../components/ui/Controls';

interface Buf {
  id: number;
  items: string[];
}
interface Obj {
  buf: number | null;
}

const COLORS = ['var(--c1)', 'var(--c2)', 'var(--c3)', 'var(--c4)', 'var(--c5)'];
const INIT_ITEMS = ['"ab"', '"cd"', '"ef"', '"gh"', '"ij"'];

/** Visualises std::vector copy vs move: who points at which heap buffer. */
export function MoveVisualizer() {
  const [bufs, setBufs] = useState<Buf[]>([{ id: 1, items: INIT_ITEMS }]);
  const [a, setA] = useState<Obj>({ buf: 1 });
  const [b, setB] = useState<Obj>({ buf: null });
  const [allocs, setAllocs] = useState(1);
  const [copies, setCopies] = useState(0);
  const [log, setLog] = useState<string[]>(['std::vector<std::string> a = {…5 strings…};  // 1 allocation']);
  const nextId = Math.max(0, ...bufs.map((x) => x.id)) + 1;

  const freeIfOrphan = (id: number | null, others: (number | null)[]) =>
    id !== null && !others.includes(id) ? setBufs((bs) => bs.filter((x) => x.id !== id)) : null;

  const copy = () => {
    const src = bufs.find((x) => x.id === a.buf);
    if (!src) {
      setLog((l) => [...l, 'b = a;  // a is empty → b becomes empty']);
      freeIfOrphan(b.buf, [a.buf]);
      setB({ buf: null });
      return;
    }
    freeIfOrphan(b.buf, [a.buf]);
    setBufs((bs) => [...bs.filter((x) => x.id !== b.buf || x.id === a.buf), { id: nextId, items: [...src.items] }]);
    setB({ buf: nextId });
    setAllocs((n) => n + 1);
    setCopies((n) => n + src.items.length);
    setLog((l) => [...l, `b = a;  // new buffer + ${src.items.length} string copies (each may allocate too!)`]);
  };

  const move = () => {
    freeIfOrphan(b.buf, [a.buf]);
    setB({ buf: a.buf });
    setA({ buf: null });
    setLog((l) => [...l, 'b = std::move(a);  // 3 pointer copies. a is now empty. 0 allocations.']);
  };

  const reset = () => {
    setBufs([{ id: 1, items: INIT_ITEMS }]);
    setA({ buf: 1 });
    setB({ buf: null });
    setAllocs(1);
    setCopies(0);
    setLog(['std::vector<std::string> a = {…5 strings…};  // 1 allocation']);
  };

  const color = (id: number | null) => (id === null ? 'var(--muted)' : COLORS[(id - 1) % COLORS.length]);
  const size = (o: Obj) => bufs.find((x) => x.id === o.buf)?.items.length ?? 0;

  const ObjBox = ({ name, o }: { name: string; o: Obj }) => (
    <motion.div layout className="obj-box" style={{ flex: '1 1 160px' }}>
      <div className="title">stack · {name}</div>
      <div>
        data ={' '}
        <b style={{ color: color(o.buf) }}>{o.buf === null ? 'nullptr' : `→ buffer #${o.buf}`}</b>
      </div>
      <div>size = {size(o)}</div>
      <div>capacity = {size(o)}</div>
    </motion.div>
  );

  return (
    <Widget
      title="Copy vs. move a std::vector"
      icon={<ArrowRightLeft />}
      help={
        <>
          <p>
            The two boxes at the top are the <code>std::vector</code> objects themselves (on the stack). Each holds a
            pointer to a heap buffer plus its size and capacity. The coloured blocks below are heap buffers.
          </p>
          <p>
            <strong>Copy</strong> allocates a brand-new buffer and copy-constructs every element into it. For a{' '}
            <code>vector&lt;string&gt;</code>, each string copy may itself allocate — so copying is O(n) work and
            potentially n+1 allocations.
          </p>
          <p>
            <strong>Move</strong> copies three machine words (pointer, size, capacity) and nulls out the source. It is
            O(1) no matter how large the vector is, and touches no elements. The moved-from <code>a</code> is left empty
            (for vector, the standard guarantees that in practice; in general it is “valid but unspecified”).
          </p>
          <p>
            When an object’s buffer is no longer referenced by anyone, its owner’s destructor (or assignment) frees it —
            watch buffers disappear when you overwrite <code>b</code>.
          </p>
        </>
      }
    >
      <div className="row" style={{ alignItems: 'stretch' }}>
        <ObjBox name="a" o={a} />
        <ObjBox name="b" o={b} />
      </div>
      <div className="mem-label">heap</div>
      <div style={{ display: 'grid', gap: 8, minHeight: 50 }}>
        <AnimatePresence>
          {bufs.map((x) => (
            <motion.div
              key={x.id}
              layout
              initial={{ opacity: 0, scale: 0.8, y: 10 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.8, transition: { duration: 0.25 } }}
              className="row"
              style={{ gap: 6 }}
            >
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, color: color(x.id), minWidth: 70 }}>buffer #{x.id}</span>
              <div className="mem-row">
                {x.items.map((it, i) => (
                  <motion.span
                    key={i}
                    className="mem-cell used"
                    style={{ background: color(x.id), width: 46, fontSize: 11 }}
                    initial={{ scale: 0 }}
                    animate={{ scale: 1 }}
                    transition={{ delay: i * 0.05, type: 'spring', stiffness: 400, damping: 20 }}
                  >
                    {it}
                  </motion.span>
                ))}
              </div>
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
      <div className="widget-row">
        <button className="btn btn-sm btn-outline" onClick={copy}>
          <Copy /> b = a
        </button>
        <button className="btn btn-sm btn-primary" onClick={move} disabled={a.buf === null}>
          <ArrowRightLeft /> b = std::move(a)
        </button>
        <button className="btn btn-sm btn-ghost" onClick={reset}>
          <RotateCcw /> Reset
        </button>
      </div>
      <div className="stats-row">
        <Stat k="heap allocations" v={allocs} />
        <Stat k="element copies" v={copies} />
        <Stat k="live buffers" v={bufs.length} />
      </div>
      <div className="log">
        {log.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </Widget>
  );
}
