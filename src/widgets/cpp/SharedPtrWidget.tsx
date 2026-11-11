import { useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Link2, RotateCcw } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented } from '../../components/ui/Controls';

interface H {
  name: string;
  kind: 'shared' | 'weak';
}

/** shared_ptr / weak_ptr / control block visualiser. */
export function SharedPtrWidget() {
  const [mode, setMode] = useState<'make' | 'new'>('make');
  const [handles, setHandles] = useState<H[]>([{ name: 'p1', kind: 'shared' }]);
  const [counter, setCounter] = useState({ s: 2, w: 1 });
  const [log, setLog] = useState<string[]>(['auto p1 = std::make_shared<Widget>();']);
  const [objFreed, setObjFreed] = useState(false);

  const strong = handles.filter((h) => h.kind === 'shared').length;
  const weak = handles.filter((h) => h.kind === 'weak').length;
  const alive = strong > 0;
  const cbAlive = strong > 0 || weak > 0;

  const update = (next: H[], msg: string) => {
    const s = next.filter((h) => h.kind === 'shared').length;
    const w = next.filter((h) => h.kind === 'weak').length;
    const msgs = [msg];
    if (strong > 0 && s === 0) {
      msgs.push('  → strong count hit 0: ~Widget() runs' + (mode === 'new' ? ', object memory freed' : ' (memory stays: shared block)'));
      if (mode === 'new') setObjFreed(true);
    }
    if ((strong > 0 || weak > 0) && s === 0 && w === 0) {
      msgs.push(mode === 'make' ? '  → weak count hit 0: combined block freed' : '  → weak count hit 0: control block freed');
      setObjFreed(true);
    }
    setHandles(next);
    setLog((l) => [...l, ...msgs]);
  };

  const reset = (m = mode) => {
    setHandles([{ name: 'p1', kind: 'shared' }]);
    setCounter({ s: 2, w: 1 });
    setObjFreed(false);
    setLog([m === 'make' ? 'auto p1 = std::make_shared<Widget>();' : 'std::shared_ptr<Widget> p1(new Widget);']);
  };

  const copy = () => {
    const src = handles.find((h) => h.kind === 'shared');
    if (!src) return;
    const name = `p${counter.s}`;
    setCounter((c) => ({ ...c, s: c.s + 1 }));
    update([...handles, { name, kind: 'shared' }], `auto ${name} = ${src.name};   // atomic ++strong`);
  };
  const mkWeak = () => {
    const src = handles.find((h) => h.kind === 'shared');
    if (!src) return;
    const name = `w${counter.w}`;
    setCounter((c) => ({ ...c, w: c.w + 1 }));
    update([...handles, { name, kind: 'weak' }], `std::weak_ptr<Widget> ${name} = ${src.name};   // ++weak`);
  };
  const drop = (h: H) =>
    update(
      handles.filter((x) => x !== h),
      `${h.name}.reset();   // ${h.kind === 'shared' ? 'atomic --strong' : '--weak'}`
    );
  const lock = (h: H) => {
    if (!alive) {
      setLog((l) => [...l, `${h.name}.lock()  → empty shared_ptr (object expired)`]);
      return;
    }
    const name = `p${counter.s}`;
    setCounter((c) => ({ ...c, s: c.s + 1 }));
    update([...handles, { name, kind: 'shared' }], `auto ${name} = ${h.name}.lock();   // CAS loop: ++strong only if strong > 0`);
  };

  const Block = ({ children, label, dead, dashed }: { children: React.ReactNode; label: string; dead?: boolean; dashed?: boolean }) => (
    <motion.div
      layout
      className="obj-box"
      animate={{ opacity: dead ? 0.35 : 1 }}
      style={{ borderStyle: dashed ? 'dashed' : 'solid', background: dead ? 'transparent' : 'var(--surface-2)', flex: '1 1 160px' }}
    >
      <div className="title">{label}</div>
      {children}
    </motion.div>
  );

  return (
    <Widget
      title="shared_ptr, weak_ptr and the control block"
      icon={<Link2 />}
      help={
        <>
          <p>
            Every <code>shared_ptr</code> handle is two pointers: one to the object, one to a <strong>control block</strong>
            . The control block holds the <strong>strong count</strong> (number of <code>shared_ptr</code>s), the{' '}
            <strong>weak count</strong> (number of <code>weak_ptr</code>s, plus one while any strong owner exists), and
            the deleter/allocator.
          </p>
          <ul>
            <li>
              When the strong count reaches 0 the <strong>object is destroyed</strong> (its destructor runs).
            </li>
            <li>
              When the weak count also reaches 0 the <strong>control block is freed</strong>.
            </li>
          </ul>
          <p>
            Switch between <code>make_shared</code> and <code>shared_ptr(new T)</code>: <code>make_shared</code> puts the
            object and control block in <em>one</em> allocation. That’s faster and more cache-friendly — but the
            object’s memory can only be released when the whole block is freed, i.e. when the last{' '}
            <code>weak_ptr</code> is gone. Try: create a weak_ptr, reset all shared_ptrs, and see which memory is still
            held.
          </p>
          <p>
            The counts shown here are the <em>user-visible</em> ones (<code>use_count()</code> and number of weak_ptrs).
          </p>
        </>
      }
    >
      <div className="row" style={{ marginBottom: 12 }}>
        <Segmented
          value={mode}
          onChange={(m) => (setMode(m), reset(m))}
          options={[
            { value: 'make', label: 'std::make_shared<Widget>()' },
            { value: 'new', label: 'shared_ptr<Widget>(new Widget)' },
          ]}
        />
      </div>
      <div className="mem-label">handles on the stack</div>
      <div className="row" style={{ minHeight: 44 }}>
        <AnimatePresence>
          {handles.map((h) => (
            <motion.div
              key={h.name}
              layout
              initial={{ opacity: 0, scale: 0.7 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.7 }}
              className="obj-box"
              style={{ display: 'flex', gap: 8, alignItems: 'center', padding: '6px 8px 6px 12px', borderColor: h.kind === 'shared' ? 'var(--c1)' : 'var(--c2)' }}
            >
              <b style={{ color: h.kind === 'shared' ? 'var(--c1)' : 'var(--c2)' }}>{h.name}</b>
              <span className="muted">{h.kind === 'shared' ? 'shared_ptr' : 'weak_ptr'}</span>
              {h.kind === 'weak' && (
                <button className="btn btn-sm btn-outline" style={{ height: 26 }} onClick={() => lock(h)}>
                  lock()
                </button>
              )}
              <button className="btn btn-sm btn-ghost" style={{ height: 26 }} onClick={() => drop(h)}>
                reset
              </button>
            </motion.div>
          ))}
        </AnimatePresence>
        {handles.length === 0 && <span className="muted" style={{ fontSize: 13 }}>(no handles)</span>}
      </div>

      <div className="mem-label">heap</div>
      <div className="row" style={{ alignItems: 'stretch', padding: mode === 'make' ? '18px 8px 8px' : 0, marginTop: mode === 'make' ? 8 : 0, borderRadius: 14, border: mode === 'make' ? `1.5px dashed ${cbAlive ? 'var(--accent)' : 'var(--border)'}` : 'none', position: 'relative' }}>
        {mode === 'make' && (
          <span className="chip chip-accent" style={{ position: 'absolute', top: -13, left: 10, height: 22 }}>
            one allocation {cbAlive ? '' : '— freed'}
          </span>
        )}
        <Block label="control block" dead={!cbAlive}>
          <div>
            strong = <b style={{ color: 'var(--c1)' }}>{strong}</b>
          </div>
          <div>
            weak = <b style={{ color: 'var(--c2)' }}>{weak}</b> <span className="muted">(+1 internally while strong&gt;0)</span>
          </div>
          <div className="muted">deleter, allocator</div>
        </Block>
        <Block label="Widget object" dead={!alive} dashed={!alive}>
          <div>{alive ? 'alive ✓' : objFreed && mode === 'new' ? 'destroyed, memory freed' : mode === 'make' && cbAlive ? 'destroyed — but memory still held!' : 'destroyed'}</div>
        </Block>
      </div>

      <div className="widget-row">
        <button className="btn btn-sm btn-primary" onClick={copy} disabled={!alive}>
          copy a shared_ptr
        </button>
        <button className="btn btn-sm btn-outline" onClick={mkWeak} disabled={!alive}>
          make weak_ptr
        </button>
        <button className="btn btn-sm btn-ghost" onClick={() => reset()}>
          <RotateCcw /> Reset
        </button>
      </div>
      <div className="log">
        {log.map((l, i) => (
          <div key={i} style={{ color: l.startsWith('  →') ? 'var(--c3)' : undefined }}>
            {l}
          </div>
        ))}
      </div>
    </Widget>
  );
}
