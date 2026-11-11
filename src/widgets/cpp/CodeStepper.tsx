import { useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { ChevronLeft, Layers, RotateCcw, StepForward } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Tokens, dedent } from '../../components/ui/Code';
import type { ReactNode } from 'react';

export interface Step {
  /** 1-based line currently executing */
  line: number;
  /** live objects, bottom of stack first */
  live: { name: string; detail?: string; heap?: boolean }[];
  /** what happened in this step (shown in the log) */
  note: string;
}

/**
 * Step through a snippet line by line and watch objects come alive and die.
 * Used for lifetimes, RAII, moves and smart pointers.
 */
export function CodeStepper({ title, code, steps, help }: { title: string; code: string; steps: Step[]; help?: ReactNode }) {
  const [i, setI] = useState(0);
  const lines = dedent(code).split('\n');
  const step = steps[i];
  return (
    <Widget title={title} icon={<Layers />} help={help}>
      <div className="grid-2" style={{ alignItems: 'start' }}>
        <div className="code-block" style={{ margin: 0 }}>
          <pre style={{ padding: '10px 0' }}>
            {lines.map((l, k) => (
              <span key={k} className={`code-line${k + 1 === step.line ? ' hl' : ''}`} style={{ padding: '0 16px', margin: 0, transition: 'background .25s' }}>
                <Tokens code={l} lang="cpp" />
              </span>
            ))}
          </pre>
        </div>
        <div>
          <div className="mem-label">live objects (top = most recent)</div>
          <div style={{ display: 'flex', flexDirection: 'column-reverse', gap: 6, minHeight: 120 }}>
            <AnimatePresence initial={false}>
              {step.live.map((o) => (
                <motion.div
                  key={o.name}
                  layout
                  className="obj-box"
                  initial={{ opacity: 0, x: 30, scale: 0.9 }}
                  animate={{ opacity: 1, x: 0, scale: 1 }}
                  exit={{ opacity: 0, x: -30, scale: 0.9, transition: { duration: 0.2 } }}
                  style={o.heap ? { borderStyle: 'dashed', background: 'var(--accent-soft)' } : undefined}
                >
                  <b style={{ color: 'var(--text)' }}>{o.name}</b>
                  {o.detail && <span className="muted"> — {o.detail}</span>}
                  {o.heap && <span className="chip" style={{ marginLeft: 8, height: 20 }}>heap</span>}
                </motion.div>
              ))}
            </AnimatePresence>
            {step.live.length === 0 && <div className="muted" style={{ fontSize: 13 }}>(nothing alive)</div>}
          </div>
          <div className="log" aria-live="polite">
            {steps.slice(0, i + 1).map((s, k) => (
              <div key={k} style={{ opacity: k === i ? 1 : 0.55 }}>
                <span className="muted">L{s.line}</span> {s.note}
              </div>
            ))}
          </div>
        </div>
      </div>
      <div className="widget-row">
        <button className="btn btn-sm btn-outline" onClick={() => setI(Math.max(0, i - 1))} disabled={i === 0}>
          <ChevronLeft /> Back
        </button>
        <button className="btn btn-sm btn-primary" onClick={() => setI(Math.min(steps.length - 1, i + 1))} disabled={i === steps.length - 1}>
          Step <StepForward />
        </button>
        <button className="btn btn-sm btn-ghost" onClick={() => setI(0)}>
          <RotateCcw /> Reset
        </button>
        <span className="muted" style={{ fontSize: 13, marginLeft: 'auto' }}>
          step {i + 1}/{steps.length}
        </span>
      </div>
    </Widget>
  );
}
