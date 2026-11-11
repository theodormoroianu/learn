import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { LoaderCircle, Play, RotateCcw } from 'lucide-react';
import { Tokens, dedent } from '../ui/Code';
import { getPyState, restartPython, runPython, subscribePyState, warmUpPython } from '../../lib/python';

interface Chunk {
  text: string;
  err?: boolean;
}

export function usePyState() {
  return useSyncExternalStore(subscribePyState, getPyState);
}

export function PyStatePill() {
  const s = usePyState();
  return (
    <span className="py-pill" title="CPython running in your browser via WebAssembly">
      <i className={s} />
      {s === 'ready' ? 'Python ready' : s === 'warming' ? 'Starting Python…' : 'Python (WASM)'}
    </span>
  );
}

/** Hook that runs code and collects its output. */
export function usePyRun() {
  const [out, setOut] = useState<Chunk[]>([]);
  const [status, setStatus] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [ms, setMs] = useState<number | null>(null);
  const run = async (code: string) => {
    setRunning(true);
    setOut([]);
    setMs(null);
    setStatus('Starting…');
    await runPython(code, (e) => {
      if (e.type === 'stdout') setOut((o) => [...o, { text: e.text }]);
      else if (e.type === 'stderr') setOut((o) => [...o, { text: e.text, err: true }]);
      else if (e.type === 'error') setOut((o) => [...o, { text: e.text + '\n', err: true }]);
      else if (e.type === 'status') setStatus(e.text);
      else if (e.type === 'done') setMs(e.ms);
    });
    setStatus(null);
    setRunning(false);
  };
  return { out, status, running, ms, run, clear: () => setOut([]) };
}

export function Output({ out, status, ms }: { out: Chunk[]; status: string | null; ms: number | null }) {
  if (!out.length && !status && ms === null) return null;
  return (
    <div className="runner-out">
      {status && (
        <div className="runner-status">
          <LoaderCircle className="spin" size={14} /> {status}
        </div>
      )}
      {out.length > 0 && (
        <pre>
          {out.map((c, i) => (
            <span key={i} className={c.err ? 'err' : undefined}>
              {c.text}
            </span>
          ))}
        </pre>
      )}
      {!status && out.length === 0 && ms !== null && <div className="runner-status">(no output)</div>}
    </div>
  );
}

/** Lightweight code editor: a transparent textarea over a syntax-highlighted <pre>. */
export function Editor({ value, onChange, onRun }: { value: string; onChange: (v: string) => void; onRun?: () => void }) {
  const ta = useRef<HTMLTextAreaElement>(null);
  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      onRun?.();
      return;
    }
    if (e.key === 'Tab' && !e.shiftKey) {
      e.preventDefault();
      const el = e.currentTarget;
      const { selectionStart: s, selectionEnd: t } = el;
      const next = value.slice(0, s) + '    ' + value.slice(t);
      onChange(next);
      requestAnimationFrame(() => {
        el.selectionStart = el.selectionEnd = s + 4;
      });
    }
    if (e.key === 'Enter' && !e.ctrlKey && !e.metaKey) {
      // keep indentation of the current line (+4 after a colon)
      const el = e.currentTarget;
      const s = el.selectionStart;
      const lineStart = value.lastIndexOf('\n', s - 1) + 1;
      const line = value.slice(lineStart, s);
      let indent = line.match(/^\s*/)![0];
      if (line.trimEnd().endsWith(':')) indent += '    ';
      e.preventDefault();
      const next = value.slice(0, s) + '\n' + indent + value.slice(el.selectionEnd);
      onChange(next);
      requestAnimationFrame(() => {
        el.selectionStart = el.selectionEnd = s + 1 + indent.length;
      });
    }
  };
  return (
    <div className="editor">
      <div className="editor-scroll">
        <div className="editor-inner">
          <pre aria-hidden>
            <Tokens code={value + '\n'} lang="python" />
          </pre>
          <textarea
            ref={ta}
            value={value}
            spellCheck={false}
            autoCapitalize="off"
            autoCorrect="off"
            autoComplete="off"
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={onKeyDown}
            aria-label="Python code editor"
          />
        </div>
      </div>
    </div>
  );
}

/** An editable, runnable Python cell. CPython runs in a Web Worker via Pyodide. */
export function PyRunner({ code, title = 'Python — editable', autoRun = false }: { code: string; title?: string; autoRun?: boolean }) {
  const initial = dedent(code);
  const [src, setSrc] = useState(initial);
  const { out, status, running, ms, run } = usePyRun();
  useEffect(() => {
    warmUpPython();
    if (autoRun) void run(initial);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return (
    <div className="runner">
      <div className="code-head">
        <span className="dots">
          <i />
          <i />
          <i />
        </span>
        <span>{title}</span>
        <span className="spacer" />
        <PyStatePill />
        {src !== initial && (
          <button className="copy-btn" onClick={() => setSrc(initial)} title="Reset code">
            <RotateCcw /> <span className="hide-sm">Reset</span>
          </button>
        )}
        {running && (
          <button className="copy-btn" onClick={restartPython} title="Stop (restarts the interpreter)">
            Stop
          </button>
        )}
        <button className="btn btn-primary btn-sm" onClick={() => run(src)} disabled={running} title="Run (Ctrl+Enter)">
          {running ? <LoaderCircle className="spin" /> : <Play />} Run
        </button>
      </div>
      <Editor value={src} onChange={setSrc} onRun={() => !running && run(src)} />
      <Output out={out} status={status} ms={ms} />
    </div>
  );
}
