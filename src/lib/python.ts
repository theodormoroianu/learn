/** Main-thread client for the Pyodide web worker (public/pyodide-worker.js). */

export type PyEvent =
  | { type: 'status'; text: string }
  | { type: 'stdout'; text: string }
  | { type: 'stderr'; text: string }
  | { type: 'done'; ms: number }
  | { type: 'error'; text: string };

type Listener = (e: PyEvent) => void;

let worker: Worker | null = null;
let nextId = 1;
const listeners = new Map<number, Listener>();
let readyState: 'cold' | 'warming' | 'ready' = 'cold';
const stateSubs = new Set<() => void>();

function setState(s: typeof readyState) {
  readyState = s;
  stateSubs.forEach((f) => f());
}

function getWorker(): Worker {
  if (!worker) {
    worker = new Worker(`${import.meta.env.BASE_URL}pyodide-worker.js`, { type: 'module' });
    worker.onerror = (ev) => {
      // e.g. the CDN is unreachable: fail every pending run instead of spinning forever
      const msg = `Could not start Python: ${ev.message || 'failed to load the interpreter (are you offline?)'}`;
      listeners.forEach((l) => l({ type: 'error', text: msg }));
      listeners.clear();
      worker?.terminate();
      worker = null;
      setState('cold');
    };
    worker.onmessage = (ev: MessageEvent) => {
      const { id, ...rest } = ev.data as { id: number } & PyEvent;
      listeners.get(id)?.(rest as PyEvent);
      if (rest.type === 'done' || rest.type === 'error') {
        listeners.delete(id);
        if (readyState !== 'ready' && rest.type === 'done') setState('ready');
      }
    };
  }
  return worker;
}

function send(msg: Record<string, unknown>, onEvent: Listener): Promise<void> {
  const id = nextId++;
  return new Promise((resolve) => {
    listeners.set(id, (e) => {
      onEvent(e);
      if (e.type === 'done' || e.type === 'error') resolve();
    });
    getWorker().postMessage({ id, ...msg });
  });
}

/** Start downloading the interpreter in the background. Safe to call many times. */
export function warmUpPython() {
  if (readyState !== 'cold') return;
  setState('warming');
  void send({ type: 'init' }, () => {});
}

export function runPython(code: string, onEvent: Listener): Promise<void> {
  if (readyState === 'cold') setState('warming');
  return send({ type: 'run', code }, onEvent);
}

/** Kill the worker (e.g. after an infinite loop) — the next run starts fresh. */
export function restartPython() {
  worker?.terminate();
  worker = null;
  listeners.forEach((l) => l({ type: 'error', text: 'Interpreter restarted.' }));
  listeners.clear();
  setState('cold');
}

export function subscribePyState(f: () => void) {
  stateSubs.add(f);
  return () => stateSubs.delete(f);
}
export function getPyState() {
  return readyState;
}
