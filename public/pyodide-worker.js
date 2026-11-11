/* Module Web Worker hosting CPython (Pyodide) compiled to WebAssembly.
 *
 * Protocol (main thread -> worker):
 *   { id, type: 'init' }                 warm up the interpreter
 *   { id, type: 'run', code }            run a cell in a fresh namespace
 * Worker -> main thread:
 *   { id, type: 'status', text }         progress text (loading packages, ...)
 *   { id, type: 'stdout', text }
 *   { id, type: 'stderr', text }
 *   { id, type: 'done', ms }
 *   { id, type: 'error', text }
 */
const PYODIDE_VERSION = '314.0.7';
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;


let currentId = null;
const post = (msg) => self.postMessage({ id: currentId, ...msg });

const RUNNER = `
import ast, sys, traceback

def __learn_run(src):
    ns = {"__name__": "__main__"}
    try:
        tree = ast.parse(src, "<cell>", "exec")
    except SyntaxError:
        traceback.print_exc(limit=0)
        return
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    try:
        exec(compile(tree, "<cell>", "exec"), ns)
        if last is not None:
            value = eval(compile(last, "<cell>", "eval"), ns)
            if value is not None:
                print(repr(value))
    except BaseException:
        etype, evalue, tb = sys.exc_info()
        # hide the runner's own frame from the traceback
        traceback.print_exception(etype, evalue, tb.tb_next)
`;

let readyPromise = null;
function ready() {
  if (!readyPromise) {
    readyPromise = (async () => {
      post({ type: 'status', text: 'Downloading CPython (WebAssembly)…' });
      // Pyodide ≥ 314 only supports module workers, so load the ES module build.
      const { loadPyodide } = await import(INDEX_URL + 'pyodide.mjs');
      const py = await loadPyodide({ indexURL: INDEX_URL });
      py.setStdout({ batched: (s) => post({ type: 'stdout', text: s + '\n' }) });
      py.setStderr({ batched: (s) => post({ type: 'stderr', text: s + '\n' }) });
      await py.runPythonAsync(RUNNER);
      return py;
    })().catch((err) => {
      readyPromise = null; // allow a retry on the next run (e.g. after a network hiccup)
      throw err;
    });
  }
  return readyPromise;
}

const configured = new Set();
async function configure(py, pkgs) {
  if (pkgs.has('polars') && !configured.has('polars')) {
    configured.add('polars');
    await py.runPythonAsync(
      'import polars as pl\n' +
        'pl.Config.set_tbl_rows(12)\n' +
        'pl.Config.set_tbl_cols(10)\n' +
        'pl.Config.set_fmt_str_lengths(40)\n'
    );
  }
  if (pkgs.has('numpy') && !configured.has('numpy')) {
    configured.add('numpy');
    await py.runPythonAsync('import numpy as np\nnp.set_printoptions(precision=4, suppress=True, linewidth=90)');
  }
}

// Messages are processed strictly in order.
let queue = Promise.resolve();
self.onmessage = (event) => {
  const msg = event.data;
  queue = queue.then(() => handle(msg)).catch(() => {});
};

async function handle(msg) {
  currentId = msg.id;
  const t0 = performance.now();
  try {
    const py = await ready();
    if (msg.type === 'init') {
      post({ type: 'done', ms: performance.now() - t0 });
      return;
    }
    const imports = new Set();
    const re = /^\s*(?:import|from)\s+([A-Za-z_][\w]*)/gm;
    let m;
    while ((m = re.exec(msg.code))) imports.add(m[1]);
    if (imports.has('polars')) imports.add('numpy'); // Series.to_numpy etc. need numpy importable
    const needsPkgs = [...imports].filter((p) => ['numpy', 'polars', 'pandas', 'scipy', 'pyarrow'].includes(p));
    if (needsPkgs.length) {
      post({ type: 'status', text: `Loading ${needsPkgs.join(', ')}… (first time only)` });
      await py.loadPackagesFromImports(msg.code + (imports.has('numpy') ? '\nimport numpy' : ''), {
        messageCallback: () => {},
        errorCallback: (e) => post({ type: 'stderr', text: e + '\n' }),
      });
      await configure(py, imports);
    }
    post({ type: 'status', text: 'Running…' });
    const runner = py.globals.get('__learn_run');
    await runner(msg.code);
    runner.destroy();
    post({ type: 'done', ms: performance.now() - t0 });
  } catch (err) {
    post({ type: 'error', text: String(err && err.message ? err.message : err) });
  }
}
