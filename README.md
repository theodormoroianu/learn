# Underhood

*See how things really work.* Underhood is an interactive learning platform built with React + TypeScript (Vite), with four tracks:

| Track | Chapters | Highlights |
|---|---|---|
| **Modern C++** | Essentials · Containers under the hood · Smart pointers · Templates · Advanced idioms | vector growth, SSO, deque, hash-map and `shared_ptr` control-block visualisers; deduction explorer; fold expander; litmus tests for the memory model |
| **Python · NumPy · Polars** | Foundations · Polars fundamentals · Aggregation & windows · Joins & reshaping · Lazy engine, time series & quant recipes | every code cell is **real CPython running in the browser** (Pyodide/WebAssembly) with NumPy and Polars |
| **Statistics** | Describing data · Probability · Distributions · Inference · Regression · Statistics for trading | ~20 interactive widgets: CLT, CI coverage, power, multiple testing, regression/overfitting, volatility drag, AR(1)/ACF, Kelly, drawdowns |
| **LLMs & Transformers** | Neural-network foundations · Text as numbers · Attention · The Transformer · Training at scale · Inference · Efficient attention & long context · Mixture of Experts · Post-training · Running models yourself · Using & evaluating LLMs | *in progress* |

Each chapter has lessons, and each lesson ends with a quiz. Each chapter also ends with a longer quiz. Quizzes include
**code-assembly questions**: instead of typing, you pick the right line for every critical step, which works well on a
phone. Python code questions can be executed against tests in the browser. Complex concepts have **(?)** buttons that
open detailed explanations, shown as a popover on desktop and a bottom sheet on mobile. The **Roadmap** tab shows every
lesson and its prerequisites, including dependencies that cross tracks. Light/dark themes are supported, and progress
is saved in `localStorage`.

## Development

```bash
npm install
npm run dev          # http://localhost:5173
npm run build        # typecheck + production build into dist/
npm run preview      # serve dist/ at http://localhost:4173
```

The build uses relative paths and hash routing, so `dist/` can be hosted from any static file server or sub-path (for
example GitHub Pages). It must be served over HTTP: browsers block the module worker on `file://`.

## Project layout

```
src/
  content/<track>/index.ts        curriculum registry: chapters, lessons, prerequisites (`requires`)
  content/<track>/cN/lM.tsx        a lesson: default export = content, `quiz` = lesson quiz
  content/<track>/cN/quiz.tsx      chapter quiz
  components/                      UI kit: Help popover, Code, Math (KaTeX), Quiz engine, PyRunner, Plot
  widgets/{cpp,python,stats,llm}/  interactive widgets used by lessons
  lib/                             theme, progress store, Pyodide client, numerical helpers
public/pyodide-worker.js           module Web Worker hosting CPython (Pyodide 314.0.7 from jsDelivr)
```

**In-browser Polars limitations.** The WebAssembly build of Polars has no Parquet support and no streaming engine,
and it cannot collect `scan_*` queries. The lessons account for this: those examples are shown as "run locally" code.

## Tests

| Command | What it checks |
|---|---|
| `npm test` | Vitest: curriculum integrity (ids, prerequisites exist, no cycles, every quiz well-formed) and the numerical helpers |
| `npm run test:python` | Extracts every Python lesson cell and every assembled quiz solution, then runs them with local CPython. Needs `pip install -r requirements-ci.txt` |
| `npm run test:e2e` | Playwright on desktop and a 360 px phone: every page renders without errors, without KaTeX errors and without horizontal overflow; quiz, popover and theme interactions |
| `npm run test:pyodide` | Playwright runs every Python snippet through the real in-browser Pyodide worker. Needs network access |

The e2e tests expect a build in `dist/` (`npm run build`). Locally you can point Playwright at an existing Chromium
with `PW_CHROMIUM=/path/to/chrome`.

CI (`.github/workflows/ci.yml`) runs all four on every push and pull request.
