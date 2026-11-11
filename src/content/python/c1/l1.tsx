import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';

export default function Lesson() {
  return (
    <>
      <p>
        Every code cell in this track runs <strong>real CPython</strong> compiled to WebAssembly, right in your browser
        — no server involved. Edit any cell and press <strong>Run</strong> (or <span className="kbd">Ctrl</span>+
        <span className="kbd">Enter</span>).
        <Help title="How Python runs in your browser">
          <p>
            The interpreter is <strong>Pyodide</strong>: the reference CPython implementation compiled to WebAssembly
            with Emscripten, plus a collection of scientific packages (NumPy, Polars, pandas…) compiled the same way.
          </p>
          <ul>
            <li>
              It runs in a <strong>Web Worker</strong>, a background thread of the browser, so long computations don’t
              freeze the page. The first run downloads the interpreter (~10 MB); packages like Polars are fetched on
              first import and cached by your browser.
            </li>
            <li>
              Each cell runs in a <strong>fresh namespace</strong>, so cells are independent. The last expression of a
              cell is printed automatically, like in a notebook.
            </li>
            <li>
              WebAssembly is single-threaded here, so Polars runs without its usual multi-threading — everything still
              works, just without parallel speed-ups.
            </li>
            <li>
              If you write an infinite loop, press <strong>Stop</strong>: it terminates the worker and the next run
              starts a fresh interpreter.
            </li>
          </ul>
        </Help>
      </p>
      <p>
        Before diving into NumPy and Polars, this lesson reviews the Python idioms that data code relies on. If you
        already write Python daily, skim it and take the quiz.
      </p>

      <h2>Comprehensions</h2>
      <p>
        List, dict and set comprehensions build collections declaratively. They are faster than equivalent{' '}
        <code>for</code> loops with <code>.append</code> and read like set-builder notation.
      </p>
      <PyRunner
        code={`
          prices = [101.2, 99.8, 102.5, 98.1, 100.0]
          returns = [b / a - 1 for a, b in zip(prices, prices[1:])]
          print([round(r, 4) for r in returns])

          up_days = [i for i, r in enumerate(returns) if r > 0]
          print("up days:", up_days)

          by_ticker = {t: len(t) for t in ["AAPL", "MSFT", "V"]}
          print(by_ticker)
          {len(t) for t in ["AAPL", "MSFT", "V"]}
        `}
      />

      <h2>Generators: lazy sequences</h2>
      <p>
        A generator produces values one at a time, on demand, and keeps only its current state in memory. Generator
        expressions use parentheses; generator functions use <code>yield</code>.
      </p>
      <PyRunner
        code={`
          import itertools

          # sum of squares of a billion numbers without building a list:
          # (we only take the first million so the cell finishes quickly)
          squares = (i * i for i in range(1_000_000_000))
          print(sum(itertools.islice(squares, 1_000_000)))

          def running_max(xs):
              best = float("-inf")
              for x in xs:
                  best = max(best, x)
                  yield best

          print(list(running_max([3, 1, 4, 1, 5, 9, 2, 6])))
        `}
      />
      <Callout kind="info">
        This “stream of values, computed lazily” idea comes back in a much more powerful form in Polars’ lazy API, where
        an entire query is planned before any data is read.
      </Callout>

      <h2>Dictionaries and their helpers</h2>
      <p>
        Python’s <code>dict</code> is a hash table that preserves insertion order. <code>collections</code> adds{' '}
        <code>Counter</code> and <code>defaultdict</code> for the most common patterns.
      </p>
      <PyRunner
        code={`
          from collections import Counter, defaultdict

          trades = [("AAPL", 100), ("MSFT", 50), ("AAPL", -30), ("NVDA", 20), ("MSFT", 10)]

          position = defaultdict(int)          # missing keys start at int() == 0
          for sym, qty in trades:
              position[sym] += qty
          print(dict(position))

          print(Counter(sym for sym, _ in trades).most_common(2))

          # merging dicts (3.9+) and safe lookups
          defaults = {"fee": 0.001, "slippage": 0.0005}
          config = defaults | {"fee": 0.0008}
          print(config, config.get("leverage", 1.0))
        `}
      />

      <h2>Unpacking and functions as values</h2>
      <p>
        Functions are ordinary objects: you can pass them to other functions, store them in dicts, and create small
        anonymous ones with <code>lambda</code>. Sorting with a <code>key</code> function is the everyday example.
      </p>
      <PyRunner
        code={`
          quotes = [("MSFT", 410.5, 2.1), ("AAPL", 191.2, -0.4), ("NVDA", 120.0, 5.3)]

          # sort by the 3rd field (daily % change), descending
          for sym, px, chg in sorted(quotes, key=lambda q: q[2], reverse=True):
              print(f"{sym:<5} {px:>8.2f} {chg:+.1f}%")

          first, *rest = quotes            # star-unpacking
          print(first[0], len(rest))

          def apply_all(fns, x):
              return {f.__name__: f(x) for f in fns}

          import math
          print(apply_all([math.sqrt, math.log, abs], 16.0))
        `}
      />

      <h2>Dataclasses</h2>
      <p>
        <code>@dataclass</code> generates <code>__init__</code>, <code>__repr__</code> and <code>__eq__</code> from type
        annotations — the quickest way to define a record type.
      </p>
      <Code lang="python">{`
        from dataclasses import dataclass

        @dataclass(frozen=True, slots=True)   # immutable, compact, hashable
        class Fill:
            symbol: str
            qty: int
            price: float

            @property
            def notional(self) -> float:
                return self.qty * self.price
      `}</Code>

      <h2>Why loops are slow — and what to do about it</h2>
      <p>
        A Python <code>for</code> loop executes bytecode for every element: each iteration boxes numbers into objects,
        looks up methods dynamically and checks types. That costs roughly 20–100 ns per element — fine for thousands of
        items, painful for hundreds of millions.
      </p>
      <PyRunner
        code={`
          import time

          xs = list(range(2_000_000))
          t = time.perf_counter()
          total = 0
          for x in xs:
              total += x * x
          print(f"python loop: {time.perf_counter() - t:.3f}s")

          t = time.perf_counter()
          total2 = sum(x * x for x in xs)
          print(f"generator + sum: {time.perf_counter() - t:.3f}s")
          print(total == total2)
        `}
      />
      <p>
        The fix for numerical work is <strong>vectorisation</strong>: describe the operation on a whole array, and let
        compiled code (C for NumPy, Rust for Polars) execute the loop. That is the subject of the next lesson.
      </p>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What does `[x * 2 for x in range(5) if x % 2 == 0]` evaluate to?',
    options: ['`[0, 2, 4, 6, 8]`', '`[0, 4, 8]`', '`[2, 6]`', '`[0, 2, 4]`'],
    answer: 1,
    explain: 'The filter keeps 0, 2, 4; each is doubled.',
  },
  {
    type: 'mcq',
    prompt: 'What is the main advantage of `sum(x*x for x in data)` over `sum([x*x for x in data])`?',
    options: ['It is always 10× faster', 'It doesn’t materialise the intermediate list, so memory stays O(1)', 'It runs in parallel', 'It uses NumPy internally'],
    answer: 1,
    explain: 'The generator yields values one by one; the list comprehension builds a full list first.',
  },
  {
    type: 'mcq',
    prompt: 'With `d = defaultdict(list)`, what does `d["x"].append(1)` do when "x" is missing?',
    options: ['Raises KeyError', 'Creates `d["x"] = []`, then appends 1', 'Returns None', 'Creates `d["x"] = 1`'],
    answer: 1,
    explain: 'The default factory (`list`) is called to create the missing value.',
  },
  {
    type: 'code',
    prompt: 'Write `pnl_by_symbol(fills)` that returns a dict mapping each symbol to its total cash flow, where a fill `(sym, qty, px)` contributes `-qty * px` (buying spends cash).',
    lang: 'python',
    lines: [
      {
        options: ['from collections import defaultdict', 'from collections import Counter as defaultdict', 'import defaultdict'],
        answer: 0,
        explain: '`defaultdict` lives in the `collections` module.',
      },
      '',
      'def pnl_by_symbol(fills):',
      {
        options: ['    cash = defaultdict(float)', '    cash = defaultdict(list)', '    cash = {}'],
        answer: 0,
        explain: 'Missing symbols should start at 0.0 so `+=` works. A plain dict would raise KeyError on first use.',
      },
      {
        options: ['    for sym, qty, px in fills:', '    for sym, (qty, px) in fills:', '    for fill in fills.items():'],
        answer: 0,
        explain: 'Each fill is a flat 3-tuple; unpack it directly in the loop header.',
      },
      {
        options: ['        cash[sym] -= qty * px', '        cash[sym] = -qty * px', '        cash.append(-qty * px)'],
        answer: 0,
        explain: 'Accumulate; plain assignment would keep only the last fill.',
      },
      '    return dict(cash)',
    ],
    harness: `fills = [("AAPL", 10, 100.0), ("AAPL", -10, 105.0), ("MSFT", 5, 400.0)]
res = pnl_by_symbol(fills)
print(res)
assert res == {"AAPL": 50.0, "MSFT": -2000.0}, "unexpected result"
print("✓ all tests passed")`,
    explain: 'AAPL: bought 10 @100 (−1000), sold 10 @105 (+1050) → +50. Try running your solution with the tests!',
  },
];
