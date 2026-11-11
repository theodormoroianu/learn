import { useState } from 'react';
import { Layers } from 'lucide-react';
import type { Question } from '../../types';
import { Code, Tokens } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { Widget } from '../../../components/ui/Widget';
import { Segmented, Slider } from '../../../components/ui/Controls';

type Fold = 'ur' | 'ul' | 'br' | 'bl';

function FoldExpander() {
  const [kind, setKind] = useState<Fold>('ul');
  const [n, setN] = useState(4);
  const [op, setOp] = useState<'+' | '-' | '&&' | ','>('-');
  const args = Array.from({ length: n }, (_, i) => `a${i + 1}`);
  const syntax = { ur: `(args ${op} ...)`, ul: `(... ${op} args)`, br: `(args ${op} ... ${op} init)`, bl: `(init ${op} ... ${op} args)` }[kind];
  let expansion: string;
  if (n === 0) {
    expansion =
      kind === 'br' || kind === 'bl'
        ? 'init'
        : op === '&&'
          ? 'true   // empty unary fold over && is true'
          : op === ','
            ? 'void()   // empty unary fold over , is void()'
            : 'ill-formed: empty unary fold over ' + op;
  } else {
    const wrap = (x: string) => (x.includes(' ') ? `(${x})` : x);
    if (kind === 'ul') expansion = args.slice(1).reduce((acc, a) => `${wrap(acc)} ${op} ${a}`, args[0]);
    else if (kind === 'ur') expansion = args.slice(0, -1).reduceRight((acc, a) => `${a} ${op} ${wrap(acc)}`, args[n - 1]);
    else if (kind === 'bl') expansion = args.reduce((acc, a) => `${wrap(acc)} ${op} ${a}`, 'init');
    else expansion = args.reduceRight((acc, a) => `${a} ${op} ${wrap(acc)}`, 'init');
  }
  const value = (() => {
    if (op !== '-' && op !== '+') return null;
    const vals = Array.from({ length: n }, (_, i) => i + 1);
    const init = 100;
    const f = (a: number, b: number) => (op === '+' ? a + b : a - b);
    if (n === 0) return kind === 'br' || kind === 'bl' ? init : null;
    if (kind === 'ur') return vals.reduceRight((acc, v, i) => (i === n - 1 ? v : f(v, acc)), 0);
    if (kind === 'ul') return vals.slice(1).reduce((acc, v) => f(acc, v), vals[0]);
    if (kind === 'br') return vals.reduceRight((acc, v) => f(v, acc), init);
    return vals.reduce((acc, v) => f(acc, v), init);
  })();
  return (
    <Widget
      title="Fold expression expander"
      icon={<Layers />}
      help={
        <>
          <p>
            A fold expression applies a binary operator across a parameter pack. The position of the <code>...</code>{' '}
            decides the associativity:
          </p>
          <ul>
            <li>
              <strong>Unary right</strong> <code>(pack op ...)</code> → <code>a1 op (a2 op (a3 op a4))</code>
            </li>
            <li>
              <strong>Unary left</strong> <code>(... op pack)</code> → <code>((a1 op a2) op a3) op a4</code>
            </li>
            <li>
              <strong>Binary</strong> forms add an initial value <code>init</code> on the right or left, which also makes
              empty packs well-defined.
            </li>
          </ul>
          <p>
            For associative operators like <code>+</code> the order doesn’t change the result (for integers), but for{' '}
            <code>-</code> it does. Try it with values a1=1, a2=2, … and init=100.
          </p>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 10 }}>
        <Segmented
          value={kind}
          onChange={setKind}
          options={[
            { value: 'ul', label: 'unary left' },
            { value: 'ur', label: 'unary right' },
            { value: 'bl', label: 'binary left' },
            { value: 'br', label: 'binary right' },
          ]}
        />
        <Segmented
          value={op}
          onChange={setOp}
          options={(['+', '-', '&&', ','] as const).map((o) => ({ value: o, label: <code>{o}</code> }))}
        />
      </div>
      <div className="widget-controls">
        <Slider label="pack size" value={n} min={0} max={6} onChange={setN} />
      </div>
      <div className="code-block">
        <pre>
          <Tokens code={`// fold:\n${syntax}\n\n// expands to:\n${expansion}${value !== null ? `\n\n// with a_i = i, init = 100  →  ${value}` : ''}`} lang="cpp" />
        </pre>
      </div>
    </Widget>
  );
}

export default function Lesson() {
  return (
    <>
      <p>
        Variadic templates let a template accept any number of arguments of any types. Together with{' '}
        <code>constexpr</code>, they let you compute things at compile time — generating code shaped exactly to the
        types you use, with zero runtime cost.
      </p>

      <h2>Parameter packs</h2>
      <Code>{`
        template <class... Ts>          // template parameter pack: zero or more types
        void log(const Ts&... args);    // function parameter pack

        log(1, "two", 3.0);             // Ts = {int, const char*, double}

        template <class... Ts>
        constexpr std::size_t count = sizeof...(Ts);   // number of elements in the pack
      `}</Code>
      <p>
        A pack can’t be indexed or iterated like an array. Instead you <strong>expand</strong> it with{' '}
        <code>...</code> after a pattern: the pattern is repeated for every element, separated by commas.
      </p>
      <Code>{`
        f(args...);                          // f(a1, a2, a3)
        f(std::forward<Ts>(args)...);        // f(std::forward<T1>(a1), std::forward<T2>(a2), ...)
        f(g(args)...);                       // f(g(a1), g(a2), g(a3))
        f(g(args...));                       // f(g(a1, a2, a3))
        std::tuple<std::vector<Ts>...> cols; // tuple<vector<T1>, vector<T2>, ...>
      `}</Code>

      <h2>Before C++17: recursion</h2>
      <p>The classic technique peels off one argument at a time with a base-case overload:</p>
      <Code>{`
        void print() {}                                   // base case: empty pack

        template <class T, class... Rest>
        void print(const T& first, const Rest&... rest) {
          std::cout << first << ' ';
          print(rest...);                                 // recurse on the tail
        }
      `}</Code>

      <h2>Fold expressions (C++17)</h2>
      <p>
        Fold expressions reduce a pack with an operator in one line — no recursion, no extra instantiations.
      </p>
      <FoldExpander />
      <Code>{`
        template <class... Ts> auto sum(Ts... xs) { return (xs + ... + 0); }          // binary right fold
        template <class... Ts> bool all(Ts... bs) { return (... && bs); }             // true for empty pack

        template <class... Ts>
        void print(const Ts&... xs) { ((std::cout << xs << ' '), ...); }              // comma fold: in order

        template <class T, class... Ts>
        constexpr bool is_any_of = (std::is_same_v<T, Ts> || ...);
      `}</Code>
      <Callout kind="tip">
        The comma fold <code>((expr), ...)</code> is the idiomatic “for each element of the pack” loop. Evaluation order
        is guaranteed left to right.
      </Callout>

      <h2>constexpr: run it at compile time</h2>
      <p>
        A <code>constexpr</code> function <em>can</em> be evaluated at compile time if its arguments are constants and
        the result is needed in a constant context. Since C++20 it may use loops, local variables,{' '}
        <code>std::vector</code> and <code>std::string</code> (as long as allocations are freed before the evaluation
        ends), virtual calls and even <code>try</code> blocks.
        <Help title="constexpr, consteval, constinit — what's the difference?">
          <ul>
            <li>
              <strong>constexpr</strong> function: may be evaluated at compile time; also callable at runtime.
            </li>
            <li>
              <strong>constexpr</strong> variable: must be initialised by a constant expression; implicitly{' '}
              <code>const</code>.
            </li>
            <li>
              <strong>consteval</strong> (C++20) function: an <em>immediate function</em> — every call must produce a
              compile-time constant. Useful for things like compile-time format-string checking (which is how{' '}
              <code>std::format</code> validates its format strings).
            </li>
            <li>
              <strong>constinit</strong> (C++20) variable: must be initialised at compile time (avoiding the static
              initialisation order fiasco) but is <em>not</em> const — it can be modified at runtime.
            </li>
            <li>
              <code>if consteval</code> (C++23) lets a constexpr function choose a different implementation for
              compile-time vs. runtime evaluation.
            </li>
          </ul>
          <p>
            Undefined behaviour is not allowed during constant evaluation: the compiler must diagnose it. This makes{' '}
            <code>static_assert</code> + constexpr a cheap way to unit-test functions for UB.
          </p>
        </Help>
      </p>
      <Code>{`
        constexpr std::uint64_t fnv1a(std::string_view s) {
          std::uint64_t h = 1469598103934665603ull;
          for (char c : s) { h ^= static_cast<unsigned char>(c); h *= 1099511628211ull; }
          return h;
        }

        switch (fnv1a(cmd)) {                          // switch on strings via compile-time hashes
          case fnv1a("BUY"):  buy();  break;           // case labels must be constant expressions
          case fnv1a("SELL"): sell(); break;
        }

        constexpr auto table = [] {                    // build a lookup table at compile time
          std::array<double, 256> t{};
          for (int i = 0; i < 256; ++i) t[i] = i / 255.0;
          return t;
        }();

        consteval int must_be_compile_time(int x) { return x * x; }
        static_assert(fnv1a("abc") != fnv1a("abd"));
      `}</Code>

      <h2>Putting it together: a typed tuple-like record</h2>
      <Code>{`
        template <class... Cols>
        struct Table {
          std::tuple<std::vector<Cols>...> columns;            // one vector per column type

          void append(const Cols&... row) {
            std::apply([&](auto&... col) { (col.push_back(row), ...); }, columns);
          }
          std::size_t size() const { return std::get<0>(columns).size(); }
        };

        Table<std::int64_t, double, int> trades;               // ts, price, qty — a mini columnar store
        trades.append(1'700'000'000, 101.5, 300);
      `}</Code>
      <p>
        Note how the two packs <code>Cols...</code> and <code>row...</code> expand <em>in lockstep</em> inside the fold:
        the first column gets the first value, and so on. This is the same column-oriented layout that Polars and Arrow
        use — you’ll meet it again in the Python track.
      </p>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What does `(... - xs)` expand to for xs = a, b, c?',
    options: ['`a - (b - c)`', '`(a - b) - c`', '`c - b - a`', '`-(a + b + c)`'],
    answer: 1,
    explain: 'Ellipsis on the left = unary left fold = left-associative.',
  },
  {
    type: 'mcq',
    prompt: 'What does `f(g(args)...)` expand to for args = x, y?',
    options: ['`f(g(x, y))`', '`f(g(x), g(y))`', '`f(g(x)), f(g(y))`', '`g(f(x), f(y))`'],
    answer: 1,
    explain: 'The pattern `g(args)` is repeated for each pack element, separated by commas, inside f’s argument list.',
  },
  {
    type: 'mcq',
    prompt: 'What is the value of `sizeof...(Ts)` for `Ts = {int, double, char}`?',
    options: ['3', '13 (sum of sizes)', '8 (largest size)', '1'],
    answer: 0,
    explain: '`sizeof...` counts pack elements; it has nothing to do with byte sizes.',
  },
  {
    type: 'mcq',
    prompt: 'Which keyword guarantees a function call is evaluated at compile time?',
    options: ['`constexpr`', '`consteval`', '`constinit`', '`inline`'],
    answer: 1,
    explain: 'consteval makes the function an immediate function. constexpr only *permits* compile-time evaluation.',
  },
  {
    type: 'code',
    prompt: 'Write a `print_all` that prints every argument separated by `", "` (no trailing separator), using a fold.',
    lang: 'cpp',
    lines: [
      {
        options: ['template <class First, class... Rest>', 'template <class... Rest, class First>', 'template <class First, class Rest>'],
        answer: 0,
        explain: 'Peel off the first argument so the separator can go *before* every following one. A pack must come last in a function template’s deducible parameters.',
      },
      'void print_all(const First& first, const Rest&... rest) {',
      '  std::cout << first;',
      {
        options: ['  ((std::cout << ", " << rest), ...);', '  (std::cout << ", " << ... << rest);', '  std::cout << (", " + ... + rest);'],
        answer: 0,
        explain: 'Comma fold over a pattern containing `rest`: one statement per element, in order. Option 2 would print the separator once, then all elements with no separators.',
      },
      '  std::cout << "\\n";',
      '}',
    ],
    explain: 'Leading-separator pattern: print the first element, then “sep + element” for the rest.',
  },
];
