import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';

export default function Lesson() {
  return (
    <>
      <p>
        Modern C++ (C++11 through C++23) added a toolkit that makes everyday code shorter <em>and</em> safer. This
        lesson tours the features you will see constantly in the rest of the track, with a focus on what they compile
        to.
      </p>

      <h2>auto and type deduction</h2>
      <p>
        <code>auto</code> deduces a variable’s type from its initializer using (almost) the same rules as template
        argument deduction. Crucially, plain <code>auto</code> <strong>drops references and top-level const</strong>.
      </p>
      <Code>{`
        const std::vector<int>& get();

        auto a = get();         // std::vector<int>          — a COPY!
        auto& b = get();        // const std::vector<int>&   — no copy
        const auto& c = get();  // const std::vector<int>&
        decltype(auto) d = get(); // exactly the declared type: const std::vector<int>&

        for (auto x : v) {}           // copies each element
        for (const auto& x : v) {}    // reads in place
        for (auto&& x : v) {}         // binds to anything (forwarding reference) — good in generic code
      `}</Code>
      <Callout kind="warn">
        <code>auto x = expensive_ref();</code> silently copies. Use <code>const auto&amp;</code> when you only read.
      </Callout>

      <h2>Lambdas are objects</h2>
      <p>
        A lambda expression creates an object of a unique, unnamed <strong>closure type</strong>. Captures become data
        members; the body becomes <code>operator()</code>.
        <Help title="What the compiler generates for a lambda">
          <p>This lambda:</p>
          <pre>
            <code>{`int base = 10;
auto add = [base](int x) { return base + x; };`}</code>
          </pre>
          <p>is (roughly) translated into:</p>
          <pre>
            <code>{`class __lambda_1 {
  int base;                       // capture by value = data member
public:
  __lambda_1(int b) : base(b) {}
  int operator()(int x) const {   // const by default!
    return base + x;
  }
};
auto add = __lambda_1{base};`}</code>
          </pre>
          <ul>
            <li>
              Capture by value copies at the point of <em>creation</em>, not at the point of call.
            </li>
            <li>
              <code>operator()</code> is <code>const</code> unless you write <code>mutable</code>, so by-value captures
              can’t be modified.
            </li>
            <li>
              Capture by reference stores a reference (pointer) — the lambda must not outlive the referent.
            </li>
            <li>
              A capture-less lambda converts implicitly to a plain function pointer.
            </li>
            <li>
              Each lambda has a distinct type, so <code>std::sort(v.begin(), v.end(), lambda)</code> can inline the
              comparison completely — usually faster than passing a function pointer.
            </li>
          </ul>
        </Help>
      </p>
      <Code>{`
        int threshold = 5;
        auto above   = [threshold](int x) { return x > threshold; };   // by value
        auto counter = [n = 0]() mutable { return ++n; };              // init-capture + mutable state
        auto log_to  = [&out = std::cout](auto const& x) { out << x; }; // generic lambda, captured reference
        auto owner   = [p = std::make_unique<Widget>()] { p->run(); };  // move-only capture ⇒ move-only lambda

        std::sort(v.begin(), v.end(), [](const Trade& a, const Trade& b) { return a.ts < b.ts; });
      `}</Code>
      <Callout kind="warn" title="Dangling captures">
        <code>[&amp;]</code> in a lambda that is stored or run later (a callback, a thread, an async task) is the most
        common source of use-after-free in modern C++. If the lambda escapes the current scope, capture by value or
        move ownership in.
      </Callout>

      <h2>Structured bindings</h2>
      <p>Unpack pairs, tuples, arrays and simple structs into named variables:</p>
      <Code>{`
        std::map<std::string, double> prices{{"AAPL", 191.2}, {"MSFT", 410.5}};
        for (const auto& [ticker, px] : prices)
          std::println("{} {}", ticker, px);

        auto [it, inserted] = prices.try_emplace("NVDA", 120.0);
        struct Quote { double bid, ask; };
        auto [bid, ask] = Quote{99.5, 100.5};
      `}</Code>
      <p>
        Under the hood the binding introduces one hidden variable holding the whole object;{' '}
        <code>ticker</code> and <code>px</code> are names referring to its members (they are not separate copies).
      </p>

      <h2>Vocabulary types: optional, variant, expected</h2>
      <h3>std::optional&lt;T&gt;</h3>
      <p>
        “A <code>T</code>, or nothing.” It stores the <code>T</code> <em>inline</em> (no heap allocation) plus a bool.
      </p>
      <Code>{`
        std::optional<double> parse_price(std::string_view s);

        if (auto px = parse_price(text)) use(*px);     // contextual bool check
        double v = parse_price(text).value_or(0.0);
      `}</Code>
      <h3>std::variant&lt;Ts...&gt;</h3>
      <p>
        A type-safe tagged union: holds exactly one of the alternatives, stored inline, with a small index tag.{' '}
        <code>std::visit</code> dispatches on the active alternative.
        <Help title="How std::variant is laid out and how visit dispatches">
          <p>
            A <code>variant&lt;int, double, std::string&gt;</code> contains storage large and aligned enough for the
            biggest alternative (here, <code>std::string</code>, typically 32 bytes) plus a small integer index saying
            which alternative is alive. Its size is therefore around 40 bytes — no heap allocation.
          </p>
          <p>
            Assigning a different alternative destroys the current one and constructs the new one in place. If that
            construction throws, the variant may become <code>valueless_by_exception()</code>.
          </p>
          <p>
            <code>std::visit(f, v)</code> typically compiles to a jump table indexed by <code>v.index()</code>, each
            entry calling <code>f</code> with the right type. It is a form of closed-set polymorphism: the compiler
            checks you handle every alternative, and there’s no virtual dispatch or heap allocation.
          </p>
        </Help>
      </p>
      <Code>{`
        struct Limit  { double px; int qty; };
        struct Market { int qty; };
        struct Cancel { std::uint64_t id; };
        using Order = std::variant<Limit, Market, Cancel>;

        template <class... Fs> struct overloaded : Fs... { using Fs::operator()...; };

        void handle(const Order& o) {
          std::visit(overloaded{
            [](const Limit& l)  { place_limit(l.px, l.qty); },
            [](const Market& m) { place_market(m.qty); },
            [](const Cancel& c) { cancel(c.id); },
          }, o);
        }
      `}</Code>
      <p>
        C++23 adds <code>std::expected&lt;T, E&gt;</code>: either a value or an error, a structured alternative to
        exceptions for expected failures.
      </p>

      <h2>Non-owning views: string_view and span</h2>
      <p>
        <code>std::string_view</code> is just a pointer and a length into characters owned by someone else;{' '}
        <code>std::span&lt;T&gt;</code> is the same for contiguous arrays. They are cheap to pass by value and accept
        many sources (string literals, <code>std::string</code>, <code>std::vector</code>, C arrays) without copying.
      </p>
      <Code hl={[6]}>{`
        double sum(std::span<const double> xs) {
          return std::accumulate(xs.begin(), xs.end(), 0.0);
        }
        sum(std::vector<double>{1, 2, 3});   // OK: the temporary lives until the end of the full expression

        std::string_view bad = std::string("temp");  // DANGLING: the string dies at the semicolon
      `}</Code>
      <Callout kind="info" title="Ownership rule">
        Views never own. Use them for <strong>parameters</strong>; be very careful using them as members or return
        values.
      </Callout>

      <h2>Ranges (C++20)</h2>
      <p>
        Range algorithms take whole containers, and <strong>views</strong> compose lazily with <code>|</code>. Nothing
        is computed until you iterate.
      </p>
      <Code>{`
        auto big_buys = trades
                      | std::views::filter([](const Trade& t) { return t.side == Side::Buy; })
                      | std::views::transform(&Trade::qty)
                      | std::views::take(10);
        for (int q : big_buys) std::println("{}", q);   // filter/transform run here, element by element

        std::ranges::sort(trades, {}, &Trade::ts);       // sort by projection
      `}</Code>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Given `const std::vector<int>& get();`, what is the type of `x` in `auto x = get();`?',
    options: ['`const std::vector<int>&`', '`std::vector<int>&`', '`std::vector<int>` (a copy)', '`const std::vector<int>`'],
    answer: 2,
    explain: 'Plain `auto` strips references and top-level const, so you get a fresh copy of the vector.',
  },
  {
    type: 'mcq',
    prompt: 'What does this print?',
    code: `int x = 1;\nauto f = [x]() { return x; };\nx = 42;\nstd::cout << f();`,
    options: ['1', '42', 'Undefined', 'Compile error: x must be mutable'],
    answer: 0,
    explain: 'By-value captures are copied when the lambda is **created**. Later changes to `x` don’t affect the closure’s member.',
  },
  {
    type: 'mcq',
    prompt: 'Why does `[n = 0]() { return ++n; }` fail to compile?',
    options: ['Init-captures must be references', 'The closure’s `operator()` is `const` by default; add `mutable`', 'Lambdas cannot have state', '`n` has no type'],
    answer: 1,
    explain: 'By-value captures are members of the closure object and `operator()` is const unless the lambda is declared `mutable`.',
  },
  {
    type: 'mcq',
    prompt: 'Which statements about `std::variant<int, std::string>` are true?',
    options: [
      'It allocates its alternatives on the heap',
      'It stores the active alternative inline plus an index',
      '`std::visit` dispatches on the active alternative, usually via a jump table',
      'It can hold an int and a string at the same time',
    ],
    answer: [1, 2],
    explain: 'A variant is a type-safe tagged union: inline storage sized for the largest alternative, plus a discriminator.',
  },
  {
    type: 'mcq',
    prompt: 'What is wrong here?',
    code: `std::string_view name() {\n  std::string s = load_name();\n  return s;\n}`,
    options: ['Nothing', 'Returns a view into a destroyed string — dangling', 'string_view cannot be returned', 'It copies the string twice'],
    answer: 1,
    explain: '`s` is destroyed when the function returns; the view points to freed memory. Return `std::string` instead.',
  },
];
