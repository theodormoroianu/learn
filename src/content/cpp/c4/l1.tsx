import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { DeductionWidget } from '../../../widgets/cpp/DeductionWidget';

export default function Lesson() {
  return (
    <>
      <p>
        Templates are C++’s compile-time code generator. A template is not code — it is a recipe from which the compiler{' '}
        <strong>instantiates</strong> real functions and classes for each set of template arguments you use. This is
        how <code>std::vector&lt;int&gt;</code> and <code>std::vector&lt;Order&gt;</code> become two fully optimised,
        independent classes.
      </p>

      <h2>Instantiation and the two-phase lookup</h2>
      <Code>{`
        template <class T>
        T max_of(const T& a, const T& b) { return a < b ? b : a; }

        max_of(3, 7);            // instantiates max_of<int>
        max_of(2.5, 1.0);        // instantiates max_of<double>
        max_of<double>(3, 1.5);  // explicit argument: no deduction needed
        // max_of(3, 1.5);       // error: T deduced as int AND double — conflict
      `}</Code>
      <p>
        Template code is checked twice: once when defined (syntax, and names that don’t depend on <code>T</code>), and
        again when instantiated with concrete types.
        <Help title="Instantiation, code bloat and where templates live">
          <ul>
            <li>
              Each distinct instantiation produces separate machine code. That enables full inlining and specialisation
              per type (zero-cost abstraction), but can bloat binaries.
            </li>
            <li>
              Because the compiler needs the full definition to instantiate, templates are normally defined in headers.
              Duplicate instantiations across translation units are merged by the linker (they are implicitly inline /
              COMDAT).
            </li>
            <li>
              <code>extern template class std::vector&lt;Order&gt;;</code> tells other translation units not to
              instantiate it, and one <code>.cpp</code> provides <code>template class std::vector&lt;Order&gt;;</code>{' '}
              — this can cut compile times.
            </li>
            <li>
              Names that depend on <code>T</code> (“dependent names”) are looked up at instantiation. This is why you
              must write <code>typename T::value_type</code> and <code>this-&gt;member</code> in some contexts: the
              compiler can’t know what <code>T::value_type</code> is until <code>T</code> is known.
            </li>
          </ul>
        </Help>
      </p>

      <h2>How T is deduced</h2>
      <p>
        When you call a function template without explicit arguments, the compiler deduces <code>T</code> by matching
        the parameter type pattern against the argument type. The rules depend on the shape of the parameter. Explore
        them:
      </p>
      <DeductionWidget />

      <h2>Forwarding references</h2>
      <p>
        <code>T&amp;&amp;</code> where <code>T</code> is being deduced (and <code>auto&amp;&amp;</code>) is special: it
        is not an rvalue reference but a <strong>forwarding reference</strong> (Scott Meyers called it a “universal
        reference”). It binds to everything and records in <code>T</code> whether the argument was an lvalue or an
        rvalue.
      </p>
      <Code>{`
        template <class T> void f(T&& x);          // forwarding reference
        template <class T> void g(std::vector<T>&& v); // plain rvalue reference (the pattern isn't just T&&)
        void h(Widget&& w);                        // plain rvalue reference (no deduction)
        auto&& r = expr;                           // forwarding reference
      `}</Code>

      <h3>Reference collapsing</h3>
      <p>
        Deducing <code>T = int&amp;</code> makes the parameter <code>int&amp; &amp;&amp;</code>. You can’t write
        references to references, but they can arise through templates and aliases, and collapse by one rule:{' '}
        <strong>if either is an lvalue reference, the result is an lvalue reference</strong>.
      </p>
      <table>
        <thead>
          <tr>
            <th>Formed</th>
            <th>Collapses to</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <code>T&amp; &amp;</code>, <code>T&amp; &amp;&amp;</code>, <code>T&amp;&amp; &amp;</code>
            </td>
            <td>
              <code>T&amp;</code>
            </td>
          </tr>
          <tr>
            <td>
              <code>T&amp;&amp; &amp;&amp;</code>
            </td>
            <td>
              <code>T&amp;&amp;</code>
            </td>
          </tr>
        </tbody>
      </table>

      <h2>Perfect forwarding with std::forward</h2>
      <p>
        Inside <code>f</code>, the parameter <code>x</code> has a name, so it is an lvalue. To pass it on with the{' '}
        <em>original</em> value category — moving if the caller passed an rvalue, copying otherwise — use{' '}
        <code>std::forward&lt;T&gt;(x)</code>.
      </p>
      <Code hl={[3]}>{`
        template <class T, class... Args>
        std::unique_ptr<T> make_unique(Args&&... args) {
          return std::unique_ptr<T>(new T(std::forward<Args>(args)...));
        }

        std::string s = "abc";
        auto p = make_unique<Person>(s);              // Args = std::string&  → forwards an lvalue → copy
        auto q = make_unique<Person>(std::move(s));   // Args = std::string   → forwards an rvalue → move
      `}</Code>
      <p>
        <code>std::forward</code> is a conditional cast:
        <Help title="std::forward, line by line">
          <pre>
            <code>{`template <class T>
constexpr T&& forward(std::remove_reference_t<T>& x) noexcept {
  return static_cast<T&&>(x);
}`}</code>
          </pre>
          <ul>
            <li>
              Caller passed an <strong>lvalue</strong> ⇒ <code>T = U&amp;</code> ⇒ returns{' '}
              <code>U&amp; &amp;&amp;</code> = <code>U&amp;</code>: an lvalue. No move.
            </li>
            <li>
              Caller passed an <strong>rvalue</strong> ⇒ <code>T = U</code> ⇒ returns <code>U&amp;&amp;</code>: an
              xvalue. The callee can move from it.
            </li>
          </ul>
          <p>
            The parameter type uses <code>remove_reference_t</code> on purpose so that <code>T</code> is{' '}
            <strong>not deduced</strong> — you must spell <code>std::forward&lt;T&gt;</code> explicitly, because only
            the outer template’s <code>T</code> remembers the original category.
          </p>
          <p>
            Compare <code>std::move</code>, which always casts to an rvalue.
          </p>
        </Help>
      </p>
      <Callout kind="warn" title="Rules of thumb">
        <ul style={{ margin: 0 }}>
          <li>
            <code>std::move</code> rvalue references; <code>std::forward</code> forwarding references.
          </li>
          <li>Forward each argument at most once — after forwarding, it may have been moved from.</li>
          <li>Don’t overload on a forwarding reference: it is a greedier match than you expect (e.g. it beats the copy constructor for non-const lvalues).</li>
        </ul>
      </Callout>

      <h2>Class template argument deduction (CTAD)</h2>
      <p>Since C++17, class templates can deduce their arguments from constructors:</p>
      <Code>{`
        std::pair p{1, 2.5};                 // std::pair<int, double>
        std::vector v{1, 2, 3};              // std::vector<int>
        std::lock_guard lock(mtx);           // std::lock_guard<std::mutex>

        template <class T> struct Wrapper { T value; };
        Wrapper w{42};                        // aggregate CTAD (C++20): Wrapper<int>

        template <class It> Range(It, It) -> Range<typename std::iterator_traits<It>::value_type>;   // deduction guide
      `}</Code>

      <h2>Specialisation</h2>
      <p>Templates can be specialised for particular arguments — fully (any template) or partially (class templates only):</p>
      <Code>{`
        template <class T> struct is_pointer        : std::false_type {};
        template <class T> struct is_pointer<T*>    : std::true_type  {};   // partial specialisation

        template <> struct std::hash<Order> {                                // full specialisation
          std::size_t operator()(const Order& o) const noexcept { return std::hash<std::uint64_t>{}(o.id); }
        };
      `}</Code>
      <p>
        Function templates can’t be partially specialised; overload them instead (or dispatch to a class template).
      </p>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Given `template <class T> void f(T&& x);` and `int i = 0;`, what is `T` for the call `f(i)`?',
    options: ['`int`', '`int&`', '`int&&`', '`const int&`'],
    answer: 1,
    explain: 'Forwarding reference + lvalue ⇒ T = int&, and the parameter `int& &&` collapses to `int&`.',
  },
  {
    type: 'mcq',
    prompt: 'Which of these declares a **forwarding** reference?',
    options: ['`void f(Widget&& w);`', '`template <class T> void f(std::vector<T>&& v);`', '`template <class T> void f(T&& x);`', '`template <class T> void f(const T&& x);`'],
    answer: 2,
    explain: 'Only the exact form `T&&` with T deduced (or `auto&&`) is a forwarding reference. Any extra decoration (const, vector<T>) makes it an ordinary rvalue reference.',
  },
  {
    type: 'mcq',
    prompt: 'What does `std::forward<T>(x)` return when the caller passed an lvalue?',
    options: ['An rvalue reference, so the value is moved', 'An lvalue reference — no move happens', 'A copy of x', 'It depends on whether x is const'],
    answer: 1,
    explain: 'T = U& so `static_cast<T&&>` = `static_cast<U&>`: still an lvalue.',
  },
  {
    type: 'mcq',
    prompt: 'For `template <class T> void f(T x);` and `const int cx = 1;`, what is T in `f(cx)`?',
    options: ['`const int`', '`int`', '`const int&`', '`int&`'],
    answer: 1,
    explain: 'By-value parameters are copies, so top-level const and references are dropped.',
  },
  {
    type: 'code',
    prompt: 'Write `emplace_into`, which constructs a `T` in-place inside a container with perfectly forwarded constructor arguments.',
    lang: 'cpp',
    lines: [
      {
        options: ['template <class C, class... Args>', 'template <class C, class Args>', 'template <class... C, class Args>'],
        answer: 0,
        explain: 'A parameter pack `Args...` accepts any number of constructor arguments.',
      },
      {
        options: ['decltype(auto) emplace_into(C& c, Args&&... args) {', 'decltype(auto) emplace_into(C& c, Args... args) {', 'decltype(auto) emplace_into(C& c, const Args&... args) {'],
        answer: 0,
        explain: '`Args&&...` are forwarding references: they bind to anything and remember lvalue/rvalue-ness. By value would copy; `const&` would prevent moves.',
      },
      {
        options: ['  return c.emplace_back(std::forward<Args>(args)...);', '  return c.emplace_back(std::move(args)...);', '  return c.emplace_back(args...);'],
        answer: 0,
        explain: '`std::forward<Args>` preserves each argument’s category. `std::move` would steal from the caller’s lvalues; plain `args...` would always copy.',
      },
      '}',
    ],
    explain: 'This is exactly the shape of `emplace_back`, `make_unique`, `make_shared` and `std::invoke`.',
  },
];
