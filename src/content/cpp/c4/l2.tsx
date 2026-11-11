import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';

export default function Lesson() {
  return (
    <>
      <p>
        Generic code constantly needs to ask questions about types: <em>is this an integer? does it have a{' '}
        <code>size()</code>? can I hash it?</em> — and then choose a different implementation or reject the type with a
        clear error. C++ has evolved three generations of tools for this: <strong>type traits + SFINAE</strong>,{' '}
        <strong>if constexpr</strong>, and <strong>concepts</strong>.
      </p>

      <h2>Type traits: functions from types to values</h2>
      <p>
        A type trait is a class template whose specialisations encode a fact about a type. The standard library ships
        dozens in <code>&lt;type_traits&gt;</code>.
      </p>
      <Code>{`
        static_assert(std::is_integral_v<long>);
        static_assert(!std::is_integral_v<double>);
        static_assert(std::is_same_v<std::remove_cvref_t<const int&>, int>);
        static_assert(std::is_nothrow_move_constructible_v<std::string>);
        static_assert(std::is_trivially_copyable_v<std::array<double, 4>>);   // OK to memcpy

        // How a trait is implemented: primary template + specialisations
        template <class T> struct is_void       : std::false_type {};
        template <>        struct is_void<void> : std::true_type  {};
        template <class T> inline constexpr bool is_void_v = is_void<T>::value;
      `}</Code>

      <h2>SFINAE: Substitution Failure Is Not An Error</h2>
      <p>
        When the compiler considers a function template for overload resolution, it substitutes the deduced arguments
        into the <em>signature</em>. If that substitution produces an invalid type or expression, the template is
        silently removed from the candidate set rather than causing an error.
        <Help title="Exactly what counts as a substitution failure">
          <p>
            Only errors in the <strong>immediate context</strong> of the declaration — the function type, template
            parameter types, default template arguments, and expressions in <code>decltype</code>/
            <code>noexcept</code> in the signature — are substitution failures.
          </p>
          <p>
            Errors that occur while instantiating something else (for example, inside the body of a class template that
            the signature mentions, or inside the function body) are <strong>hard errors</strong>. That’s why SFINAE
            checks are always written as type expressions in the signature, never as code in the body.
          </p>
          <p>
            <code>std::enable_if&lt;Cond, T&gt;</code> works because its specialisation for <code>false</code> simply
            has no <code>type</code> member: referring to <code>enable_if&lt;false&gt;::type</code> is a substitution
            failure.
          </p>
        </Help>
      </p>
      <Code>{`
        template <bool B, class T = void> struct enable_if {};
        template <class T> struct enable_if<true, T> { using type = T; };   // only 'true' has ::type

        // Overload 1: integers
        template <class T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
        std::string describe(T x) { return "integer " + std::to_string(x); }

        // Overload 2: floating point
        template <class T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
        std::string describe(T x) { return "float " + std::to_string(x); }

        // Expression SFINAE: only viable if t.size() is a valid expression
        template <class T>
        auto count(const T& t) -> decltype(t.size()) { return t.size(); }
      `}</Code>
      <p>
        It works, but it is hard to read, produces famously awful error messages, and is easy to get subtly wrong.
      </p>

      <h2>if constexpr: branch at compile time</h2>
      <p>
        C++17’s <code>if constexpr</code> evaluates its condition at compile time and <strong>discards</strong> the
        other branch — which then isn’t instantiated, so it may contain code that wouldn’t compile for this{' '}
        <code>T</code>. Often this replaces a whole family of SFINAE overloads with one function:
      </p>
      <Code>{`
        template <class T>
        std::string to_text(const T& x) {
          if constexpr (std::is_arithmetic_v<T>)
            return std::to_string(x);
          else if constexpr (std::is_convertible_v<T, std::string_view>)
            return std::string(x);
          else if constexpr (requires { x.to_string(); })    // C++20 requires-expression
            return x.to_string();
          else
            static_assert(sizeof(T) == 0, "to_text: unsupported type");   // fires only if instantiated
        }
      `}</Code>

      <h2>Concepts: named requirements (C++20)</h2>
      <p>
        A <strong>concept</strong> is a named, compile-time predicate on types. Constraining a template with a concept
        expresses intent directly, participates in overload resolution, and produces readable errors.
      </p>
      <Code>{`
        template <class T>
        concept Numeric = std::integral<T> || std::floating_point<T>;

        template <class T>
        concept Hashable = requires(const T& a) {
          { std::hash<T>{}(a) } -> std::convertible_to<std::size_t>;
        };

        template <class B>
        concept OrderBook = requires(B book, double px, int qty) {
          typename B::level_type;                     // nested type must exist
          { book.best_bid() } -> std::same_as<double>;
          book.add(px, qty);                          // expression must compile
          requires std::is_nothrow_move_constructible_v<B>;   // nested requirement
        };

        // Four equivalent ways to constrain:
        template <Numeric T> T twice(T x) { return 2 * x; }
        template <class T> requires Numeric<T> T twice2(T x) { return 2 * x; }
        template <class T> T twice3(T x) requires Numeric<T> { return 2 * x; }
        auto twice4(Numeric auto x) { return 2 * x; }          // abbreviated function template
      `}</Code>
      <p>Compare the error messages for <code>twice(std::string{"{}"})</code>:</p>
      <Code lang="text" title="compiler output (abridged)">{`
        error: no matching function for call to 'twice(std::string)'
        note: candidate: 'template<class T>  requires  Numeric<T> T twice(T)'
        note:   constraints not satisfied
        note:   the expression 'integral<T>' evaluated to 'false'
        note:   the expression 'floating_point<T>' evaluated to 'false'
      `}</Code>

      <h3>Subsumption: the most constrained overload wins</h3>
      <p>
        When two constrained overloads are viable, the compiler picks the one whose constraints <strong>subsume</strong>{' '}
        the other’s — but only if both are expressed through the same named concepts.
        <Help title="How subsumption works (and why concepts must be named)">
          <p>
            The compiler normalises each constraint into a conjunction/disjunction of <em>atomic constraints</em> and
            checks logical implication. Overload A is more constrained than B if A’s constraints imply B’s.
          </p>
          <pre>
            <code>{`template <std::forward_iterator I>       void advance(I& it, int n); // #1
template <std::random_access_iterator I> void advance(I& it, int n); // #2
// random_access_iterator<I> is defined as forward…&& more, so #2 subsumes #1
// → vector iterators pick #2, list iterators pick #1.`}</code>
          </pre>
          <p>
            Atomic constraints are compared by <strong>identity of the expression in the source</strong>. Two identical-
            looking <code>requires std::is_integral_v&lt;T&gt;</code> clauses written in two places are{' '}
            <em>different</em> atoms, so neither subsumes the other → ambiguity. Wrapping the condition in a named
            concept and reusing it fixes this.
          </p>
        </Help>
      </p>
      <Code>{`
        template <std::ranges::range R>              void process(R&& r);   // generic
        template <std::ranges::random_access_range R> void process(R&& r);   // chosen for vector, deque, span…
      `}</Code>

      <Callout kind="tip" title="Which tool when?">
        <ul style={{ margin: 0 }}>
          <li>
            <strong>Concepts</strong> to state requirements on a template’s interface and select overloads.
          </li>
          <li>
            <strong>if constexpr</strong> for small differences inside one implementation.
          </li>
          <li>
            <strong>SFINAE</strong> only for pre-C++20 code bases — you’ll still read lots of it.
          </li>
        </ul>
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What does SFINAE do when substituting a template argument into a function signature produces an invalid type?',
    options: ['Emits a compile error', 'Removes that template from the overload set and keeps looking', 'Picks a default implementation', 'Instantiates the body anyway'],
    answer: 1,
    explain: 'Substitution failure in the immediate context isn’t an error — the candidate is simply discarded.',
  },
  {
    type: 'mcq',
    prompt: 'Why does this work for `T = int` even though `int` has no `.size()`?',
    code: `template <class T>\nauto len(const T& x) {\n  if constexpr (std::is_arithmetic_v<T>) return 1;\n  else return x.size();\n}`,
    options: [
      'Because `x.size()` returns 0 for int',
      'The discarded branch of `if constexpr` is not instantiated',
      'It doesn’t compile',
      'SFINAE removes the else branch at runtime',
    ],
    answer: 1,
    explain: 'In a template, the non-taken `if constexpr` branch is discarded and never instantiated for that T.',
  },
  {
    type: 'mcq',
    prompt: 'Which requires-expression checks that `t.price()` is valid **and** returns something convertible to `double`?',
    options: [
      '`requires(T t) { t.price(); }`',
      '`requires(T t) { { t.price() } -> std::convertible_to<double>; }`',
      '`requires(T t) { std::is_same_v<decltype(t.price()), double>; }`',
      '`requires(T t) { double = t.price(); }`',
    ],
    answer: 1,
    explain: 'A compound requirement `{ expr } -> concept<…>;` checks validity and constrains the result type. Option 3 only checks that the expression `is_same_v<…>` compiles, not that it is true!',
  },
  {
    type: 'mcq',
    prompt: '`advance` is overloaded for `std::bidirectional_iterator` and `std::random_access_iterator`. Which is called for a `std::vector<int>::iterator`?',
    options: ['bidirectional', 'random_access, because its constraints subsume the other’s', 'Ambiguous call', 'Whichever is declared first'],
    answer: 1,
    explain: 'random_access_iterator is defined in terms of bidirectional_iterator plus more, so it is more constrained.',
  },
  {
    type: 'code',
    prompt: 'Define a concept `PriceSource` and a constrained function using it.',
    lang: 'cpp',
    lines: [
      'template <class S>',
      {
        options: ['concept PriceSource = requires(S& s, std::string_view sym) {', 'concept PriceSource = requires {', 'concept PriceSource(S& s) = requires {'],
        answer: 0,
        explain: 'A requires-expression may introduce local parameters to use in the requirements.',
      },
      {
        options: ['  { s.price(sym) } -> std::convertible_to<double>;', '  s.price(sym) -> double;', '  double s.price(sym);'],
        answer: 0,
        explain: 'Compound requirement syntax: braces around the expression, arrow, then a type-constraint.',
      },
      '};',
      '',
      {
        options: ['double mid(PriceSource auto& src, std::string_view sym) {', 'double mid(auto PriceSource& src, std::string_view sym) {', 'double mid(PriceSource& src, std::string_view sym) {'],
        answer: 0,
        explain: 'Abbreviated template syntax: `Concept auto` declares a constrained template parameter. A concept is not a type, so `PriceSource&` alone is invalid.',
      },
      '  return src.price(sym);',
      '}',
    ],
    explain: 'Any type with a suitable `price` member now works, and others are rejected with a readable diagnostic.',
  },
];
