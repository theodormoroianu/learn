import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: '`template <class T> void f(const T& x);` called as `f(42)`. What are T and the parameter type?',
    options: ['T = int, param = const int&', 'T = const int, param = const int&', 'T = int&&, param = int&&', 'Doesn’t compile: 42 is an rvalue'],
    answer: 0,
    explain: 'const lvalue references bind to rvalues; T is deduced as the plain type.',
  },
  {
    type: 'mcq',
    prompt: 'Why is `std::forward<T>(x)` written with an explicit `<T>`?',
    options: [
      'For readability only',
      'Its parameter is `remove_reference_t<T>&`, a non-deduced context, so T must be supplied — only the caller’s T remembers the original value category',
      'Because forward is a class template',
      'To force a copy',
    ],
    answer: 1,
    explain: 'If forward deduced T from x, it would always see an lvalue (x has a name).',
  },
  {
    type: 'mcq',
    prompt: 'Which statements about concepts are true?',
    options: [
      'A concept is a compile-time boolean predicate on template arguments',
      'Constraints participate in overload resolution',
      'Concepts add a vtable to constrained types',
      'A more constrained overload is preferred when its constraints subsume another’s',
    ],
    answer: [0, 1, 3],
    explain: 'Concepts are purely compile-time; they generate no runtime machinery.',
  },
  {
    type: 'mcq',
    prompt: 'What does `(xs + ... + 0)` evaluate to for an empty pack?',
    options: ['Compile error', '0', 'Undefined', 'void()'],
    answer: 1,
    explain: 'Binary folds have an initial value, so the empty case is just `0`.',
  },
  {
    type: 'mcq',
    prompt: 'Which is NOT a substitution failure (i.e. is a hard error)?',
    options: [
      '`typename T::value_type` in the return type when T has no value_type',
      '`decltype(t.size())` in the return type when T has no size()',
      'Calling `t.size()` inside the function body when T has no size()',
      '`std::enable_if_t<false>` as a default template argument',
    ],
    answer: 2,
    explain: 'The body is not part of the immediate context of substitution; errors there are hard errors.',
  },
  {
    type: 'mcq',
    prompt: 'What does this print?',
    code: `template <class T> void f(T&&)  { std::cout << "fwd "; }\nvoid f(const std::string&)     { std::cout << "cref "; }\n\nstd::string s;\nf(s);`,
    options: ['`cref`', '`fwd`', 'Ambiguous', 'Doesn’t compile'],
    answer: 1,
    explain: 'For a non-const lvalue, the template deduces `T = std::string&` and binds exactly, which beats `const std::string&` (requires adding const). This is why overloading on forwarding references is a trap.',
  },
  {
    type: 'code',
    prompt: 'Implement a compile-time `index_of<T, Ts...>` that gives the position of T in the pack (C++17, fold-based).',
    lang: 'cpp',
    lines: [
      'template <class T, class... Ts>',
      'constexpr std::size_t index_of() {',
      '  std::size_t i = 0;',
      {
        options: [
          '  bool found = ((std::is_same_v<T, Ts> || (++i, false)) || ...);',
          '  bool found = (std::is_same_v<T, Ts> && ...);',
          '  for (auto t : Ts...) if (t == T) break; else ++i;',
        ],
        answer: 0,
        explain: 'An `||` fold short-circuits at the first match; each non-matching element increments `i`. Packs can’t be iterated with a for-loop.',
      },
      {
        options: ['  return found ? i : sizeof...(Ts);', '  return i - 1;', '  return found;'],
        answer: 0,
        explain: 'Return the index if found, otherwise one past the end (a common “not found” sentinel).',
      },
      '}',
      'static_assert(index_of<double, int, double, char>() == 1);',
    ],
    explain: 'A short-circuiting fold over `||` is a neat way to “loop until” over a pack in constexpr code.',
  },
  {
    type: 'code',
    prompt: 'Write a constrained `average` that accepts any range whose elements are arithmetic, and returns a double.',
    lang: 'cpp',
    lines: [
      'template <class R>',
      {
        options: [
          '  requires std::ranges::input_range<R> && std::is_arithmetic_v<std::ranges::range_value_t<R>>',
          '  requires std::is_arithmetic_v<R>',
          '  requires std::ranges::input_range<R> || std::is_arithmetic_v<R>',
        ],
        answer: 0,
        explain: 'Both conditions must hold: R is a range, and its value type is arithmetic.',
      },
      'double average(R&& r) {',
      '  double sum = 0;',
      '  std::size_t n = 0;',
      {
        options: ['  for (auto&& x : r) { sum += x; ++n; }', '  for (int i = 0; i < r.size(); ++i) sum += r[i];', '  sum = std::accumulate(r);'],
        answer: 0,
        explain: 'input_range only guarantees single-pass iteration — not size() or operator[]. Range-for works on every range.',
      },
      '  return n ? sum / n : 0.0;',
      '}',
    ],
    explain: 'Constrain on exactly what you use: iteration and arithmetic values. Now `average(std::list<int>{})` works and `average(std::vector<std::string>{})` is rejected clearly.',
  },
];

export default quiz;
