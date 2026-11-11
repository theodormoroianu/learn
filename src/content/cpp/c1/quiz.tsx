import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A function throws after `auto p = new Widget;` and before `delete p;`. What is the cleanest fix?',
    options: [
      'Wrap the body in try/catch and delete in the catch block',
      'Use `auto p = std::make_unique<Widget>();` so the destructor frees it during unwinding',
      'Call `delete p` in a global exception handler',
      'Make Widget’s destructor noexcept',
    ],
    answer: 1,
    explain: 'RAII: an owning object on the stack is destroyed during stack unwinding. No manual cleanup paths needed.',
  },
  {
    type: 'mcq',
    prompt: 'A class declares only a destructor `~T() = default;`. What happens to its implicit move operations?',
    options: ['They are generated as usual', 'They are not declared, so moves fall back to copies', 'They are deleted, so `std::move(t)` fails to compile', 'Only move assignment is generated'],
    answer: 1,
    explain: 'A user-declared destructor suppresses the implicit move operations. Rvalues then bind to the copy constructor — correct but potentially slow.',
  },
  {
    type: 'mcq',
    prompt: 'Which expression is an **xvalue**?',
    options: ['`x`', '`42`', '`std::move(x)`', '`x + 1`'],
    answer: 2,
    explain: '`std::move(x)` yields an rvalue reference to an object with identity: an expiring value. `42` and `x + 1` are prvalues, `x` is an lvalue.',
  },
  {
    type: 'mcq',
    prompt: 'How many copies of the string are made by `Person p(std::string("Ada"));` if the constructor is `Person(std::string n) : name_(std::move(n)) {}`?',
    options: ['0', '1', '2', '3'],
    answer: 0,
    explain: 'The prvalue initialises the parameter directly (guaranteed elision), then it is moved into the member. Zero copies.',
  },
  {
    type: 'mcq',
    prompt: 'You store `[&](){ use(config); }` in a `std::function` member and call it after the current function returned. What is the risk?',
    options: ['None, references are reference-counted', 'Dangling reference: `config` may have been destroyed', 'The lambda is copied every call', 'Deadlock'],
    answer: 1,
    explain: 'Reference captures don’t extend lifetimes. Capture by value (or move ownership in) for anything that escapes.',
  },
  {
    type: 'mcq',
    prompt: 'Why should a move constructor be marked `noexcept`?',
    options: [
      'It is required by the language',
      'So containers like `std::vector` can use it during reallocation without losing the strong exception guarantee',
      'It makes the move faster by skipping checks',
      'It prevents the compiler from generating a copy constructor',
    ],
    answer: 1,
    explain: '`std::move_if_noexcept` makes vector copy elements unless the move is noexcept (or copying is impossible).',
  },
  {
    type: 'mcq',
    prompt: 'Select every type that is a **non-owning** view.',
    options: ['`std::string_view`', '`std::span<int>`', '`std::optional<int>`', '`std::unique_ptr<int>`', '`std::vector<int>`'],
    answer: [0, 1],
    explain: '`string_view` and `span` are pointer+length pairs into memory owned elsewhere. The others own their contents.',
  },
  {
    type: 'code',
    prompt: 'Write a scope guard: an RAII object that runs a callable when it goes out of scope (unless dismissed). It should be move-only.',
    lang: 'cpp',
    lines: [
      'template <class F>',
      'class ScopeGuard {',
      '  F f_;',
      '  bool active_ = true;',
      'public:',
      {
        options: ['  explicit ScopeGuard(F f) : f_(std::move(f)) {}', '  explicit ScopeGuard(F& f) : f_(f) {}', '  ScopeGuard() = default;'],
        answer: 0,
        explain: 'Take the callable by value and move it in — a sink parameter.',
      },
      {
        options: ['  ~ScopeGuard() { f_(); }', '  ~ScopeGuard() { if (active_) f_(); }', '  ~ScopeGuard() noexcept(false) { if (active_) f_(); }'],
        answer: 1,
        explain: 'Run only if not dismissed. Destructors should not throw, so keep the default `noexcept`.',
      },
      {
        options: [
          '  ScopeGuard(ScopeGuard&& o) noexcept : f_(std::move(o.f_)), active_(std::exchange(o.active_, false)) {}',
          '  ScopeGuard(ScopeGuard&& o) noexcept : f_(std::move(o.f_)), active_(o.active_) {}',
          '  ScopeGuard(const ScopeGuard& o) : f_(o.f_), active_(o.active_) {}',
        ],
        answer: 0,
        explain: 'Deactivate the source, or the action would run twice (once per guard).',
      },
      '  ScopeGuard(const ScopeGuard&) = delete;',
      '  ScopeGuard& operator=(const ScopeGuard&) = delete;',
      {
        options: ['  void dismiss() noexcept { active_ = false; }', '  void dismiss() { f_(); }', '  void dismiss() { delete this; }'],
        answer: 0,
        explain: 'Dismissing just disarms the guard (e.g. after a transaction commits successfully).',
      },
      '};',
    ],
    explain: 'This is exactly how `std::experimental::scope_exit` and many codebases’ `SCOPE_EXIT` macros work.',
  },
  {
    type: 'code',
    prompt: 'Complete a copy-and-swap assignment operator for a resource-owning `Matrix`. It must give the strong exception guarantee and handle self-assignment.',
    lang: 'cpp',
    lines: [
      'class Matrix {',
      '  std::size_t n_ = 0;',
      '  double* d_ = nullptr;',
      'public:',
      '  Matrix(const Matrix& o);                 // allocates and copies (may throw)',
      '  friend void swap(Matrix& a, Matrix& b) noexcept {',
      {
        options: ['    std::swap(a, b);', '    std::swap(a.n_, b.n_);\n    std::swap(a.d_, b.d_);', '    a = b;'],
        answer: 1,
        explain: 'Swap members one by one. `std::swap(a, b)` would call `Matrix`’s own assignment → infinite recursion.',
      },
      '  }',
      {
        options: ['  Matrix& operator=(Matrix o) noexcept {', '  Matrix& operator=(Matrix& o) {', '  Matrix& operator=(const Matrix& o) noexcept {'],
        answer: 0,
        explain: 'Taking the parameter **by value** does the copy (or move!) before we touch `*this`. If the copy throws, `*this` is untouched.',
      },
      {
        options: ['    swap(*this, o);', '    *this = o;', '    delete[] d_;\n    swap(*this, o);'],
        answer: 0,
        explain: 'Swap our state with the fresh copy. Deleting first would break the strong guarantee and leak nothing useful.',
      },
      '    return *this;',
      {
        options: ['  }                                         // o (our old state) is destroyed here', '    delete[] o.d_;\n  }', '    o.d_ = nullptr;\n  }'],
        answer: 0,
        explain: 'The parameter now holds our **old** state and its destructor frees it automatically.',
      },
      '};',
    ],
    explain: 'Copy-and-swap is self-assignment-safe and exception-safe, and the by-value parameter makes it serve as both copy and move assignment.',
  },
];

export default quiz;
