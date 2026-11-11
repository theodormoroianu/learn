import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { MoveVisualizer } from '../../../widgets/cpp/MoveVisualizer';

export default function Lesson() {
  return (
    <>
      <p>
        Value semantics are safe, but copying a vector of a million strings just to hand it to someone else is wasteful
        — especially when the original is about to be destroyed anyway. C++11 introduced <strong>move semantics</strong>:
        a way to <em>transfer</em> the guts of an object instead of duplicating them.
      </p>

      <h2>Copy vs. move, physically</h2>
      <p>
        A <code>std::vector</code> object is tiny — essentially three pointers — while its elements live in a separate
        heap buffer. Copying must allocate a new buffer and copy every element. Moving just steals the pointers and
        leaves the source empty. Try both:
      </p>
      <MoveVisualizer />

      <h2>Value categories: lvalues and rvalues</h2>
      <p>
        The compiler decides between copying and moving based on the <strong>value category</strong> of the source
        expression.
        <Help title="Value categories in detail (lvalue, prvalue, xvalue)">
          <p>Every C++ expression has a type and a value category. Since C++11 there are three primary categories:</p>
          <ul>
            <li>
              <strong>lvalue</strong> — has identity and cannot be moved from implicitly: a named variable{' '}
              <code>x</code>, <code>*p</code>, <code>v[0]</code>, a function returning <code>T&amp;</code>. You can take
              its address.
            </li>
            <li>
              <strong>prvalue</strong> (“pure rvalue”) — a temporary with no identity yet: <code>42</code>,{' '}
              <code>a + b</code>, <code>std::string("hi")</code>, a function returning <code>T</code> by value. Since
              C++17 a prvalue is not even an object until it is used to initialise one (that’s guaranteed copy elision).
            </li>
            <li>
              <strong>xvalue</strong> (“eXpiring value”) — has identity but is marked as safe to move from:{' '}
              <code>std::move(x)</code>, a function returning <code>T&amp;&amp;</code>.
            </li>
          </ul>
          <p>
            <strong>glvalue</strong> = lvalue ∪ xvalue (things with identity). <strong>rvalue</strong> = prvalue ∪
            xvalue (things you may move from). An rvalue reference <code>T&amp;&amp;</code> binds only to rvalues.
          </p>
          <p>
            The surprising consequence: a <em>named</em> rvalue reference is an lvalue. Inside{' '}
            <code>void f(std::string&amp;&amp; s)</code>, the expression <code>s</code> is an lvalue — you must write{' '}
            <code>std::move(s)</code> again to move from it.
          </p>
        </Help>{' '}
        In short: an <strong>lvalue</strong> is something with a name and an address that will still be around after
        this expression; an <strong>rvalue</strong> is a temporary, or something explicitly marked as expendable.
      </p>
      <Code>{`
        std::string a = "hello";
        std::string b = a;              // a is an lvalue        → copy
        std::string c = a + " world";   // a + "..." is a prvalue → move (or elided entirely)
        std::string d = std::move(a);   // std::move(a) is an xvalue → move; a is now "valid but unspecified"
      `}</Code>

      <h2>Rvalue references and the move operations</h2>
      <p>
        Overload resolution picks a constructor taking <code>T&amp;&amp;</code> (an <strong>rvalue reference</strong>)
        for rvalues and <code>const T&amp;</code> for lvalues. Here is a simplified string buffer with all five special
        members:
      </p>
      <Code title="buffer.hpp" hl={[12, 13, 14, 15, 22, 23, 24, 25, 26, 27, 28]}>{`
        class Buffer {
        public:
          explicit Buffer(std::size_t n) : size_(n), data_(new char[n]) {}
          ~Buffer() { delete[] data_; }

          Buffer(const Buffer& o)                       // copy: allocate + copy
            : size_(o.size_), data_(new char[o.size_]) {
            std::copy(o.data_, o.data_ + size_, data_);
          }

          // move: steal the pointer, leave the source empty but destructible
          Buffer(Buffer&& o) noexcept
            : size_(std::exchange(o.size_, 0)),
              data_(std::exchange(o.data_, nullptr)) {}

          Buffer& operator=(const Buffer& o) {          // copy-and-swap
            Buffer tmp(o);
            swap(tmp);
            return *this;
          }

          Buffer& operator=(Buffer&& o) noexcept {
            if (this != &o) {
              delete[] data_;
              size_ = std::exchange(o.size_, 0);
              data_ = std::exchange(o.data_, nullptr);
            }
            return *this;
          }

          void swap(Buffer& o) noexcept { std::swap(size_, o.size_); std::swap(data_, o.data_); }

        private:
          std::size_t size_;
          char* data_;
        };
      `}</Code>
      <p>
        <code>std::exchange(x, v)</code> sets <code>x</code> to <code>v</code> and returns the old value — perfect for
        “take it and leave an empty husk”. The moved-from object must remain <strong>destructible and assignable</strong>
        ; the standard library only guarantees “valid but unspecified state” for its own types.
      </p>

      <h2>std::move doesn’t move anything</h2>
      <p>
        <code>std::move</code> is just a cast to <code>T&amp;&amp;</code>. It makes an lvalue look like an xvalue so
        that overload resolution picks the move overload. The actual moving happens in the move constructor or
        assignment.
        <Help title="What std::move actually compiles to">
          <p>The entire implementation is essentially:</p>
          <pre>
            <code>{`template <class T>
constexpr std::remove_reference_t<T>&& move(T&& t) noexcept {
  return static_cast<std::remove_reference_t<T>&&>(t);
}`}</code>
          </pre>
          <p>
            It generates no instructions. If the type has no move constructor (or the object is <code>const</code>),
            the cast result simply binds to <code>const T&amp;</code> and a <em>copy</em> happens — silently.
          </p>
          <p>
            This is why <code>std::move</code> on a <code>const</code> object is a classic bug: a{' '}
            <code>const T&amp;&amp;</code> cannot bind to <code>T&amp;&amp;</code>, so the copy constructor is chosen.
          </p>
        </Help>
      </p>
      <Callout kind="warn" title="Common mistakes">
        <ul style={{ margin: 0 }}>
          <li>
            <code>return std::move(local);</code> — this <em>prevents</em> return-value optimisation. Just write{' '}
            <code>return local;</code>; the compiler moves automatically if it can’t elide.
          </li>
          <li>
            Using an object after moving from it (other than assigning to it or destroying it).
          </li>
          <li>
            <code>std::move</code> on a <code>const</code> object — silently copies.
          </li>
        </ul>
      </Callout>

      <h2>Copy elision and RVO</h2>
      <p>
        Often there is neither a copy nor a move. When a function returns a prvalue, C++17 <em>guarantees</em> the
        object is constructed directly in the caller’s storage (<strong>guaranteed copy elision</strong>). For named
        locals (<strong>NRVO</strong>) elision is allowed but optional; if it doesn’t happen, the return is treated as
        an rvalue and moved.
      </p>
      <Code>{`
        std::vector<int> make() {
          return std::vector<int>(1'000'000);   // prvalue: constructed directly in the caller (C++17 guarantee)
        }
        std::vector<int> make_named() {
          std::vector<int> v(1'000'000);
          v[0] = 42;
          return v;                             // NRVO usually; otherwise an implicit move — never a copy
        }
      `}</Code>

      <h2>Why noexcept on moves matters</h2>
      <p>
        When <code>std::vector</code> grows, it must transfer existing elements to the new buffer. If it moved them and
        a move threw half-way, the original buffer would be partially gutted and the{' '}
        <strong>strong exception guarantee</strong> of <code>push_back</code> would be broken. So vector uses{' '}
        <code>std::move_if_noexcept</code>: it only moves if the move constructor is <code>noexcept</code> (or if the
        type can’t be copied at all); otherwise it copies.
        <Help title="The strong exception guarantee and move_if_noexcept">
          <p>
            <code>push_back</code> promises: if an exception is thrown, the vector is unchanged (the “strong
            guarantee”). During reallocation, the vector constructs elements in a new buffer and only then frees the old
            one.
          </p>
          <ul>
            <li>
              If it <strong>copies</strong>, the old elements are untouched; if a copy throws, it destroys the partial
              new buffer and the old state is intact.
            </li>
            <li>
              If it <strong>moves</strong> and a move throws after some elements were moved, the originals are already
              gutted — and moving them back could throw too. No way to restore.
            </li>
          </ul>
          <p>
            So <code>std::move_if_noexcept(x)</code> returns <code>std::move(x)</code> only when{' '}
            <code>std::is_nothrow_move_constructible_v&lt;T&gt;</code> is true (or the type is not copyable), otherwise
            a <code>const T&amp;</code> that leads to a copy.
          </p>
          <p>
            The practical lesson: forgetting <code>noexcept</code> on a hand-written move constructor can make vector
            growth copy everything — a silent and potentially huge performance loss. Compiler-generated moves are{' '}
            <code>noexcept</code> automatically when all members’ moves are.
          </p>
        </Help>
      </p>
      <Callout kind="tip">
        Mark your move constructor and move assignment <code>noexcept</code>. They usually only swap pointers, so they
        can’t throw anyway.
      </Callout>

      <h2>Sink parameters: pass by value, then move</h2>
      <p>
        When a function stores its argument, take it <strong>by value</strong> and move it into place. Callers with an
        lvalue pay one copy; callers with an rvalue pay only moves.
      </p>
      <Code>{`
        class Person {
        public:
          explicit Person(std::string name) : name_(std::move(name)) {}
        private:
          std::string name_;
        };

        std::string n = "Ada";
        Person p1(n);                 // 1 copy (into the parameter) + 1 move
        Person p2("Grace");           // 0 copies: constructed in the parameter, then moved
        Person p3(std::move(n));      // 2 moves; n is now empty
      `}</Code>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What does `std::move(x)` do at runtime?',
    options: [
      'It moves the contents of x into a temporary',
      'Nothing — it is a cast to an rvalue reference; the move constructor/assignment does the work',
      'It sets x to its default value',
      'It marks x for destruction at the end of the statement',
    ],
    answer: 1,
    explain: '`std::move` is `static_cast<T&&>`. It only changes the value category so that move overloads are selected.',
  },
  {
    type: 'mcq',
    prompt: 'Inside `void f(std::string&& s)`, what is the value category of the expression `s`?',
    options: ['prvalue', 'xvalue', 'lvalue', 'It depends on the caller'],
    answer: 2,
    explain: 'Anything with a name is an lvalue — even if its type is an rvalue reference. Write `std::move(s)` to move from it.',
  },
  {
    type: 'mcq',
    prompt: 'Your type has a move constructor that is **not** `noexcept` and a copy constructor. What does `std::vector<T>` do on reallocation?',
    options: ['Moves the elements anyway', 'Copies the elements, to keep the strong exception guarantee', 'Fails to compile', 'Calls std::terminate'],
    answer: 1,
    explain: 'Vector uses `std::move_if_noexcept`. A throwing move could leave both buffers broken, so it falls back to copying when it can.',
  },
  {
    type: 'mcq',
    prompt: 'Which of these is a pessimisation?',
    code: `std::vector<int> build() {\n  std::vector<int> v(100);\n  return std::move(v);\n}`,
    options: ['Nothing, this is optimal', '`return std::move(v)` prevents NRVO; plain `return v;` is better', 'v should be declared static', 'The function should return `std::vector<int>&&`'],
    answer: 1,
    explain: '`std::move(v)` is no longer the name of a local, so NRVO cannot apply. `return v;` either elides or moves automatically.',
  },
  {
    type: 'mcq',
    prompt: 'What happens here?',
    code: `const std::string s = "big string ...";\nstd::string t = std::move(s);`,
    options: ['s is moved into t and becomes empty', 'A copy is made: `const std::string&&` cannot bind to `std::string&&`', 'Compile error', 'Undefined behaviour'],
    answer: 1,
    explain: 'The move constructor takes `std::string&&` (non-const). A `const std::string&&` only binds to `const std::string&`, so the copy constructor is called.',
  },
  {
    type: 'code',
    prompt: 'Implement the move constructor and move assignment for this owning `IntArray`.',
    lang: 'cpp',
    lines: [
      'class IntArray {',
      '  std::size_t n_;',
      '  int* p_;',
      'public:',
      {
        options: ['  IntArray(IntArray&& o) noexcept', '  IntArray(const IntArray&& o) noexcept', '  IntArray(IntArray& o)'],
        answer: 0,
        explain: 'A move constructor takes a non-const rvalue reference (it must modify the source) and should be `noexcept`.',
      },
      {
        options: [
          '    : n_(o.n_), p_(o.p_) {}',
          '    : n_(std::exchange(o.n_, 0)), p_(std::exchange(o.p_, nullptr)) {}',
          '    : n_(o.n_), p_(new int[o.n_]) {}',
        ],
        answer: 1,
        explain: 'Steal the pointer **and** null out the source; otherwise both destructors would `delete[]` the same buffer.',
      },
      '  IntArray& operator=(IntArray&& o) noexcept {',
      {
        options: ['    if (this != &o) {', '    if (*this != o) {', '    {'],
        answer: 0,
        explain: 'Guard against self-move-assignment by comparing addresses, not values.',
      },
      {
        options: ['      delete p_;', '      delete[] p_;', '      p_ = nullptr;'],
        answer: 1,
        explain: 'Release our current buffer first (with `delete[]` because it was allocated with `new[]`).',
      },
      '      n_ = std::exchange(o.n_, 0);',
      '      p_ = std::exchange(o.p_, nullptr);',
      '    }',
      '    return *this;',
      '  }',
      '  ~IntArray() { delete[] p_; }',
      '};',
    ],
    explain: 'Moves transfer ownership in O(1) and leave the source empty but destructible. `delete[] nullptr` is a no-op, so the moved-from destructor is safe.',
  },
];
