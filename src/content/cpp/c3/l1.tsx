import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';

export default function Lesson() {
  return (
    <>
      <p>
        A raw pointer <code>T*</code> tells you nothing about ownership: should you delete it? Will someone else? Smart
        pointers encode ownership in the <strong>type</strong>. The simplest — and the one you should reach for first
        — is <code>std::unique_ptr</code>: exactly one owner, zero overhead.
      </p>

      <h2>What unique_ptr guarantees</h2>
      <ul>
        <li>It owns the pointee and deletes it in its destructor (RAII).</li>
        <li>It is <strong>move-only</strong>: copying is deleted, moving transfers ownership and nulls the source.</li>
        <li>
          With the default deleter it is exactly the size of a raw pointer, and every operation compiles to the same
          instructions as hand-written code.
        </li>
      </ul>
      <Code>{`
        auto w = std::make_unique<Widget>(42, "name");   // allocate + construct, exception-safe
        w->run();
        std::unique_ptr<Widget> w2 = std::move(w);       // ownership moves; w is now nullptr
        // std::unique_ptr<Widget> w3 = w2;              // error: copy constructor is deleted

        std::vector<std::unique_ptr<Shape>> shapes;      // a container of polymorphic owned objects
        shapes.push_back(std::make_unique<Circle>(1.0));
      `}</Code>

      <h2>Build your own</h2>
      <p>The essence of <code>unique_ptr</code> fits on one screen:</p>
      <Code title="mini_unique_ptr.hpp" hl={[7, 8, 9, 10, 11, 12]}>{`
        template <class T, class D = std::default_delete<T>>
        class unique_ptr {
          T* p_ = nullptr;
          [[no_unique_address]] D del_;   // takes no space when D is empty (C++20)
        public:
          constexpr unique_ptr() noexcept = default;
          explicit unique_ptr(T* p) noexcept : p_(p) {}
          ~unique_ptr() { if (p_) del_(p_); }

          unique_ptr(const unique_ptr&) = delete;
          unique_ptr& operator=(const unique_ptr&) = delete;

          unique_ptr(unique_ptr&& o) noexcept : p_(std::exchange(o.p_, nullptr)), del_(std::move(o.del_)) {}
          unique_ptr& operator=(unique_ptr&& o) noexcept {
            reset(std::exchange(o.p_, nullptr));
            del_ = std::move(o.del_);
            return *this;
          }

          void reset(T* p = nullptr) noexcept {
            T* old = std::exchange(p_, p);     // update first: the deleter may re-enter
            if (old) del_(old);
          }
          T* release() noexcept { return std::exchange(p_, nullptr); }   // give up ownership, don't delete
          T* get() const noexcept { return p_; }
          T& operator*() const { return *p_; }
          T* operator->() const noexcept { return p_; }
          explicit operator bool() const noexcept { return p_ != nullptr; }
        };
      `}</Code>
      <p>
        Note how <code>reset</code> first stores the new pointer and only then deletes the old one. If the old
        object’s destructor somehow accesses this <code>unique_ptr</code>, it sees a consistent state.
      </p>

      <h2>Custom deleters and the empty-base optimisation</h2>
      <p>
        The deleter is part of the type. Any callable works, which makes <code>unique_ptr</code> a general RAII
        wrapper for C APIs:
      </p>
      <Code>{`
        struct FileCloser { void operator()(std::FILE* f) const noexcept { std::fclose(f); } };
        using FilePtr = std::unique_ptr<std::FILE, FileCloser>;

        FilePtr f{std::fopen("data.csv", "r")};
        static_assert(sizeof(FilePtr) == sizeof(std::FILE*));   // empty deleter: no extra space

        auto g = std::unique_ptr<std::FILE, decltype(&std::fclose)>(std::fopen("x", "r"), &std::fclose);
        static_assert(sizeof(g) == 2 * sizeof(void*));          // stores the function pointer too
      `}</Code>
      <p>
        How does an empty deleter take no space when every C++ object must have size ≥ 1?
        <Help title="Empty-base optimisation and [[no_unique_address]]">
          <p>
            Every complete object has a size of at least 1 byte so distinct objects have distinct addresses. A struct
            with a <code>T*</code> member and an empty <code>D</code> member would therefore be 16 bytes (8 + 1, padded
            to the alignment of 8).
          </p>
          <p>
            But a <strong>base class subobject</strong> may have size zero — the <strong>empty-base optimisation
            (EBO)</strong>. Pre-C++20 libraries stored the pointer and deleter in a “compressed pair” that inherits from
            the deleter when it is empty (libstdc++ uses <code>std::tuple&lt;T*, D&gt;</code>, whose implementation does
            exactly that).
          </p>
          <p>
            C++20 added the attribute <code>[[no_unique_address]]</code>, which allows an empty <em>member</em> to
            overlap with other members — the same effect without inheritance tricks. (MSVC needs{' '}
            <code>[[msvc::no_unique_address]]</code>.)
          </p>
          <p>
            Stateless lambdas are empty types too, so <code>unique_ptr&lt;T, decltype(lambda)&gt;</code> is also
            pointer-sized — unlike a function-pointer deleter, which must be stored.
          </p>
        </Help>
      </p>

      <h2>Why make_unique?</h2>
      <p>
        Before C++17, <code>f(std::unique_ptr&lt;A&gt;(new A), g())</code> could leak: the compiler was allowed to
        evaluate <code>new A</code>, then call <code>g()</code> (which throws), before constructing the{' '}
        <code>unique_ptr</code>. C++17 tightened evaluation order, but <code>make_unique</code> is still preferred: it
        never exposes a raw <code>new</code>, and you don’t repeat the type.
      </p>
      <Callout kind="info">
        <code>std::make_unique&lt;T[]&gt;(n)</code> creates an owned array (deleted with <code>delete[]</code>), and
        C++20 <code>make_unique_for_overwrite</code> skips value-initialisation for big buffers you’ll fill anyway.
      </Callout>

      <h2>Passing smart pointers around</h2>
      <table>
        <thead>
          <tr>
            <th>Signature</th>
            <th>Meaning</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <code>void f(Widget&amp;)</code> / <code>const Widget&amp;</code>
            </td>
            <td>Uses the object; doesn’t care about ownership. <strong>The default.</strong></td>
          </tr>
          <tr>
            <td>
              <code>void f(Widget*)</code>
            </td>
            <td>Same, but the object is optional (may be null). Non-owning.</td>
          </tr>
          <tr>
            <td>
              <code>void f(std::unique_ptr&lt;Widget&gt;)</code>
            </td>
            <td>
              <strong>Sink</strong>: takes ownership. Callers must <code>std::move</code>.
            </td>
          </tr>
          <tr>
            <td>
              <code>std::unique_ptr&lt;Widget&gt; make()</code>
            </td>
            <td>Factory: transfers ownership to the caller.</td>
          </tr>
          <tr>
            <td>
              <code>void f(std::unique_ptr&lt;Widget&gt;&amp;)</code>
            </td>
            <td>Might reseat the pointer (rare).</td>
          </tr>
        </tbody>
      </table>

      <h2>The pimpl idiom</h2>
      <p>
        <code>unique_ptr</code> to an incomplete type lets you hide implementation details and cut compile-time
        dependencies — as long as the destructor is defined where the type is complete.
      </p>
      <Code>{`
        // engine.hpp
        class Engine {
        public:
          Engine();
          ~Engine();                        // declared here…
          void step();
        private:
          struct Impl;                      // incomplete type
          std::unique_ptr<Impl> impl_;
        };

        // engine.cpp
        struct Engine::Impl { /* heavy members, third-party headers… */ };
        Engine::Engine() : impl_(std::make_unique<Impl>()) {}
        Engine::~Engine() = default;        // …defined where Impl is complete (default_delete needs sizeof(Impl))
      `}</Code>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What is `sizeof(std::unique_ptr<int>)` on a 64-bit platform?',
    options: ['8', '16', '24', 'Depends on the int'],
    answer: 0,
    explain: 'The default deleter is empty and takes no space, so unique_ptr is exactly a pointer.',
  },
  {
    type: 'mcq',
    prompt: 'What does `p.release()` do?',
    options: [
      'Deletes the object and sets p to null',
      'Returns the raw pointer and sets p to null **without** deleting — the caller now owns it',
      'Decrements a reference count',
      'Releases a lock held by the object',
    ],
    answer: 1,
    explain: 'release() relinquishes ownership. Forgetting to delete the returned pointer leaks. Use `reset()` to delete.',
  },
  {
    type: 'mcq',
    prompt: 'Why is `std::unique_ptr<FILE, decltype(&fclose)>` 16 bytes while `std::unique_ptr<FILE, FileCloser>` (an empty functor) is 8?',
    options: [
      'Function pointers are 16 bytes',
      'A function-pointer deleter has state (the pointer value) that must be stored; an empty functor occupies no space thanks to EBO / [[no_unique_address]]',
      'FileCloser is inlined into FILE',
      'Because fclose is variadic',
    ],
    answer: 1,
    explain: 'Which function to call is a runtime value for the function-pointer version; for the functor it is encoded in the type.',
  },
  {
    type: 'mcq',
    prompt: 'A function should take ownership of a widget. Which signature expresses that best?',
    options: ['`void adopt(Widget* w)`', '`void adopt(std::unique_ptr<Widget> w)`', '`void adopt(const std::unique_ptr<Widget>& w)`', '`void adopt(Widget& w)`'],
    answer: 1,
    explain: 'By-value unique_ptr is a sink: the caller must explicitly `std::move` ownership in.',
  },
  {
    type: 'code',
    prompt: 'Implement `reset` and the move assignment for a minimal unique_ptr with member `T* p_`.',
    lang: 'cpp',
    lines: [
      'void reset(T* p = nullptr) noexcept {',
      {
        options: ['  T* old = std::exchange(p_, p);', '  delete p_;\n  T* old = nullptr;', '  T* old = p;'],
        answer: 0,
        explain: 'Install the new pointer first, keeping the old one aside.',
      },
      {
        options: ['  if (old) delete old;', '  delete p_;', '  if (old != p) p_ = old;'],
        answer: 0,
        explain: 'Then delete the old object. (`delete nullptr` is fine, but the check avoids calling a custom deleter with null.)',
      },
      '}',
      'unique_ptr& operator=(unique_ptr&& o) noexcept {',
      {
        options: ['  reset(o.release());', '  p_ = o.p_;', '  reset(o.p_);'],
        answer: 0,
        explain: '`o.release()` takes the pointer out of `o` (nulling it), and `reset` deletes our old object. Self-move-assignment is also safe: release nulls, reset installs the same pointer.',
      },
      '  return *this;',
      '}',
    ],
    explain: '`p_ = o.p_` would leak our old object and leave two owners; `reset(o.p_)` leaves `o` still owning → double delete.',
  },
];
