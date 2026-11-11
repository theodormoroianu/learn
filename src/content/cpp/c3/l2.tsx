import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { SharedPtrWidget } from '../../../widgets/cpp/SharedPtrWidget';

export default function Lesson() {
  return (
    <>
      <p>
        Sometimes ownership is genuinely shared: a market-data snapshot read by several strategies, a node referenced
        by several graphs, a callback target used by asynchronous tasks. <code>std::shared_ptr</code> keeps an object
        alive as long as <em>any</em> owner exists, using <strong>reference counting</strong>.
      </p>

      <h2>Two pointers and a control block</h2>
      <p>
        A <code>shared_ptr&lt;T&gt;</code> is two pointers wide (16 bytes): a pointer to the object and a pointer to a
        heap-allocated <strong>control block</strong> containing the reference counts, the deleter and the allocator.
        Play with it:
      </p>
      <SharedPtrWidget />

      <h2>Build your own (simplified)</h2>
      <p>Here is the core of a shared pointer, without weak_ptr support, custom deleters or the aliasing constructor:</p>
      <Code title="mini_shared_ptr.hpp" hl={[3, 4, 14, 15, 22, 23, 24, 25, 26]}>{`
        template <class T>
        class shared_ptr {
          T* ptr_ = nullptr;
          struct Ctrl { std::atomic<long> strong{1}; }* ctrl_ = nullptr;

          void release() noexcept {
            if (ctrl_ && ctrl_->strong.fetch_sub(1, std::memory_order_acq_rel) == 1) {
              delete ptr_;       // last owner: destroy the object
              delete ctrl_;      // (with weak_ptr support this would wait for weak == 0)
            }
          }
        public:
          explicit shared_ptr(T* p) : ptr_(p), ctrl_(new Ctrl) {}   // (real code deletes p if new Ctrl throws)
          shared_ptr(const shared_ptr& o) noexcept : ptr_(o.ptr_), ctrl_(o.ctrl_) {
            if (ctrl_) ctrl_->strong.fetch_add(1, std::memory_order_relaxed);
          }
          shared_ptr(shared_ptr&& o) noexcept
            : ptr_(std::exchange(o.ptr_, nullptr)), ctrl_(std::exchange(o.ctrl_, nullptr)) {}  // no count change!
          ~shared_ptr() { release(); }

          shared_ptr& operator=(shared_ptr o) noexcept {   // copy-and-swap handles both copy & move
            std::swap(ptr_, o.ptr_);
            std::swap(ctrl_, o.ctrl_);
            return *this;                                  // o releases our old state
          }

          long use_count() const noexcept { return ctrl_ ? ctrl_->strong.load(std::memory_order_relaxed) : 0; }
          T* get() const noexcept { return ptr_; }
          T& operator*() const noexcept { return *ptr_; }
          T* operator->() const noexcept { return ptr_; }
        };
      `}</Code>

      <h3>Why those memory orders?</h3>
      <p>
        Incrementing can be <code>relaxed</code>: you already hold a reference, so the object can’t disappear, and the
        increment doesn’t need to publish anything. Decrementing must be <code>acq_rel</code> (or{' '}
        <code>release</code> followed by an <code>acquire</code> fence on the last decrement).
        <Help title="The memory-ordering argument for reference counts">
          <p>
            Suppose thread A writes to the object and then drops its <code>shared_ptr</code>; thread B drops the last
            reference and runs the destructor. The destructor must see A’s writes — otherwise it may destroy a
            half-updated object.
          </p>
          <ul>
            <li>
              The <strong>release</strong> half of A’s decrement makes all of A’s prior writes visible to whoever{' '}
              <em>acquires</em> that counter value later.
            </li>
            <li>
              The <strong>acquire</strong> half of B’s final decrement (the one that observes 1 → 0) synchronises with
              every earlier release-decrement, so B sees all writes made by every previous owner before deleting.
            </li>
          </ul>
          <p>
            Increments need no ordering because they never cause destruction and the incrementing thread already has
            a valid reference keeping the object alive.
          </p>
          <p>
            libstdc++ additionally avoids atomics entirely when the program is not linked with pthreads (it checks{' '}
            <code>__gthread_active_p()</code>), so single-threaded programs don’t pay for them.
          </p>
        </Help>
      </p>
      <Callout kind="tip" title="Moves are free, copies are not">
        Copying a <code>shared_ptr</code> is an atomic read-modify-write on a shared cache line — easily 20–100 cycles,
        far worse under contention. Moving changes no counts. Pass <code>const shared_ptr&lt;T&gt;&amp;</code> or a
        plain <code>T&amp;</code> when you don’t need to share ownership.
      </Callout>

      <h2>make_shared: one allocation instead of two</h2>
      <p>
        <code>std::shared_ptr&lt;T&gt;(new T)</code> performs two allocations: the object, then the control block.{' '}
        <code>std::make_shared&lt;T&gt;()</code> performs one, placing the object <em>inside</em> the control block
        (libstdc++ calls this <code>_Sp_counted_ptr_inplace</code>).
      </p>
      <ul>
        <li>Faster creation, less memory overhead, and the counts and object share cache lines.</li>
        <li>
          Downside: the memory of a large object is held until the last <code>weak_ptr</code> dies, because it is part
          of the control block allocation.
        </li>
        <li>
          Can’t specify a custom deleter (use <code>allocate_shared</code> for a custom allocator).
        </li>
      </ul>

      <h2>The control block is type-erased</h2>
      <p>
        <code>shared_ptr&lt;Base&gt; p = std::make_shared&lt;Derived&gt;();</code> deletes a <code>Derived</code>{' '}
        correctly <em>even if <code>Base</code> has no virtual destructor</em>. The control block was created for{' '}
        <code>Derived</code> and stores a type-erased “dispose” function that knows the real type.
        <Help title="How the control block remembers the real type">
          <p>
            libstdc++’s control block is a class hierarchy: an abstract <code>_Sp_counted_base</code> with the two
            atomic counts and virtual functions <code>_M_dispose()</code> (destroy the object) and{' '}
            <code>_M_destroy()</code> (free the control block). Concrete subclasses are templates over the real pointer
            type and deleter:
          </p>
          <ul>
            <li>
              <code>_Sp_counted_ptr&lt;Derived*&gt;</code> — for <code>shared_ptr(new Derived)</code>, calls{' '}
              <code>delete static_cast&lt;Derived*&gt;(p)</code>.
            </li>
            <li>
              <code>_Sp_counted_deleter&lt;Ptr, Deleter, Alloc&gt;</code> — custom deleters.
            </li>
            <li>
              <code>_Sp_counted_ptr_inplace&lt;T, Alloc&gt;</code> — <code>make_shared</code>, object stored inline.
            </li>
          </ul>
          <p>
            This is <strong>type erasure</strong> (covered in chapter 5): <code>shared_ptr&lt;Base&gt;</code> doesn’t
            know the derived type, but its control block does. It is also why <code>shared_ptr&lt;void&gt;</code> can
            still destroy objects correctly.
          </p>
        </Help>
      </p>

      <h2>The aliasing constructor</h2>
      <p>
        Because the stored pointer and the control block are separate, a <code>shared_ptr</code> can point at one thing
        while owning another:
      </p>
      <Code>{`
        struct Book { std::vector<Level> bids, asks; };
        auto book = std::make_shared<Book>();

        // shares ownership of the whole Book, but points at its member
        std::shared_ptr<std::vector<Level>> bids(book, &book->bids);
        book.reset();            // Book stays alive: 'bids' still owns it
      `}</Code>
      <p>
        <code>std::static_pointer_cast</code> and <code>dynamic_pointer_cast</code> are built on the aliasing
        constructor too.
      </p>

      <h2>Pitfall: two control blocks</h2>
      <Code hl={[3]}>{`
        Widget* raw = new Widget;
        std::shared_ptr<Widget> a(raw);
        std::shared_ptr<Widget> b(raw);   // second, independent control block → double delete!
      `}</Code>
      <p>
        Each construction from a raw pointer creates a new control block. Always create the first owner with{' '}
        <code>make_shared</code>, then copy the <code>shared_ptr</code> — never re-wrap the raw pointer. (Next lesson:
        how an object can safely get a <code>shared_ptr</code> to itself.)
      </p>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What does a `std::shared_ptr<T>` object itself contain (typical implementation)?',
    options: ['Only a pointer to T', 'A pointer to T and a pointer to the control block', 'A pointer to T and the reference count', 'A pointer to the control block only'],
    answer: 1,
    explain: 'Two pointers: the stored pointer (what `get()` returns) and the control-block pointer. The counts live in the control block.',
  },
  {
    type: 'mcq',
    prompt: 'How many heap allocations does `std::make_shared<Widget>()` perform?',
    options: ['0', '1', '2', '3'],
    answer: 1,
    explain: 'Object and control block share a single allocation. `shared_ptr<Widget>(new Widget)` performs two.',
  },
  {
    type: 'mcq',
    prompt: 'You create the only `shared_ptr` with `make_shared<Huge>()` and a `weak_ptr` to it, then reset the `shared_ptr`. What happens?',
    options: [
      'Huge’s destructor runs and all memory is freed',
      'Huge’s destructor runs, but the combined block (including Huge’s bytes) stays allocated until the weak_ptr is gone',
      'Nothing happens until the weak_ptr is gone',
      'The weak_ptr becomes a shared_ptr',
    ],
    answer: 1,
    explain: 'Destruction happens at strong == 0; deallocation of the combined block happens at weak == 0.',
  },
  {
    type: 'mcq',
    prompt: 'Why can reference-count increments use `memory_order_relaxed`?',
    options: [
      'Because increments are never concurrent',
      'Because the incrementing thread already holds a reference, so the object can’t be destroyed, and nothing needs to be published',
      'Because x86 is strongly ordered anyway',
      'They can’t — they need seq_cst',
    ],
    answer: 1,
    explain: 'Only the decrement that may trigger destruction needs acquire/release ordering.',
  },
  {
    type: 'mcq',
    prompt: 'What is wrong with constructing two `shared_ptr`s from the same raw pointer?',
    options: ['Nothing, they share the count', 'Each creates its own control block; both will delete the object', 'It is a compile error', 'It leaks the object'],
    answer: 1,
    explain: 'Counts are in the control block. Two blocks means two independent counts reaching zero → double delete.',
  },
  {
    type: 'code',
    prompt: 'Implement the copy constructor and destructor of a minimal `shared_ptr` with members `T* ptr_` and `Ctrl* ctrl_` (`Ctrl` has `std::atomic<long> strong`).',
    lang: 'cpp',
    lines: [
      'shared_ptr(const shared_ptr& o) noexcept : ptr_(o.ptr_), ctrl_(o.ctrl_) {',
      {
        options: [
          '  if (ctrl_) ctrl_->strong.fetch_add(1, std::memory_order_relaxed);',
          '  if (ctrl_) ++ctrl_->strong; ptr_ = new T(*o.ptr_);',
          '  ctrl_ = new Ctrl;',
        ],
        answer: 0,
        explain: 'Sharing means: same object, same control block, one more owner. No new allocation, no copy of T.',
      },
      '}',
      '~shared_ptr() {',
      {
        options: [
          '  if (ctrl_ && ctrl_->strong.fetch_sub(1, std::memory_order_acq_rel) == 1) {',
          '  if (ctrl_ && --ctrl_->strong.load() == 0) {',
          '  if (ctrl_->strong == 0) {',
        ],
        answer: 0,
        explain: '`fetch_sub` returns the **previous** value atomically; if it was 1, we were the last owner. Separate load-then-decrement is a race.',
      },
      '    delete ptr_;',
      '    delete ctrl_;',
      '  }',
      '}',
    ],
    explain: 'Copy = atomic increment; destroy = atomic decrement, and the thread that takes the count to zero cleans up.',
  },
];
