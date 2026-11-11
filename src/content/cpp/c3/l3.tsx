import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { CodeStepper } from '../../../widgets/cpp/CodeStepper';

export default function Lesson() {
  return (
    <>
      <p>
        Reference counting has one famous weakness: <strong>cycles</strong>. If A owns B and B owns A, neither count
        can ever reach zero. <code>std::weak_ptr</code> is the tool for references that should <em>observe</em> an
        object without keeping it alive.
      </p>

      <h2>A cycle that leaks</h2>
      <CodeStepper
        title="Two nodes that own each other"
        code={`
          struct Node {
            std::shared_ptr<Node> other;
            ~Node() { std::puts("~Node"); }
          };

          void f() {
            auto a = std::make_shared<Node>();
            auto b = std::make_shared<Node>();
            a->other = b;
            b->other = a;
          }   // a and b go out of scope...
        `}
        steps={[
          { line: 7, live: [], note: 'enter f()' },
          { line: 8, live: [{ name: 'A', heap: true, detail: 'strong = 1 (a)' }], note: 'make_shared A' },
          { line: 9, live: [{ name: 'A', heap: true, detail: 'strong = 1 (a)' }, { name: 'B', heap: true, detail: 'strong = 1 (b)' }], note: 'make_shared B' },
          { line: 10, live: [{ name: 'A', heap: true, detail: 'strong = 1 (a)' }, { name: 'B', heap: true, detail: 'strong = 2 (b, A.other)' }], note: 'A.other = b → B strong 2' },
          { line: 11, live: [{ name: 'A', heap: true, detail: 'strong = 2 (a, B.other)' }, { name: 'B', heap: true, detail: 'strong = 2 (b, A.other)' }], note: 'B.other = a → A strong 2' },
          { line: 12, live: [{ name: 'A', heap: true, detail: 'strong = 1 (B.other)' }, { name: 'B', heap: true, detail: 'strong = 1 (A.other)' }], note: 'local a, b destroyed → counts drop to 1 — never 0. LEAK: ~Node never prints' },
        ]}
        help={
          <p>
            Each node holds a strong reference to the other. When the locals <code>a</code> and <code>b</code> die,
            each count only drops to 1: the remaining owner is the <em>other node</em>, which is itself unreachable.
            Neither destructor ever runs. Making one of the two links a <code>std::weak_ptr</code> breaks the cycle.
          </p>
        }
      />
      <p>
        The fix: decide which direction is ownership and make the back-reference weak — a child owns nothing of its
        parent; an observer doesn’t own its subject.
      </p>
      <Code>{`
        struct TreeNode {
          std::vector<std::shared_ptr<TreeNode>> children;   // owning, downward
          std::weak_ptr<TreeNode> parent;                    // non-owning, upward
        };
      `}</Code>

      <h2>weak_ptr: lock before use</h2>
      <p>
        A <code>weak_ptr</code> shares the control block (it bumps the weak count) but never the object. To use the
        object, you must <code>lock()</code> it, which atomically produces a <code>shared_ptr</code> — empty if the
        object is already gone.
      </p>
      <Code>{`
        std::weak_ptr<Session> ws = session;

        if (auto s = ws.lock()) {     // strong ref for the duration of this block
          s->send(msg);
        } else {
          // expired: the session was destroyed
        }

        // WRONG: race between the check and the use
        if (!ws.expired()) ws.lock()->send(msg);   // may be expired by the time lock() runs → null deref
      `}</Code>
      <p>
        <code>lock()</code> must never resurrect a dead object, so it can’t just do <code>++strong</code>.
        <Help title="How lock() is implemented: a compare-and-swap loop">
          <p>
            <code>lock()</code> must increment the strong count <em>only if it is non-zero</em>. If it simply
            incremented, it could race with the last owner’s decrement — the destructor would already be running while
            a new shared_ptr points at the object.
          </p>
          <pre>
            <code>{`long n = ctrl->strong.load(std::memory_order_relaxed);
do {
  if (n == 0) return shared_ptr<T>();          // expired
} while (!ctrl->strong.compare_exchange_weak(n, n + 1,
                                             std::memory_order_acq_rel,
                                             std::memory_order_relaxed));
return shared_ptr<T>(ptr, ctrl);               // we now own a strong reference`}</code>
          </pre>
          <p>
            And the control block itself can’t disappear under us during this loop because the{' '}
            <code>weak_ptr</code> we are calling <code>lock()</code> on holds a weak count.
          </p>
        </Help>
      </p>

      <h2>Typical uses of weak_ptr</h2>
      <ul>
        <li>
          <strong>Back-pointers</strong> (child → parent, subscriber → publisher).
        </li>
        <li>
          <strong>Caches</strong>: keep <code>weak_ptr</code>s to expensive objects; reuse them while someone else
          still holds them, rebuild when expired.
        </li>
        <li>
          <strong>Callbacks</strong> that must not extend an object’s life: capture a <code>weak_ptr</code> in the
          lambda and <code>lock()</code> when it fires.
        </li>
      </ul>
      <Code>{`
        void Connection::start_read() {
          socket_.async_read(buf_, [weak = weak_from_this()](error_code ec, size_t n) {
            if (auto self = weak.lock()) self->on_read(ec, n);   // connection gone? silently drop
          });
        }
      `}</Code>

      <h2>enable_shared_from_this</h2>
      <p>
        How does a member function get a <code>shared_ptr</code> to <code>this</code>?{' '}
        <code>std::shared_ptr&lt;T&gt;(this)</code> would create a second control block — a double delete. Instead,
        inherit from <code>std::enable_shared_from_this&lt;T&gt;</code>:
      </p>
      <Code>{`
        class Connection : public std::enable_shared_from_this<Connection> {
        public:
          void start() {
            registry.add(shared_from_this());   // shares the existing control block
          }
        };

        auto c = std::make_shared<Connection>();
        c->start();                 // OK
        Connection stack_conn;
        stack_conn.start();         // throws std::bad_weak_ptr (C++17): no shared_ptr owns it
      `}</Code>
      <p>
        Mechanism: the base class holds a <code>weak_ptr&lt;T&gt;</code> member. When a <code>shared_ptr</code> is
        constructed for an object whose type derives from <code>enable_shared_from_this</code>, the constructor detects
        this at compile time and fills in that weak pointer. <code>shared_from_this()</code> is then just{' '}
        <code>weak_this.lock()</code> (throwing if empty). This is a nice example of the CRTP, which you’ll meet in
        chapter 5.
      </p>
      <Callout kind="warn">
        Don’t call <code>shared_from_this()</code> in the constructor: the owning <code>shared_ptr</code> doesn’t exist
        yet.
      </Callout>

      <h2>Thread-safety guarantees</h2>
      <ul>
        <li>
          The <strong>control block is thread-safe</strong>: different threads may copy and destroy different{' '}
          <code>shared_ptr</code> instances that share ownership, without synchronisation.
        </li>
        <li>
          A single <code>shared_ptr</code> <strong>instance</strong> is not: one thread assigning to <code>p</code>{' '}
          while another copies <code>p</code> is a data race. Use <code>std::atomic&lt;std::shared_ptr&lt;T&gt;&gt;</code>{' '}
          (C++20) for that.
        </li>
        <li>
          The <strong>pointee</strong> has no protection at all: concurrent access to <code>*p</code> needs its own
          synchronisation.
        </li>
      </ul>
      <Code>{`
        std::atomic<std::shared_ptr<const Config>> current;   // RCU-style config publishing

        void reload() { current.store(std::make_shared<const Config>(load())); }
        void handle() { auto cfg = current.load(); use(*cfg); }   // a consistent snapshot, kept alive while used
      `}</Code>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Two objects hold `shared_ptr`s to each other and nothing else references them. What happens?',
    options: ['Both are destroyed at the end of scope', 'They leak: each strong count stays at 1', 'Undefined behaviour', 'The runtime detects the cycle and frees them'],
    answer: 1,
    explain: 'Reference counting can’t detect cycles. Break them with a weak_ptr in one direction.',
  },
  {
    type: 'mcq',
    prompt: 'Why is `if (!w.expired()) w.lock()->f();` wrong in multithreaded code?',
    options: [
      '`expired()` is not thread-safe',
      'The object may expire between the check and `lock()`, which then returns an empty shared_ptr that gets dereferenced',
      '`lock()` throws if expired',
      'It isn’t wrong',
    ],
    answer: 1,
    explain: 'Check-then-act race. Use the result of `lock()` itself: `if (auto s = w.lock()) s->f();`.',
  },
  {
    type: 'mcq',
    prompt: 'What does `enable_shared_from_this<T>` store to make `shared_from_this()` work?',
    options: ['A raw `T*`', 'A `weak_ptr<T>` filled in when the first owning shared_ptr is created', 'A `shared_ptr<T>` to itself', 'A second control block'],
    answer: 1,
    explain: 'A shared_ptr to itself would be a cycle (never freed). A weak_ptr observes the existing control block; `shared_from_this` locks it.',
  },
  {
    type: 'mcq',
    prompt: 'Which of these need extra synchronisation?',
    options: [
      'Thread A copies `p1` while thread B destroys `p2`, where p1 and p2 share ownership',
      'Thread A assigns to `p` while thread B copies the same `p` object',
      'Thread A writes `p->x` while thread B reads `p->x`',
      'Thread A calls `lock()` on a weak_ptr while thread B resets the last shared_ptr',
    ],
    answer: [1, 2],
    explain: 'The control block is synchronised (options 1 and 4 are safe). Concurrent access to one shared_ptr instance, or to the pointee, is not.',
  },
  {
    type: 'code',
    prompt: 'Implement `weak_ptr<T>::lock()` given `T* ptr_` and `Ctrl* ctrl_` with `std::atomic<long> strong`.',
    lang: 'cpp',
    lines: [
      'shared_ptr<T> lock() const noexcept {',
      '  if (!ctrl_) return {};',
      '  long n = ctrl_->strong.load(std::memory_order_relaxed);',
      '  do {',
      {
        options: ['    if (n == 0) return {};', '    if (n < 0) return {};', '    n = 1;'],
        answer: 0,
        explain: 'If the count is already zero, the object is being or has been destroyed — never resurrect it.',
      },
      {
        options: [
          '  } while (!ctrl_->strong.compare_exchange_weak(n, n + 1));',
          '  } while (ctrl_->strong.fetch_add(1) == 0);',
          '  } while (++ctrl_->strong == 0);',
        ],
        answer: 0,
        explain: 'Increment only if the count is still `n` (non-zero). On failure, CAS reloads `n` and we retry. A blind fetch_add could resurrect a dying object.',
      },
      {
        options: ['  return shared_ptr<T>(ptr_, ctrl_);   // adopts the reference we just took', '  return shared_ptr<T>(ptr_);', '  return shared_ptr<T>(new T(*ptr_));'],
        answer: 0,
        explain: 'Build a shared_ptr that adopts the already-incremented count on the *existing* control block (a private constructor in real code). `shared_ptr<T>(ptr_)` would create a second control block.',
      },
      '}',
    ],
    explain: 'This is essentially libstdc++’s `_M_add_ref_lock_nothrow`.',
  },
];
