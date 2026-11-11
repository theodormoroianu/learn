import { useState } from 'react';
import { motion } from 'motion/react';
import { FlaskConical } from 'lucide-react';
import type { Question } from '../../types';
import { Code, Tokens } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { Widget } from '../../../components/ui/Widget';
import { Segmented } from '../../../components/ui/Controls';

type Test = 'mp' | 'sb';
type Order = 'relaxed' | 'acqrel' | 'seqcst';

const TESTS: Record<Test, { t1: string; t2: string; outcomes: { o: string; allowed: Record<Order, boolean>; why: string }[] }> = {
  mp: {
    t1: 'data = 42;                       // plain int\nflag.store(1, {W});',
    t2: 'while (flag.load({R}) == 0) {}\nr = data;',
    outcomes: [
      { o: 'r == 42', allowed: { relaxed: true, acqrel: true, seqcst: true }, why: 'The intended result.' },
      {
        o: 'r == 0 (stale data)',
        allowed: { relaxed: true, acqrel: false, seqcst: false },
        why: 'With relaxed ordering, the store to `data` may become visible after the store to `flag` (compiler or CPU reordering — common on ARM). Worse: `data` is a plain int, so this is a data race = undefined behaviour. Release/acquire makes the write to `data` happen-before the read.',
      },
    ],
  },
  sb: {
    t1: 'x.store(1, {W});\nr1 = y.load({R});',
    t2: 'y.store(1, {W});\nr2 = x.load({R});',
    outcomes: [
      { o: 'r1 == 1, r2 == 1', allowed: { relaxed: true, acqrel: true, seqcst: true }, why: 'Both stores happened before both loads.' },
      { o: 'r1 == 0, r2 == 1', allowed: { relaxed: true, acqrel: true, seqcst: true }, why: 'Thread 1 ran completely first.' },
      { o: 'r1 == 1, r2 == 0', allowed: { relaxed: true, acqrel: true, seqcst: true }, why: 'Thread 2 ran completely first.' },
      {
        o: 'r1 == 0, r2 == 0',
        allowed: { relaxed: true, acqrel: true, seqcst: false },
        why: 'Each CPU’s store sits in its store buffer while its load reads the old value from cache. This happens even on x86! Only seq_cst (an MFENCE / locked instruction on x86) forbids it, because it requires a single total order of all seq_cst operations.',
      },
    ],
  },
};

function LitmusWidget() {
  const [test, setTest] = useState<Test>('mp');
  const [order, setOrder] = useState<Order>('relaxed');
  const W = { relaxed: 'std::memory_order_relaxed', acqrel: 'std::memory_order_release', seqcst: 'std::memory_order_seq_cst' }[order];
  const R = { relaxed: 'std::memory_order_relaxed', acqrel: 'std::memory_order_acquire', seqcst: 'std::memory_order_seq_cst' }[order];
  const t = TESTS[test];
  const sub = (s: string) => s.replaceAll('{W}', W).replaceAll('{R}', R);
  return (
    <Widget
      title="Litmus tests: which outcomes can you observe?"
      icon={<FlaskConical />}
      help={
        <>
          <p>
            Litmus tests are tiny two-thread programs used to define memory models. All variables start at 0. For each
            possible final result, the widget shows whether the C++ memory model <strong>allows</strong> it with the
            chosen memory orders.
          </p>
          <p>
            <strong>Message passing (MP)</strong>: thread 1 writes data and then raises a flag; thread 2 waits for the
            flag then reads the data. Release/acquire is exactly the tool for this.
          </p>
          <p>
            <strong>Store buffering (SB)</strong>: each thread writes one variable and reads the other. Surprisingly,
            both can read 0 unless you use sequentially consistent operations. This breaks naïve mutual-exclusion
            algorithms like Dekker’s or Peterson’s if you don’t use seq_cst.
          </p>
          <p>
            “Allowed” means the standard permits it; whether you actually observe it depends on the compiler and CPU
            (ARM and POWER reorder much more than x86).
          </p>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 10 }}>
        <Segmented
          value={test}
          onChange={setTest}
          options={[
            { value: 'mp', label: 'message passing' },
            { value: 'sb', label: 'store buffering' },
          ]}
        />
        <Segmented
          value={order}
          onChange={setOrder}
          options={[
            { value: 'relaxed', label: 'relaxed' },
            { value: 'acqrel', label: 'release / acquire' },
            { value: 'seqcst', label: 'seq_cst' },
          ]}
        />
      </div>
      <div className="grid-2" style={{ marginTop: 12 }}>
        <div className="code-block" style={{ margin: 0 }}>
          <div className="code-head">thread 1</div>
          <pre>
            <Tokens code={sub(t.t1)} lang="cpp" />
          </pre>
        </div>
        <div className="code-block" style={{ margin: 0 }}>
          <div className="code-head">thread 2</div>
          <pre>
            <Tokens code={sub(t.t2)} lang="cpp" />
          </pre>
        </div>
      </div>
      <div style={{ display: 'grid', gap: 8, marginTop: 12 }}>
        {t.outcomes.map((o) => {
          const ok = o.allowed[order];
          return (
            <motion.div
              key={o.o + order}
              initial={{ opacity: 0, x: -10 }}
              animate={{ opacity: 1, x: 0 }}
              className={`q-feedback ${ok ? 'no' : 'ok'}`}
              style={{ marginTop: 0, background: ok ? 'var(--warn-soft)' : 'var(--good-soft)' }}
            >
              <div className="verdict" style={{ color: ok ? 'var(--warn)' : 'var(--good)' }}>
                <code>{o.o}</code> — {ok ? 'allowed' : 'forbidden'}
              </div>
              <span style={{ fontSize: 13.5 }}>{o.why}</span>
            </motion.div>
          );
        })}
      </div>
    </Widget>
  );
}

export default function Lesson() {
  return (
    <>
      <p>
        Since C++11 the language has a formal <strong>memory model</strong> defining what multi-threaded programs mean.
        Its first rule is brutal: a <strong>data race</strong> — two threads accessing the same memory location, at
        least one writing, without synchronisation — is <em>undefined behaviour</em>. Atomics and mutexes are how you
        synchronise.
      </p>

      <h2>Why "just use a bool flag" is broken</h2>
      <p>Both the compiler and the CPU reorder memory operations as long as a single thread can’t tell the difference:</p>
      <Code hl={[2, 6]}>{`
        int data = 0;
        bool ready = false;                 // plain bool: data race!

        void producer() { data = 42; ready = true; }   // stores may be reordered
        void consumer() {
          while (!ready) {}                 // compiler may hoist the load: infinite loop
          use(data);                        // may see 0
        }
      `}</Code>
      <p>
        The compiler is entitled to assume no other thread modifies <code>ready</code> (that would be a race), so it may
        read it once and spin forever. And on ARM, the CPU itself can make <code>ready = true</code> visible before{' '}
        <code>data = 42</code>.
        <Help title="Where reordering comes from: compilers, store buffers, caches">
          <ul>
            <li>
              <strong>Compiler</strong>: reorders, merges, hoists out of loops or eliminates loads and stores that are
              invisible to the current thread.
            </li>
            <li>
              <strong>Store buffers</strong>: a core puts its writes in a private queue and continues executing; a later
              load can read from cache before the earlier store has reached it (the store-buffering outcome — allowed
              even on x86).
            </li>
            <li>
              <strong>Weakly ordered CPUs</strong> (ARM, POWER, RISC-V) may additionally reorder loads with loads and
              stores with stores, and different cores may observe writes in different orders.
            </li>
          </ul>
          <p>
            Memory orders are instructions to <em>both</em> the compiler and the CPU about which reorderings are
            forbidden. On x86 (TSO), acquire loads and release stores are plain <code>mov</code>s — the hardware already
            provides those guarantees — and only seq_cst stores need an <code>xchg</code> or <code>mfence</code>. On ARM,
            they become <code>ldar</code>/<code>stlr</code> instructions.
          </p>
        </Help>
      </p>

      <h2>std::atomic and memory orders</h2>
      <p>
        <code>std::atomic&lt;T&gt;</code> makes every access indivisible and race-free. Each operation takes a{' '}
        <strong>memory order</strong> describing how it orders <em>other</em> memory accesses around it:
      </p>
      <table>
        <thead>
          <tr>
            <th>Order</th>
            <th>Guarantee</th>
            <th>Typical use</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <code>relaxed</code>
            </td>
            <td>Atomicity only; no ordering of other accesses</td>
            <td>Counters, statistics, refcount increments</td>
          </tr>
          <tr>
            <td>
              <code>release</code> (store)
            </td>
            <td>Prior reads/writes can’t move after it</td>
            <td>Publishing data</td>
          </tr>
          <tr>
            <td>
              <code>acquire</code> (load)
            </td>
            <td>Later reads/writes can’t move before it</td>
            <td>Consuming published data</td>
          </tr>
          <tr>
            <td>
              <code>acq_rel</code> (RMW)
            </td>
            <td>Both</td>
            <td>
              <code>fetch_sub</code> in refcounts, CAS loops
            </td>
          </tr>
          <tr>
            <td>
              <code>seq_cst</code> (default)
            </td>
            <td>Acq/rel + a single total order of all seq_cst ops</td>
            <td>When in doubt</td>
          </tr>
        </tbody>
      </table>
      <p>
        The key relation: if a <strong>release</strong> store is read by an <strong>acquire</strong> load, everything the
        writer did before the store <em>happens-before</em> everything the reader does after the load.
      </p>
      <Code>{`
        int data = 0;
        std::atomic<bool> ready{false};

        void producer() {
          data = 42;                                         // (1)
          ready.store(true, std::memory_order_release);      // (2) publishes (1)
        }
        void consumer() {
          while (!ready.load(std::memory_order_acquire)) {}  // (3) synchronises-with (2)
          assert(data == 42);                                // (4) guaranteed: (1) happens-before (4)
        }
      `}</Code>
      <LitmusWidget />

      <h2>Compare-and-swap: the lock-free building block</h2>
      <p>
        <code>compare_exchange_weak(expected, desired)</code> atomically does: “if the value equals{' '}
        <code>expected</code>, replace it with <code>desired</code> and return true; otherwise load the current value
        into <code>expected</code> and return false.” Loops around CAS implement arbitrary atomic updates:
      </p>
      <Code>{`
        // atomically: max_seen = max(max_seen, x)
        void update_max(std::atomic<double>& max_seen, double x) {
          double cur = max_seen.load(std::memory_order_relaxed);
          while (x > cur && !max_seen.compare_exchange_weak(cur, x, std::memory_order_relaxed)) {
            // cur was refreshed with the latest value; loop re-checks x > cur
          }
        }

        // Lock-free stack push (Treiber stack)
        struct Node { int value; Node* next; };
        std::atomic<Node*> head{nullptr};
        void push(int v) {
          Node* n = new Node{v, head.load(std::memory_order_relaxed)};
          while (!head.compare_exchange_weak(n->next, n, std::memory_order_release, std::memory_order_relaxed)) {}
        }
      `}</Code>
      <Callout kind="warn" title="Lock-free is hard">
        <code>pop</code> on that stack is where the real difficulty lies: the ABA problem and safe memory reclamation
        (hazard pointers, epoch-based reclamation — C++26 adds <code>std::hazard_pointer</code> and{' '}
        <code>std::rcu</code>). Prefer mutexes or proven libraries unless profiling says otherwise.
      </Callout>

      <h2>False sharing</h2>
      <p>
        Caches work in 64-byte lines. If two threads write to <em>different</em> variables that sit on the same cache
        line, the line ping-pongs between cores — each write invalidates the other core’s copy. There’s no data race,
        but performance can drop by 10× or more.
        <Help title="MESI and cache-line ping-pong">
          <p>
            Cores keep caches coherent with a protocol like MESI (Modified, Exclusive, Shared, Invalid). To write a
            line, a core needs it in Modified/Exclusive state, which requires invalidating every other core’s copy.
          </p>
          <p>
            When two cores alternately write to the same line, every write triggers an invalidation and a transfer of
            the line across the interconnect (tens of nanoseconds, more across sockets). The data never conflicts
            logically — only physically.
          </p>
          <p>
            <code>std::hardware_destructive_interference_size</code> (C++17) is the minimum offset to avoid false
            sharing — usually 64, though some Intel CPUs prefetch adjacent pairs of lines, so 128 is a safer padding in
            practice.
          </p>
        </Help>
      </p>
      <Code>{`
        struct Counters {                         // BAD: both counters share one cache line
          std::atomic<long> produced{0};
          std::atomic<long> consumed{0};
        };

        struct CountersPadded {                   // GOOD: each on its own cache line
          alignas(64) std::atomic<long> produced{0};
          alignas(64) std::atomic<long> consumed{0};
        };
        static_assert(sizeof(CountersPadded) == 128);
      `}</Code>
      <Callout kind="tip" title="Practical summary">
        <ul style={{ margin: 0 }}>
          <li>Any shared mutable state needs a mutex or atomics — no exceptions.</li>
          <li>Default to <code>seq_cst</code>; relax to acquire/release only with a clear happens-before argument.</li>
          <li>Pad independently-written hot variables to separate cache lines.</li>
          <li>
            <code>volatile</code> is <strong>not</strong> a synchronisation primitive in C++.
          </li>
        </ul>
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Two threads increment a plain `int counter` without synchronisation. What does the C++ standard say?',
    options: ['The result may be lower than expected', 'It is a data race: undefined behaviour', 'It is fine on x86', 'The increments are atomic for int'],
    answer: 1,
    explain: 'Lost updates are the *likely* symptom, but formally any data race makes the whole program undefined.',
  },
  {
    type: 'mcq',
    prompt: 'A release store to `flag` is read by an acquire load in another thread. What is guaranteed?',
    options: [
      'Nothing beyond the value of flag',
      'All writes the first thread made before the release store are visible to the second thread after the acquire load',
      'All threads see all operations in the same order',
      'The two threads now hold a lock',
    ],
    answer: 1,
    explain: 'That is the synchronises-with / happens-before relation that makes message passing work.',
  },
  {
    type: 'mcq',
    prompt: 'In the store-buffering test (each thread stores to one atomic, then loads the other), which order is needed to forbid r1 == r2 == 0?',
    options: ['relaxed', 'release/acquire', 'seq_cst', 'It can never be forbidden'],
    answer: 2,
    explain: 'Release/acquire doesn’t order a store before a later load to a different location; only seq_cst’s single total order does.',
  },
  {
    type: 'mcq',
    prompt: 'Two threads each increment their own `std::atomic<long>`, but the two atomics are adjacent members of one struct. Throughput is terrible. Why?',
    options: ['Atomics are always slow', 'False sharing: both live on the same cache line, which bounces between cores', 'A data race', 'Memory leak'],
    answer: 1,
    explain: 'Pad them with `alignas(64)` (or 128) so each sits on its own line.',
  },
  {
    type: 'code',
    prompt: 'Implement a spin lock with correct memory orders using `std::atomic_flag`.',
    lang: 'cpp',
    lines: [
      'class SpinLock {',
      '  std::atomic_flag f_ = ATOMIC_FLAG_INIT;',
      'public:',
      '  void lock() noexcept {',
      {
        options: [
          '    while (f_.test_and_set(std::memory_order_acquire)) {',
          '    while (f_.test_and_set(std::memory_order_release)) {',
          '    while (!f_.test_and_set(std::memory_order_relaxed)) {',
        ],
        answer: 0,
        explain: 'Taking a lock must **acquire**: the critical section’s reads must not move before it. Loop while the previous value was `true` (someone else holds it).',
      },
      '      while (f_.test(std::memory_order_relaxed)) std::this_thread::yield();  // spin on reads, not RMWs',
      '    }',
      '  }',
      '  void unlock() noexcept {',
      {
        options: ['    f_.clear(std::memory_order_release);', '    f_.clear(std::memory_order_acquire);', '    f_.clear(std::memory_order_relaxed);'],
        answer: 0,
        explain: 'Releasing the lock must **release**: writes inside the critical section must be visible to the next owner who acquires it.',
      },
      '  }',
      '};',
    ],
    explain: 'Lock = acquire, unlock = release. The inner read-only loop (“test-and-test-and-set”) avoids hammering the cache line with writes while waiting.',
  },
];
