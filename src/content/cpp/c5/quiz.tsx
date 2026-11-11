import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A pricing engine is called 50M times/sec with a model type fixed at compile time. Which dispatch fits best?',
    options: ['Virtual functions', 'std::function stored in a member', 'Templates / CRTP (static dispatch)', 'std::any'],
    answer: 2,
    explain: 'When the type is known at compile time, static dispatch allows inlining and vectorisation.',
  },
  {
    type: 'mcq',
    prompt: 'What does the vtable of a class contain (Itanium ABI)?',
    options: [
      'A copy of every data member',
      'Pointers to the class’s virtual function implementations (plus RTTI/offset info)',
      'The vptr of each object',
      'Pointers to all member functions, virtual or not',
    ],
    answer: 1,
    explain: 'One vtable per class (not per object). Objects hold a vptr into it.',
  },
  {
    type: 'mcq',
    prompt: 'Which of these use type erasure internally?',
    options: ['`std::function`', '`std::any`', '`std::shared_ptr` (its deleter)', '`std::array`'],
    answer: [0, 1, 2],
    explain: 'All three hide a concrete type behind a uniform interface; std::array is a plain aggregate.',
  },
  {
    type: 'mcq',
    prompt: 'What does C++23 “deducing this” (`void f(this auto& self)`) give you?',
    options: [
      'Virtual dispatch without vtables',
      'Access to the most-derived static type of the object in a member function — static polymorphism without a CRTP template base',
      'Automatic `const` overloads only',
      'A way to call members on null pointers',
    ],
    answer: 1,
    explain: 'The object parameter’s type is deduced at the call site, so a non-template base can see the derived type.',
  },
  {
    type: 'mcq',
    prompt: 'Which memory order is sufficient for a statistics counter that is only read after all threads are joined?',
    options: ['seq_cst', 'acq_rel', 'relaxed', 'consume'],
    answer: 2,
    explain: '`thread::join` already synchronises. The increments only need atomicity.',
  },
  {
    type: 'mcq',
    prompt: 'What is the main problem with `std::function` parameters on hot paths?',
    options: [
      'They can’t hold lambdas',
      'Type-erased call (no inlining) and a possible heap allocation when constructed from a large callable',
      'They are not copyable',
      'They are always 8 bytes',
    ],
    answer: 1,
    explain: 'Use a template parameter or `std::function_ref` when you only need to call the function.',
  },
  {
    type: 'mcq',
    prompt: 'Which statement about `volatile` in C++ is correct?',
    options: [
      'It makes accesses atomic',
      'It provides acquire/release ordering',
      'It prevents the compiler from eliding accesses (for memory-mapped I/O), but gives no inter-thread guarantees',
      'It is equivalent to `std::atomic` with relaxed order',
    ],
    answer: 2,
    explain: 'volatile is for hardware registers and signal handlers, not threads. (Java/C# volatile are different.)',
  },
  {
    type: 'code',
    prompt: 'Write a single-producer/single-consumer ring buffer `push` and `pop` with correct memory orders. `head_` is written only by the consumer, `tail_` only by the producer.',
    lang: 'cpp',
    lines: [
      'template <class T, std::size_t N>',
      'class SpscQueue {',
      '  std::array<T, N> buf_;',
      '  alignas(64) std::atomic<std::size_t> head_{0};   // next slot to read',
      '  alignas(64) std::atomic<std::size_t> tail_{0};   // next slot to write',
      'public:',
      '  bool push(const T& v) {',
      '    auto t = tail_.load(std::memory_order_relaxed);   // only we write tail_',
      {
        options: [
          '    if (t - head_.load(std::memory_order_acquire) == N) return false;   // full',
          '    if (t - head_.load(std::memory_order_relaxed) == N) return false;   // full',
          '    if (t == N) return false;',
        ],
        answer: 0,
        explain: 'Acquire on the consumer’s index: we must not overwrite a slot before the consumer finished reading it (its release on head_).',
      },
      '    buf_[t % N] = v;',
      {
        options: ['    tail_.store(t + 1, std::memory_order_release);', '    tail_.store(t + 1, std::memory_order_relaxed);', '    tail_.fetch_add(1, std::memory_order_acquire);'],
        answer: 0,
        explain: 'Release publishes the element written just before; the consumer’s acquire load of tail_ will then see it.',
      },
      '    return true;',
      '  }',
      '  bool pop(T& out) {',
      '    auto h = head_.load(std::memory_order_relaxed);   // only we write head_',
      {
        options: [
          '    if (h == tail_.load(std::memory_order_acquire)) return false;   // empty',
          '    if (h == tail_.load(std::memory_order_relaxed)) return false;   // empty',
          '    if (h == 0) return false;',
        ],
        answer: 0,
        explain: 'Acquire pairs with the producer’s release store, so the element’s contents are visible.',
      },
      '    out = buf_[h % N];',
      '    head_.store(h + 1, std::memory_order_release);   // slot may now be reused',
      '    return true;',
      '  }',
      '};',
    ],
    explain: 'Classic SPSC queue: monotonically increasing indices, each side owns one index, release/acquire pairs on the hand-offs, and cache-line padding to avoid false sharing.',
  },
];

export default quiz;
