import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { VectorGrowth } from '../../../widgets/cpp/VectorGrowth';

export default function Lesson() {
  return (
    <>
      <p>
        <code>std::vector</code> is the default container in C++, and for good reason: contiguous memory is what modern
        CPUs are built for. Let’s open it up.
      </p>

      <h2>The layout: three pointers</h2>
      <p>
        All three major implementations (libstdc++, libc++, MSVC) store a vector as three pointers into one heap
        allocation:
      </p>
      <Code title="simplified libstdc++ layout">{`
        template <class T, class Alloc = std::allocator<T>>
        class vector {
          T* begin_;           // first element
          T* end_;             // one past the last constructed element      → size()     = end_ - begin_
          T* end_of_storage_;  // one past the end of the allocated buffer    → capacity() = end_of_storage_ - begin_
        };
        static_assert(sizeof(std::vector<int>) == 3 * sizeof(void*));   // 24 bytes on 64-bit
      `}</Code>
      <p>
        Elements in <code>[begin_, end_)</code> are live objects. Memory in <code>[end_, end_of_storage_)</code> is{' '}
        <strong>raw storage</strong>: allocated, but no objects constructed there yet. How can memory exist without
        objects in it? That is the subject of the next section.
        <Help title="Under the hood: allocator_traits">
          <p>
            The next section uses <code>::operator new</code> and placement new directly. A real vector routes every
            step through its allocator via <code>std::allocator_traits&lt;Alloc&gt;</code>:
          </p>
          <ul>
            <li>
              <code>allocate(a, n)</code> / <code>deallocate(a, p, n)</code> — raw bytes for <code>n</code> objects;
            </li>
            <li>
              <code>construct(a, p, args...)</code> — defaults to <code>std::construct_at</code> (placement new);
            </li>
            <li>
              <code>destroy(a, p)</code> — defaults to <code>std::destroy_at</code> (<code>p-&gt;~T()</code>).
            </li>
          </ul>
          <p>
            The indirection lets custom allocators (memory pools, <code>std::pmr</code> arenas, shared memory) supply
            the bytes or hook construction, while <code>std::vector</code>’s own code stays the same.
          </p>
        </Help>
      </p>

      <h2>Allocating memory without creating objects</h2>
      <p>
        Here is the key idea behind the whole design: a vector <strong>cannot</strong> simply allocate an array of{' '}
        <code>T</code> with <code>new T[capacity]</code>. That expression doesn’t just get memory — it also runs{' '}
        <code>T</code>’s constructor for <em>every</em> slot, including the spare capacity nobody has used yet. So
        instead a vector allocates <strong>raw, uninitialised bytes</strong>, and constructs objects in them one at a
        time, only when elements are actually added.
      </p>

      <h3>The problem with new T[n]</h3>
      <p>Take a type that announces every construction and destruction:</p>
      <Code title="new T[n] constructs everything">{`
        struct Widget {
          Widget()  { std::puts("Widget()"); }
          ~Widget() { std::puts("~Widget()"); }
        };

        // We want room for 8, but we only use 1…
        Widget* a = new Widget[8]; // prints "Widget()" 8×
        delete[] a;                // prints "~Widget()" 8×

        std::vector<Widget> v;
        v.reserve(8);              // prints nothing
        v.emplace_back();          // prints "Widget()" once
      `}</Code>
      <p>
        If a vector were built on <code>new T[cap]</code>, every <code>reserve</code> and every growth step would
        construct <code>cap</code> objects up front. That is:
      </p>
      <ul>
        <li>
          <strong>Wasteful.</strong> Constructors can be expensive: a type that opens a file, locks a mutex or
          allocates its own buffer would do so for hundreds of slots that may never be used.
        </li>
        <li>
          <strong>Sometimes impossible.</strong> <code>new T[n]</code> needs a default constructor. Many types have
          none (think of a <code>Connection</code> that must be given an address), yet{' '}
          <code>std::vector&lt;Connection&gt;</code> works perfectly well.
        </li>
        <li>
          <strong>Semantically wrong.</strong> The buffer would hold <code>capacity()</code> live objects, not{' '}
          <code>size()</code>, so “size” would no longer mean “number of objects”. <code>push_back</code> would have
          to <em>assign</em> over an existing placeholder object rather than create a new one, and{' '}
          <code>delete[]</code> would run destructors on slots that never held a real element.
        </li>
      </ul>

      <h3>The solution: two separate steps</h3>
      <p>A vector splits “get memory” and “create an object” apart, and does the same in reverse:</p>
      <ol>
        <li>
          <strong>Allocate raw bytes.</strong> <code>::operator new(cap * sizeof(T))</code> (or{' '}
          <code>std::allocator&lt;T&gt;().allocate(cap)</code>) returns a block of memory big enough for{' '}
          <code>cap</code> objects — but no constructor runs. No <code>T</code> exists yet.
        </li>
        <li>
          <strong>Construct in place, one at a time.</strong> When <code>push_back</code> or{' '}
          <code>emplace_back</code> runs, the vector builds exactly one object in the first free slot with{' '}
          <strong>placement new</strong>: <code>::new (static_cast&lt;void*&gt;(p)) T(args...)</code>, or{' '}
          <code>std::construct_at(p, args...)</code> in C++20. Placement new allocates nothing; it just runs the
          constructor at address <code>p</code>.
        </li>
        <li>
          <strong>Tear down in mirror image.</strong> To destroy, call the destructor explicitly —{' '}
          <code>p-&gt;~T()</code> or <code>std::destroy_at(p)</code> — on only the <code>size()</code> live elements.
          That ends each object’s lifetime but frees no memory. Then return the whole block with{' '}
          <code>::operator delete</code> (or <code>deallocate</code>).
        </li>
      </ol>
      <p>
        What about alignment? <code>::operator new</code> returns memory suitably aligned for any standard type, so
        a <code>T*</code> into it is fine. Over-aligned types (say, <code>alignas(64)</code>) need the{' '}
        <code>std::align_val_t</code> overload of <code>operator new</code>; <code>std::allocator</code> picks the
        right one for you.
      </p>

      <h3>A mini-vector</h3>
      <p>
        Here are those primitives at work. To keep it short, this version ignores exception safety (a throwing
        constructor or move would leak or lose elements; a real vector guards every step) and forbids copying.
      </p>
      <Code title="mini_vector.cpp" hl={[15, 16, 31, 37, 38]}>{`
        template <class T>
        class MiniVec {
          T* begin_ = nullptr;          // first live object
          T* end_ = nullptr;            // one past the last one
          T* end_of_storage_ = nullptr; // one past the raw bytes

        public:
          MiniVec() = default;
          MiniVec(const MiniVec&) = delete;  // keep it short
          MiniVec& operator=(const MiniVec&) = delete;

          void reserve(std::size_t cap) {
            if (cap <= capacity()) return;
            // (1) raw bytes: memory, but no T objects yet
            T* nb = static_cast<T*>(
                ::operator new(cap * sizeof(T)));
            // move the live objects into the new bytes
            T* ne = std::uninitialized_move(begin_, end_, nb);
            // (3) end the old objects, then free old bytes
            std::destroy(begin_, end_);
            ::operator delete(begin_);
            begin_ = nb;
            end_ = ne;
            end_of_storage_ = nb + cap;
          }

          void push_back(const T& x) {
            if (end_ == end_of_storage_)
              reserve(capacity() ? 2 * capacity() : 1);
            // (2) construct ONE object in the first raw slot
            ::new (static_cast<void*>(end_)) T(x);
            ++end_;  // the slot now holds a live object
          }

          ~MiniVec() {
            for (T* p = begin_; p != end_; ++p)
              p->~T();                 // only [begin_, end_)
            ::operator delete(begin_); // the whole capacity
          }

          std::size_t size() const { return end_ - begin_; }
          std::size_t capacity() const {
            return end_of_storage_ - begin_;
          }
        };
      `}</Code>
      <p>
        Notice that <code>std::uninitialized_move</code> is used rather than <code>std::move</code> or{' '}
        <code>std::copy</code>: the destination is raw memory, so elements must be <em>constructed</em> there, not
        assigned to. (A real vector moves with <code>std::move_if_noexcept</code> here, which is why the checklist at
        the end asks for a <code>noexcept</code> move constructor.)
      </p>

      <h3>Back to the three pointers</h3>
      <p>The three pointers now have a precise meaning:</p>
      <ul>
        <li>
          <code>[begin_, end_)</code> — <strong>constructed objects</strong>. Exactly <code>size()</code> of them,
          and these are the only ones whose destructors will ever run.
        </li>
        <li>
          <code>[end_, end_of_storage_)</code> — <strong>raw bytes</strong>. Allocated and correctly aligned, but no
          object lives there. <code>push_back</code> turns the first of these bytes into an object and bumps{' '}
          <code>end_</code>; <code>pop_back</code> destroys the last object and turns its slot back into raw bytes.
        </li>
      </ul>
      <p>
        This also explains <code>reserve</code> versus <code>resize</code>. <code>reserve(n)</code> only allocates
        raw storage: <code>capacity()</code> grows, <code>size()</code> stays the same, and no constructor runs — which
        is why it works even when <code>T</code> has no default constructor. <code>resize(n)</code> actually{' '}
        <em>constructs</em> objects (value-initialising them) until <code>size() == n</code>, so it does need one.
      </p>

      <h2>Growth and amortised O(1) push_back</h2>
      <p>
        When <code>size() == capacity()</code>, <code>push_back</code> must reallocate: allocate a larger buffer, move
        the elements over, destroy the old ones, and free the old buffer. If capacity grew by a constant (+1, +100…),
        pushing <M>{'n'}</M> elements would cost <M>{'O(n^2)'}</M>. Instead the capacity is multiplied by a growth
        factor <M>{'g'}</M> (2 in libstdc++/libc++, 1.5 in MSVC):
      </p>
      <MB>{'\\text{total moves} \\;\\le\\; n\\left(\\frac{1}{g} + \\frac{1}{g^2} + \\cdots\\right) = \\frac{n}{g-1}'}</MB>
      <p>
        So the <em>average</em> cost per <code>push_back</code> is constant: about 1 move for <M>g=2</M> and 2 moves for{' '}
        <M>g=1.5</M>. Try it — watch the “moves / push” statistic stay bounded:
      </p>
      <VectorGrowth />
      <Callout kind="info" title="Why 1.5 instead of 2?">
        With factor 2, the new block is always bigger than the sum of all previously freed blocks, so the allocator can
        never reuse that freed memory for future growth. With a factor below the golden ratio (≈1.618), the freed
        blocks eventually add up to enough space to be reused. The trade-off: more frequent reallocations.
      </Callout>

      <h2>push_back vs. emplace_back</h2>
      <p>
        <code>push_back(x)</code> takes an existing object and copies or moves it into the buffer.{' '}
        <code>emplace_back(args...)</code> forwards constructor arguments and builds the element directly in place.
      </p>
      <Code>{`
        std::vector<std::pair<std::string, int>> v;
        v.push_back({"AAPL", 100});           // builds a temporary pair, then moves it in
        v.emplace_back("AAPL", 100);          // constructs the pair in place — no temporary
        v.emplace_back(std::string(1000, 'x'), 1);

        std::vector<std::unique_ptr<int>> ptrs;
        ptrs.emplace_back(new int(5));        // DANGER: if the reallocation throws, the int leaks
        ptrs.push_back(std::make_unique<int>(5)); // safe
      `}</Code>
      <p>
        For an element type you already have an object of, the two are equivalent. <code>emplace_back</code> shines
        when constructing from arguments — but because it can call <code>explicit</code> constructors, it is slightly
        less type-safe.
      </p>

      <h2>Iterator invalidation</h2>
      <p>
        Because elements live in one buffer that may be replaced, iterators, pointers and references into a vector can
        be <strong>invalidated</strong>:
      </p>
      <table>
        <thead>
          <tr>
            <th>Operation</th>
            <th>Invalidates</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <code>push_back</code>/<code>emplace_back</code>/<code>insert</code> with reallocation
            </td>
            <td>Everything</td>
          </tr>
          <tr>
            <td>… without reallocation</td>
            <td>
              <code>end()</code> (and, for <code>insert</code>, everything at or after the insertion point)
            </td>
          </tr>
          <tr>
            <td>
              <code>erase(it)</code>
            </td>
            <td>Everything at or after the erased element</td>
          </tr>
          <tr>
            <td>
              <code>reserve(n)</code> with <code>n &gt; capacity()</code>
            </td>
            <td>Everything</td>
          </tr>
        </tbody>
      </table>
      <Code hl={[3]}>{`
        std::vector<int> v{1, 2, 3};
        int& first = v[0];
        v.push_back(4);       // may reallocate…
        std::cout << first;   // …so this may read freed memory: undefined behaviour
      `}</Code>

      <h2>Erasing efficiently: the erase–remove idiom</h2>
      <p>
        <code>erase</code> in the middle shifts every later element left: O(n). Removing many elements one at a time is
        O(n²). Instead, compact the survivors in one pass and erase the tail once — C++20 wraps this as{' '}
        <code>std::erase_if</code>.
      </p>
      <Code>{`
        // O(n): one pass, survivors are moved forward, then the tail is chopped off
        std::erase_if(orders, [](const Order& o) { return o.cancelled; });

        // pre-C++20 spelling
        orders.erase(std::remove_if(orders.begin(), orders.end(), is_cancelled), orders.end());

        // O(1) unordered erase when order doesn't matter
        std::swap(v[i], v.back());
        v.pop_back();
      `}</Code>

      <h2>Why contiguity wins</h2>
      <p>
        Iterating a vector reads memory sequentially. The CPU prefetcher streams cache lines (64 bytes = 16{' '}
        <code>int</code>s) ahead of you, so nearly every access is a cache hit. A linked list jumps to random addresses,
        and each node can be a cache miss (~100 ns — hundreds of instructions’ worth).
        <Help title="Caches, prefetching and why big-O lies">
          <p>
            Main memory latency is roughly 60–100 ns, while an L1 cache hit is about 1 ns. Memory is moved in 64-byte{' '}
            <strong>cache lines</strong>, and the hardware prefetcher detects sequential access patterns and fetches
            upcoming lines before you need them.
          </p>
          <p>
            Consequence: inserting into the middle of a <code>std::vector</code> (O(n) shifting with{' '}
            <code>memmove</code>) often beats <code>std::list</code> insertion (O(1) after an O(n) <em>search</em>{' '}
            that chases pointers) for surprisingly large n — Bjarne Stroustrup famously showed vectors winning into the
            hundreds of thousands of elements.
          </p>
          <p>
            Rule of thumb: start with <code>std::vector</code>, measure, and only switch when a profile tells you to.
          </p>
        </Help>
      </p>
      <Callout kind="tip" title="Practical checklist">
        <ul style={{ margin: 0 }}>
          <li>
            <code>reserve()</code> when you know (roughly) how many elements are coming.
          </li>
          <li>Give element types a <code>noexcept</code> move constructor.</li>
          <li>Don’t hold pointers/iterators across insertions.</li>
          <li>
            <code>shrink_to_fit()</code> is a non-binding request; <code>clear()</code> keeps the capacity.
          </li>
        </ul>
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What is `sizeof(std::vector<int>)` on a typical 64-bit implementation, regardless of how many elements it holds?',
    options: ['8 bytes', '24 bytes', '4 × size() bytes', '16 bytes'],
    answer: 1,
    explain: 'Three pointers: begin, end, end_of_storage. The elements live in a separate heap buffer.',
  },
  {
    type: 'mcq',
    prompt: 'Why does `std::vector` grow its capacity geometrically instead of by a fixed amount?',
    options: [
      'To keep memory usage minimal',
      'So the total cost of n push_backs is O(n), i.e. amortised O(1) each',
      'Because allocators only allocate powers of two',
      'To keep iterators valid',
    ],
    answer: 1,
    explain: 'With factor g the total element moves are bounded by n/(g−1). Fixed increments make it O(n²).',
  },
  {
    type: 'mcq',
    prompt: 'After `v.reserve(100)` on an empty vector, what are `size()` and `capacity()`?',
    options: ['0 and ≥ 100', '100 and 100', '100 and ≥ 100', '0 and 0'],
    answer: 0,
    explain: '`reserve` allocates raw storage only; no elements are constructed. `resize(100)` would change the size.',
  },
  {
    type: 'mcq',
    prompt: 'Why does `std::vector` not get its buffer with `new T[capacity]`? Select all that apply.',
    options: [
      'It would run T’s constructor for every slot, including unused capacity',
      'It would not compile for types without a default constructor',
      '`new T[n]` does not return contiguous memory',
      'Destructors would later run on slots that never held a real element',
    ],
    answer: [0, 1, 3],
    explain: 'Arrays from `new T[n]` are contiguous, but they contain n live objects. A vector wants raw bytes (`::operator new`) and constructs each element with placement new only when it is added.',
  },
  {
    type: 'mcq',
    prompt: '`Widget`’s default constructor prints a line. How many lines does this print?',
    code: 'std::vector<Widget> v;\nv.reserve(8);\nv.emplace_back();',
    lang: 'cpp',
    options: ['0', '1', '8', '9'],
    answer: 1,
    explain: '`reserve(8)` only allocates raw bytes, so no constructor runs. `emplace_back()` constructs exactly one Widget in place. With `new Widget[8]` you would see 8.',
  },
  {
    type: 'mcq',
    prompt: 'Which operations may invalidate a reference `int& r = v[0];`?',
    options: ['`v.push_back(1)` when size() == capacity()', '`v[3] = 7`', '`v.reserve(v.capacity() * 2)`', '`v.erase(v.begin())`'],
    answer: [0, 2, 3],
    explain: 'Reallocation (push_back on a full vector, reserve beyond capacity) moves everything; erase shifts elements at/after the erased position (including index 0 here). Plain element assignment invalidates nothing.',
  },
  {
    type: 'code',
    prompt: 'Implement the core of `push_back(const T&)` for a minimal vector with members `T* b_, *e_, *cap_;`.',
    lang: 'cpp',
    lines: [
      'void push_back(const T& x) {',
      {
        options: ['  if (e_ == cap_) {', '  if (e_ == b_) {', '  if (e_ > cap_) {'],
        answer: 0,
        explain: 'Grow only when the buffer is full: end of elements has reached end of storage.',
      },
      '    std::size_t n = e_ - b_;',
      {
        options: ['    std::size_t new_cap = n + 1;', '    std::size_t new_cap = n ? 2 * n : 1;', '    std::size_t new_cap = n * n;'],
        answer: 1,
        explain: 'Geometric growth (here ×2) gives amortised O(1); +1 would be quadratic.',
      },
      '    T* nb = static_cast<T*>(::operator new(new_cap * sizeof(T)));',
      {
        options: [
          '    std::uninitialized_move(b_, e_, nb);   // (real code uses move_if_noexcept)',
          '    std::copy(b_, e_, nb);',
          '    std::memcpy(nb, b_, n);',
        ],
        answer: 0,
        explain: '`nb` is raw memory, so elements must be **constructed** there (uninitialized_*), not assigned (std::copy). memcpy is wrong for non-trivial types and the size is in bytes.',
      },
      '    std::destroy(b_, e_);',
      '    ::operator delete(b_);',
      '    b_ = nb; e_ = nb + n; cap_ = nb + new_cap;',
      '  }',
      {
        options: ['  *e_ = x;', '  ::new (static_cast<void*>(e_)) T(x);', '  e_ = new T(x);'],
        answer: 1,
        explain: 'The slot is raw storage: construct with placement new. Assignment would call operator= on an object that doesn’t exist.',
      },
      '  ++e_;',
      '}',
    ],
    explain: 'Real implementations also handle the case where `x` refers to an element of the vector itself (it must be copied before the old buffer is destroyed!).',
  },
];
