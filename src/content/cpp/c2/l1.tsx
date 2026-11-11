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
        <strong>raw storage</strong>: allocated, but no objects constructed there yet.
        <Help title="Raw storage, allocators and placement new">
          <p>
            A vector separates <em>allocating memory</em> from <em>constructing objects</em>. It asks its allocator for
            raw bytes (<code>allocator_traits::allocate</code>, which ultimately calls <code>operator new</code>), and
            later constructs elements in that memory with <strong>placement new</strong>:
          </p>
          <pre>
            <code>{`::new (static_cast<void*>(end_)) T(std::forward<Args>(args)...);  // construct in place
++end_;`}</code>
          </pre>
          <p>
            Destroying an element calls its destructor explicitly (<code>p-&gt;~T()</code>) without freeing memory.
            Only when the whole buffer is discarded is it returned with <code>deallocate</code>.
          </p>
          <p>
            This is why <code>reserve(n)</code> doesn’t create any elements (size stays 0) while{' '}
            <code>resize(n)</code> does, and why <code>T</code> doesn’t need a default constructor for{' '}
            <code>reserve</code>.
          </p>
        </Help>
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
