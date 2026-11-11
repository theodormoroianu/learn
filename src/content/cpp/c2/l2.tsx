import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { DequeWidget, SsoWidget } from '../../../widgets/cpp/SsoAndDeque';

export default function Lesson() {
  return (
    <>
      <p>
        Beyond <code>std::vector</code>, the standard library offers sequence containers with different trade-offs in
        memory layout, iterator stability and insertion cost. Knowing how each is built tells you exactly when to use
        it.
      </p>

      <h2>std::array: a C array with manners</h2>
      <p>
        <code>std::array&lt;T, N&gt;</code> is an aggregate wrapping <code>T[N]</code>. No heap, no pointer, size fixed
        at compile time. <code>sizeof(std::array&lt;int, 4&gt;) == 16</code>. It adds value semantics (copyable,
        comparable, returnable from functions) and the container interface.
      </p>
      <Code>{`
        std::array<double, 3> v{1.0, 2.0, 3.0};   // lives entirely on the stack (or inline in its owner)
        auto w = v;                               // copies 3 doubles — a C array can't even be assigned
        constexpr std::array<int, 3> lut{1, 10, 100};
        static_assert(lut[2] == 100);             // usable at compile time
      `}</Code>

      <h2>std::string and the small-string optimisation</h2>
      <p>
        <code>std::string</code> is essentially a <code>vector&lt;char&gt;</code> that also keeps a terminating{' '}
        <code>'\0'</code> (so <code>c_str()</code> is O(1)). But most strings in real programs are short — names,
        tickers, keys — so every implementation avoids heap allocation for short strings by storing the characters{' '}
        <em>inside</em> the string object.
      </p>
      <SsoWidget />
      <Callout kind="warn" title="SSO consequences">
        <ul style={{ margin: 0 }}>
          <li>
            Moving a short string copies its characters — and does <strong>not</strong> keep <code>data()</code>{' '}
            pointers valid.
          </li>
          <li>
            A <code>vector&lt;std::string&gt;</code> of tickers like <code>"AAPL"</code> does one allocation total, not
            one per string.
          </li>
          <li>
            Since C++11, copy-on-write strings are forbidden (they were incompatible with the new concurrency and
            iterator-invalidation rules).
          </li>
        </ul>
      </Callout>

      <h2>std::deque: blocks plus a map</h2>
      <p>
        A double-ended queue supports O(1) <code>push_front</code>/<code>push_back</code> and O(1) random access. It
        does this with a two-level structure: fixed-size blocks of elements, and a <em>map</em> of pointers to those
        blocks.
      </p>
      <DequeWidget />
      <p>
        Because elements never move once constructed, <strong>pointers and references</strong> to deque elements stay
        valid on <code>push_front</code>/<code>push_back</code> — something vector can’t offer. It’s the default
        underlying container of <code>std::queue</code> and <code>std::stack</code>.
        <Help title="Deque performance in practice">
          <p>
            Element access needs an extra indirection and the iterator is a fat object (current pointer, block begin,
            block end, pointer into the map), so iterating a deque is noticeably slower than iterating a vector.
          </p>
          <p>
            Block size varies a lot: libstdc++ uses 512-byte blocks (so 128 <code>int</code>s per block, but only one
            element per block if the element is bigger than 512 bytes!), libc++ uses 4096 bytes, and MSVC uses only 16
            bytes — which makes MSVC’s deque behave more like a list of tiny arrays.
          </p>
          <p>
            For a FIFO queue of trivially copyable items, a ring buffer over a vector is usually faster still.
          </p>
        </Help>
      </p>

      <h2>std::list and std::forward_list: node-based</h2>
      <p>
        <code>std::list</code> is a doubly linked list: every element lives in its own heap-allocated node with{' '}
        <code>prev</code> and <code>next</code> pointers. <code>forward_list</code> drops <code>prev</code>.
      </p>
      <Code title="libstdc++ node, simplified">{`
        struct _List_node_base { _List_node_base* next; _List_node_base* prev; };
        template <class T>
        struct _List_node : _List_node_base { T value; };
        // the list object itself holds a sentinel node (and the size): begin() == sentinel.next
      `}</Code>
      <ul>
        <li>
          <strong>Pros</strong>: O(1) insert/erase anywhere <em>given an iterator</em>; iterators and references are
          never invalidated except for erased elements; <code>splice</code> moves nodes between lists in O(1) with no
          allocation.
        </li>
        <li>
          <strong>Cons</strong>: one allocation per element, 16 bytes of pointers overhead per element, and terrible
          cache locality.
        </li>
      </ul>
      <Callout kind="tip" title="When a list actually wins">
        LRU caches (move a node to the front on access with <code>splice</code>), intrusive order books where orders
        must keep stable addresses, and situations where elements are large and must never move. Otherwise prefer{' '}
        <code>vector</code>.
      </Callout>

      <h2>Choosing a sequence container</h2>
      <table>
        <thead>
          <tr>
            <th>Container</th>
            <th>Memory</th>
            <th>Random access</th>
            <th>Insert at end</th>
            <th>Insert at front</th>
            <th>Reference stability</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <code>array</code>
            </td>
            <td>inline</td>
            <td>O(1)</td>
            <td>—</td>
            <td>—</td>
            <td>always</td>
          </tr>
          <tr>
            <td>
              <code>vector</code>
            </td>
            <td>1 contiguous block</td>
            <td>O(1)</td>
            <td>amortised O(1)</td>
            <td>O(n)</td>
            <td>until reallocation</td>
          </tr>
          <tr>
            <td>
              <code>deque</code>
            </td>
            <td>blocks + map</td>
            <td>O(1), 2 hops</td>
            <td>O(1)</td>
            <td>O(1)</td>
            <td>on push at ends</td>
          </tr>
          <tr>
            <td>
              <code>list</code>
            </td>
            <td>1 node / element</td>
            <td>O(n)</td>
            <td>O(1)</td>
            <td>O(1)</td>
            <td>always</td>
          </tr>
        </tbody>
      </table>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'With libstdc++, which of these strings requires a heap allocation?',
    options: ['`std::string s = "AAPL";`', '`std::string s = "hello, world!!";` (14 chars)', '`std::string s(40, \'x\');`', '`std::string s;`'],
    answer: 2,
    explain: 'libstdc++ stores up to 15 characters inline. 40 characters exceed the SSO buffer, so the string allocates.',
  },
  {
    type: 'mcq',
    prompt: 'You hold `T& r = d.front();` for a `std::deque<T> d`. Which operation keeps `r` valid?',
    options: ['`d.push_back(x)`', '`d.insert(d.begin() + 3, x)`', '`d.erase(d.begin())`', '`d.shrink_to_fit()`'],
    answer: 0,
    explain: 'Pushing at either end of a deque never moves existing elements, so references stay valid (iterators do not). Inserting in the middle may move elements; erasing the front destroys the element.',
  },
  {
    type: 'mcq',
    prompt: 'What does `std::list::splice` cost when moving a range of nodes from one list to another (same allocator)?',
    options: ['O(n) copies', 'O(1) pointer relinking, no allocation (except computing the size for a partial range)', 'O(n log n)', 'It reallocates both lists'],
    answer: 1,
    explain: 'Splice only rewires next/prev pointers. (For a sub-range, maintaining size() may need O(distance).)',
  },
  {
    type: 'mcq',
    prompt: 'Why is iterating a `std::list<int>` typically much slower than a `std::vector<int>` of the same size?',
    options: [
      'list iterators perform bounds checks',
      'Each node is a separate allocation, so traversal chases pointers to scattered addresses and misses the cache',
      'list stores elements in reverse',
      'list::iterator is a virtual class',
    ],
    answer: 1,
    explain: 'Contiguous memory is prefetched efficiently; pointer chasing defeats the prefetcher and each hop can be a cache miss.',
  },
  {
    type: 'mcq',
    prompt: 'What is `sizeof(std::array<int, 100>)`?',
    options: ['8 (a pointer)', '24', '400', 'Implementation-defined, usually 416'],
    answer: 2,
    explain: '`std::array` is an aggregate around `int[100]` with no extra members: 100 × 4 bytes.',
  },
];
