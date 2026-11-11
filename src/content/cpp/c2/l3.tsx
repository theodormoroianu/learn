import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { HashMapWidget } from '../../../widgets/cpp/HashMapWidget';

export default function Lesson() {
  return (
    <>
      <p>
        The standard library has two families of associative containers: <strong>ordered</strong> ones (
        <code>map</code>, <code>set</code>, <code>multimap</code>, <code>multiset</code>) built on balanced binary
        search trees, and <strong>unordered</strong> ones (<code>unordered_map</code>, …) built on hash tables.
      </p>

      <h2>std::map is a red-black tree</h2>
      <p>
        Every implementation uses a <strong>red-black tree</strong>: a binary search tree where each node is coloured
        red or black and a few invariants keep the tree approximately balanced, so its height is at most{' '}
        <M>{'2\\log_2(n+1)'}</M>.
        <Help title="Red-black tree invariants and rebalancing">
          <p>The invariants are:</p>
          <ol>
            <li>Every node is red or black; the root is black.</li>
            <li>A red node never has a red child.</li>
            <li>Every path from a node down to a leaf (null) passes through the same number of black nodes.</li>
          </ol>
          <p>
            Rule 3 means the shortest root-to-leaf path is all black, and rule 2 means the longest alternates red and
            black — so no path is more than twice as long as another. That bounds the height by{' '}
            <code>2·log₂(n+1)</code>.
          </p>
          <p>
            After an insertion (new nodes are red) or deletion, the invariants are restored with recolouring and at most
            a constant number of <strong>rotations</strong> (2 for insert, 3 for erase) — local pointer swaps that
            don’t invalidate any other node.
          </p>
          <p>
            Compared with AVL trees, red-black trees are slightly less strictly balanced (slightly slower lookups) but
            need fewer rotations on modification.
          </p>
        </Help>
      </p>
      <Code title="libstdc++ _Rb_tree node, simplified">{`
        struct _Rb_tree_node_base {
          _Rb_tree_color _M_color;          // red or black
          _Rb_tree_node_base* _M_parent;    // parent pointer: needed for ++it without a stack
          _Rb_tree_node_base* _M_left;
          _Rb_tree_node_base* _M_right;
        };
        template <class Val>
        struct _Rb_tree_node : _Rb_tree_node_base { Val _M_value; };   // Val = std::pair<const Key, T>
        // ⇒ ~32 bytes of overhead + one heap allocation per element
      `}</Code>
      <p>What this buys you:</p>
      <ul>
        <li>
          Lookup, insert, erase in <M>{'O(\\log n)'}</M>, worst-case guaranteed.
        </li>
        <li>
          Iteration in <strong>sorted order</strong>; range queries via <code>lower_bound</code>/
          <code>upper_bound</code>.
        </li>
        <li>
          Iterators and references are <strong>never invalidated</strong> except for erased elements (nodes never
          move).
        </li>
      </ul>
      <Code>{`
        std::map<double, int> book;              // price → quantity (one side of an order book)
        book[100.25] += 300;
        book.emplace(100.50, 200);
        auto best_ask = book.begin();            // smallest key
        auto it = book.lower_bound(100.30);      // first level ≥ 100.30: O(log n)
        for (auto [px, qty] : book) {}           // ascending price order

        std::map<std::string, int, std::less<>> m;   // transparent comparator:
        m.find(std::string_view("AAPL"));            // no temporary std::string constructed
      `}</Code>
      <Callout kind="warn" title="operator[] inserts">
        <code>m[key]</code> default-constructs and inserts a value if <code>key</code> is missing — so it can’t be used
        on a <code>const</code> map and silently grows the map when used for lookup. Use <code>find</code>,{' '}
        <code>contains</code> (C++20) or <code>at</code> for read-only access.
      </Callout>

      <h2>std::unordered_map is a chained hash table</h2>
      <p>
        <code>unordered_map</code> uses <strong>separate chaining</strong>: an array of buckets, each pointing to a
        linked list of nodes. The standard’s requirements (stable references, bucket interface, local iterators)
        effectively mandate this design.
      </p>
      <HashMapWidget />
      <p>
        Average lookup is O(1): hash the key, jump to the bucket, compare keys along a short chain. But the constant
        factors are real: hashing, a pointer chase to the bucket, another to the node, and key comparisons.
        <Help title="Why std::unordered_map is often slower than you expect">
          <p>
            The standard requires that references to elements remain valid across rehashes, and exposes a bucket API (
            <code>bucket(key)</code>, <code>begin(n)</code>…). That rules out <strong>open addressing</strong> (storing
            elements directly in the array and probing neighbouring slots), which is what high-performance tables use.
          </p>
          <p>
            So every element is a separate node allocation, and every lookup involves at least two dependent memory
            loads. libstdc++ even links all nodes into one singly linked list (buckets point to the node <em>before</em>{' '}
            their first element) so iteration is O(n) rather than O(bucket_count).
          </p>
          <p>
            Libraries like <code>absl::flat_hash_map</code>, <code>boost::unordered_flat_map</code> and{' '}
            <code>ankerl::unordered_dense</code> use open addressing with SIMD-accelerated probing, typically 2–5×
            faster — at the cost of reference stability.
          </p>
          <p>
            Also note: <code>std::hash&lt;int&gt;</code> is the identity function in libstdc++. Combined with prime
            bucket counts that’s fine, but with power-of-two tables it would be disastrous for keys with patterns.
          </p>
        </Help>
      </p>
      <Code>{`
        struct Key { std::string sym; int venue; bool operator==(const Key&) const = default; };

        struct KeyHash {
          std::size_t operator()(const Key& k) const noexcept {
            std::size_t h = std::hash<std::string>{}(k.sym);
            return h ^ (std::hash<int>{}(k.venue) + 0x9e3779b97f4a7c15 + (h << 6) + (h >> 2));  // boost::hash_combine
          }
        };

        std::unordered_map<Key, double, KeyHash> last_px;
        last_px.reserve(10'000);          // pre-size the bucket array: no rehashing while filling
      `}</Code>

      <h2>Which one?</h2>
      <table>
        <thead>
          <tr>
            <th />
            <th>
              <code>map</code>
            </th>
            <th>
              <code>unordered_map</code>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Lookup</td>
            <td>O(log n) worst case</td>
            <td>O(1) average, O(n) worst</td>
          </tr>
          <tr>
            <td>Ordered iteration / range queries</td>
            <td>yes</td>
            <td>no</td>
          </tr>
          <tr>
            <td>Key requirements</td>
            <td>strict weak ordering (<code>&lt;</code>)</td>
            <td>hash + equality</td>
          </tr>
          <tr>
            <td>Reference stability</td>
            <td>always</td>
            <td>always (iterators invalidated on rehash)</td>
          </tr>
          <tr>
            <td>Memory per element</td>
            <td>node + 3 pointers + colour</td>
            <td>node + next pointer (+ cached hash) + bucket slot</td>
          </tr>
        </tbody>
      </table>
      <Callout kind="tip" title="Also consider">
        For small or read-mostly data, a <strong>sorted <code>std::vector</code></strong> with{' '}
        <code>std::lower_bound</code> (or C++23 <code>std::flat_map</code>) beats both: contiguous memory, no per-node
        allocations, binary search that stays in cache.
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What data structure do all major standard libraries use for `std::map`?',
    options: ['A hash table', 'A B-tree', 'A red-black tree', 'A sorted vector'],
    answer: 2,
    explain: 'The complexity and iterator-stability requirements are met by a balanced BST; every implementation uses red-black trees.',
  },
  {
    type: 'mcq',
    prompt: 'The load factor of an `unordered_map` exceeds `max_load_factor()` on insert. What happens?',
    options: [
      'Insertion fails',
      'It rehashes: allocates more buckets and relinks every node; iterators are invalidated, references are not',
      'It switches to a red-black tree',
      'All nodes are reallocated, invalidating references',
    ],
    answer: 1,
    explain: 'Nodes stay where they are in memory and are only relinked into new buckets.',
  },
  {
    type: 'mcq',
    prompt: 'Why is `if (m[key] == 0)` a problem for looking up a key in a `std::map<std::string,int> m`?',
    options: ['It is O(n)', 'It inserts `key` with a default value if it is missing', 'It throws if the key is missing', 'It compares pointers'],
    answer: 1,
    explain: '`operator[]` is an insert-or-access operation. Use `find`, `contains` or `at` for lookups.',
  },
  {
    type: 'mcq',
    prompt: 'You need the first price level ≥ 100.30 in a `std::map<double,int>`. What do you call?',
    options: ['`find(100.30)`', '`lower_bound(100.30)`', '`upper_bound(100.30)`', '`equal_range(100.30).second`'],
    answer: 1,
    explain: '`lower_bound(k)` returns the first element with key ≥ k; `upper_bound(k)` returns the first with key > k.',
  },
  {
    type: 'mcq',
    prompt: 'Why can’t `std::unordered_map` use open addressing like `absl::flat_hash_map`?',
    options: [
      'Open addressing is patented',
      'The standard requires stable references to elements and a bucket interface, which force node-based chaining',
      'Open addressing can’t handle string keys',
      'It would make lookups O(log n)',
    ],
    answer: 1,
    explain: 'In open addressing elements live in the array and move on rehash, breaking reference stability.',
  },
];
