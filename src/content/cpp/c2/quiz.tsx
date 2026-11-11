import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A vector with growth factor 2 receives 1,000,000 push_backs starting empty. Roughly how many element moves do reallocations cause in total?',
    options: ['~20 (log₂ n)', '~1,000,000', '~500,000,000,000 (n²/2)', '0'],
    answer: 1,
    explain: '1 + 2 + 4 + … + 2^19 ≈ 2^20 ≈ 1M. The geometric series sums to about n, i.e. ≈ 1 move per push on average.',
  },
  {
    type: 'mcq',
    prompt: 'Which container keeps references to existing elements valid when you `push_front`?',
    options: ['`std::vector`', '`std::deque`', '`std::list`', '`std::string`'],
    answer: [1, 2],
    explain: 'deque adds a new block without moving elements; list allocates a new node. vector/string would have to shift everything.',
  },
  {
    type: 'mcq',
    prompt: 'What does `std::erase_if(v, pred)` do on a vector, and how fast is it?',
    options: [
      'Calls erase for each match: O(n²)',
      'Compacts survivors forward in one pass, then erases the tail: O(n)',
      'Sorts then erases: O(n log n)',
      'Swaps matches to the back: O(1)',
    ],
    answer: 1,
    explain: 'It is the erase–remove idiom packaged up.',
  },
  {
    type: 'mcq',
    prompt: 'Moving a `std::string` holding `"EURUSD"` (6 chars) — what happens to `const char* p = s.data();` taken before the move?',
    options: [
      'p still points to the moved-to string’s characters',
      'p points into the moved-from object’s inline buffer — not to the new string’s data',
      'p becomes nullptr',
      'The move is a compile error',
    ],
    answer: 1,
    explain: 'With SSO the characters live inside the object; moving copies them into the destination’s own inline buffer.',
  },
  {
    type: 'mcq',
    prompt: 'For ~50 key/value pairs that are built once and looked up millions of times, which is usually fastest?',
    options: ['`std::map`', '`std::unordered_map`', 'A sorted `std::vector<std::pair<K,V>>` with binary search (or `std::flat_map`)', '`std::list` with linear search'],
    answer: 2,
    explain: 'Contiguous data stays in a few cache lines; no node chasing. For tiny sizes even a linear scan over a vector is competitive.',
  },
  {
    type: 'mcq',
    prompt: 'What is the purpose of the parent pointer in a red-black tree node?',
    options: ['Garbage collection', 'Allowing `++it` and `--it` to walk the tree in order without an explicit stack', 'Storing the node colour', 'Thread safety'],
    answer: 1,
    explain: 'In-order successor: go right then all the way left, or climb parents until coming from a left child. That needs parent links.',
  },
  {
    type: 'code',
    prompt: 'Implement `find` for a minimal chained hash map with `std::vector<Node*> buckets_;` where `struct Node { K key; V value; Node* next; };`.',
    lang: 'cpp',
    lines: [
      'V* find(const K& key) {',
      {
        options: [
          '  std::size_t b = Hash{}(key) % buckets_.size();',
          '  std::size_t b = Hash{}(key);',
          '  std::size_t b = key % buckets_.size();',
        ],
        answer: 0,
        explain: 'Map the full hash into the bucket range. Not every key type supports `%` directly — hash first.',
      },
      {
        options: ['  for (Node* n = buckets_[b]; n; n = n->next)', '  for (Node* n = buckets_[0]; n; n = n->next)', '  for (std::size_t i = 0; i < buckets_.size(); ++i)'],
        answer: 0,
        explain: 'Only the chain of the key’s own bucket needs to be inspected — that is what makes it O(1) on average.',
      },
      {
        options: ['    if (Hash{}(n->key) == Hash{}(key)) return &n->value;', '    if (n->key == key) return &n->value;', '    if (&n->key == &key) return &n->value;'],
        answer: 1,
        explain: 'Equal hashes don’t imply equal keys (collisions). Compare keys with equality.',
      },
      '  return nullptr;',
      '}',
    ],
    explain: 'Lookup = hash, pick bucket, walk the (short) chain comparing keys.',
  },
  {
    type: 'code',
    prompt: 'Complete `insert` (no duplicate keys) including the rehash check, for the same chained map with `size_` and `max_load_ = 1.0`.',
    lang: 'cpp',
    lines: [
      'bool insert(K key, V value) {',
      '  if (find(key)) return false;',
      {
        options: [
          '  if (double(size_ + 1) / buckets_.size() > max_load_)',
          '  if (size_ + 1 > buckets_.size() * 2)',
          '  if (buckets_.size() == size_ * 2)',
        ],
        answer: 0,
        explain: 'Rehash when the load factor after this insert would exceed the maximum.',
      },
      '    rehash(next_prime(2 * buckets_.size()));     // relinks every node into the new array',
      '  std::size_t b = Hash{}(key) % buckets_.size();',
      {
        options: [
          '  buckets_[b] = new Node{std::move(key), std::move(value), buckets_[b]};',
          '  buckets_[b] = new Node{std::move(key), std::move(value), nullptr};',
          '  buckets_[b]->next = new Node{std::move(key), std::move(value), nullptr};',
        ],
        answer: 0,
        explain: 'Push at the front of the chain: the new node’s `next` is the old head. Setting next to nullptr would drop the rest of the chain; the third option crashes on an empty bucket.',
      },
      '  ++size_;',
      '  return true;',
      '}',
    ],
    explain: 'Note the bucket index must be computed **after** a possible rehash, because bucket_count changed.',
  },
];

export default quiz;
