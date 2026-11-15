import type { TrackMeta } from '../types';

export const cppTrack: TrackMeta = {
  id: 'cpp',
  title: 'Modern C++',
  tagline: 'How modern C++ really works — down to the bytes.',
  description:
    'Value semantics, RAII and move semantics; how the standard containers and smart pointers are actually implemented; then templates, concepts, CRTP, type erasure and the memory model.',
  chapters: [
    {
      id: 'modern',
      title: 'Modern C++ Essentials',
      summary: 'Object lifetime, RAII, move semantics and the modern language toolkit.',
      lessons: [
        { id: 'raii', title: 'Value semantics, RAII & the Rule of Zero', summary: 'Object lifetime, destructors and why C++ has no garbage collector.', minutes: 14, load: () => import('./c1/l1') },
        { id: 'move', title: 'Move semantics & value categories', summary: 'lvalues, rvalues, std::move and why noexcept matters.', minutes: 18, requires: ['modern/raii'], load: () => import('./c1/l2') },
        { id: 'toolkit', title: 'The modern toolkit', summary: 'auto, lambdas & closures, structured bindings, optional, variant, string_view.', minutes: 15, requires: ['modern/raii'], load: () => import('./c1/l3') },
      ],
      loadQuiz: () => import('./c1/quiz'),
    },
    {
      id: 'containers',
      title: 'Containers Under the Hood',
      summary: 'How std::vector, deque, string, map and unordered_map are implemented.',
      lessons: [
        { id: 'vector', title: 'std::vector internals', summary: 'Three pointers, geometric growth, amortised O(1) and iterator invalidation.', minutes: 20, requires: ['modern/move'], load: () => import('./c2/l1') },
        { id: 'sequences', title: 'string, array, deque & list', summary: 'Small-string optimisation, chunked deques and node-based lists.', minutes: 14, requires: ['containers/vector'], load: () => import('./c2/l2') },
        { id: 'associative', title: 'map & unordered_map', summary: 'Red-black trees, hash buckets, load factors and rehashing.', minutes: 16, requires: ['containers/vector'], load: () => import('./c2/l3') },
      ],
      loadQuiz: () => import('./c2/quiz'),
    },
    {
      id: 'smart-pointers',
      title: 'Smart Pointers',
      summary: 'Ownership in types: unique_ptr, shared_ptr, weak_ptr — and how to build them.',
      lessons: [
        { id: 'unique', title: 'unique_ptr: zero-cost ownership', summary: 'Exclusive ownership, custom deleters and the empty-base optimisation.', minutes: 13, requires: ['modern/move'], load: () => import('./c3/l1') },
        { id: 'shared', title: 'shared_ptr & the control block', summary: 'Atomic reference counts, make_shared and the aliasing constructor.', minutes: 18, requires: ['smart-pointers/unique'], load: () => import('./c3/l2') },
        { id: 'weak', title: 'weak_ptr, cycles & enable_shared_from_this', summary: 'Breaking cycles, observing lifetimes and thread-safety guarantees.', minutes: 13, requires: ['smart-pointers/shared'], load: () => import('./c3/l3') },
      ],
      loadQuiz: () => import('./c3/quiz'),
    },
    {
      id: 'templates',
      title: 'Templates & Generic Programming',
      summary: 'Deduction, perfect forwarding, SFINAE, concepts and compile-time computation.',
      lessons: [
        { id: 'deduction', title: 'Templates, deduction & perfect forwarding', summary: 'How T is deduced, forwarding references and reference collapsing.', minutes: 17, requires: ['modern/move', 'modern/toolkit'], load: () => import('./c4/l1') },
        { id: 'concepts', title: 'From SFINAE to Concepts', summary: 'Type traits, enable_if, if constexpr and C++20 concepts.', minutes: 16, requires: ['templates/deduction'], load: () => import('./c4/l2') },
        { id: 'variadic', title: 'Variadic templates & constexpr', summary: 'Parameter packs, fold expressions, constexpr and consteval.', minutes: 14, requires: ['templates/deduction'], load: () => import('./c4/l3') },
      ],
      loadQuiz: () => import('./c4/quiz'),
    },
    {
      id: 'advanced',
      title: 'Advanced Idioms & Performance',
      summary: 'CRTP, type erasure, virtual dispatch costs and the C++ memory model.',
      lessons: [
        { id: 'crtp', title: 'The Curiously Recurring Template Pattern', summary: 'Static polymorphism, mixins and C++23 deducing this.', minutes: 15, requires: ['templates/deduction'], load: () => import('./c5/l1') },
        { id: 'type-erasure', title: 'Virtual dispatch & type erasure', summary: 'vtables, std::function, std::any and small-buffer optimisation.', minutes: 17, requires: ['smart-pointers/unique', 'templates/deduction'], load: () => import('./c5/l2') },
        { id: 'memory-model', title: 'Atomics & the memory model', summary: 'Data races, memory orders, false sharing and lock-free basics.', minutes: 18, requires: ['smart-pointers/shared'], load: () => import('./c5/l3') },
      ],
      loadQuiz: () => import('./c5/quiz'),
    },
  ],
};
