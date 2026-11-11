import { useState } from 'react';
import { Cpu } from 'lucide-react';
import type { Question } from '../../types';
import { Code, Tokens } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { Widget } from '../../../components/ui/Widget';
import { Segmented } from '../../../components/ui/Controls';

const ASM = {
  virtual: `; total += s->area();   (s is Shape*)
mov   rax, [rdi]          ; load vptr from the object
call  [rax + 16]          ; indirect call through vtable slot #2
addsd xmm1, xmm0          ; accumulate
; → cannot inline, needs branch prediction on the target,
;   blocks auto-vectorisation of the loop`,
  crtp: `; total += s.area();    (s is Circle, via ShapeBase<Circle>)
movsd xmm0, [rdi]         ; load r
mulsd xmm0, xmm0          ; r*r
mulsd xmm0, [pi]          ; * pi       ← area() fully inlined
addsd xmm1, xmm0
; → no call at all; the loop can be unrolled & vectorised`,
};

function DispatchWidget() {
  const [mode, setMode] = useState<'virtual' | 'crtp'>('virtual');
  return (
    <Widget
      title="What the compiler emits: virtual vs. CRTP"
      icon={<Cpu />}
      help={
        <>
          <p>
            Simplified x86-64 for the body of <code>for (auto&amp; s : shapes) total += s.area();</code>.
          </p>
          <p>
            With <strong>virtual</strong> dispatch the target function is only known at runtime: the CPU loads the vtable
            pointer from the object, loads the function pointer from the vtable, and performs an indirect call. Modern
            branch predictors make this cheap when the target is predictable (~1–3 ns), but the real cost is that the
            compiler can’t <em>inline</em> across the call — so no constant folding, no vectorisation.
          </p>
          <p>
            With <strong>CRTP</strong> the derived type is a template argument, so <code>static_cast&lt;Derived*&gt;(this)-&gt;area_impl()</code>{' '}
            is an ordinary direct call that the optimiser inlines away entirely.
          </p>
          <p>
            Trade-off: CRTP gives you no common base type — you can’t put a <code>Circle</code> and a <code>Square</code>{' '}
            in one <code>std::vector&lt;ShapeBase*&gt;</code>, because <code>ShapeBase&lt;Circle&gt;</code> and{' '}
            <code>ShapeBase&lt;Square&gt;</code> are unrelated types.
          </p>
        </>
      }
    >
      <Segmented
        value={mode}
        onChange={setMode}
        options={[
          { value: 'virtual', label: 'virtual function' },
          { value: 'crtp', label: 'CRTP' },
        ]}
      />
      <div className="code-block">
        <pre>
          <Tokens code={ASM[mode]} lang="text" />
        </pre>
      </div>
    </Widget>
  );
}

export default function Lesson() {
  return (
    <>
      <p>
        The <strong>Curiously Recurring Template Pattern</strong> (CRTP) is a class that derives from a template
        instantiated with <em>itself</em>:
      </p>
      <Code>{`
        template <class Derived>
        class Base { /* ... can use Derived ... */ };

        class Widget : public Base<Widget> { /* ... */ };   // "curiously recurring"
      `}</Code>
      <p>
        It looks circular, but it’s legal: inside <code>Base&lt;Widget&gt;</code>’s member functions,{' '}
        <code>Widget</code> is complete by the time they’re instantiated. The base class therefore knows the exact type
        of the most-derived object at <strong>compile time</strong> — and can call into it without virtual functions.
        <Help title="Why the incomplete type isn’t a problem">
          <p>
            When the compiler processes <code>class Widget : public Base&lt;Widget&gt;</code>, it instantiates the{' '}
            <em>class definition</em> of <code>Base&lt;Widget&gt;</code> while <code>Widget</code> is still incomplete.
            That’s fine as long as the class definition doesn’t need <code>Widget</code>’s size or members — e.g. no
            data member of type <code>Derived</code>, no <code>sizeof(Derived)</code>, no{' '}
            <code>typename Derived::value_type</code> at class scope.
          </p>
          <p>
            Member function <em>bodies</em> of a class template are only instantiated when called, which happens after{' '}
            <code>Widget</code> is complete. So <code>static_cast&lt;Derived&amp;&gt;(*this).foo()</code> in a body is
            fine.
          </p>
          <p>
            Common gotcha: trying to use <code>typename Derived::some_type</code> in the base’s declaration (e.g. a
            return type). That fails — pass the type as an extra template parameter or use a traits class instead.
          </p>
        </Help>
      </p>

      <h2>Static polymorphism</h2>
      <Code hl={[4, 5]}>{`
        template <class Derived>
        struct Shape {
          double area() const {
            // "downcast" to the real type, known at compile time — no vtable
            return static_cast<const Derived&>(*this).area_impl();
          }
          void describe() const { std::println("area = {}", area()); }  // shared logic in the base
        };

        struct Circle : Shape<Circle> {
          double r;
          double area_impl() const { return std::numbers::pi * r * r; }
        };
        struct Square : Shape<Square> {
          double s;
          double area_impl() const { return s * s; }
        };

        template <class S>
        double total_area(const std::vector<S>& shapes) {   // works with any Shape<...>
          double t = 0;
          for (const auto& s : shapes) t += s.area();       // fully inlined
          return t;
        }
      `}</Code>
      <DispatchWidget />
      <Callout kind="info" title="When to use which">
        Use <strong>virtual functions</strong> when the set of types is open and you need heterogeneous collections at
        runtime (plugins, strategies loaded from config). Use <strong>CRTP</strong> (or plain templates/concepts) when
        the type is known at compile time and the call is on a hot path — e.g. a market-data handler called millions of
        times per second.
      </Callout>

      <h2>Mixins: inject behaviour into the derived class</h2>
      <p>The second big use of CRTP is adding functionality defined in terms of the derived class’s interface.</p>
      <Code>{`
        // Give any class with operator< the other comparison operators (pre-C++20 style)
        template <class D>
        struct Ordered {
          friend bool operator>(const D& a, const D& b)  { return b < a; }
          friend bool operator<=(const D& a, const D& b) { return !(b < a); }
          friend bool operator>=(const D& a, const D& b) { return !(a < b); }
        };
        struct Price : Ordered<Price> {
          std::int64_t ticks;
          friend bool operator<(const Price& a, const Price& b) { return a.ticks < b.ticks; }
        };

        // Per-type instance counter: each Derived gets its OWN static counters
        template <class D>
        struct Counted {
          inline static std::atomic<int> alive{0};
          Counted()  { ++alive; }
          Counted(const Counted&) { ++alive; }
          ~Counted() { --alive; }
        };
        struct Order : Counted<Order> {};
        struct Fill  : Counted<Fill>  {};     // Counted<Order>::alive and Counted<Fill>::alive are distinct
      `}</Code>
      <p>
        You have already used a CRTP mixin: <code>std::enable_shared_from_this&lt;T&gt;</code> needs <code>T</code> so
        that its internal <code>weak_ptr&lt;T&gt;</code> and <code>shared_from_this()</code> return the right type.
        Other standard examples: <code>std::ranges::view_interface&lt;D&gt;</code>, which gives your view{' '}
        <code>empty()</code>, <code>front()</code>, <code>operator[]</code> etc. based on your <code>begin()</code>/
        <code>end()</code>.
      </p>

      <h2>Pitfalls</h2>
      <ul>
        <li>
          <strong>Wrong derived argument</strong>: <code>struct B : Shape&lt;A&gt;</code> compiles and casts to the wrong
          type — undefined behaviour. Defend with a private constructor and <code>friend Derived;</code> in the base.
        </li>
        <li>
          <strong>Infinite recursion</strong>: if the base calls <code>derived().area()</code> and the derived class
          forgets to define it, the base’s own <code>area()</code> is found → it calls itself forever. Name the
          customisation point differently (<code>area_impl</code>).
        </li>
        <li>
          <strong>No common base</strong>: <code>Shape&lt;Circle&gt;</code> and <code>Shape&lt;Square&gt;</code> are
          unrelated; you can’t store them together without type erasure (next lesson).
        </li>
      </ul>
      <Code>{`
        template <class D>
        class Shape {
          Shape() = default;
          friend D;                 // only D can construct Shape<D> → "struct B : Shape<A>" fails to compile
          const D& derived() const { return static_cast<const D&>(*this); }
        public:
          double area() const { return derived().area_impl(); }
        };
      `}</Code>

      <h2>C++23: deducing this</h2>
      <p>
        C++23’s <strong>explicit object parameter</strong> lets a member function deduce the type of the object it’s
        called on, which removes the need for CRTP in many cases:
      </p>
      <Code>{`
        struct Shape {
          template <class Self>
          double area(this const Self& self) { return self.area_impl(); }   // Self = Circle when called on a Circle
          void describe(this const auto& self) { std::println("area = {}", self.area()); }
        };
        struct Circle : Shape { double r; double area_impl() const { return 3.14159 * r * r; } };

        Circle c{.r = 2};
        c.describe();      // Self deduced as Circle — static dispatch, no template base needed
      `}</Code>
      <p>
        <code>Shape</code> is now an ordinary class, yet its members see the most-derived type. Deducing{' '}
        <code>this</code> also eliminates duplicated const/non-const/&amp;&amp; overloads of accessors.
      </p>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What makes CRTP faster than virtual functions on hot paths?',
    options: [
      'It uses a smaller vtable',
      'The derived type is known at compile time, so calls are direct and can be inlined',
      'It avoids constructors',
      'It stores functions in registers',
    ],
    answer: 1,
    explain: 'No vtable load or indirect call, and — more importantly — the optimiser can inline and vectorise.',
  },
  {
    type: 'mcq',
    prompt: 'Why can’t you put a `Circle` and a `Square` (both CRTP-derived from `Shape<…>`) in one `std::vector<Shape*>`?',
    options: [
      'Shape is abstract',
      '`Shape<Circle>` and `Shape<Square>` are different, unrelated types — there is no single `Shape` type',
      'Because vectors can’t hold pointers',
      'You can, with a static_cast',
    ],
    answer: 1,
    explain: 'Each instantiation is a separate class. Heterogeneous storage needs virtual functions, std::variant, or type erasure.',
  },
  {
    type: 'mcq',
    prompt: 'In `template <class D> struct Counted { inline static int alive = 0; };`, how many `alive` counters exist if `Order` and `Fill` both derive from `Counted<their own type>`?',
    options: ['1, shared', '2, one per instantiation', '0, statics aren’t allowed in templates', 'One per object'],
    answer: 1,
    explain: 'Static members are per class, and `Counted<Order>` and `Counted<Fill>` are distinct classes.',
  },
  {
    type: 'mcq',
    prompt: 'Which standard facility is a CRTP mixin?',
    options: ['`std::enable_shared_from_this<T>`', '`std::vector<T>`', '`std::function<R(Args...)>`', '`std::ranges::view_interface<D>`'],
    answer: [0, 3],
    explain: 'Both take the derived class as a template argument to provide functionality written in terms of it.',
  },
  {
    type: 'code',
    prompt: 'Complete a CRTP base that gives any derived class a `clone()` returning `std::unique_ptr<Derived>`.',
    lang: 'cpp',
    lines: [
      {
        options: ['template <class Derived>', 'template <class Base>', 'template <class... Derived>'],
        answer: 0,
        explain: 'The base is parameterised on the class that derives from it.',
      },
      'struct Cloneable {',
      '  std::unique_ptr<Derived> clone() const {',
      {
        options: [
          '    return std::make_unique<Derived>(static_cast<const Derived&>(*this));',
          '    return std::make_unique<Derived>(*this);',
          '    return std::unique_ptr<Derived>(dynamic_cast<Derived*>(this));',
        ],
        answer: 0,
        explain: 'Downcast `*this` to the derived type and copy-construct it. Passing `*this` directly would try to construct a Derived from a base reference; dynamic_cast would not copy at all (and requires a polymorphic type).',
      },
      '  }',
      '};',
      {
        options: ['struct Order : Cloneable<Order> {', 'struct Order : Cloneable<Cloneable> {', 'struct Order : Cloneable {'],
        answer: 0,
        explain: 'The derived class passes itself — the “curiously recurring” part.',
      },
      '  std::int64_t id; double px;',
      '};',
    ],
    explain: 'One generic implementation, no virtual functions, and `clone()` returns the precise type.',
  },
];
