import { useState } from 'react';
import { motion } from 'motion/react';
import { Network } from 'lucide-react';
import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { Widget } from '../../../components/ui/Widget';
import { Segmented } from '../../../components/ui/Controls';

function VtableDiagram() {
  const [obj, setObj] = useState<'circle' | 'square'>('circle');
  const vt = {
    circle: ['Circle::~Circle()', 'Circle::~Circle() [deleting]', 'Circle::area()', 'Shape::name()'],
    square: ['Square::~Square()', 'Square::~Square() [deleting]', 'Square::area()', 'Square::name()'],
  }[obj];
  const fields = obj === 'circle' ? ['r = 2.0'] : ['side = 3.0'];
  return (
    <Widget
      title="Objects, vptrs and vtables"
      icon={<Network />}
      help={
        <>
          <p>
            Every object of a polymorphic class starts (in the Itanium ABI used by GCC/Clang) with a hidden{' '}
            <strong>vptr</strong> pointing to its class’s <strong>vtable</strong>: a static, read-only array of function
            pointers shared by all objects of that class, plus RTTI information at a negative offset.
          </p>
          <p>
            A virtual call <code>s-&gt;area()</code> compiles to: load the vptr from the object, load slot #2 from the
            vtable, call it indirectly. Slot positions are fixed by the declaration order in the base, so the caller
            doesn’t need to know the dynamic type.
          </p>
          <p>
            The two destructor entries exist because the Itanium ABI uses a “complete object destructor” and a
            “deleting destructor” (which also calls <code>operator delete</code>, used by <code>delete p</code>).
          </p>
          <p>
            Note <code>Circle</code> doesn’t override <code>name()</code>, so its slot points to <code>Shape::name()</code>.
          </p>
        </>
      }
    >
      <Segmented
        value={obj}
        onChange={setObj}
        options={[
          { value: 'circle', label: 'Circle object' },
          { value: 'square', label: 'Square object' },
        ]}
      />
      <div className="row" style={{ alignItems: 'flex-start', marginTop: 14, gap: 24 }}>
        <motion.div layout className="obj-box" style={{ minWidth: 170 }}>
          <div className="title">{obj} object (heap)</div>
          <div style={{ color: 'var(--c3)' }}>vptr → vtable for {obj === 'circle' ? 'Circle' : 'Square'}</div>
          {fields.map((f) => (
            <div key={f}>{f}</div>
          ))}
        </motion.div>
        <motion.div key={obj} className="obj-box" initial={{ opacity: 0, x: 20 }} animate={{ opacity: 1, x: 0 }} style={{ minWidth: 240 }}>
          <div className="title">vtable for {obj === 'circle' ? 'Circle' : 'Square'} (.rodata)</div>
          <div className="muted">[-1] typeinfo for {obj === 'circle' ? 'Circle' : 'Square'}</div>
          {vt.map((f, i) => (
            <div key={i} style={i === 2 ? { color: 'var(--accent-text)', fontWeight: 700 } : undefined}>
              [{i}] {f} {i === 2 && '← s->area()'}
            </div>
          ))}
        </motion.div>
      </div>
    </Widget>
  );
}

export default function Lesson() {
  return (
    <>
      <p>
        Runtime polymorphism lets one piece of code work with many types chosen at runtime. C++ offers two flavours:
        classic <strong>inheritance + virtual functions</strong>, and <strong>type erasure</strong>, which gives value
        semantics and works with types that share no base class at all. <code>std::function</code>,{' '}
        <code>std::any</code> and <code>shared_ptr</code>’s deleter are all type erasure.
      </p>

      <h2>How virtual dispatch works</h2>
      <VtableDiagram />
      <Code>{`
        struct Shape {
          virtual ~Shape() = default;           // ALWAYS virtual if deleting through a base pointer
          virtual double area() const = 0;      // pure virtual: Shape is abstract
          virtual std::string name() const { return "shape"; }
        };
        struct Circle final : Shape {           // final: enables devirtualisation
          double r;
          double area() const override { return std::numbers::pi * r * r; }
        };
      `}</Code>
      <p>Costs to be aware of:</p>
      <ul>
        <li>
          <strong>Size</strong>: +8 bytes per object for the vptr.
        </li>
        <li>
          <strong>Indirect call</strong>: cheap when predictable, ~15–20 cycles when mispredicted.
        </li>
        <li>
          <strong>No inlining</strong> unless the compiler can prove the dynamic type (devirtualisation —{' '}
          <code>final</code> helps).
        </li>
        <li>
          <strong>Ownership</strong>: polymorphic objects usually live on the heap behind pointers — allocation and
          pointer chasing.
        </li>
      </ul>

      <h2>Type erasure: polymorphism without inheritance</h2>
      <p>
        Inheritance forces every type to derive from your interface — impossible for <code>int</code>, lambdas, or a
        third-party class. Type erasure flips it: the <em>wrapper</em> internally creates a small hierarchy for any type
        that has the right operations. This is Sean Parent’s “concept / model” technique:
      </p>
      <Code title="any_shape.hpp" hl={[3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14]}>{`
        class AnyShape {
          // internal interface ("concept")
          struct Concept {
            virtual ~Concept() = default;
            virtual double area() const = 0;
            virtual std::unique_ptr<Concept> clone() const = 0;
          };
          // implementation for ANY type T that has area() ("model")
          template <class T>
          struct Model final : Concept {
            T value;
            explicit Model(T v) : value(std::move(v)) {}
            double area() const override { return value.area(); }
            std::unique_ptr<Concept> clone() const override { return std::make_unique<Model>(*this); }
          };
          std::unique_ptr<Concept> self_;
        public:
          template <class T>
          AnyShape(T v) : self_(std::make_unique<Model<T>>(std::move(v))) {}     // erase T here
          AnyShape(const AnyShape& o) : self_(o.self_->clone()) {}              // value semantics!
          AnyShape(AnyShape&&) noexcept = default;
          AnyShape& operator=(AnyShape o) noexcept { std::swap(self_, o.self_); return *this; }
          double area() const { return self_->area(); }
        };

        struct Circle { double r; double area() const { return 3.14159 * r * r; } };   // no base class!
        struct Rect   { double w, h; double area() const { return w * h; } };

        std::vector<AnyShape> shapes{Circle{1}, Rect{2, 3}};    // heterogeneous, value-semantic container
      `}</Code>
      <p>
        The type <code>T</code> is known only inside the templated constructor; afterwards, it’s “erased” behind the{' '}
        <code>Concept</code> interface. Users get a regular value type: copyable, storable in vectors, no pointers or
        inheritance in sight.
      </p>

      <h2>std::function and the small-buffer optimisation</h2>
      <p>
        <code>std::function&lt;R(Args...)&gt;</code> is exactly this pattern for “anything callable with this
        signature”. To avoid a heap allocation for every lambda, implementations reserve a small inline buffer inside
        the <code>std::function</code> object itself — the <strong>small-buffer optimisation (SBO)</strong>.
        <Help title="SBO sizes and when std::function allocates">
          <ul>
            <li>
              <code>sizeof(std::function&lt;void()&gt;)</code> is 32 bytes in libstdc++ and libc++ (48 in libc++’s newer
              ABI, 64 in MSVC).
            </li>
            <li>
              libstdc++ stores a callable inline only if it fits in 16 bytes (two pointers) <em>and</em> is nothrow
              move-constructible (and suitably aligned). A lambda capturing three <code>double</code>s (24 bytes) already
              allocates.
            </li>
            <li>
              Function pointers and member-function pointers always fit.
            </li>
            <li>
              Instead of a real vtable, implementations typically store one or two plain function pointers (a “manager”
              for copy/move/destroy and an “invoker” for calls) — a hand-rolled vtable that avoids an extra
              indirection.
            </li>
          </ul>
          <p>
            Alternatives: <code>std::move_only_function</code> (C++23) supports move-only callables;{' '}
            <code>std::function_ref</code> (C++26) is a non-owning, never-allocating reference to a callable — ideal for
            callback parameters.
          </p>
        </Help>
      </p>
      <Code>{`
        std::function<double(double)> f = [](double x) { return x * 2; };     // small: stored inline
        std::array<double, 8> weights{};
        std::function<double(double)> g = [weights](double x) { return x * weights[0]; };  // 64 bytes: heap allocation

        // Template parameter instead of std::function when the callable doesn't need to be stored:
        template <std::invocable<double> F>
        double apply_all(std::span<const double> xs, F&& f);                    // zero overhead, inlinable
      `}</Code>
      <Callout kind="tip" title="Hot-path advice">
        Don’t take <code>std::function</code> parameters on hot paths just to call them: use a template parameter (or{' '}
        <code>function_ref</code>). Use <code>std::function</code> when you must <em>store</em> heterogeneous callables
        — event handlers, timer callbacks.
      </Callout>

      <h2>std::any and std::variant revisited</h2>
      <table>
        <thead>
          <tr>
            <th />
            <th>Set of types</th>
            <th>Storage</th>
            <th>Dispatch</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Virtual base</td>
            <td>Open (must inherit)</td>
            <td>Usually heap</td>
            <td>vtable</td>
          </tr>
          <tr>
            <td>Type erasure</td>
            <td>Open (any type with the operations)</td>
            <td>Heap or SBO</td>
            <td>vtable/function pointers</td>
          </tr>
          <tr>
            <td>
              <code>std::variant</code>
            </td>
            <td>Closed (listed in the type)</td>
            <td>Inline</td>
            <td>
              <code>std::visit</code> jump table
            </td>
          </tr>
          <tr>
            <td>
              <code>std::any</code>
            </td>
            <td>Anything copyable</td>
            <td>Heap or SBO</td>
            <td>
              Only <code>any_cast</code> to the exact type
            </td>
          </tr>
        </tbody>
      </table>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What does a call through `Shape* s; s->area();` compile to when `area` is virtual?',
    options: [
      'A direct call to Shape::area',
      'Load the vptr from *s, load the function pointer from the vtable slot, indirect call',
      'A switch over all derived types',
      'A hash-table lookup by function name',
    ],
    answer: 1,
    explain: 'Two dependent loads and an indirect call; slot indices are fixed at compile time.',
  },
  {
    type: 'mcq',
    prompt: 'Why must `Shape` have a virtual destructor if you `delete` a `Circle` through a `Shape*`?',
    options: [
      'Otherwise only ~Shape runs (and the deallocation size is wrong): undefined behaviour',
      'Virtual destructors are faster',
      'Otherwise the vtable is not generated',
      'It doesn’t matter',
    ],
    answer: 0,
    explain: 'Deleting a derived object through a base pointer without a virtual destructor is UB.',
  },
  {
    type: 'mcq',
    prompt: 'In the concept/model type-erasure pattern, where is the concrete type T still known?',
    options: ['Everywhere', 'Only inside `Model<T>` and the templated constructor that creates it', 'Only at runtime via typeid', 'Nowhere — it is lost'],
    answer: 1,
    explain: 'The constructor template instantiates Model<T>; everything else talks to the Concept interface.',
  },
  {
    type: 'mcq',
    prompt: 'When does `std::function` typically avoid a heap allocation?',
    options: [
      'Never',
      'When the callable is small enough for the internal buffer (and nothrow-movable)',
      'When the callable is a lambda',
      'Always, it uses alloca',
    ],
    answer: 1,
    explain: 'Small-buffer optimisation: function pointers and lambdas with tiny captures fit; larger closures allocate.',
  },
  {
    type: 'code',
    prompt: 'Complete a minimal type-erased `Task` (move-only, calls `void()`).',
    lang: 'cpp',
    lines: [
      'class Task {',
      '  struct Concept {',
      '    virtual ~Concept() = default;',
      {
        options: ['    virtual void run() = 0;', '    void run();', '    template <class F> virtual void run(F f) = 0;'],
        answer: 0,
        explain: 'The erased interface is a pure virtual function. Virtual function templates are not allowed.',
      },
      '  };',
      '  template <class F>',
      '  struct Model final : Concept {',
      '    F f;',
      '    explicit Model(F fn) : f(std::move(fn)) {}',
      {
        options: ['    void run() override { f(); }', '    void run() override { F{}(); }', '    void run() override { std::invoke(&F::operator()); }'],
        answer: 0,
        explain: 'Forward the call to the stored callable.',
      },
      '  };',
      '  std::unique_ptr<Concept> self_;',
      'public:',
      '  template <class F>',
      {
        options: ['  Task(F f) : self_(std::make_unique<Model<F>>(std::move(f))) {}', '  Task(F f) : self_(new Concept(f)) {}', '  Task(F f) : self_(std::make_unique<Concept>()) {}'],
        answer: 0,
        explain: 'The constructor template is where the type is erased: it creates a `Model<F>`. Concept is abstract and can’t be instantiated.',
      },
      '  void operator()() { self_->run(); }',
      '};',
    ],
    explain: 'This is essentially `std::move_only_function<void()>` without the small-buffer optimisation.',
  },
];
