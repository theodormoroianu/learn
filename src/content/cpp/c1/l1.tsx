import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { CodeStepper } from '../../../widgets/cpp/CodeStepper';

export default function Lesson() {
  return (
    <>
      <p>
        Most mainstream languages manage memory with a garbage collector. C++ takes a different path: every object has a
        precisely defined <strong>lifetime</strong>, and the language guarantees that a special function — the{' '}
        <strong>destructor</strong> — runs at the exact moment that lifetime ends. That single guarantee is the
        foundation for everything else in this track: containers, smart pointers, locks, files, sockets.
      </p>

      <h2>Values, not references</h2>
      <p>
        In Python or Java, <code>b = a</code> makes <code>b</code> refer to the <em>same</em> object as{' '}
        <code>a</code>. In C++, objects have <strong>value semantics</strong> by default: <code>b = a</code> creates an
        independent copy.
        <Help title="What exactly is “value semantics”?">
          <p>
            A type has <strong>value semantics</strong> when copying an object produces a new, independent object with
            the same observable value. Afterwards, modifying one never affects the other — just like copying an{' '}
            <code>int</code>.
          </p>
          <p>
            <code>std::string</code>, <code>std::vector</code> and <code>std::map</code> all behave like this: copying a
            vector allocates a <em>new</em> buffer and copies every element into it. This is why passing a big vector{' '}
            <em>by value</em> to a function can be expensive, and why C++ code so often takes parameters as{' '}
            <code>const T&amp;</code>.
          </p>
          <p>
            The opposite is <strong>reference semantics</strong>: the variable is a handle to a shared object. In C++ you
            opt into that explicitly with references (<code>T&amp;</code>), pointers (<code>T*</code>) or shared
            ownership (<code>std::shared_ptr&lt;T&gt;</code>).
          </p>
          <p>
            Value semantics make code much easier to reason about locally: if you hold a value, nobody else can mutate
            it behind your back. The cost of copying is addressed by <em>move semantics</em> (next lesson).
          </p>
        </Help>
      </p>
      <Code>{`
        std::vector<int> a{1, 2, 3};
        std::vector<int> b = a;   // deep copy: b owns its own buffer
        b.push_back(4);           // a is still {1, 2, 3}

        std::vector<int>& r = a;  // a reference: just another name for a
        r.push_back(9);           // a is now {1, 2, 3, 9}
      `}</Code>

      <h2>Storage duration & object lifetime</h2>
      <p>Where an object lives determines when it dies:</p>
      <table>
        <thead>
          <tr>
            <th>Storage</th>
            <th>Created</th>
            <th>Destroyed</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <strong>Automatic</strong> (local variables)
            </td>
            <td>When execution reaches the declaration</td>
            <td>At the closing <code>{'}'}</code> of the enclosing scope — in reverse order of construction</td>
          </tr>
          <tr>
            <td>
              <strong>Dynamic</strong> (<code>new</code>)
            </td>
            <td>
              At <code>new T(...)</code>
            </td>
            <td>
              Only at <code>delete p</code> — never automatically
            </td>
          </tr>
          <tr>
            <td>
              <strong>Static</strong> (globals, <code>static</code>)
            </td>
            <td>Before <code>main</code> (or on first use for function-local statics)</td>
            <td>After <code>main</code> returns</td>
          </tr>
          <tr>
            <td>
              <strong>Member / element</strong>
            </td>
            <td>Right before the owner’s constructor body runs</td>
            <td>Right after the owner’s destructor body runs</td>
          </tr>
        </tbody>
      </table>
      <p>
        The <em>reverse order</em> rule matters: objects declared later may depend on earlier ones, so they are torn
        down first. Step through the example below and watch the stack of live objects.
      </p>

      <CodeStepper
        title="Lifetimes: step through the scopes"
        code={`
          struct Noisy {
            std::string name;
            Noisy(std::string n) : name(n) { log("ctor ", name); }
            ~Noisy()                       { log("dtor ", name); }
          };

          int main() {
            Noisy a{"a"};
            {
              Noisy b{"b"};
              Noisy c{"c"};
            }
            auto* d = new Noisy{"d"};
            Noisy e{"e"};
            delete d;
          }
        `}
        steps={[
          { line: 7, live: [], note: 'enter main()' },
          { line: 8, live: [{ name: 'a' }], note: 'ctor a' },
          { line: 9, live: [{ name: 'a' }], note: 'enter inner scope' },
          { line: 10, live: [{ name: 'a' }, { name: 'b' }], note: 'ctor b' },
          { line: 11, live: [{ name: 'a' }, { name: 'b' }, { name: 'c' }], note: 'ctor c' },
          { line: 12, live: [{ name: 'a' }, { name: 'b' }], note: 'scope ends → dtor c (reverse order!)' },
          { line: 12, live: [{ name: 'a' }], note: 'dtor b' },
          { line: 13, live: [{ name: 'a' }, { name: 'd', heap: true, detail: 'owned by nobody' }], note: 'ctor d on the heap' },
          { line: 14, live: [{ name: 'a' }, { name: 'd', heap: true, detail: 'owned by nobody' }, { name: 'e' }], note: 'ctor e' },
          { line: 15, live: [{ name: 'a' }, { name: 'e' }], note: 'delete d → dtor d, memory freed' },
          { line: 16, live: [{ name: 'a' }], note: 'main ends → dtor e' },
          { line: 16, live: [], note: 'dtor a' },
        ]}
        help={
          <>
            <p>
              Each press of <strong>Step</strong> advances execution. The highlighted line is what is executing; the
              right panel shows which objects are alive.
            </p>
            <p>
              Notice that <code>d</code> lives on the heap and survives the scope boundaries: nothing destroys it until
              the explicit <code>delete</code>. If that line were missing, or an exception were thrown before it, the
              object would leak — its destructor would <em>never</em> run. This is precisely the problem RAII solves.
            </p>
          </>
        }
      />

      <h2>RAII: Resource Acquisition Is Initialization</h2>
      <p>
        The unfortunately-named <strong>RAII</strong> idiom says: tie every resource to the lifetime of an object.
        Acquire the resource in the constructor, release it in the destructor. Then the compiler’s lifetime rules
        guarantee the release — on normal return, early <code>return</code>, <code>break</code>, and{' '}
        <strong>exceptions</strong>.
        <Help title="Why RAII is exception-safe: stack unwinding">
          <p>
            When an exception is thrown, the runtime searches up the call stack for a matching <code>catch</code>. As it
            leaves each scope, it destroys every fully-constructed automatic object in that scope, in reverse order.
            This process is called <strong>stack unwinding</strong>.
          </p>
          <p>
            Because destructors run during unwinding, any resource owned by an RAII object is released even though the
            normal code path was abandoned. Manual cleanup code like <code>fclose(f)</code> at the bottom of a function
            would simply be skipped.
          </p>
          <p>
            Two consequences:
          </p>
          <ul>
            <li>
              Destructors should not throw. Since C++11 they are implicitly <code>noexcept</code>; if one throws during
              unwinding, <code>std::terminate</code> is called.
            </li>
            <li>
              If a constructor throws, the object never existed, so <em>its</em> destructor does not run — but the
              destructors of its already-constructed members and bases do. That’s why each resource should be owned by
              its own member object.
            </li>
          </ul>
        </Help>
      </p>
      <Code title="file_handle.hpp" hl={[4, 7]}>{`
        class File {
        public:
          explicit File(const char* path, const char* mode)
            : f_(std::fopen(path, mode)) {             // acquire
            if (!f_) throw std::runtime_error("open failed");
          }
          ~File() { if (f_) std::fclose(f_); }          // release

          File(const File&) = delete;                   // a file handle is not copyable
          File& operator=(const File&) = delete;

          std::FILE* get() const { return f_; }
        private:
          std::FILE* f_;
        };

        void write_report() {
          File out("report.txt", "w");
          compute_and_write(out.get());   // may throw — the file is still closed
        }                                 // ~File() runs here, always
      `}</Code>
      <p>
        The standard library is RAII all the way down: <code>std::vector</code> owns a heap buffer,{' '}
        <code>std::unique_ptr</code> owns a heap object, <code>std::lock_guard</code> owns a mutex lock,{' '}
        <code>std::fstream</code> owns a file, <code>std::jthread</code> owns a thread.
      </p>

      <Callout kind="tip" title="Rule of thumb">
        If you ever write <code>new</code>/<code>delete</code>, <code>lock</code>/<code>unlock</code> or{' '}
        <code>open</code>/<code>close</code> in pairs in application code, there is almost certainly an RAII type that
        should be doing it for you.
      </Callout>

      <h2>The special member functions</h2>
      <p>
        A class controls its lifetime through six <strong>special member functions</strong>, which the compiler can
        generate for you:
      </p>
      <Code>{`
        struct T {
          T();                          // default constructor
          ~T();                         // destructor
          T(const T&);                  // copy constructor
          T& operator=(const T&);       // copy assignment
          T(T&&) noexcept;              // move constructor      (C++11)
          T& operator=(T&&) noexcept;   // move assignment       (C++11)
        };
      `}</Code>
      <p>
        The compiler-generated versions simply apply the same operation to each base and member, in declaration order
        (destruction: reverse order). For a class whose members are all well-behaved RAII types, that is exactly right.
        <Help title="When does the compiler generate (or not generate) them?">
          <p>The rules are intricate, but the important ones are:</p>
          <ul>
            <li>
              The <strong>default constructor</strong> is generated only if you declare no constructors at all.
            </li>
            <li>
              The <strong>move operations</strong> are generated only if you declare none of: copy constructor, copy
              assignment, move operations, or destructor. Declaring a destructor (even <code>= default</code>) silently
              disables implicit moves — copies are used instead, which is correct but may be slow.
            </li>
            <li>
              Declaring a move operation makes the implicit <strong>copy operations</strong> deleted.
            </li>
            <li>
              The copy operations are still generated when you declare a destructor, but this is deprecated — a hint
              that you probably need to write them yourself (Rule of Three).
            </li>
          </ul>
          <p>
            You can always be explicit with <code>= default</code> (please generate it) or <code>= delete</code>{' '}
            (forbid it).
          </p>
        </Help>
      </p>

      <h3>Rule of Three / Five</h3>
      <p>
        If a class <em>directly</em> manages a resource, the generated copy is wrong: it copies the raw handle, and
        now two objects will both release it — a <strong>double free</strong>. So if you need a custom destructor, you
        almost certainly need custom (or deleted) copy operations too — the <strong>Rule of Three</strong>. With C++11
        moves added, it becomes the <strong>Rule of Five</strong>.
      </p>
      <Code hl={[5]}>{`
        struct Buffer {             // BROKEN: has a destructor but default copy
          int* data;
          explicit Buffer(std::size_t n) : data(new int[n]) {}
          ~Buffer() { delete[] data; }
        };                          // Buffer b2 = b1;  →  both delete[] the same pointer!
      `}</Code>

      <h3>Rule of Zero</h3>
      <p>
        The modern guidance is the <strong>Rule of Zero</strong>: classes that model business logic should declare{' '}
        <em>none</em> of the special members. Delegate ownership to members that already know how to manage themselves.
      </p>
      <Code>{`
        struct Buffer {                       // correct copy, move and destruction for free
          std::vector<int> data;
          explicit Buffer(std::size_t n) : data(n) {}
        };

        struct Connection {
          std::string host;
          std::unique_ptr<Socket> socket;     // move-only member ⇒ Connection is move-only
        };
      `}</Code>
      <Callout kind="info" title="Write resource classes rarely">
        Only small, dedicated <em>resource-owning</em> classes (like <code>File</code> above, or your own container)
        should follow the Rule of Five. Everything else follows the Rule of Zero by composing them.
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'In what order are `x`, `y`, `z` destroyed when `f` returns?',
    code: `void f() {\n  Widget x;\n  Widget y;\n  Widget z;\n}`,
    options: ['x, y, z', 'z, y, x', 'Unspecified — it depends on the compiler', 'They are destroyed by the garbage collector later'],
    answer: 1,
    explain: 'Automatic objects are destroyed in **reverse** order of construction, so later objects (which may depend on earlier ones) go first.',
  },
  {
    type: 'mcq',
    prompt: 'An exception is thrown inside `compute()`. What happens to `lock`?',
    code: `void update(std::mutex& m) {\n  std::lock_guard<std::mutex> lock(m);\n  compute();   // throws\n}`,
    options: [
      'The mutex stays locked forever — a deadlock waiting to happen',
      'The mutex is unlocked during stack unwinding when `~lock_guard` runs',
      'The program calls std::terminate immediately',
      'It depends on whether `compute` is noexcept',
    ],
    answer: 1,
    explain: 'During stack unwinding every fully-constructed automatic object is destroyed. `lock_guard`’s destructor unlocks the mutex — that is the whole point of RAII.',
  },
  {
    type: 'mcq',
    prompt: 'A class holds a raw owning pointer and defines only a destructor that deletes it. What goes wrong with `B b2 = b1;`?',
    options: [
      'Compile error: the copy constructor is not generated',
      'b2 gets its own deep copy of the pointee',
      'Both objects hold the same pointer and both delete it — a double free',
      'Nothing; the destructor is smart enough to detect sharing',
    ],
    answer: 2,
    explain: 'The implicit copy constructor copies the pointer value (a shallow copy). Both destructors then `delete` the same address: undefined behaviour. This is why the Rule of Three exists.',
  },
  {
    type: 'mcq',
    prompt: 'Which statements about the **Rule of Zero** are true?',
    options: [
      'Business-logic classes should not declare any special member functions',
      'Ownership is delegated to members such as `std::vector`, `std::string`, `std::unique_ptr`',
      'It means a class should have zero data members',
      'A class with a `std::unique_ptr` member becomes move-only automatically',
    ],
    answer: [0, 1, 3],
    explain: 'The Rule of Zero is about **not writing** destructors/copy/move by hand. The generated members do the right thing when each member manages itself; a move-only member makes the generated copy operations deleted.',
  },
  {
    type: 'code',
    prompt: 'Complete this minimal RAII wrapper around a C-style socket handle. It must close the handle exactly once and must not be copyable.',
    lang: 'cpp',
    lines: [
      'class Socket {',
      'public:',
      {
        options: ['  explicit Socket(int fd) : fd_(fd) {}', '  Socket(int fd) { fd_ = open_socket(); close(fd); }', '  explicit Socket(int fd) : fd_(-1) {}'],
        answer: 0,
        explain: 'The constructor takes ownership of the handle it is given. `explicit` prevents accidental implicit conversions from `int`.',
      },
      {
        options: ['  ~Socket() { close(fd_); fd_ = 0; }', '  ~Socket() { if (fd_ >= 0) close(fd_); }', '  void destroy() { close(fd_); }'],
        answer: 1,
        explain: 'Release happens in the destructor, guarded against an invalid handle. A separate `destroy()` would rely on callers remembering to call it — the opposite of RAII.',
      },
      {
        options: ['  Socket(const Socket&) = default;', '  Socket(const Socket&) = delete;', '  Socket(const Socket& o) : fd_(o.fd_) {}'],
        answer: 1,
        explain: 'Copying would create two owners of the same handle and close it twice. Deleting the copy constructor turns that bug into a compile error.',
      },
      '  Socket& operator=(const Socket&) = delete;',
      '  int get() const { return fd_; }',
      'private:',
      '  int fd_;',
      '};',
    ],
    explain: 'Acquire in the constructor, release in the destructor, forbid copies. (In the next lesson you’ll add a move constructor so a Socket can be returned from functions.)',
  },
];
