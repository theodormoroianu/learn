import { useState } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { Braces } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented } from '../../components/ui/Controls';
import { Tokens } from '../../components/ui/Code';
import { Rich } from '../../components/ui/Rich';

type Param = 'T' | 'T&' | 'const T&' | 'T&&';
type Arg = 'x' | 'cx' | 'rx' | '42' | 'std::move(x)';

const ARGS: { value: Arg; label: string; desc: string; lvalue: boolean; c: boolean }[] = [
  { value: 'x', label: 'x', desc: 'int x — lvalue', lvalue: true, c: false },
  { value: 'cx', label: 'cx', desc: 'const int cx — const lvalue', lvalue: true, c: true },
  { value: 'rx', label: 'rx', desc: 'int& rx = x — lvalue (references are “invisible”)', lvalue: true, c: false },
  { value: '42', label: '42', desc: 'prvalue', lvalue: false, c: false },
  { value: 'std::move(x)', label: 'std::move(x)', desc: 'xvalue (an rvalue)', lvalue: false, c: false },
];

function deduce(p: Param, a: Arg): { T: string; param: string; note: string } | { error: string } {
  const info = ARGS.find((x) => x.value === a)!;
  const base = info.c ? 'const int' : 'int';
  switch (p) {
    case 'T':
      return {
        T: 'int',
        param: 'int',
        note: 'By value: the argument is copied, so references and top-level const are dropped (“decay”). This is also how plain `auto` works.',
      };
    case 'T&':
      if (!info.lvalue) return { error: 'An rvalue cannot bind to a non-const lvalue reference `T&`. Deduction succeeds (T = int) but the call is ill-formed.' };
      return { T: base, param: `${base}&`, note: info.c ? 'const is part of the referred-to type, so it is kept in T: you cannot modify cx through the parameter.' : 'T is the referred-to type; the reference-ness of the argument is ignored.' };
    case 'const T&':
      return { T: 'int', param: 'const int&', note: info.lvalue ? 'Binds directly to the lvalue. The const in the pattern absorbs any const of the argument.' : 'const lvalue references can bind to rvalues — the temporary lives until the end of the full-expression.' };
    case 'T&&':
      if (info.lvalue)
        return {
          T: `${base}&`,
          param: `${base}&`,
          note: 'Forwarding reference + lvalue ⇒ T is deduced as an lvalue reference. Then `T&&` = `int& &&` collapses to `int&`.',
        };
      return { T: 'int', param: 'int&&', note: 'Forwarding reference + rvalue ⇒ T is the plain type and the parameter is an rvalue reference.' };
  }
}

/** Interactive template argument deduction table. */
export function DeductionWidget() {
  const [p, setP] = useState<Param>('T&&');
  const [a, setA] = useState<Arg>('x');
  const r = deduce(p, a);
  const code = `template <class T>\nvoid f(${p.replace('T', 'T')} param);\n\nf(${a});`;
  return (
    <Widget
      title="Template argument deduction explorer"
      icon={<Braces />}
      help={
        <>
          <p>
            Pick the shape of the function parameter and the kind of argument. The widget shows what the compiler deduces
            for <code>T</code> and the resulting parameter type.
          </p>
          <p>The three rule sets:</p>
          <ol>
            <li>
              <strong>By value</strong> (<code>T</code>): ignore references, then ignore top-level <code>const</code>/
              <code>volatile</code>; arrays and functions decay to pointers.
            </li>
            <li>
              <strong>Lvalue reference</strong> (<code>T&amp;</code>, <code>const T&amp;</code>): ignore the argument’s
              reference, then match the rest against the pattern. const is preserved.
            </li>
            <li>
              <strong>Forwarding reference</strong> (<code>T&amp;&amp;</code> with deduced <code>T</code>): if the argument
              is an lvalue of type <code>A</code>, <code>T = A&amp;</code>; otherwise <code>T = A</code>. Then reference
              collapsing: <code>&amp; &amp;&amp; → &amp;</code>, <code>&amp;&amp; &amp;&amp; → &amp;&amp;</code>.
            </li>
          </ol>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 10 }}>
        <div className="row">
          <span className="muted" style={{ fontSize: 13, width: 80 }}>parameter</span>
          <Segmented value={p} onChange={setP} options={(['T', 'T&', 'const T&', 'T&&'] as Param[]).map((v) => ({ value: v, label: v }))} />
        </div>
        <div className="row">
          <span className="muted" style={{ fontSize: 13, width: 80 }}>argument</span>
          <Segmented value={a} onChange={setA} options={ARGS.map((x) => ({ value: x.value, label: x.label }))} />
        </div>
      </div>
      <div className="grid-2" style={{ marginTop: 14 }}>
        <div className="code-block" style={{ margin: 0 }}>
          <pre>
            <Tokens code={`int x = 1;\nconst int cx = 2;\nint& rx = x;\n\n${code}`} lang="cpp" />
          </pre>
        </div>
        <AnimatePresence mode="wait">
          <motion.div
            key={`${p}-${a}`}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.18 }}
            style={{ display: 'grid', gap: 8, alignContent: 'start' }}
          >
            <div className="muted" style={{ fontSize: 13 }}>{ARGS.find((x) => x.value === a)!.desc}</div>
            {'error' in r ? (
              <div className="q-feedback no" style={{ marginTop: 0 }}>
                <div className="verdict">✗ does not compile</div>
                <Rich>{r.error}</Rich>
              </div>
            ) : (
              <>
                <div className="stats-row" style={{ marginTop: 0 }}>
                  <div className="stat">
                    <div className="k">T</div>
                    <div className="v">{r.T}</div>
                  </div>
                  <div className="stat">
                    <div className="k">param type</div>
                    <div className="v">{r.param}</div>
                  </div>
                </div>
                <div style={{ fontSize: 14, lineHeight: 1.6 }}>
                  <Rich>{r.note}</Rich>
                </div>
              </>
            )}
          </motion.div>
        </AnimatePresence>
      </div>
    </Widget>
  );
}
