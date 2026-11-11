import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { ArrowRight, Check, ChevronLeft, LoaderCircle, Play, RotateCcw, Trophy, X } from 'lucide-react';
import type { CodeQuestion, CodeSlot, McqQuestion, Question } from '../../content/types';
import { Rich } from '../ui/Rich';
import { Code, Tokens } from '../ui/Code';
import { PASS_MARK } from '../../lib/progress';
import { mulberry32, randomSeed } from '../../lib/stats';
import { Output, usePyRun } from '../lesson/PyRunner';
import { warmUpPython } from '../../lib/python';

type Answer = number[]; // mcq: selected original option indices; code: chosen original option index per slot (-1 = none)

interface QuizProps {
  questions: Question[];
  title: string;
  subtitle?: string;
  onFinish?: (score: number) => void;
  best?: number;
}

function permutation(n: number, rng: () => number) {
  const p = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [p[i], p[j]] = [p[j], p[i]];
  }
  return p;
}

const slotsOf = (q: CodeQuestion) => q.lines.filter((l): l is CodeSlot => typeof l !== 'string');

function scoreOf(q: Question, a: Answer | undefined): number {
  if (!a) return 0;
  if (q.type === 'mcq') {
    const want = Array.isArray(q.answer) ? [...q.answer].sort() : [q.answer];
    const got = [...a].sort();
    return want.length === got.length && want.every((v, i) => v === got[i]) ? 1 : 0;
  }
  const slots = slotsOf(q);
  return slots.filter((s, i) => a[i] === s.answer).length / slots.length;
}

export function Quiz({ questions, title, subtitle, onFinish, best }: QuizProps) {
  const [attempt, setAttempt] = useState(0);
  const [idx, setIdx] = useState(0);
  const [dir, setDir] = useState(1);
  const [answers, setAnswers] = useState<(Answer | undefined)[]>([]);
  const [checked, setChecked] = useState<boolean[]>([]);
  const [done, setDone] = useState(false);

  // Shuffle options once per attempt so answers aren't memorised by position.
  const perms = useMemo(() => {
    const rng = mulberry32(randomSeed());
    return questions.map((q) =>
      q.type === 'mcq' ? [permutation(q.options.length, rng)] : slotsOf(q).map((s) => permutation(s.options.length, rng))
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [questions, attempt]);

  useEffect(() => {
    if (questions.some((q) => q.type === 'code' && q.harness)) warmUpPython();
  }, [questions]);

  const q = questions[idx];
  const a = answers[idx];
  const isChecked = !!checked[idx];
  const total = questions.reduce((s, qq, i) => s + scoreOf(qq, answers[i]), 0);
  const finalScore = total / questions.length;

  const setAnswer = (v: Answer) => setAnswers((arr) => Object.assign([...arr], { [idx]: v }));
  const canCheck = q && a && (q.type === 'mcq' ? a.length > 0 : a.every((v) => v >= 0) && a.length === slotsOf(q).length);

  const check = () => setChecked((c) => Object.assign([...c], { [idx]: true }));
  const go = (i: number) => {
    setDir(i > idx ? 1 : -1);
    setIdx(i);
  };
  const next = () => {
    if (idx + 1 < questions.length) go(idx + 1);
    else {
      setDone(true);
      onFinish?.(finalScore);
    }
  };
  const restart = () => {
    setAttempt((x) => x + 1);
    setAnswers([]);
    setChecked([]);
    setIdx(0);
    setDone(false);
  };

  useEffect(() => {
    if (done || !q) return;
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest('textarea, input')) return;
      if (q.type === 'mcq' && !isChecked && /^[1-9]$/.test(e.key)) {
        const pos = Number(e.key) - 1;
        const orig = perms[idx][0][pos];
        if (orig === undefined) return;
        const multi = Array.isArray(q.answer);
        setAnswer(multi ? toggle(a ?? [], orig) : [orig]);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  return (
    <section className="quiz" id="quiz">
      <div className="quiz-head">
        <span className="track-badge sm">
          <Trophy />
        </span>
        <div style={{ flex: 1, minWidth: 0 }}>
          <h3>{title}</h3>
          <p>
            {subtitle ?? `${questions.length} questions`}
            {best !== undefined && best > 0 && ` · best ${Math.round(best * 100)}%`}
          </p>
        </div>
      </div>
      {!done && (
        <div className="quiz-steps">
          {questions.map((qq, i) => (
            <button
              key={i}
              aria-label={`Question ${i + 1}`}
              className={i === idx ? 'cur' : checked[i] ? (scoreOf(qq, answers[i]) === 1 ? 'right' : 'wrong') : ''}
              onClick={() => go(i)}
            />
          ))}
        </div>
      )}
      <AnimatePresence mode="wait" custom={dir} initial={false}>
        {done ? (
          <Result key="result" score={finalScore} onRetry={restart} onReview={() => (setDone(false), go(0))} />
        ) : (
          <motion.div
            key={`${attempt}-${idx}`}
            className="quiz-body"
            custom={dir}
            initial={{ opacity: 0, x: dir * 40 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: dir * -40 }}
            transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
          >
            <div className="q-num">
              Question {idx + 1} / {questions.length}
              {q.type === 'code' && <span className="chip chip-accent">Code</span>}
              {q.type === 'mcq' && Array.isArray(q.answer) && <span className="chip">Select all that apply</span>}
            </div>
            {q.type === 'mcq' ? (
              <McqView q={q} perm={perms[idx][0]} answer={a ?? []} checked={isChecked} onChange={setAnswer} />
            ) : (
              <CodeView
                q={q}
                perms={perms[idx]}
                answer={a ?? slotsOf(q).map(() => -1)}
                checked={isChecked}
                onChange={setAnswer}
              />
            )}
          </motion.div>
        )}
      </AnimatePresence>
      {!done && (
        <div className="quiz-foot">
          <button className="btn btn-ghost" onClick={() => go(idx - 1)} disabled={idx === 0}>
            <ChevronLeft /> Back
          </button>
          {isChecked ? (
            <button className="btn btn-primary" onClick={next}>
              {idx + 1 < questions.length ? 'Next question' : 'See results'} <ArrowRight />
            </button>
          ) : (
            <button className="btn btn-primary" onClick={check} disabled={!canCheck}>
              Check answer <Check />
            </button>
          )}
        </div>
      )}
    </section>
  );
}

const toggle = (arr: number[], v: number) => (arr.includes(v) ? arr.filter((x) => x !== v) : [...arr, v]);

function McqView({
  q,
  perm,
  answer,
  checked,
  onChange,
}: {
  q: McqQuestion;
  perm: number[];
  answer: number[];
  checked: boolean;
  onChange: (a: number[]) => void;
}) {
  const multi = Array.isArray(q.answer);
  const correct = multi ? (q.answer as number[]) : [q.answer as number];
  const ok = scoreOf(q, answer) === 1;
  return (
    <>
      <div className="q-prompt">
        <Rich>{q.prompt}</Rich>
      </div>
      {q.code && <Code lang={q.lang ?? 'cpp'}>{q.code}</Code>}
      <div className="q-options">
        {perm.map((orig, pos) => {
          const sel = answer.includes(orig);
          const cls = checked ? (correct.includes(orig) ? 'right' : sel ? 'wrong' : '') : sel ? 'sel' : '';
          return (
            <motion.button
              key={orig}
              className={`q-option ${multi ? 'multi' : ''} ${cls}`}
              disabled={checked}
              onClick={() => onChange(multi ? toggle(answer, orig) : [orig])}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.04 * pos }}
            >
              <span className="key">
                {checked && correct.includes(orig) ? <Check size={14} /> : checked && sel ? <X size={14} /> : String.fromCharCode(65 + pos)}
              </span>
              <span className="txt">
                <Rich>{q.options[orig]}</Rich>
              </span>
            </motion.button>
          );
        })}
      </div>
      {checked && <Feedback ok={ok}>{q.explain}</Feedback>}
    </>
  );
}

function Feedback({ ok, children, partial }: { ok: boolean; children?: ReactNode; partial?: string }) {
  return (
    <motion.div
      className={`q-feedback ${ok ? 'ok' : 'no'}`}
      initial={{ opacity: 0, y: 8, scale: 0.98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ type: 'spring', stiffness: 400, damping: 30 }}
    >
      <div className="verdict">
        {ok ? <Check /> : <X />} {ok ? 'Correct!' : partial ?? 'Not quite.'}
      </div>
      {children && <Rich>{children}</Rich>}
    </motion.div>
  );
}

function CodeView({
  q,
  perms,
  answer,
  checked,
  onChange,
}: {
  q: CodeQuestion;
  perms: number[][];
  answer: number[];
  checked: boolean;
  onChange: (a: number[]) => void;
}) {
  const [open, setOpen] = useState<number | null>(() => (answer.every((v) => v < 0) ? 0 : null));
  const slots = slotsOf(q);
  const nRight = slots.filter((s, i) => answer[i] === s.answer).length;
  const py = usePyRun();

  let slotNo = -1;
  const assembled = () => {
    let k = -1;
    return q.lines
      .map((l) => {
        if (typeof l === 'string') return l;
        k++;
        return l.options[answer[k]] ?? '';
      })
      .join('\n');
  };

  const choose = (si: number, orig: number) => {
    const nextA = [...answer];
    nextA[si] = orig;
    onChange(nextA);
    const nextEmpty = nextA.findIndex((v, i) => v < 0 && i > si);
    setOpen(nextEmpty >= 0 ? nextEmpty : nextA.findIndex((v) => v < 0) >= 0 ? nextA.findIndex((v) => v < 0) : null);
  };

  return (
    <>
      <div className="q-prompt">
        <Rich>{q.prompt}</Rich>
      </div>
      <div className="cq">
        <div className="cq-scroll">
          {q.lines.map((line, li) => {
            if (typeof line === 'string')
              return (
                <div className="cq-line" key={li}>
                  <Tokens code={line} lang={q.lang} />
                </div>
              );
            slotNo++;
            const si = slotNo;
            const chosen = answer[si];
            const state = checked ? (chosen === line.answer ? 'right' : 'wrong') : chosen >= 0 ? 'filled' : '';
            return (
              <div key={li} className={`cq-slot ${state}`}>
                <button className="cq-slot-btn" disabled={checked} onClick={() => setOpen(open === si ? null : si)}>
                  <span className="tag">
                    {checked ? chosen === line.answer ? <Check size={11} /> : <X size={11} /> : `#${si + 1}`}
                  </span>
                  {chosen >= 0 ? (
                    <span className="code">
                      <Tokens code={line.options[chosen]} lang={q.lang} />
                    </span>
                  ) : (
                    <span className="placeholder">Choose the line for this step…</span>
                  )}
                </button>
                <AnimatePresence initial={false}>
                  {open === si && !checked && (
                    <motion.div
                      className="cq-choices"
                      initial={{ height: 0, opacity: 0 }}
                      animate={{ height: 'auto', opacity: 1 }}
                      exit={{ height: 0, opacity: 0 }}
                      transition={{ duration: 0.22 }}
                      style={{ overflow: 'hidden' }}
                    >
                      {perms[si].map((orig) => (
                        <button key={orig} className={`cq-choice ${chosen === orig ? 'sel' : ''}`} onClick={() => choose(si, orig)}>
                          <Tokens code={line.options[orig]} lang={q.lang} />
                        </button>
                      ))}
                    </motion.div>
                  )}
                </AnimatePresence>
                {checked && chosen !== line.answer && (
                  <div className="cq-explain">
                    <div style={{ marginBottom: 4 }}>
                      Correct line: <code style={{ whiteSpace: 'pre' }}>{line.options[line.answer].trim()}</code>
                    </div>
                    {line.explain && <Rich>{line.explain}</Rich>}
                  </div>
                )}
                {checked && chosen === line.answer && line.explain && (
                  <div className="cq-explain">
                    <Rich>{line.explain}</Rich>
                  </div>
                )}
              </div>
            );
          })}
        </div>
        {q.harness && (
          <div style={{ borderTop: '1px solid var(--code-border)', padding: '8px 10px', display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <button
              className="btn btn-sm btn-outline"
              disabled={answer.some((v) => v < 0) || py.running}
              onClick={() => py.run(assembled() + '\n\n' + q.harness)}
            >
              {py.running ? <LoaderCircle className="spin" /> : <Play />} Run with tests
            </button>
            <span className="muted" style={{ fontSize: 12.5, fontFamily: 'var(--font-sans)' }}>
              Executes your assembled solution in CPython (WebAssembly).
            </span>
          </div>
        )}
        {q.harness && <Output out={py.out} status={py.status} ms={py.ms} />}
      </div>
      {!checked && <p className="cq-hint">Tap each highlighted step to pick the line that belongs there.</p>}
      {checked && (
        <Feedback ok={nRight === slots.length} partial={`${nRight} of ${slots.length} steps correct.`}>
          {q.explain}
        </Feedback>
      )}
    </>
  );
}

function Result({ score, onRetry, onReview }: { score: number; onRetry: () => void; onReview: () => void }) {
  const pct = Math.round(score * 100);
  const pass = score >= PASS_MARK;
  const r = 52;
  const c = 2 * Math.PI * r;
  return (
    <motion.div className="quiz-result" initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0 }}>
      {pass && <Confetti />}
      <svg width={132} height={132} viewBox="0 0 132 132" style={{ display: 'block', margin: '0 auto' }}>
        <defs>
          <linearGradient id="ringg" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor={pass ? 'var(--good)' : 'var(--warn)'} />
            <stop offset="1" stopColor={pass ? 'var(--accent-2)' : 'var(--bad)'} />
          </linearGradient>
        </defs>
        <circle cx={66} cy={66} r={r} fill="none" stroke="var(--surface-3)" strokeWidth={10} />
        <motion.circle
          cx={66}
          cy={66}
          r={r}
          fill="none"
          stroke="url(#ringg)"
          strokeWidth={10}
          strokeLinecap="round"
          strokeDasharray={c}
          initial={{ strokeDashoffset: c }}
          animate={{ strokeDashoffset: c * (1 - score) }}
          transition={{ duration: 1.1, ease: [0.22, 1, 0.36, 1], delay: 0.15 }}
          transform="rotate(-90 66 66)"
        />
        <text x={66} y={66} dy="0.35em" textAnchor="middle" className="ring-label">
          {pct}%
        </text>
      </svg>
      <h3>{pass ? (pct === 100 ? 'Flawless!' : 'Nicely done!') : 'Keep going!'}</h3>
      <p>{pass ? 'You passed this quiz — the lesson is marked as complete.' : `You need ${Math.round(PASS_MARK * 100)}% to pass. Review the explanations and try again.`}</p>
      <div className="row" style={{ justifyContent: 'center' }}>
        <button className="btn btn-outline" onClick={onReview}>
          Review answers
        </button>
        <button className="btn btn-primary" onClick={onRetry}>
          <RotateCcw /> Try again
        </button>
      </div>
    </motion.div>
  );
}

function Confetti() {
  const pieces = useMemo(
    () =>
      Array.from({ length: 70 }, (_, i) => ({
        left: Math.random() * 100,
        delay: Math.random() * 0.4,
        dur: 1.6 + Math.random() * 1.4,
        rot: Math.random() * 720 - 360,
        x: Math.random() * 120 - 60,
        color: ['var(--c1)', 'var(--c2)', 'var(--c3)', 'var(--c4)', 'var(--c5)'][i % 5],
      })),
    []
  );
  return (
    <div className="confetti" aria-hidden>
      {pieces.map((p, i) => (
        <motion.i
          key={i}
          style={{ left: `${p.left}%`, background: p.color }}
          initial={{ y: -20, x: 0, rotate: 0, opacity: 1 }}
          animate={{ y: 520, x: p.x, rotate: p.rot, opacity: 0 }}
          transition={{ duration: p.dur, delay: p.delay, ease: 'easeIn' }}
        />
      ))}
    </div>
  );
}
