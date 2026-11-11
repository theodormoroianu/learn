import { describe, expect, it } from 'vitest';
import { lessonKey, tracks } from '../src/content';
import type { CodeSlot, Question } from '../src/content/types';

/** Structural checks on every lesson, quiz and the dependency graph. */

function checkQuestion(q: Question, where: string) {
  if (q.type === 'mcq') {
    expect(q.options.length, `${where}: needs ≥ 2 options`).toBeGreaterThanOrEqual(2);
    const answers = Array.isArray(q.answer) ? q.answer : [q.answer];
    expect(answers.length, `${where}: needs an answer`).toBeGreaterThan(0);
    for (const a of answers) {
      expect(Number.isInteger(a) && a >= 0 && a < q.options.length, `${where}: answer ${a} out of range`).toBe(true);
    }
    expect(new Set(answers).size, `${where}: duplicate answers`).toBe(answers.length);
    expect(q.explain, `${where}: missing explanation`).toBeTruthy();
  } else {
    const slots = q.lines.filter((l): l is CodeSlot => typeof l !== 'string');
    expect(slots.length, `${where}: code question without slots`).toBeGreaterThan(0);
    for (const [i, s] of slots.entries()) {
      expect(s.options.length, `${where} slot ${i}: needs ≥ 2 options`).toBeGreaterThanOrEqual(2);
      expect(s.answer >= 0 && s.answer < s.options.length, `${where} slot ${i}: answer out of range`).toBe(true);
      expect(new Set(s.options).size, `${where} slot ${i}: duplicate options`).toBe(s.options.length);
    }
    if (q.harness) expect(q.lang, `${where}: harness only supported for Python`).toBe('python');
  }
}

describe('curriculum structure', () => {
  const allKeys = new Set(tracks.flatMap((t) => t.chapters.flatMap((c) => c.lessons.map((l) => lessonKey(t.id, c.id, l.id)))));

  it('has unique ids at every level', () => {
    expect(new Set(tracks.map((t) => t.id)).size).toBe(tracks.length);
    for (const t of tracks) {
      expect(new Set(t.chapters.map((c) => c.id)).size, t.id).toBe(t.chapters.length);
      for (const c of t.chapters) expect(new Set(c.lessons.map((l) => l.id)).size, `${t.id}/${c.id}`).toBe(c.lessons.length);
    }
  });

  it('only references existing prerequisites, without cycles', () => {
    const deps = new Map<string, string[]>();
    for (const t of tracks)
      for (const c of t.chapters)
        for (const l of c.lessons) {
          const key = lessonKey(t.id, c.id, l.id);
          const req = (l.requires ?? []).map((r) => (r.split('/').length === 2 ? `${t.id}/${r}` : r));
          for (const r of req) expect(allKeys.has(r), `${key} requires unknown lesson ${r}`).toBe(true);
          deps.set(key, req);
        }
    const state = new Map<string, 'visiting' | 'done'>();
    const visit = (k: string, path: string[]) => {
      if (state.get(k) === 'done') return;
      expect(state.get(k), `dependency cycle: ${[...path, k].join(' → ')}`).not.toBe('visiting');
      state.set(k, 'visiting');
      for (const d of deps.get(k) ?? []) visit(d, [...path, k]);
      state.set(k, 'done');
    };
    for (const k of deps.keys()) visit(k, []);
  });

  for (const t of tracks)
    for (const c of t.chapters) {
      for (const l of c.lessons)
        it(`lesson ${t.id}/${c.id}/${l.id} loads with a valid quiz`, async () => {
          const mod = await l.load();
          expect(typeof mod.default).toBe('function');
          expect(mod.quiz.length, 'lesson quiz should have ≥ 3 questions').toBeGreaterThanOrEqual(3);
          mod.quiz.forEach((q, i) => checkQuestion(q, `${t.id}/${c.id}/${l.id} Q${i + 1}`));
        });
      it(`chapter quiz ${t.id}/${c.id} is longer than the lesson quizzes`, async () => {
        const quiz = (await c.loadQuiz()).default;
        expect(quiz.length).toBeGreaterThanOrEqual(6);
        expect(quiz.some((q) => q.type === 'code'), 'chapter quiz needs a code exercise').toBe(true);
        quiz.forEach((q, i) => checkQuestion(q, `${t.id}/${c.id} chapter Q${i + 1}`));
      });
    }
});
