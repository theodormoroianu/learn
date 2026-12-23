import { describe, expect, it } from 'vitest';
import { chapterKey, lessonKey, tracks } from '../src/content';
import { findResume } from '../src/lib/resume';
import type { ProgressState } from '../src/lib/progress';

const empty = (): ProgressState => ({ lessons: {}, chapterQuiz: {} });
const cpp = tracks.find((t) => t.id === 'cpp')!;
const [c1] = cpp.chapters;
const k = (ci: number, li: number) => lessonKey('cpp', cpp.chapters[ci].id, cpp.chapters[ci].lessons[li].id);

describe('findResume', () => {
  it('returns null for a new learner', () => {
    expect(findResume(tracks, empty())).toBeNull();
  });

  it('resumes the last opened lesson while it is unfinished', () => {
    const p = { ...empty(), last: k(0, 1), lessons: { [k(0, 1)]: { visited: true } } };
    const r = findResume(tracks, p)!;
    expect(r.track.id).toBe('cpp');
    expect(r.path).toBe(`/cpp/${c1.id}/${c1.lessons[1].id}`);
  });

  it('moves on to the next unfinished step after a completed last lesson', () => {
    const p = { ...empty(), last: k(0, 0), lessons: { [k(0, 0)]: { visited: true, completed: true } } };
    const r = findResume(tracks, p)!;
    expect(r.step.kind).toBe('lesson');
    expect(r.path).toBe(`/cpp/${c1.id}/${c1.lessons[1].id}`);
    expect(r.done).toBe(1);
  });

  it('offers the chapter quiz once all lessons of the chapter are done', () => {
    const lessons = Object.fromEntries(c1.lessons.map((_, i) => [k(0, i), { visited: true, completed: true }]));
    const p = { ...empty(), last: k(0, c1.lessons.length - 1), lessons };
    expect(findResume(tracks, p)!.path).toBe(`/cpp/${c1.id}/quiz`);
    p.chapterQuiz = { [chapterKey('cpp', c1.id)]: 1 };
    expect(findResume(tracks, p)!.path).toBe(`/cpp/${cpp.chapters[1].id}/${cpp.chapters[1].lessons[0].id}`);
  });

  it('falls back to the most active track for progress saved before `last` existed', () => {
    const stats = tracks.find((t) => t.id === 'stats')!;
    const s = (li: number) => lessonKey('stats', stats.chapters[0].id, stats.chapters[0].lessons[li].id);
    const p = { ...empty(), lessons: { [k(0, 0)]: { visited: true }, [s(0)]: { visited: true }, [s(1)]: { visited: true } } };
    expect(findResume(tracks, p)!.track.id).toBe('stats');
  });
});
