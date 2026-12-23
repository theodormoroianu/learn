import { useSyncExternalStore } from 'react';

/** Learner progress, persisted in localStorage. */
export interface ProgressState {
  /** key: `${track}/${chapter}/${lesson}` */
  lessons: Record<string, { visited?: boolean; quizBest?: number; completed?: boolean }>;
  /** key: `${track}/${chapter}` */
  chapterQuiz: Record<string, number>;
  /** Most recently opened lesson key (drives "continue where you left off"). */
  last?: string;
}

const KEY = 'learn.progress.v1';
export const PASS_MARK = 0.7;

function load(): ProgressState {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) return { lessons: {}, chapterQuiz: {}, ...JSON.parse(raw) };
  } catch {
    /* ignore */
  }
  return { lessons: {}, chapterQuiz: {} };
}

let state = load();
const subs = new Set<() => void>();

function commit(next: ProgressState) {
  state = next;
  try {
    localStorage.setItem(KEY, JSON.stringify(state));
  } catch {
    /* ignore */
  }
  subs.forEach((f) => f());
}

export const progress = {
  get: () => state,
  subscribe(f: () => void) {
    subs.add(f);
    return () => subs.delete(f);
  },
  visit(key: string) {
    if (state.lessons[key]?.visited && state.last === key) return;
    commit({ ...state, last: key, lessons: { ...state.lessons, [key]: { ...state.lessons[key], visited: true } } });
  },
  lessonQuiz(key: string, score: number) {
    const prev = state.lessons[key] ?? {};
    const best = Math.max(prev.quizBest ?? 0, score);
    commit({
      ...state,
      lessons: { ...state.lessons, [key]: { ...prev, visited: true, quizBest: best, completed: prev.completed || score >= PASS_MARK } },
    });
  },
  chapterQuiz(key: string, score: number) {
    commit({ ...state, chapterQuiz: { ...state.chapterQuiz, [key]: Math.max(state.chapterQuiz[key] ?? 0, score) } });
  },
  reset() {
    commit({ lessons: {}, chapterQuiz: {} });
  },
};

export function useProgress(): ProgressState {
  return useSyncExternalStore(progress.subscribe, progress.get);
}
