import type { ComponentType, ReactNode } from 'react';

export type Lang = 'cpp' | 'python' | 'text';

/** Strings in quizzes support a tiny inline markup: `code`, $math$, **bold**. */
export type Rich = string | ReactNode;

export interface McqQuestion {
  type: 'mcq';
  prompt: Rich;
  /** Optional code shown under the prompt. */
  code?: string;
  lang?: Lang;
  options: Rich[];
  /** Index of the correct option, or several indices for "select all that apply". */
  answer: number | number[];
  explain: Rich;
}

/** A line of a code question: either fixed code or a slot the learner fills by picking an option. */
export type CodeLine = string | CodeSlot;
export interface CodeSlot {
  options: string[];
  answer: number;
  /** Why the right answer is right (and the others are not). */
  explain?: Rich;
}

export interface CodeQuestion {
  type: 'code';
  prompt: Rich;
  lang: Lang;
  lines: CodeLine[];
  explain?: Rich;
  /** Python only: code appended after the assembled solution so learners can run it. */
  harness?: string;
}

export type Question = McqQuestion | CodeQuestion;

export interface LessonModule {
  default: ComponentType;
  quiz: Question[];
}

export interface LessonMeta {
  id: string;
  title: string;
  summary: string;
  minutes: number;
  /** Prerequisite lessons as `track/chapter/lesson` keys (may point into other tracks). */
  requires?: string[];
  load: () => Promise<LessonModule>;
}

export interface ChapterMeta {
  id: string;
  title: string;
  summary: string;
  lessons: LessonMeta[];
  loadQuiz: () => Promise<{ default: Question[] }>;
}

export type TrackId = 'cpp' | 'python' | 'stats' | 'llm';

export interface TrackMeta {
  id: TrackId;
  title: string;
  tagline: string;
  description: string;
  chapters: ChapterMeta[];
}
