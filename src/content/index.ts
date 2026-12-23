import type { TrackId, TrackMeta } from './types';
import { cppTrack } from './cpp';
import { pythonTrack } from './python';
import { statsTrack } from './stats';
import { llmTrack } from './llm';

export const tracks: TrackMeta[] = [cppTrack, pythonTrack, statsTrack, llmTrack];

export const getTrack = (id: string | undefined) => tracks.find((t) => t.id === id);

export function findLesson(trackId?: string, chapterId?: string, lessonId?: string) {
  const track = getTrack(trackId);
  const chapter = track?.chapters.find((c) => c.id === chapterId);
  const lesson = chapter?.lessons.find((l) => l.id === lessonId);
  return { track, chapter, lesson };
}

export const lessonKey = (t: TrackId | string, c: string, l: string) => `${t}/${c}/${l}`;
export const chapterKey = (t: TrackId | string, c: string) => `${t}/${c}`;

/** Linear sequence of "steps" in a track: each lesson, then the chapter quiz. */
export type Step =
  | { kind: 'lesson'; chapterId: string; lessonId: string; title: string }
  | { kind: 'quiz'; chapterId: string; title: string };

export function trackSteps(track: TrackMeta): Step[] {
  const out: Step[] = [];
  for (const c of track.chapters) {
    for (const l of c.lessons) out.push({ kind: 'lesson', chapterId: c.id, lessonId: l.id, title: l.title });
    out.push({ kind: 'quiz', chapterId: c.id, title: `${c.title} — chapter quiz` });
  }
  return out;
}

export const stepPath = (trackId: string, s: Step) =>
  s.kind === 'lesson' ? `/${trackId}/${s.chapterId}/${s.lessonId}` : `/${trackId}/${s.chapterId}/quiz`;
