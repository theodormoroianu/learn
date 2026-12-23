import { chapterKey, lessonKey, stepPath, trackSteps, type Step } from '../content';
import type { TrackMeta } from '../content/types';
import { PASS_MARK, type ProgressState } from './progress';

export interface Resume {
  track: TrackMeta;
  step: Step;
  path: string;
  /** Lessons completed / total in that track. */
  done: number;
  total: number;
}

const stepDone = (p: ProgressState, t: TrackMeta, s: Step) =>
  s.kind === 'lesson'
    ? !!p.lessons[lessonKey(t.id, s.chapterId, s.lessonId)]?.completed
    : (p.chapterQuiz[chapterKey(t.id, s.chapterId)] ?? 0) >= PASS_MARK;

/**
 * Where a returning learner should pick up: the last opened lesson if it is unfinished,
 * otherwise the next unfinished step after it (wrapping to earlier gaps). Without a
 * recorded last lesson (older saved progress), use the track with the most activity.
 * Returns null for brand-new learners or when every step is done.
 */
export function findResume(tracks: TrackMeta[], p: ProgressState): Resume | null {
  let track: TrackMeta | undefined;
  let from = 0;
  if (p.last) {
    const [tid, cid, lid] = p.last.split('/');
    track = tracks.find((t) => t.id === tid);
    if (track) {
      const i = trackSteps(track).findIndex((s) => s.kind === 'lesson' && s.chapterId === cid && s.lessonId === lid);
      from = Math.max(0, i);
    }
  }
  if (!track) {
    let best = 0;
    for (const t of tracks) {
      const n = Object.keys(p.lessons).filter((k) => k.startsWith(`${t.id}/`)).length;
      if (n > best) [best, track] = [n, t];
    }
  }
  if (!track) return null;
  const steps = trackSteps(track);
  const ordered = [...steps.slice(from), ...steps.slice(0, from)];
  const step = ordered.find((s) => !stepDone(p, track, s));
  if (!step) return null;
  const keys = track.chapters.flatMap((c) => c.lessons.map((l) => lessonKey(track.id, c.id, l.id)));
  return {
    track,
    step,
    path: stepPath(track.id, step),
    done: keys.filter((k) => p.lessons[k]?.completed).length,
    total: keys.length,
  };
}
