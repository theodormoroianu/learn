import { useEffect } from 'react';
import { Link, Navigate, useParams } from 'react-router-dom';
import { motion } from 'motion/react';
import { ChevronRight, Clock } from 'lucide-react';
import { chapterKey, findLesson, lessonKey, stepPath, trackSteps } from '../content';
import { progress, useProgress } from '../lib/progress';
import { useModule } from '../lib/useModule';
import { Quiz } from '../components/quiz/Quiz';
import type { ChapterMeta, TrackMeta } from '../content/types';

export function LessonPage() {
  const { trackId, chapterId, lessonId } = useParams();
  const { track, chapter, lesson } = findLesson(trackId, chapterId, lessonId);
  const mod = useModule(lesson?.load);
  const p = useProgress();
  const key = track && chapter && lesson ? lessonKey(track.id, chapter.id, lesson.id) : '';

  useEffect(() => {
    if (key) progress.visit(key);
  }, [key]);

  if (!track || !chapter || !lesson) return <Navigate to={track ? `/${track.id}` : '/'} replace />;
  const Content = mod?.default;
  const ci = track.chapters.indexOf(chapter);
  const li = chapter.lessons.indexOf(lesson);

  return (
    <article className="lesson">
      <Crumbs track={track} chapter={chapter} />
      <motion.div key={key} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}>
        <div className="row" style={{ marginBottom: 10 }}>
          <span className="chip chip-accent">
            Lesson {ci + 1}.{li + 1}
          </span>
          <span className="chip">
            <Clock /> {lesson.minutes} min
          </span>
        </div>
        <h1 className="lesson-title">{lesson.title}</h1>
        <p className="lesson-sub">{lesson.summary}</p>
        {Content ? (
          <div className="prose">
            <Content />
          </div>
        ) : (
          <LoadingProse />
        )}
        {mod && (
          <Quiz
            key={key}
            questions={mod.quiz}
            title="Lesson quiz"
            subtitle={`${mod.quiz.length} questions · pass with 70%`}
            best={p.lessons[key]?.quizBest}
            onFinish={(s) => progress.lessonQuiz(key, s)}
          />
        )}
        <PrevNext track={track} current={`/${track.id}/${chapter.id}/${lesson.id}`} />
      </motion.div>
    </article>
  );
}

export function ChapterQuizPage() {
  const { trackId, chapterId } = useParams();
  const { track, chapter } = findLesson(trackId, chapterId);
  const mod = useModule(chapter?.loadQuiz);
  const p = useProgress();
  if (!track || !chapter) return <Navigate to={track ? `/${track.id}` : '/'} replace />;
  const key = chapterKey(track.id, chapter.id);
  const ci = track.chapters.indexOf(chapter);
  return (
    <article className="lesson">
      <Crumbs track={track} chapter={chapter} />
      <motion.div key={key} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }}>
        <span className="chip chip-accent" style={{ marginBottom: 10 }}>
          Chapter {ci + 1} · final quiz
        </span>
        <h1 className="lesson-title">{chapter.title}: chapter quiz</h1>
        <p className="lesson-sub">
          A longer quiz covering every lesson of the chapter — including code you assemble line by line. Score 70% or more to complete the chapter.
        </p>
        {mod ? (
          <div style={{ marginTop: -24 }}>
            <Quiz
              key={key}
              questions={mod.default}
              title={`${chapter.title} — chapter quiz`}
              subtitle={`${mod.default.length} questions`}
              best={p.chapterQuiz[key]}
              onFinish={(s) => progress.chapterQuiz(key, s)}
            />
          </div>
        ) : (
          <LoadingProse />
        )}
        <PrevNext track={track} current={`/${track.id}/${chapter.id}/quiz`} />
      </motion.div>
    </article>
  );
}

function Crumbs({ track, chapter }: { track: TrackMeta; chapter: ChapterMeta }) {
  return (
    <div className="lesson-crumbs">
      <Link to={`/${track.id}`}>{track.title}</Link>
      <ChevronRight />
      <span>{chapter.title}</span>
    </div>
  );
}

function PrevNext({ track, current }: { track: TrackMeta; current: string }) {
  const steps = trackSteps(track);
  const i = steps.findIndex((s) => stepPath(track.id, s) === current);
  const prev = steps[i - 1];
  const next = steps[i + 1];
  return (
    <nav className="lesson-footer">
      {prev ? (
        <Link to={stepPath(track.id, prev)}>
          <small>← Previous</small>
          <span>{prev.title}</span>
        </Link>
      ) : (
        <span />
      )}
      {next && (
        <Link to={stepPath(track.id, next)} className="next">
          <small>Next →</small>
          <span>{next.title}</span>
        </Link>
      )}
    </nav>
  );
}

function LoadingProse() {
  return (
    <div style={{ display: 'grid', gap: 12, marginTop: 24 }}>
      {[90, 100, 75, 95, 60].map((w, i) => (
        <div key={i} className="skeleton" style={{ height: 16, width: `${w}%` }} />
      ))}
      <div className="skeleton" style={{ height: 200, marginTop: 12 }} />
    </div>
  );
}
