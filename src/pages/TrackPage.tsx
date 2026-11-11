import { Link, Navigate, useParams } from 'react-router-dom';
import { motion } from 'motion/react';
import { ArrowRight, Check, Clock, Trophy } from 'lucide-react';
import { chapterKey, getTrack, lessonKey, stepPath, trackSteps } from '../content';
import { PASS_MARK, useProgress } from '../lib/progress';
import { TrackIcon } from '../components/TrackIcon';

export function TrackPage() {
  const { trackId } = useParams();
  const track = getTrack(trackId);
  const p = useProgress();
  if (!track) return <Navigate to="/" replace />;
  const steps = trackSteps(track);
  const nextStep =
    steps.find((s) =>
      s.kind === 'lesson'
        ? !p.lessons[lessonKey(track.id, s.chapterId, s.lessonId)]?.completed
        : (p.chapterQuiz[chapterKey(track.id, s.chapterId)] ?? 0) < PASS_MARK
    ) ?? steps[0];

  return (
    <div className={`track-page track-${track.id}`}>
      <motion.div className="track-head" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}>
        <span className="track-badge" style={{ width: 56, height: 56, borderRadius: 18 }}>
          <TrackIcon id={track.id} />
        </span>
        <div>
          <h1>
            <span className="grad-text">{track.title}</span>
          </h1>
          <div className="muted">{track.tagline}</div>
        </div>
      </motion.div>
      <motion.p className="lesson-sub" style={{ marginTop: 16 }} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.1 }}>
        {track.description}
      </motion.p>
      <Link to={stepPath(track.id, nextStep)} className="btn btn-primary btn-lg" style={{ background: 'linear-gradient(135deg, var(--g1), var(--g2))' }}>
        <span className="btn-label">
          {nextStep === steps[0] ? 'Start learning' : 'Continue'}: {nextStep.title}
        </span>
        <ArrowRight />
      </Link>

      {track.chapters.map((c, ci) => {
        const best = p.chapterQuiz[chapterKey(track.id, c.id)] ?? 0;
        return (
          <motion.section
            key={c.id}
            className="card chapter-card"
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: '-40px' }}
            transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
          >
            <header>
              <span className="chapter-num">{String(ci + 1).padStart(2, '0')}</span>
              <div>
                <h2>{c.title}</h2>
                <p>{c.summary}</p>
              </div>
            </header>
            {c.lessons.map((l) => {
              const st = p.lessons[lessonKey(track.id, c.id, l.id)];
              return (
                <Link key={l.id} to={`/${track.id}/${c.id}/${l.id}`} className="lesson-row">
                  <span className={`side-dot ${st?.completed ? 'done' : st?.visited ? 'visited' : ''}`}>{st?.completed && <Check />}</span>
                  <div style={{ minWidth: 0 }}>
                    <div className="t">{l.title}</div>
                    <div className="s">{l.summary}</div>
                  </div>
                  <span className="meta">
                    {st?.quizBest !== undefined && <span className="chip chip-good">{Math.round(st.quizBest * 100)}%</span>}
                    <span className="chip chip-time">
                      <Clock /> {l.minutes} min
                    </span>
                  </span>
                </Link>
              );
            })}
            <Link to={`/${track.id}/${c.id}/quiz`} className="lesson-row quiz-row">
              <span className={`side-dot ${best >= PASS_MARK ? 'done' : ''}`}>{best >= PASS_MARK ? <Check /> : <Trophy size={11} style={{ color: 'var(--muted)' }} />}</span>
              <div>
                <div className="t">Chapter quiz</div>
                <div className="s">A longer quiz covering the whole chapter, with code exercises.</div>
              </div>
              <span className="meta">{best > 0 && <span className={`chip ${best >= PASS_MARK ? 'chip-good' : ''}`}>{Math.round(best * 100)}%</span>}</span>
            </Link>
          </motion.section>
        );
      })}
    </div>
  );
}
