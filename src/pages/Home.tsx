import { Link } from 'react-router-dom';
import { motion } from 'motion/react';
import { ArrowRight, Brain, ListChecks, Monitor, Sparkles, Terminal, Zap } from 'lucide-react';
import { tracks, lessonKey } from '../content';
import { useProgress } from '../lib/progress';
import { TrackIcon } from '../components/TrackIcon';

const features = [
  { icon: Terminal, title: 'Real Python in the browser', text: 'CPython compiled to WebAssembly runs NumPy & Polars locally — no server.' },
  { icon: Sparkles, title: 'Interactive widgets', text: 'Drag sliders, simulate, and watch the concepts move.' },
  { icon: Brain, title: '(?) everywhere', text: 'Tap any (?) for a deep-dive explanation of what is going on.' },
  { icon: ListChecks, title: 'Quizzes with code', text: 'Assemble real functions line by line — no typing on your phone.' },
  { icon: Monitor, title: 'Desktop & mobile', text: 'Built responsive from the ground up, in light and dark.' },
  { icon: Zap, title: 'Progress saved', text: 'Your progress lives in your browser. Pick up where you left off.' },
];

export function Home() {
  const p = useProgress();
  return (
    <>
      <section className="hero">
        <motion.span className="chip chip-accent" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
          <Sparkles /> Interactive, hands-on, deep
        </motion.span>
        <motion.h1 initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.05, duration: 0.6, ease: [0.22, 1, 0.36, 1] }}>
          Master <span className="grad-text track-cpp">modern C++</span>,{' '}
          <span className="grad-text track-python">Polars</span> &{' '}
          <span className="grad-text track-stats">statistics</span>
        </motion.h1>
        <motion.p initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.12, duration: 0.6 }}>
          From how <code>std::shared_ptr</code> really works, to lightning-fast DataFrames, to the statistics that separate
          real trading edges from noise.
        </motion.p>
      </section>
      <section className="track-grid">
        {tracks.map((t, i) => {
          const lessons = t.chapters.flatMap((c) => c.lessons.map((l) => lessonKey(t.id, c.id, l.id)));
          const done = lessons.filter((k) => p.lessons[k]?.completed).length;
          return (
            <motion.div
              key={t.id}
              initial={{ opacity: 0, y: 24 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.15 + i * 0.08, duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
            >
              <Link
                to={`/${t.id}`}
                className={`card track-card track-${t.id}`}
                style={{ height: '100%' }}
                onPointerMove={(e) => {
                  const r = e.currentTarget.getBoundingClientRect();
                  e.currentTarget.style.setProperty('--mx', `${e.clientX - r.left}px`);
                  e.currentTarget.style.setProperty('--my', `${e.clientY - r.top}px`);
                }}
              >
                <div className="row" style={{ justifyContent: 'space-between' }}>
                  <span className="track-badge">
                    <TrackIcon id={t.id} />
                  </span>
                  <span className="chip">
                    {t.chapters.length} chapters · {lessons.length} lessons
                  </span>
                </div>
                <div>
                  <h2>{t.title}</h2>
                  <p style={{ marginTop: 4 }}>{t.tagline}</p>
                </div>
                <ul>
                  {t.chapters.map((c, ci) => (
                    <li key={c.id}>
                      <span className="n">{String(ci + 1).padStart(2, '0')}</span>
                      {c.title}
                    </li>
                  ))}
                </ul>
                <div className="cta">
                  <div style={{ flex: 1 }}>
                    <div className="progress-bar">
                      <motion.div initial={{ width: 0 }} animate={{ width: `${(done / lessons.length) * 100}%` }} transition={{ duration: 1, delay: 0.4 }} />
                    </div>
                    <small className="muted">
                      {done}/{lessons.length} complete
                    </small>
                  </div>
                  <span className="btn btn-primary btn-sm" style={{ background: 'linear-gradient(135deg, var(--g1), var(--g2))' }}>
                    {done ? 'Continue' : 'Start'} <ArrowRight />
                  </span>
                </div>
              </Link>
            </motion.div>
          );
        })}
      </section>
      <section className="features">
        {features.map((f, i) => (
          <motion.div
            key={f.title}
            className="card feature"
            initial={{ opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ delay: i * 0.05 }}
          >
            <span className="ico">
              <f.icon />
            </span>
            <div>
              <h3>{f.title}</h3>
              <p>{f.text}</p>
            </div>
          </motion.div>
        ))}
      </section>
    </>
  );
}
