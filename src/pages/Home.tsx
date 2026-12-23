import { Link } from 'react-router-dom';
import { motion } from 'motion/react';
import { ArrowDown, ArrowRight, CircleHelp, Puzzle, SlidersHorizontal, Terminal, Waypoints } from 'lucide-react';
import { tracks, lessonKey } from '../content';
import { useProgress } from '../lib/progress';
import { findResume } from '../lib/resume';
import { TrackIcon } from '../components/TrackIcon';
import { BrandMark } from '../components/BrandMark';

const ease = [0.22, 1, 0.36, 1] as const;
const rise = (delay: number) => ({
  initial: { opacity: 0, y: 14 },
  animate: { opacity: 1, y: 0 },
  transition: { delay, duration: 0.6, ease },
});

const features = [
  { icon: Terminal, title: 'Python that actually runs', text: 'Code cells run real CPython with NumPy and Polars in your browser tab. Edit them, break them.' },
  { icon: SlidersHorizontal, title: 'Widgets, not diagrams', text: 'Grow a vector, resample a mean, step through attention — and watch what changes.' },
  { icon: CircleHelp, title: '(?) deep dives', text: 'Optional detours into the “but why?”, right where the question comes up.' },
  { icon: Puzzle, title: 'Build-the-code quizzes', text: 'Assemble real functions by picking the right line at each step. Works fine on a phone.' },
];

const scrollToTracks = () => document.getElementById('tracks')?.scrollIntoView({ behavior: 'smooth', block: 'start' });

export function Home() {
  const p = useProgress();
  const resume = findResume(tracks, p);

  return (
    <div className="home">
      <section className="hero">
        <motion.div className="hero-brand" {...rise(0)}>
          <BrandMark className="brand-logo" />
          Underhood
        </motion.div>
        <motion.h1 {...rise(0.05)}>
          See how things <span className="grad-text">really</span> work.
        </motion.h1>
        <motion.p className="hero-sub" {...rise(0.12)}>
          Interactive courses on <span className="grad-text track-cpp">modern C++</span>,{' '}
          <span className="grad-text track-python">Polars</span>, <span className="grad-text track-stats">statistics</span> and{' '}
          <span className="grad-text track-llm">LLMs &amp; transformers</span> — down to the allocations, query plans,
          sampling distributions and attention weights.
        </motion.p>
        {!resume && (
          <motion.div className="hero-actions" {...rise(0.18)}>
            <button type="button" className="btn btn-primary btn-lg" onClick={scrollToTracks}>
              Pick a track <ArrowDown />
            </button>
            <Link to="/roadmap" className="btn btn-outline btn-lg">
              <Waypoints /> Roadmap
            </Link>
          </motion.div>
        )}
      </section>

      {resume && (
        <motion.section className="resume-wrap" {...rise(0.18)} aria-label="Continue where you left off">
          <Link to={resume.path} className={`card resume track-${resume.track.id}`}>
            <span className="track-badge">
              <TrackIcon id={resume.track.id} />
            </span>
            <div className="resume-body">
              <small className="resume-eyebrow">Continue where you left off</small>
              <strong className="resume-title">{resume.step.title}</strong>
              <div className="resume-meta">
                <span>{resume.track.title}</span>
                <span className="progress-bar" aria-hidden="true">
                  <span style={{ width: `${(resume.done / resume.total) * 100}%` }} />
                </span>
                <span>
                  {resume.done}/{resume.total} lessons
                </span>
              </div>
            </div>
            <span className="btn btn-primary resume-go" style={{ background: 'linear-gradient(135deg, var(--g1), var(--g2))' }}>
              <span className="btn-label">Continue</span> <ArrowRight />
            </span>
          </Link>
        </motion.section>
      )}

      <section className="pitch">
        <motion.div className="pitch-who" initial={{ opacity: 0, y: 14 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ duration: 0.6, ease }}>
          <h2>For people who already write code</h2>
          <p>
            You can use a <code>shared_ptr</code>, a DataFrame, a p-value or a chat model. Underhood is about what happens
            underneath — and when it bites. Short lessons you read and poke at, a quiz after each one. No videos, no account:
            your progress is saved in this browser.
          </p>
        </motion.div>
        <ul className="pitch-list">
          {features.map((f, i) => (
            <motion.li
              key={f.title}
              initial={{ opacity: 0, y: 12 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ delay: i * 0.05, duration: 0.5, ease }}
            >
              <span className="ico">
                <f.icon />
              </span>
              <div>
                <h3>{f.title}</h3>
                <p>{f.text}</p>
              </div>
            </motion.li>
          ))}
        </ul>
      </section>

      <section id="tracks" className="tracks-section" aria-labelledby="tracks-h">
        <div className="section-head">
          <h2 id="tracks-h">{tracks.length} tracks</h2>
          <Link to="/roadmap" className="section-link">
            How they connect <ArrowRight />
          </Link>
        </div>
        <div className="track-grid">
          {tracks.map((t, i) => {
            const lessons = t.chapters.flatMap((c) => c.lessons.map((l) => lessonKey(t.id, c.id, l.id)));
            const done = lessons.filter((k) => p.lessons[k]?.completed).length;
            return (
              <motion.div
                key={t.id}
                initial={{ opacity: 0, y: 24 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.06, duration: 0.6, ease }}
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
                    <h3>{t.title}</h3>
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
                        <motion.div
                          initial={{ width: 0 }}
                          animate={{ width: `${lessons.length ? (done / lessons.length) * 100 : 0}%` }}
                          transition={{ duration: 1, delay: 0.4 }}
                        />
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
        </div>
      </section>

      <footer className="home-footer">
        <BrandMark className="brand-logo sm" />
        <span>Underhood — see how things really work.</span>
      </footer>
    </div>
  );
}
