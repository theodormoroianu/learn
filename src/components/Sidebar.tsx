import { useState } from 'react';
import { NavLink, useParams } from 'react-router-dom';
import { AnimatePresence, motion } from 'motion/react';
import { Check, ChevronRight, Trophy } from 'lucide-react';
import type { TrackMeta } from '../content/types';
import { chapterKey, lessonKey } from '../content';
import { PASS_MARK, useProgress } from '../lib/progress';
import { TrackIcon } from './TrackIcon';

export function Sidebar({ track, onNavigate }: { track: TrackMeta; onNavigate?: () => void }) {
  const p = useProgress();
  const { chapterId } = useParams();
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});
  return (
    <nav className={`track-${track.id}`} aria-label={`${track.title} chapters`}>
      <NavLink to={`/${track.id}`} className="side-track" onClick={onNavigate} style={{ color: 'var(--text)' }}>
        <span className="track-badge sm">
          <TrackIcon id={track.id} />
        </span>
        {track.title}
      </NavLink>
      {track.chapters.map((c, ci) => {
        const isCollapsed = collapsed[c.id] ?? false;
        return (
          <div className="side-chapter" key={c.id}>
            <button className="side-chapter-title" onClick={() => setCollapsed((s) => ({ ...s, [c.id]: !isCollapsed }))}>
              <span>
                {ci + 1}. {c.title}
              </span>
              <ChevronRight className="chev" size={14} style={{ transform: isCollapsed ? 'none' : 'rotate(90deg)' }} />
            </button>
            <AnimatePresence initial={false}>
              {!isCollapsed && (
                <motion.div
                  initial={{ height: 0, opacity: 0 }}
                  animate={{ height: 'auto', opacity: 1 }}
                  exit={{ height: 0, opacity: 0 }}
                  transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
                  style={{ overflow: 'hidden' }}
                >
                  {c.lessons.map((l) => {
                    const st = p.lessons[lessonKey(track.id, c.id, l.id)];
                    return (
                      <NavLink key={l.id} to={`/${track.id}/${c.id}/${l.id}`} className="side-link" onClick={onNavigate}>
                        {({ isActive }) => (
                          <>
                            {isActive && <motion.span layoutId="side-active" className="active-bg" transition={{ type: 'spring', stiffness: 500, damping: 40 }} />}
                            <span className={`side-dot ${st?.completed ? 'done' : st?.visited ? 'visited' : ''}`}>{st?.completed && <Check />}</span>
                            {l.title}
                          </>
                        )}
                      </NavLink>
                    );
                  })}
                  <NavLink to={`/${track.id}/${c.id}/quiz`} className="side-link" onClick={onNavigate}>
                    {({ isActive }) => {
                      const best = p.chapterQuiz[chapterKey(track.id, c.id)] ?? 0;
                      return (
                        <>
                          {isActive && <motion.span layoutId="side-active" className="active-bg" />}
                          <span className={`side-dot ${best >= PASS_MARK ? 'done' : ''}`} style={{ borderRadius: 6 }}>
                            {best >= PASS_MARK ? <Check /> : <Trophy style={{ color: 'var(--muted)' }} />}
                          </span>
                          <span>
                            Chapter quiz {chapterId === c.id && best > 0 ? <span className="muted">· {Math.round(best * 100)}%</span> : null}
                          </span>
                        </>
                      );
                    }}
                  </NavLink>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        );
      })}
    </nav>
  );
}
