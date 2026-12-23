import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { motion } from 'motion/react';
import { ArrowRight, Check, List, Waypoints } from 'lucide-react';
import { lessonKey, tracks } from '../content';
import type { TrackId } from '../content/types';
import { useProgress, type ProgressState } from '../lib/progress';
import { Segmented } from '../components/ui/Controls';
import { Help } from '../components/ui/Help';
import { TrackIcon } from '../components/TrackIcon';
import { useMediaQuery } from '../lib/useMediaQuery';

interface Node {
  key: string;
  track: TrackId;
  title: string;
  label: string; // e.g. "2.3"
  chapterTitle: string;
  requires: string[];
  path: string;
}

/** Every lesson of every track, with prerequisites resolved to full keys. */
function buildNodes(): Map<string, Node> {
  const out = new Map<string, Node>();
  for (const t of tracks)
    t.chapters.forEach((c, ci) =>
      c.lessons.forEach((l, li) => {
        const key = lessonKey(t.id, c.id, l.id);
        out.set(key, {
          key,
          track: t.id,
          title: l.title,
          label: `${ci + 1}.${li + 1}`,
          chapterTitle: c.title,
          requires: (l.requires ?? []).map((r) => (r.split('/').length === 2 ? `${t.id}/${r}` : r)),
          path: `/${t.id}/${c.id}/${l.id}`,
        });
      })
    );
  return out;
}

const NODES = buildNodes();

/** Compact track names for the filter control. */
const SHORT_LABEL: Record<TrackId, string> = { cpp: 'C++', python: 'Polars', stats: 'Stats', llm: 'LLMs' };

function ancestors(key: string, acc = new Set<string>()) {
  for (const r of NODES.get(key)?.requires ?? []) {
    if (!acc.has(r)) {
      acc.add(r);
      ancestors(r, acc);
    }
  }
  return acc;
}
const dependents = (key: string) => [...NODES.values()].filter((n) => n.requires.includes(key)).map((n) => n.key);

type Status = 'done' | 'ready' | 'later';
function statusOf(n: Node, p: ProgressState): Status {
  if (p.lessons[n.key]?.completed) return 'done';
  return n.requires.every((r) => p.lessons[r]?.completed) ? 'ready' : 'later';
}

const NODE_H = 64;
const ROW_H = 132; // chapter label + node + vertical gap for edges
const LABEL_H = 26;
const GAP_X = 18;
const PAD = 46; // room for the side gutters used by long edges
const GAP = ROW_H - NODE_H - LABEL_H; // free vertical space between rows

type P = { x: number; y: number; w: number; row: number; col: number };

/** Polyline with rounded corners. */
function rounded(pts: [number, number][], r = 9) {
  let d = `M${pts[0][0]},${pts[0][1]}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const [x0, y0] = pts[i - 1];
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[i + 1];
    const l1 = Math.hypot(x1 - x0, y1 - y0);
    const l2 = Math.hypot(x2 - x1, y2 - y1);
    const rr = Math.min(r, l1 / 2, l2 / 2);
    const ax = x1 - ((x1 - x0) / (l1 || 1)) * rr;
    const ay = y1 - ((y1 - y0) / (l1 || 1)) * rr;
    const bx = x1 + ((x2 - x1) / (l2 || 1)) * rr;
    const by = y1 + ((y2 - y1) / (l2 || 1)) * rr;
    d += ` L${ax},${ay} Q${x1},${y1} ${bx},${by}`;
  }
  const last = pts[pts.length - 1];
  return d + ` L${last[0]},${last[1]}`;
}

/** Route an edge in the vertical layout (chapters top → bottom, lessons left → right). */
function edgePath(a: P, b: P, gutter: { left: number; right: number; lane: number; cols: number }) {
  const ax = a.x + a.w / 2;
  const bx = b.x + b.w / 2;
  if (a.row === b.row) {
    const y = a.y + NODE_H / 2;
    if (b.col === a.col + 1) return `M${a.x + a.w},${y} L${b.x - 4},${y}`;
    const y0 = a.y + NODE_H;
    const yd = y0 + GAP / 2 - 4;
    return rounded([[ax, y0], [ax, yd], [bx, yd], [bx, y0 + 4]]);
  }
  const yBelowA = a.y + NODE_H + GAP / 2;
  const yAboveB = b.y - LABEL_H - GAP / 2;
  if (b.row === a.row + 1) {
    return rounded([[ax, a.y + NODE_H], [ax, yBelowA], [bx, yBelowA], [bx, b.y - 4]], 12);
  }
  // skips one or more chapters: travel through the gap, down a side gutter, then back in
  const useLeft = (a.col + b.col) / 2 < (gutter.cols - 1) / 2 || (a.col + b.col) / 2 === (gutter.cols - 1) / 2 && gutter.lane % 2 === 0;
  const gx = useLeft ? gutter.left - 12 - gutter.lane * 6 : gutter.right + 12 + gutter.lane * 6;
  const off = (gutter.lane % 3) * 4 - 4;
  return rounded([[ax, a.y + NODE_H], [ax, yBelowA + off], [gx, yBelowA + off], [gx, yAboveB + off], [bx, yAboveB + off], [bx, b.y - 4]], 10);
}

function useWidth() {
  const [w, setW] = useState(800);
  const ref = useRef<HTMLDivElement | null>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    ro.observe(el);
    setW(el.getBoundingClientRect().width);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

function TrackGraph({
  trackId,
  p,
  focus,
  setFocus,
  lit,
}: {
  trackId: TrackId;
  p: ProgressState;
  focus: string | null;
  setFocus: (k: string | null) => void;
  lit: Set<string> | null;
}) {
  const track = tracks.find((t) => t.id === trackId)!;
  const [ref, width] = useWidth();
  const navigate = useNavigate();
  const cols = Math.max(...track.chapters.map((c) => c.lessons.length));
  const nodeW = Math.min(280, (width - PAD * 2 - GAP_X * (cols - 1)) / cols);
  const rowW = cols * nodeW + (cols - 1) * GAP_X;
  const left = (width - rowW) / 2;

  const pos = new Map<string, P>();
  track.chapters.forEach((c, ci) =>
    c.lessons.forEach((l, li) =>
      pos.set(lessonKey(track.id, c.id, l.id), { x: left + li * (nodeW + GAP_X), y: 8 + ci * ROW_H + LABEL_H, w: nodeW, row: ci, col: li })
    )
  );
  const height = 8 + track.chapters.length * ROW_H - GAP + 8;
  const nodes = [...NODES.values()].filter((n) => n.track === trackId);
  const edges = nodes.flatMap((n) => n.requires.filter((r) => pos.has(r)).map((r) => ({ from: r, to: n.key })));
  let laneCounter = 0;
  const lanes = edges.map((e) => (pos.get(e.to)!.row - pos.get(e.from)!.row > 1 ? laneCounter++ : 0));

  return (
    <section className={`card roadmap-track track-${track.id}`}>
      <header className="roadmap-track-head">
        <span className="track-badge sm">
          <TrackIcon id={track.id} />
        </span>
        <div>
          <h2>{track.title}</h2>
          <p>{track.tagline}</p>
        </div>
      </header>
      <div ref={ref} className="roadmap-canvas" style={{ height }} onPointerLeave={() => setFocus(null)}>
        <svg className="roadmap-edges" width={width} height={height}>
          <defs>
            <marker id={`rm-arrow-${trackId}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M0,0 L10,5 L0,10 z" fill="context-stroke" />
            </marker>
          </defs>
          {edges.map(({ from, to }, i) => {
            const on = lit ? lit.has(from) && lit.has(to) : false;
            return (
              <motion.path
                key={`${from}-${to}-${Math.round(width)}`}
                d={edgePath(pos.get(from)!, pos.get(to)!, { left, right: left + rowW, lane: lanes[i], cols })}
                fill="none"
                stroke={on ? 'var(--accent)' : 'var(--border-strong)'}
                strokeWidth={on ? 2.5 : 1.5}
                markerEnd={`url(#rm-arrow-${trackId})`}
                initial={{ pathLength: 0, opacity: 0 }}
                animate={{ pathLength: 1, opacity: lit ? (on ? 1 : 0.12) : 0.55 }}
                transition={{ pathLength: { duration: 0.7, delay: 0.1 + i * 0.02, ease: [0.22, 1, 0.36, 1] }, opacity: { duration: 0.2 } }}
              />
            );
          })}
        </svg>
        {track.chapters.map((c, ci) => (
          <div key={c.id} className="roadmap-colhead" style={{ left: left - 4, top: 8 + ci * ROW_H }}>
            <span className="chapter-pill">{ci + 1}</span> {c.title}
          </div>
        ))}
        {nodes.map((n, i) => {
          const pt = pos.get(n.key)!;
          const st = statusOf(n, p);
          const dim = lit && !lit.has(n.key);
          const external = n.requires.filter((r) => !pos.has(r));
          return (
            <motion.button
              key={n.key}
              className={`roadmap-node track-${n.track} ${st} ${focus === n.key ? 'focus' : ''}`}
              style={{ left: pt.x, top: pt.y, width: pt.w, height: NODE_H }}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: dim ? 0.3 : 1, y: 0 }}
              transition={{ delay: lit ? 0 : i * 0.02, duration: 0.25 }}
              onPointerEnter={(e) => e.pointerType === 'mouse' && setFocus(n.key)}
              onFocus={() => setFocus(n.key)}
              onClick={(e) => {
                if ((e.nativeEvent as PointerEvent).pointerType === 'mouse' || focus === n.key) navigate(n.path);
                else setFocus(n.key);
              }}
              title={`${n.chapterTitle} — ${n.title}`}
            >
              <span className={`side-dot ${st === 'done' ? 'done' : st === 'ready' ? 'visited' : ''}`}>{st === 'done' && <Check />}</span>
              <span className="rn-text">
                <small>{n.label}</small>
                <span>{n.title}</span>
              </span>
              {external.length > 0 && (
                <span
                  className={`rn-ext track-${NODES.get(external[0])!.track}`}
                  title={`Also builds on: ${external.map((r) => `${tracks.find((t) => t.id === NODES.get(r)!.track)!.title} ${NODES.get(r)!.label} ${NODES.get(r)!.title}`).join(', ')}`}
                >
                  <TrackIcon id={NODES.get(external[0])!.track} />
                </span>
              )}
            </motion.button>
          );
        })}
      </div>
      {nodes.some((n) => n.requires.some((r) => !pos.has(r))) && (
        <div className="roadmap-cross">
          {nodes.flatMap((n) =>
            n.requires
              .filter((r) => !pos.has(r))
              .map((r) => {
                const rn = NODES.get(r)!;
                return (
                  <span key={n.key + r}>
                    <b>{n.label}</b> {n.title} also builds on{' '}
                    <Link to={rn.path} className={`chip track-${rn.track}`}>
                      <TrackIcon id={rn.track} /> {tracks.find((t) => t.id === rn.track)!.title} {rn.label} · {rn.title}
                    </Link>
                  </span>
                );
              })
          )}
        </div>
      )}
    </section>
  );
}

export function Roadmap() {
  const p = useProgress();
  const narrow = useMediaQuery('(max-width: 600px)');
  const [filter, setFilter] = useState<'all' | TrackId>('all');
  const [mode, setMode] = useState<'graph' | 'list'>(narrow ? 'list' : 'graph');
  const [focus, setFocus] = useState<string | null>(null);

  const lit = useMemo(() => {
    if (!focus) return null;
    return new Set([focus, ...ancestors(focus), ...dependents(focus)]);
  }, [focus]);

  const shown = tracks.filter((t) => filter === 'all' || t.id === filter);

  return (
    <div className="roadmap">
      <h1 className="lesson-title" style={{ marginBottom: 6 }}>
        Roadmap
      </h1>
      <p className="lesson-sub" style={{ margin: 0 }}>
        Every lesson and what it builds on. Hover (or tap) a lesson to light up its prerequisite chain and what it unlocks.
        <Help title="How to read the roadmap">
          <p>
            Each box is a lesson; chapters run from top to bottom. An arrow <strong>A → B</strong> means <em>A is recommended
            before B</em>: B uses ideas that A introduces. Nothing is locked — you can open any lesson — but following the
            arrows gives the smoothest path.
          </p>
          <ul>
            <li>
              <strong>Green</strong> lessons are completed (you passed their quiz). <strong>Highlighted</strong> lessons are
              ready: all their prerequisites are done. Faded lessons still have open prerequisites.
            </li>
            <li>
              A small track icon in the corner of a lesson means it also builds on a lesson from <em>another</em> track —
              the links are listed under the graph (e.g. the Polars quant recipes assume the Statistics lesson on returns).
            </li>
            <li>On touch screens: tap once to highlight, tap again to open.</li>
          </ul>
        </Help>
      </p>
      <div className="row" style={{ margin: '18px 0 10px', justifyContent: 'space-between' }}>
        <Segmented
          value={filter}
          onChange={(v) => (setFilter(v), setFocus(null))}
          options={[{ value: 'all', label: 'All tracks' }, ...tracks.map((t) => ({ value: t.id, label: SHORT_LABEL[t.id] }))]}
        />
        <Segmented
          value={mode}
          onChange={setMode}
          options={[
            { value: 'graph', label: <span className="row" style={{ gap: 6 }}><Waypoints size={14} /> Graph</span> },
            { value: 'list', label: <span className="row" style={{ gap: 6 }}><List size={14} /> List</span> },
          ]}
        />
      </div>
      <div className="legend" style={{ marginBottom: 16 }}>
        <span><span className="side-dot done" style={{ width: 14, height: 14 }} /> completed</span>
        <span><span className="side-dot visited" style={{ width: 14, height: 14, borderColor: 'var(--accent)' }} /> ready to start</span>
        <span><span className="side-dot" style={{ width: 14, height: 14 }} /> has open prerequisites</span>
      </div>
      {mode === 'graph' ? (
        <div style={{ display: 'grid', gap: 22 }}>
          {shown.map((t) => (
            <TrackGraph key={t.id} trackId={t.id} p={p} focus={focus} setFocus={setFocus} lit={lit} />
          ))}
        </div>
      ) : (
        <RoadmapList filter={filter} p={p} />
      )}
    </div>
  );
}

function RoadmapList({ filter, p }: { filter: 'all' | TrackId; p: ProgressState }) {
  const shown = tracks.filter((t) => filter === 'all' || t.id === filter);
  return (
    <div className="roadmap-list" style={{ display: 'grid', gap: 18 }}>
      {shown.map((t) => (
        <section key={t.id} className={`card track-${t.id}`} style={{ padding: 18 }}>
          <div className="row" style={{ marginBottom: 8, fontWeight: 700 }}>
            <span className="track-badge sm">
              <TrackIcon id={t.id} />
            </span>
            {t.title}
          </div>
          {[...NODES.values()]
            .filter((n) => n.track === t.id)
            .map((n) => {
              const st = statusOf(n, p);
              return (
                <Link key={n.key} to={n.path} className="lesson-row" style={{ alignItems: 'flex-start' }}>
                  <span className={`side-dot ${st === 'done' ? 'done' : st === 'ready' ? 'visited' : ''}`} style={{ marginTop: 3 }}>
                    {st === 'done' && <Check />}
                  </span>
                  <div style={{ minWidth: 0 }}>
                    <div className="t">
                      <span className="muted" style={{ fontFamily: 'var(--font-mono)', fontSize: 12.5, marginRight: 6 }}>
                        {n.label}
                      </span>
                      {n.title}
                    </div>
                    {n.requires.length > 0 ? (
                      <div className="row" style={{ gap: 6, marginTop: 6 }}>
                        <span className="s">builds on</span>
                        {n.requires.map((r) => {
                          const rn = NODES.get(r)!;
                          return (
                            <span key={r} className={`chip ${p.lessons[r]?.completed ? 'chip-good' : ''}`}>
                              {rn.track !== n.track && <TrackIcon id={rn.track} />}
                              {rn.label} {rn.title}
                            </span>
                          );
                        })}
                      </div>
                    ) : (
                      <div className="s" style={{ marginTop: 4 }}>
                        No prerequisites — start here
                      </div>
                    )}
                  </div>
                  <ArrowRight size={16} className="muted" style={{ marginLeft: 'auto', flex: 'none', marginTop: 3 }} />
                </Link>
              );
            })}
        </section>
      ))}
    </div>
  );
}
