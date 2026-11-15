import { useCallback, useEffect, useRef, useState, useSyncExternalStore, type KeyboardEvent, type PointerEvent } from 'react';
import { useMediaQuery } from './useMediaQuery';

/** Desktop sidebar: resizable width + collapsed state, persisted in localStorage. */
export const SIDEBAR_DEFAULT = 300;
export const SIDEBAR_MIN = 200;
export const SIDEBAR_MAX = 560;
export const SIDEBAR_STEP = 16;
const WIDTH_KEY = 'learn.sidebar.width';
const COLLAPSED_KEY = 'learn.sidebar.collapsed';
const MOBILE_QUERY = '(max-width: 860px)';

/** Largest allowed width for a viewport: min(560px, 50vw), never below the minimum. */
export function maxSidebarWidth(viewport: number): number {
  return Math.max(SIDEBAR_MIN, Math.min(SIDEBAR_MAX, Math.floor(viewport / 2)));
}

export function clampSidebarWidth(w: number, max = SIDEBAR_MAX): number {
  if (!Number.isFinite(w)) return SIDEBAR_DEFAULT;
  return Math.round(Math.min(Math.max(w, SIDEBAR_MIN), Math.max(SIDEBAR_MIN, max)));
}

/** Parse a stored width; anything missing or invalid falls back to the default. */
export function parseSidebarWidth(raw: string | null): number {
  if (raw == null || !/^\s*\d+(\.\d+)?\s*$/.test(raw)) return SIDEBAR_DEFAULT;
  return clampSidebarWidth(Number(raw));
}

export function parseSidebarCollapsed(raw: string | null): boolean {
  return raw === '1' || raw === 'true';
}

function read(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}
function write(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* storage unavailable */
  }
}

function useViewportWidth() {
  return useSyncExternalStore(
    (cb) => {
      window.addEventListener('resize', cb);
      return () => window.removeEventListener('resize', cb);
    },
    () => window.innerWidth
  );
}

/** True when a key event comes from somewhere the user is typing. */
function isTypingTarget(t: EventTarget | null): boolean {
  if (!(t instanceof HTMLElement)) return false;
  if (t.isContentEditable) return true;
  if (t.closest('input, textarea, select, [contenteditable]:not([contenteditable="false"]), .cm-editor, .monaco-editor')) return true;
  return false;
}

export function useSidebar() {
  const isMobile = useMediaQuery(MOBILE_QUERY);
  const viewport = useViewportWidth();
  const max = maxSidebarWidth(viewport);
  const [rawWidth, setRawWidth] = useState(() => parseSidebarWidth(read(WIDTH_KEY)));
  const [collapsed, setCollapsed] = useState(() => parseSidebarCollapsed(read(COLLAPSED_KEY)));
  const [resizing, setResizing] = useState(false);
  const drag = useRef<{ x: number; w: number } | null>(null);
  const width = clampSidebarWidth(rawWidth, max);

  useEffect(() => {
    if (!resizing) write(WIDTH_KEY, String(rawWidth));
  }, [rawWidth, resizing]);
  useEffect(() => write(COLLAPSED_KEY, collapsed ? '1' : '0'), [collapsed]);

  // While dragging: col-resize cursor and no text selection anywhere on the page.
  useEffect(() => {
    if (!resizing) return;
    document.body.classList.add('sidebar-resizing');
    return () => document.body.classList.remove('sidebar-resizing');
  }, [resizing]);

  const toggle = useCallback(() => setCollapsed((c) => !c), []);

  // Ctrl+B / Cmd+B (desktop only, not while typing).
  useEffect(() => {
    if (isMobile) return;
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey || e.key?.toLowerCase() !== 'b') return;
      if (e.defaultPrevented || e.isComposing || isTypingTarget(e.target)) return;
      e.preventDefault();
      toggle();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isMobile, toggle]);

  const set = (w: number) => setRawWidth(clampSidebarWidth(w, max));

  const handleProps = {
    role: 'separator',
    'aria-orientation': 'vertical' as const,
    'aria-label': 'Resize sidebar',
    'aria-controls': 'sidebar',
    'aria-valuenow': width,
    'aria-valuemin': SIDEBAR_MIN,
    'aria-valuemax': max,
    tabIndex: 0,
    title: 'Drag to resize · double-click to reset',
    onPointerDown(e: PointerEvent<HTMLDivElement>) {
      if (e.button !== 0) return;
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      drag.current = { x: e.clientX, w: width };
      setResizing(true);
    },
    onPointerMove(e: PointerEvent<HTMLDivElement>) {
      if (!drag.current) return;
      set(drag.current.w + e.clientX - drag.current.x);
    },
    onPointerUp(e: PointerEvent<HTMLDivElement>) {
      if (!drag.current) return;
      drag.current = null;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
      setResizing(false);
    },
    onPointerCancel() {
      drag.current = null;
      setResizing(false);
    },
    onLostPointerCapture() {
      drag.current = null;
      setResizing(false);
    },
    onDoubleClick() {
      set(SIDEBAR_DEFAULT);
    },
    onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
      const next =
        e.key === 'ArrowLeft' ? width - SIDEBAR_STEP
        : e.key === 'ArrowRight' ? width + SIDEBAR_STEP
        : e.key === 'Home' ? SIDEBAR_MIN
        : e.key === 'End' ? max
        : null;
      if (next == null) return;
      e.preventDefault();
      set(next);
    },
  };

  return { width, collapsed: collapsed && !isMobile, toggle, resizing, handleProps, isMobile };
}
