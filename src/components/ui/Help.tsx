import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { AnimatePresence, motion } from 'motion/react';
import { autoUpdate, flip, offset, shift, size, useFloating } from '@floating-ui/react-dom';
import { X } from 'lucide-react';
import { useMediaQuery } from '../../lib/useMediaQuery';

interface HelpProps {
  /** Heading of the popover. */
  title: string;
  /** The detailed explanation. */
  children: ReactNode;
  /** Optional inline text that also opens the popover (rendered with a dotted underline). */
  term?: ReactNode;
}

/**
 * The (?) button. Opens an anchored popover on desktop and a bottom sheet on mobile,
 * containing a detailed explanation of the thing next to it.
 */
export function Help({ title, children, term }: HelpProps) {
  const [open, setOpen] = useState(false);
  const mobile = useMediaQuery('(max-width: 640px)');
  const id = useId();
  const btnRef = useRef<HTMLButtonElement | null>(null);
  const { refs, floatingStyles } = useFloating({
    placement: 'bottom',
    strategy: 'fixed',
    whileElementsMounted: autoUpdate,
    middleware: [
      offset(10),
      flip({ padding: 12 }),
      shift({ padding: 12 }),
      size({
        padding: 12,
        apply({ availableHeight, elements }) {
          elements.floating.style.maxHeight = `${Math.min(560, Math.max(220, availableHeight))}px`;
        },
      }),
    ],
  });

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false);
    const onDown = (e: PointerEvent) => {
      const t = e.target as Node;
      if (refs.floating.current?.contains(t) || btnRef.current?.contains(t)) return;
      setOpen(false);
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('pointerdown', onDown);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('pointerdown', onDown);
    };
  }, [open, refs.floating]);

  const setBtn = (el: HTMLButtonElement | null) => {
    btnRef.current = el;
    refs.setReference(el);
  };

  const body = (
    <>
      <div className="popover-head">
        <span className="q">?</span>
        <h4 id={id}>{title}</h4>
        <button className="btn btn-ghost btn-sm btn-icon" onClick={() => setOpen(false)} aria-label="Close explanation">
          <X />
        </button>
      </div>
      <div className="popover-body prose">{children}</div>
    </>
  );

  return (
    <>
      {term && (
        <span className="help-term" onClick={() => setOpen((o) => !o)}>
          {term}
        </span>
      )}
      <button
        ref={setBtn}
        type="button"
        className="help-btn"
        aria-label={`Explain: ${title}`}
        aria-expanded={open}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((o) => !o);
        }}
      >
        ?
      </button>
      {createPortal(
        <AnimatePresence>
          {open &&
            (mobile ? (
              <>
                <motion.div
                  key="bd"
                  className="sheet-backdrop"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  onClick={() => setOpen(false)}
                />
                <motion.div
                  key="sheet"
                  ref={refs.setFloating}
                  role="dialog"
                  aria-labelledby={id}
                  className="popover sheet"
                  initial={{ y: '100%' }}
                  animate={{ y: 0 }}
                  exit={{ y: '100%' }}
                  transition={{ type: 'spring', damping: 30, stiffness: 320 }}
                  drag="y"
                  dragConstraints={{ top: 0, bottom: 0 }}
                  dragElastic={{ top: 0, bottom: 0.6 }}
                  onDragEnd={(_, info) => info.offset.y > 120 && setOpen(false)}
                >
                  <div className="sheet-grip" />
                  {body}
                </motion.div>
              </>
            ) : (
              <div ref={refs.setFloating} style={{ ...floatingStyles, zIndex: 80 }} key="pop">
                <motion.div
                  role="dialog"
                  aria-labelledby={id}
                  className="popover"
                  style={{ maxHeight: 'inherit' }}
                  initial={{ opacity: 0, scale: 0.94, y: -6 }}
                  animate={{ opacity: 1, scale: 1, y: 0 }}
                  exit={{ opacity: 0, scale: 0.96, y: -4 }}
                  transition={{ type: 'spring', damping: 26, stiffness: 380 }}
                >
                  {body}
                </motion.div>
              </div>
            ))}
        </AnimatePresence>,
        document.body
      )}
    </>
  );
}
