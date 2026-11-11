import { useMemo } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';

function render(tex: string, display: boolean) {
  try {
    return katex.renderToString(tex, { displayMode: display, throwOnError: false, strict: false });
  } catch {
    return tex;
  }
}

/** Inline math: <M>{'\\sigma^2'}</M> */
export function M({ children }: { children: string }) {
  const html = useMemo(() => render(children, false), [children]);
  return <span dangerouslySetInnerHTML={{ __html: html }} />;
}

/** Display math block. */
export function MB({ children }: { children: string }) {
  const html = useMemo(() => render(children, true), [children]);
  return <div className="math-block" dangerouslySetInnerHTML={{ __html: html }} />;
}
